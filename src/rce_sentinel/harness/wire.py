"""Wire formats: render the neutral transcript for any provider and stream the reply back.

Four native formats (OpenAI chat, OpenAI Responses, Anthropic Messages, Gemini) plus a text
protocol for models without tool support and for the Claude CLI. Each request starts at the
richest level the model can read and steps down when the provider rejects it:

    NATIVE    the provider's own blocks replayed as they came (thinking stays valid)
    NEUTRAL   the same history without provider-only blocks
    TEXT      tool calls and results as plain text; any chat model can read this
"""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, ClassVar

import httpx

from rce_sentinel.harness.messages import Msg, ToolCall, merge_roles, new_call_id
from rce_sentinel.orchestrator.llm import ModelRegistry, ModelSpec, OpenAICompatProvider

NATIVE, NEUTRAL, TEXT = 0, 1, 2
RETRY = frozenset({408, 429, 500, 502, 503, 529})
MAX_WAIT_S = 10.0
# Accepted by Gemini in place of a signature on calls another model made.
GEMINI_FOREIGN_CALL = "skip_thought_signature_validator"
_CONTEXT = re.compile(r"context (length|window)|too long|too many tokens|maximum.{0,30}tokens|"
                      r"exceeds? .{0,40}(token|context)", re.I)
_NO_TOOLS = re.compile(r"\b(tools?|functions?)\b", re.I)


class ProviderError(Exception):
    """A model call failed. kind: "context" (prompt too big), "network" or "" (other)."""

    def __init__(self, message: str, status: int = 0, kind: str = ""):
        super().__init__(message)
        self.status = status
        self.kind = kind


class Cancelled(Exception):
    pass


@dataclass
class Reply:
    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    stop: str = ""   # end | tools | length | refusal | cut (it broke off)
    tokens_in: int = 0           # whole prompt, cached part included
    cached: int = 0
    tokens_out: int = 0
    cost: float | None = None    # provider-reported dollars
    native: Any = None           # provider blocks to replay to a model that reads them
    ttft_ms: float = 0.0
    seconds: float = 0.0
    level: int = NATIVE


def make_call(name: str, raw: Any, native_id: str = "") -> ToolCall:
    """A call with parsed arguments; anything but a JSON object is kept as `bad`."""
    args = raw
    if isinstance(raw, str):
        try:
            args = json.loads(raw or "{}", strict=False)
        except ValueError:
            args = None
    if not isinstance(args, dict):
        return ToolCall(new_call_id(), name, {}, native_id, str(raw)[:2000] or "null")
    return ToolCall(new_call_id(), name, args, native_id)


# --- request bodies ---------------------------------------------------------------------
Keep = Callable[[Msg], bool]


def _id(ids: dict[str, str], call_id: str) -> str:
    return ids.get(call_id, call_id)


def _result(m: Msg) -> str:
    return m.text if m.ok else f"ERROR: {m.text}"


def chat_body(spec: ModelSpec, system: str, msgs: list[Msg], tools: list[dict[str, Any]],
              max_tokens: int, keep: Keep) -> dict[str, Any]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    ids: dict[str, str] = {}
    for m in msgs:
        if m.role == "user":
            out.append({"role": "user", "content": m.text})
        elif m.role == "tool":
            out.append({"role": "tool", "tool_call_id": _id(ids, m.call_id),
                        "content": _result(m)})
        elif keep(m):
            ids.update({c.id: c.native_id for c in m.calls})
            out.append(m.native["data"])   # type: ignore[index]
        else:
            row: dict[str, Any] = {"role": "assistant", "content": m.text}
            if m.calls:
                row["tool_calls"] = [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.name, "arguments": json.dumps(c.args)}}
                    for c in m.calls]
            if spec.family == "deepseek" and tools:
                row["reasoning_content"] = ""   # required field with tools
            out.append(row)
    body: dict[str, Any] = {"model": spec.wire or spec.id, "messages": out, "stream": True,
                            "stream_options": {"include_usage": True},
                            "max_tokens": max_tokens}
    if tools:
        body["tools"] = [{"type": "function", "function": t} for t in tools]
    return body


def messages_body(spec: ModelSpec, system: str, msgs: list[Msg], tools: list[dict[str, Any]],
                  max_tokens: int, keep: Keep) -> dict[str, Any]:
    out: list[dict[str, Any]] = []
    ids: dict[str, str] = {}
    for m in msgs:
        if m.role == "tool":
            block = {"type": "tool_result", "tool_use_id": _id(ids, m.call_id),
                     "content": m.text or "(no output)", "is_error": not m.ok}
            # Parallel results must share one user message.
            if out and out[-1]["role"] == "user" and out[-1]["content"][0][
                    "type"] == "tool_result":
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif m.role == "user":
            out.append({"role": "user", "content": [{"type": "text", "text": m.text}]})
        elif keep(m):
            ids.update({c.id: c.native_id for c in m.calls})
            out.append({"role": "assistant", "content": m.native["data"]})  # type: ignore[index]
        else:
            blocks: list[dict[str, Any]] = []
            if m.text.strip() or not m.calls:
                blocks.append({"type": "text", "text": m.text.strip() or "(no reply)"})
            blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.args}
                       for c in m.calls]
            out.append({"role": "assistant", "content": blocks})
    mark = {"cache_control": {"type": "ephemeral"}}
    if out and out[-1]["role"] == "user":
        *head, last = out[-1]["content"]
        out[-1] = {"role": "user", "content": [*head, {**last, **mark}]}
    body: dict[str, Any] = {"model": spec.wire or spec.id, "max_tokens": max_tokens,
                            "stream": True, "messages": out,
                            "system": [{"type": "text", "text": system, **mark}]}
    if tools:
        body["tools"] = [{"name": t["name"], "description": t["description"],
                          "input_schema": t["parameters"]} for t in tools]
    return body


def responses_body(spec: ModelSpec, system: str, msgs: list[Msg], tools: list[dict[str, Any]],
                   max_tokens: int, keep: Keep) -> dict[str, Any]:
    out: list[dict[str, Any]] = []
    ids: dict[str, str] = {}
    for m in msgs:
        if m.role == "user":
            out.append({"role": "user", "content": [{"type": "input_text", "text": m.text}]})
        elif m.role == "tool":
            out.append({"type": "function_call_output", "call_id": _id(ids, m.call_id),
                        "output": _result(m)})
        elif keep(m):
            ids.update({c.id: c.native_id for c in m.calls})
            out += m.native["data"]   # type: ignore[index]
        else:
            if m.text or not m.calls:
                out.append({"role": "assistant", "content": [
                    {"type": "output_text", "text": m.text or "(no reply)"}]})
            out += [{"type": "function_call", "call_id": c.id, "name": c.name,
                     "arguments": json.dumps(c.args)} for c in m.calls]
    body: dict[str, Any] = {"model": spec.wire or spec.id, "instructions": system,
                            "input": out, "stream": True, "store": False,
                            "include": ["reasoning.encrypted_content"],
                            "max_output_tokens": max(max_tokens, 1024)}
    if tools:
        body["tools"] = [{"type": "function", "strict": False, **t} for t in tools]
    return body


def _gemini_schema(node: Any) -> Any:
    """Gemini rejects additionalProperties in function schemas."""
    if isinstance(node, dict):
        return {k: _gemini_schema(v) for k, v in node.items() if k != "additionalProperties"}
    return node


def gemini_body(spec: ModelSpec, system: str, msgs: list[Msg], tools: list[dict[str, Any]],
                max_tokens: int, keep: Keep) -> dict[str, Any]:
    out: list[dict[str, Any]] = []
    for m in msgs:
        if m.role == "tool":
            part = {"functionResponse": {"name": m.name, "response": {"result": _result(m)}}}
            if out and out[-1]["role"] == "user" and "functionResponse" in out[-1]["parts"][0]:
                out[-1]["parts"].append(part)
            else:
                out.append({"role": "user", "parts": [part]})
        elif m.role == "user":
            out.append({"role": "user", "parts": [{"text": m.text}]})
        elif keep(m):
            out.append({"role": "model", "parts": m.native["data"]})   # type: ignore[index]
        else:
            parts: list[dict[str, Any]] = []
            if m.text or not m.calls:
                parts.append({"text": m.text or "(no reply)"})
            for i, c in enumerate(m.calls):
                call: dict[str, Any] = {"functionCall": {"name": c.name, "args": c.args}}
                if i == 0:
                    call["thoughtSignature"] = GEMINI_FOREIGN_CALL
                parts.append(call)
            out.append({"role": "model", "parts": parts})
    body: dict[str, Any] = {"systemInstruction": {"parts": [{"text": system}]},
                            "contents": out,
                            "generationConfig": {"maxOutputTokens": max(max_tokens, 1024)}}
    if tools:
        body["tools"] = [{"functionDeclarations": [
            {**t, "parameters": _gemini_schema(t["parameters"])} for t in tools]}]
    return body


BODIES = {"chat": chat_body, "messages": messages_body, "responses": responses_body,
          "gemini": gemini_body}


# --- text protocol ----------------------------------------------------------------------
def tool_manual(tools: list[dict[str, Any]]) -> str:
    """How a model without native tools calls them."""
    rows = []
    for t in tools:
        props = t["parameters"]["properties"]
        need = set(t["parameters"].get("required", []))
        args = ", ".join(f"{k}{'' if k in need else '?'}: {v.get('type', 'string')}"
                         for k, v in props.items())
        rows.append(f"- {t['name']}({args}): {t['description']}")
    return ("\n\nTOOLS\nTo call a tool, end your reply with one or more blocks like this, "
            "then stop:\n```tool\n{\"name\": \"read_file\", \"args\": {\"path\": \"a.py\"}}\n"
            "```\nThe block holds one JSON object; escape newlines in strings as \\n. "
            "These blocks are the only way to call a tool. The user runs them and sends the "
            "output in the next message; never write output yourself. A reply with no tool "
            "block is final.\n" + "\n".join(rows))


def as_text(msgs: list[Msg], nonce: str) -> list[Msg]:
    """The transcript with calls and results as text, for models without tools."""
    plain = []
    for m in msgs:
        if m.role == "assistant":
            blocks = [f"```tool\n{json.dumps({'name': c.name, 'args': c.args})}\n```"
                      for c in m.calls]
            plain.append(Msg("assistant", "\n".join([m.text, *blocks]).strip()
                             or "(no reply)", m.seq))
        elif m.role == "tool":
            plain.append(Msg("user", f"<result-{nonce} tool=\"{m.name}\" ok=\"{m.ok}\">\n"
                                     f"{m.text}\n</result-{nonce}>", m.seq))
        else:
            plain.append(Msg("user", m.text, m.seq))
    return merge_roles(plain)


def turn_blocks(plain: list[Msg], nonce: str) -> list[str]:
    """The conversation as text blocks of one CLI message, one block per turn.

    Blocks are only ever appended, so the cache entry of the last call is a prefix of the
    next one. Tags carry a per-session nonce, so file contents cannot fake a turn.
    """
    lead = ("The conversation so far follows, one block per turn. Write the next assistant "
            "turn: only its content, without tags.")
    return [lead] + [f"<turn-{nonce} role=\"{m.role}\">\n{m.text}\n</turn-{nonce}>"
                     for m in plain]


def invented(text: str, nonce: str) -> int:
    """Where a reply starts to make up results or turns; -1 when it does not."""
    spots = [i for tag in ("result", "turn") if (i := text.find(f"<{tag}-{nonce}")) >= 0]
    return min(spots, default=-1)


NUDGE = ("\n\n[Reminder: call a tool with a ```tool block and stop there, or give your final "
         "answer. Do not write tool output.]")
# Our own block first, then the habits models fall back to: Hermes tags, Claude's XML, and
# the bare JSON object.
_OPENERS = ("```tool", "<tool_call>", "<function_calls>", "<invoke", '{"name":')
_OPEN = re.compile(r"^[ \t]*(?:```tool\b|<tool_call>|<(?:\w+:)?function_calls>|"
                   r"<(?:\w+:)?invoke(?:_tool)?[ >]|"
                   r"(?=\{\s*\"name\":\s*\"\w+\",\s*\"(?:args|arguments|parameters)\":))", re.M)
_INVOKE = re.compile(r"<(?:\w+:)?invoke(?:_tool)?(?:\s+name=\"([^\"]+)\")?\s*>(.*?)"
                     r"</(?:\w+:)?invoke(?:_tool)?>", re.S)
_PARAM = re.compile(r"<(?:\w+:)?parameter\s+name=\"([^\"]+)\"\s*>(.*?)</(?:\w+:)?parameter>",
                    re.S)
_CLOSERS = re.compile(r"\s*(?:```|</tool_call>|</(?:\w+:)?function_calls>)?\s*")


def json_call(obj: dict[str, Any]) -> ToolCall:
    """A call written as JSON; arguments may sit beside the name instead of under args."""
    for key in ("args", "arguments", "parameters"):
        if key in obj:
            return make_call(str(obj.get("name", "")), obj[key])
    return make_call(str(obj.get("name", "")), {k: v for k, v in obj.items() if k != "name"})


def _xml_call(m: re.Match[str]) -> ToolCall:
    params = dict(_PARAM.findall(m.group(2)))
    if m.group(1):
        return make_call(m.group(1), params)
    return make_call(params.get("name", "").strip(), params.get("args", params))


def parse_text_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Visible text, and the calls of the first run of tool blocks.

    Anything after that run is dropped: it is a result the model made up.
    """
    first = _OPEN.search(text)
    if not first:
        return text.strip(), []
    calls: list[ToolCall] = []
    dec = json.JSONDecoder(strict=False)
    pos: int = first.start()
    while m := _OPEN.match(text, pos):
        if "function_calls" in m.group():
            pos = m.end()
        elif "invoke" in m.group():
            got = _INVOKE.search(text, pos)
            calls.append(_xml_call(got) if got else make_call("", text[pos:]))
            pos = got.end() if got else len(text)
        else:
            start = text.find("{", m.end())
            try:
                if start < 0 or text[m.end():start].strip():
                    raise ValueError("no JSON object")
                obj, pos = dec.raw_decode(text, start)
                calls.append(json_call(obj))
            except ValueError:
                end = text.find("\n```", m.end())
                calls.append(make_call("", text[m.end():end if end > 0 else len(text)]))
                pos = end + 1 if end > 0 else len(text)
        pos = _CLOSERS.match(text, pos).end()   # type: ignore[union-attr]
    return text[:first.start()].strip(), calls


class HideTools:
    """Live text without the tool block, which the app shows as a card instead."""

    def __init__(self) -> None:
        self.text = ""
        self.sent = 0

    def feed(self, piece: str) -> str:
        self.text += piece
        got = _OPEN.search(self.text, max(self.sent - 1, 0))
        end = got.start() if got else len(self.text) - self._partial()
        out, self.sent = self.text[self.sent:end], max(self.sent, end)
        return out

    def _partial(self) -> int:
        """Length of a last line that could still turn into a tool block."""
        line = self.text[self.text.rfind("\n") + 1:]
        head = line.lstrip()
        return len(line) if any(o.startswith(head) or head.startswith(o)
                                for o in _OPENERS) else 0


def rescue(reply: Reply, names: set[str]) -> None:
    """A small model may write its call as bare JSON text; take it as the call it is."""
    try:
        obj = json.loads(reply.text.strip().removeprefix("```json").strip("`\n "))
    except ValueError:
        return
    if isinstance(obj, dict) and obj.get("name") in names:
        reply.text, reply.calls = "", [json_call(obj)]
        reply.native = None


# --- stream parsers ---------------------------------------------------------------------
class ChatStream:
    def __init__(self) -> None:
        self.r = Reply()
        self.calls: list[dict[str, Any]] = []
        self.extra: dict[str, Any] = {}

    def feed(self, ev: dict[str, Any]) -> str:
        if err := ev.get("error"):
            raise ProviderError(str(err.get("message") if isinstance(err, dict) else err)[:400])
        if u := ev.get("usage"):
            self.r.tokens_in = int(u.get("prompt_tokens") or 0)
            self.r.tokens_out = int(u.get("completion_tokens") or 0)
            self.r.cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens")
                                or u.get("prompt_cache_hit_tokens") or 0)
            if isinstance(u.get("cost"), int | float):
                self.r.cost = float(u["cost"])
        choice = (ev.get("choices") or [{}])[0]
        d = choice.get("delta") or {}
        for key in ("reasoning_content", "reasoning"):
            if d.get(key):
                self.extra[key] = self.extra.get(key, "") + d[key]
        if d.get("reasoning_details"):
            self.extra.setdefault("reasoning_details", []).extend(d["reasoning_details"])
        for tc in d.get("tool_calls") or []:
            self._call(tc)
        if ev.get("closed"):   # [DONE] without a finish_reason
            self.r.stop = self.r.stop or "end"
        if fin := choice.get("finish_reason"):
            self.r.stop = {"length": "length", "content_filter": "refusal"}.get(fin, "end")
        piece = d.get("content") or ""
        self.r.text += piece
        return piece

    def _call(self, tc: dict[str, Any]) -> None:
        i = int(tc.get("index") or 0)
        fn = tc.get("function") or {}
        cur = next((c for c in reversed(self.calls) if c["index"] == i), None)
        # Some servers send every parallel call with index 0 and a new id.
        if cur is None or (tc.get("id") and cur["id"] and tc["id"] != cur["id"]):
            cur = {"index": i, "id": tc.get("id") or "", "name": "", "arguments": "",
                   "extra": {}}
            self.calls.append(cur)
        cur["id"] = cur["id"] or tc.get("id") or ""
        cur["name"] += fn.get("name") or ""
        cur["arguments"] += fn.get("arguments") or ""
        if tc.get("extra_content"):
            cur["extra"]["extra_content"] = tc["extra_content"]

    def done(self) -> Reply:
        for c in self.calls:
            c["id"] = c["id"] or new_call_id()
            self.r.calls.append(make_call(c["name"], c["arguments"], c["id"]))
        if self.extra or any(c["extra"] for c in self.calls):
            self.r.native = {"role": "assistant", "content": self.r.text, **self.extra}
            if self.calls:
                self.r.native["tool_calls"] = [
                    {"id": c["id"], "type": "function", **c["extra"],
                     "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                    for c in self.calls]
        return self.r


class MessagesStream:
    STOPS: ClassVar = {"max_tokens": "length", "refusal": "refusal",
                       "model_context_window_exceeded": "length"}

    def __init__(self) -> None:
        self.r = Reply()
        self.blocks: dict[int, dict[str, Any]] = {}
        self.raw: dict[int, str] = {}

    def _usage(self, u: dict[str, Any]) -> None:
        if "input_tokens" in u:
            self.r.cached = int(u.get("cache_read_input_tokens") or 0)
            self.r.tokens_in = (int(u.get("input_tokens") or 0) + self.r.cached
                                + int(u.get("cache_creation_input_tokens") or 0))
        self.r.tokens_out = int(u.get("output_tokens") or self.r.tokens_out)

    def feed(self, ev: dict[str, Any]) -> str:
        kind, i = ev.get("type"), int(ev.get("index") or 0)
        if kind == "error":
            err = ev.get("error") or {}
            raise ProviderError(str(err.get("message") or err)[:400],
                                529 if err.get("type") == "overloaded_error" else 0)
        if kind == "message_start":
            self._usage((ev.get("message") or {}).get("usage") or {})
        elif kind == "message_delta":
            self._usage(ev.get("usage") or {})
            stop = (ev.get("delta") or {}).get("stop_reason")
            self.r.stop = self.STOPS.get(stop or "", "end")
        elif kind == "content_block_start":
            self.blocks[i] = dict(ev.get("content_block") or {})
        elif kind == "content_block_delta":
            d, b = ev.get("delta") or {}, self.blocks.setdefault(i, {"type": "text"})
            if d.get("type") == "text_delta":
                b["text"] = b.get("text", "") + d["text"]
                self.r.text += d["text"]
                return str(d["text"])
            if d.get("type") == "input_json_delta":
                self.raw[i] = self.raw.get(i, "") + d.get("partial_json", "")
            elif d.get("type") == "thinking_delta":
                b["thinking"] = b.get("thinking", "") + d.get("thinking", "")
            elif d.get("type") == "signature_delta":
                b["signature"] = b.get("signature", "") + d.get("signature", "")
        return ""

    def done(self) -> Reply:
        data = []
        for i, b in sorted(self.blocks.items()):
            if b.get("type") == "tool_use":
                raw = self.raw.get(i) or json.dumps(b.get("input") or {})
                call = make_call(b.get("name", ""), raw, b.get("id", ""))
                self.r.calls.append(call)
                b = {**b, "input": call.args}
            if b.get("type") == "text" and not b.get("text"):
                continue   # the API rejects empty text blocks
            data.append(b)
        self.r.native = data or None
        return self.r


class ResponsesStream:
    def __init__(self) -> None:
        self.r = Reply()
        self.items: list[dict[str, Any]] = []

    def feed(self, ev: dict[str, Any]) -> str:
        kind = ev.get("type", "")
        if kind == "error" or kind == "response.failed":
            err = ev.get("error") or (ev.get("response") or {}).get("error") or ev
            raise ProviderError(str(err.get("message") or err)[:400])
        if kind == "response.output_item.done":
            self.items.append(ev["item"])
        elif kind in ("response.completed", "response.incomplete"):
            resp = ev.get("response") or {}
            u = resp.get("usage") or {}
            self.r.tokens_in = int(u.get("input_tokens") or 0)
            self.r.tokens_out = int(u.get("output_tokens") or 0)
            self.r.cached = int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0)
            self.r.stop = "end"
            if kind == "response.incomplete":
                why = (resp.get("incomplete_details") or {}).get("reason")
                self.r.stop = "refusal" if why == "content_filter" else "length"
        elif kind == "response.output_text.delta":
            self.r.text += ev.get("delta", "")
            return str(ev.get("delta", ""))
        return ""

    def done(self) -> Reply:
        self.r.calls = [make_call(i.get("name", ""), i.get("arguments", ""),
                                  i.get("call_id", ""))
                        for i in self.items if i.get("type") == "function_call"]
        self.r.native = self.items or None
        return self.r


class GeminiStream:
    def __init__(self) -> None:
        self.r = Reply()
        self.parts: list[dict[str, Any]] = []

    def feed(self, ev: dict[str, Any]) -> str:
        if err := ev.get("error"):
            raise ProviderError(str(err.get("message") or err)[:400], int(err.get("code") or 0))
        if u := ev.get("usageMetadata"):
            self.r.tokens_in = int(u.get("promptTokenCount") or 0)
            self.r.tokens_out = (int(u.get("candidatesTokenCount") or 0)
                                 + int(u.get("thoughtsTokenCount") or 0))
            self.r.cached = int(u.get("cachedContentTokenCount") or 0)
        cand = (ev.get("candidates") or [{}])[0]
        if fin := cand.get("finishReason"):
            self.r.stop = {"MAX_TOKENS": "length", "STOP": "end"}.get(fin, "refusal")
        piece = ""
        for part in (cand.get("content") or {}).get("parts") or []:
            self.parts.append(part)
            if part.get("text") and not part.get("thought"):
                piece += part["text"]
        self.r.text += piece
        return piece

    def done(self) -> Reply:
        self.r.calls = [make_call(p["functionCall"].get("name", ""),
                                  p["functionCall"].get("args") or {},
                                  p["functionCall"].get("id") or "")
                        for p in self.parts if "functionCall" in p]
        self.r.native = self.parts or None
        return self.r


STREAMS = {"chat": ChatStream, "messages": MessagesStream, "responses": ResponsesStream,
           "gemini": GeminiStream}


# --- transport --------------------------------------------------------------------------
_END = object()


def cancellable(gen: Iterator[Any], cancel: threading.Event,
                on_cancel: Callable[[], None] | None = None) -> Iterator[Any]:
    """Items of a blocking generator, but a cancel takes effect at once."""
    q: queue.Queue[Any] = queue.Queue()

    def pump() -> None:
        try:
            for item in gen:
                if cancel.is_set():   # never _END: a cut reply must not pass as complete
                    q.put(Cancelled())
                    return
                q.put(item)
            q.put(_END)
        except Exception as exc:   # handed to the consumer
            q.put(exc)
        finally:
            gen.close()   # type: ignore[attr-defined]

    threading.Thread(target=pump, daemon=True).start()
    while True:
        try:
            item = q.get(timeout=0.1)
        except queue.Empty:
            if cancel.is_set():
                if on_cancel:
                    on_cancel()
                raise Cancelled from None
            continue
        if item is _END:
            return
        if isinstance(item, Exception):
            if isinstance(item, Cancelled) and on_cancel:
                on_cancel()
            raise item
        yield item


def _message_of(raw: bytes) -> str:
    try:
        data = json.loads(raw)
        data = data[0] if isinstance(data, list) else data
        err = data.get("error", data)
        return str(err.get("message") if isinstance(err, dict) else err)[:400]
    except (ValueError, AttributeError, IndexError):
        return raw.decode(errors="replace").strip()[:400]


class Wire:
    """Calls any configured model. One pooled HTTP client, so a switch back to a provider
    skips the TLS handshake."""

    def __init__(self, registry: ModelRegistry, retries: int = 2):
        self.reg = registry
        self.retries = retries
        self.http = httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0),
                                 follow_redirects=False)
        self.level: dict[str, int] = {}   # model id -> richest level it accepts

    def is_cli(self, spec: ModelSpec) -> bool:
        return self.reg.providers[spec.provider].get("kind") == "claude-cli"

    def start_level(self, spec: ModelSpec) -> int:
        return TEXT if self.is_cli(spec) else self.level.get(spec.id, NATIVE)

    def replays(self, spec: ModelSpec, m: Msg, view_key: str) -> bool:
        """Whether this model can read the blocks another call left behind.

        Claude thinking is bound to the conversation it was made in, so it is replayed to
        any Claude model but only under the same view of the history. Other providers'
        reasoning is readable by the model that wrote it.
        """
        n = m.native
        if not n or n["api"] != spec.api:
            return False
        if spec.api == "messages":
            return bool(n["family"] == spec.family and n["view"] == view_key)
        return bool(n["model"] == spec.id)

    # --- one call ----------------------------------------------------------------------
    def stream(self, spec: ModelSpec, system: str, msgs: list[Msg],
               tools: list[dict[str, Any]], *, max_tokens: int, view_key: str, nonce: str,
               on_text: Callable[[str], None], cancel: threading.Event) -> Reply:
        t0 = time.monotonic()
        while True:
            level = self.start_level(spec)
            try:
                reply = self._once(spec, system, msgs, tools, max_tokens, view_key, nonce,
                                   on_text, cancel, level, t0)
                if reply.stop == "invented" and not reply.calls:
                    reminded = [*msgs, Msg("user", NUDGE.strip())]
                    reply = self._once(spec, system, reminded, tools, max_tokens, view_key,
                                       nonce, on_text, cancel, level, t0)
            except ProviderError as exc:
                if not self._step_down(spec, exc, level, msgs, view_key):
                    raise
                continue
            reply.seconds = time.monotonic() - t0
            reply.level = level
            if reply.native is not None:
                reply.native = {"api": spec.api, "family": spec.family, "model": spec.id,
                                "view": view_key, "data": reply.native}
            if reply.stop == "invented":
                reply.stop = "end"
            if not reply.calls:
                rescue(reply, {t["name"] for t in tools})
            if reply.calls and reply.stop == "end":
                reply.stop = "tools"
            return reply

    def _step_down(self, spec: ModelSpec, exc: ProviderError, level: int, msgs: list[Msg],
                   view_key: str) -> bool:
        """After a 400, drop to a plainer rendering when that could help."""
        if exc.status not in (400, 404, 422) or exc.kind or self.is_cli(spec):
            return False
        if level == NATIVE and any(self.replays(spec, m, view_key) for m in msgs):
            self.level[spec.id] = NEUTRAL
            return True
        if level < TEXT and _NO_TOOLS.search(str(exc)):
            self.level[spec.id] = TEXT
            return True
        return False

    def _once(self, spec: ModelSpec, system: str, msgs: list[Msg],
              tools: list[dict[str, Any]], max_tokens: int, view_key: str, nonce: str,
              on_text: Callable[[str], None], cancel: threading.Event, level: int,
              t0: float) -> Reply:
        hide = HideTools() if level == TEXT else None
        if level == TEXT:
            msgs, system, tools = as_text(msgs, nonce), system + tool_manual(tools), []
        if self.is_cli(spec):
            parser: Any = MessagesStream()
            cli = _Cli(self.reg, spec, system, turn_blocks(msgs, nonce), max_tokens)
            events: Iterator[Any] = cancellable(cli.events(), cancel, cli.kill)
        else:
            cli = None
            parser = STREAMS[spec.api]()
            body = BODIES[spec.api](spec, system, msgs, tools, max_tokens,
                                    lambda m: level == NATIVE
                                    and self.replays(spec, m, view_key))
            events = cancellable(self._http(spec, body, cancel), cancel)
        ttft, cut = 0.0, -1
        for ev in events:
            piece = parser.feed(ev)
            if piece and not ttft:
                ttft = (time.monotonic() - t0) * 1000
            shown = hide.feed(piece) if hide else piece
            if hide and piece and (cut := invented(hide.text, nonce)) >= 0:
                break   # stop paying for made-up output
            if shown:
                on_text(shown)
        reply: Reply = parser.done()
        reply.stop = reply.stop or ("end" if cli else "cut")   # the CLI reports its own errors
        reply.ttft_ms = ttft or (time.monotonic() - t0) * 1000
        if cut >= 0:
            if cli:
                cli.kill()
            sent = sum(m.size() for m in msgs) + len(system)
            reply.tokens_in = reply.tokens_in or sent // 4
            reply.tokens_out = max(reply.tokens_out, len(reply.text) // 4)
            reply.text, reply.stop = reply.text[:cut], "invented"
        elif cli:
            cli.finish(reply)
        if hide:
            reply.text, reply.calls = parse_text_calls(reply.text)
            reply.native = None
        return reply

    # --- HTTP --------------------------------------------------------------------------
    def _request(self, spec: ModelSpec, body: dict[str, Any]
                 ) -> tuple[str, dict[str, str], dict[str, Any]]:
        p = self.reg.providers[spec.provider]
        key = os.environ.get(p.get("api_key_env", ""), "")
        base = self.reg.base_url(spec.provider, spec.api)
        if spec.api == "messages":
            return base + "/messages", {"x-api-key": key,
                                        "anthropic-version": "2023-06-01"}, body
        if spec.api == "gemini":
            name = spec.wire or spec.id
            return (f"{base}/models/{name}:streamGenerateContent?alt=sse",
                    {"x-goog-api-key": key}, body)
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        if p.get("kind") == "openrouter":
            routing = OpenAICompatProvider(self.reg).openrouter_routing(spec, p)
            body = {**body, **routing}
        path = "/responses" if spec.api == "responses" else "/chat/completions"
        return base + path, headers, body

    def _http(self, spec: ModelSpec, body: dict[str, Any], cancel: threading.Event
              ) -> Iterator[dict[str, Any]]:
        """Server-sent events as dicts; retries only before the first byte arrives."""
        url, headers, body = self._request(spec, body)
        for attempt in range(self.retries + 1):
            last = attempt == self.retries
            try:
                with self.http.stream("POST", url, json=body, headers=headers) as resp:
                    if resp.status_code == 200:
                        yield from self._sse(resp)
                        return
                    text = _message_of(resp.read())
                    status, wait = resp.status_code, resp.headers.get("retry-after", "")
            except httpx.ConnectError as exc:
                if last:
                    raise ProviderError(f"cannot reach {spec.provider}: {exc}",
                                        kind="network") from exc
                status, text, wait = 503, str(exc), ""
            except httpx.HTTPError as exc:   # mid-stream: a retry would repeat text
                raise ProviderError(f"{spec.provider}: {type(exc).__name__}",
                                    kind="network") from exc
            if status not in RETRY or last:
                kind = "context" if status in (400, 413) and _CONTEXT.search(text) else ""
                raise ProviderError(f"HTTP {status}: {text}", status, kind)
            pause = float(wait) if wait.replace(".", "", 1).isdigit() else 1.0 + attempt
            if cancel.wait(min(pause, MAX_WAIT_S)):
                raise Cancelled

    @staticmethod
    def _sse(resp: httpx.Response) -> Iterator[dict[str, Any]]:
        for line in resp.iter_lines():
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                yield {"closed": True}
                return
            try:
                ev = json.loads(raw)
            except ValueError:
                continue
            if isinstance(ev, dict):
                yield ev

    # --- pre-warm ----------------------------------------------------------------------
    def prewarm(self, spec: ModelSpec, system: str, msgs: list[Msg],
                tools: list[dict[str, Any]], view_key: str) -> float | None:
        """Have a model read the context before the next message is typed.

        Returns milliseconds, or None when the provider has no way to do it.
        """
        local = bool(self.reg.providers[spec.provider].get("local")) and not spec.egress
        level = self.start_level(spec)
        if level == TEXT or not (local or spec.provider == "anthropic"):
            return None
        body = BODIES[spec.api](spec, system, msgs, tools, 1 if local else 0,
                                lambda m: level == NATIVE and self.replays(spec, m, view_key))
        body.pop("stream_options", None)
        url, headers, body = self._request(spec, {**body, "stream": False})
        t0 = time.monotonic()
        try:
            resp = self.http.post(url, json=body, headers=headers)
        except httpx.HTTPError:
            return None
        return (time.monotonic() - t0) * 1000 if resp.status_code == 200 else None


class _Cli:
    """One headless `claude -p` call as a stream of Anthropic events."""

    def __init__(self, reg: ModelRegistry, spec: ModelSpec, system: str, blocks: list[str],
                 max_tokens: int):
        self.spec, self.blocks = spec, blocks
        self.system = system
        self.budget = reg.providers[spec.provider].get("max_budget_usd", 2.0)
        self.max_tokens = max_tokens
        self.proc: subprocess.Popen[str] | None = None
        self.lines: list[str] = []

    def kill(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.kill()

    def events(self) -> Iterator[dict[str, Any]]:
        from rce_sentinel.orchestrator.seat import _DROP_ENV, SeatError, command

        env = {k: v for k, v in os.environ.items() if k not in _DROP_ENV}
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(self.max_tokens)
        try:
            cmd = [*command(self.spec, self.system, self.budget), "--include-partial-messages",
                   "--input-format", "stream-json"]
        except SeatError as exc:
            raise ProviderError(str(exc)) from exc
        with tempfile.TemporaryDirectory(prefix="rce-seat-") as cwd, \
                tempfile.TemporaryFile("w+") as err:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=err, text=True, cwd=cwd, env=env)
            try:
                assert self.proc.stdin and self.proc.stdout
                content = [{"type": "text", "text": b} for b in self.blocks]
                self.proc.stdin.write(json.dumps({"type": "user", "message": {
                    "role": "user", "content": content}}) + "\n")
                self.proc.stdin.close()
                for line in self.proc.stdout:
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    if ev.get("type") == "stream_event":
                        yield ev["event"]
                    elif ev.get("type") in ("assistant", "result"):
                        self.lines.append(line)
                        if ev["type"] == "result":
                            return   # do not wait for the process to wind down
                if self.proc.wait() != 0 and not self.lines:
                    err.seek(0)
                    raise ProviderError(f"claude CLI: {err.read().strip()[:300]}")
            finally:
                self.kill()
                self.proc.wait()

    def finish(self, reply: Reply) -> None:
        """Repaired text and exact totals from the CLI; raises when the call failed."""
        from rce_sentinel.orchestrator.seat import SeatError, parse

        try:
            res = parse("".join(self.lines), self.spec, 0.0)
        except SeatError as exc:
            raise ProviderError(str(exc), exc.status) from exc
        reply.text = res.text
        reply.tokens_in, reply.cached = res.tokens_in, res.cached_tokens
        reply.tokens_out, reply.cost = res.tokens_out, res.cost
