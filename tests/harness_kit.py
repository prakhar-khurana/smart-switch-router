"""Shared by the harness tests: a strict four-format API stub, an engine, small helpers."""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from rce_sentinel.config import load_settings
from rce_sentinel.harness.session import Engine, Session
from rce_sentinel.harness.wire import Wire
from rce_sentinel.memory.store import Store
from rce_sentinel.orchestrator.llm import ModelRegistry, ModelSpec

READ = ("read_file", {"path": "a.py"})


def spec(mid: str, api: str = "chat", family: str = "x", window: int = 128_000,
         tier: str = "tier1", provider: str = "") -> ModelSpec:
    return ModelSpec(id=mid, provider=provider or api, family=family, tier=tier, price_in=1.0,
                     price_out=2.0, price_cached_in=0.1, context_tokens=window, api=api)


SPECS = [spec("chat-1"), spec("claude-a", "messages", "anthropic", tier="tier2"),
         spec("claude-b", "messages", "anthropic", tier="tier3"),
         spec("gpt-1", "responses", "openai", tier="tier3"),
         spec("gem-1", "gemini", "google", tier="tier2")]


# --- a stub that speaks all four formats and rejects what the real APIs reject ----------
class Stub:
    """Replies are (text, calls) in order; `fail` maps a model to (status, message)."""

    def __init__(self) -> None:
        self.replies: list[tuple[str, list[tuple[str, dict[str, Any]]]]] = []
        self.fail: dict[str, tuple[int, str]] = {}
        self.no_tools: set[str] = set()
        self.seen: list[tuple[str, str, dict[str, Any]]] = []
        self.delay = 0.0
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                return

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                api = {"/m/messages": "messages", "/r/responses": "responses",
                       "/c/chat/completions": "chat"}.get(self.path, "gemini")
                model = body.get("model") or self.path.split("/models/")[1].split(":")[0]
                stub.seen.append((api, model, body))
                bad = stub.fail.get(model)
                if model in stub.no_tools and body.get("tools"):
                    bad = (400, f"{model} does not support tools")
                bad = bad or stub.problem(api, body)
                if bad:
                    raw = json.dumps({"error": {"message": bad[1]}}).encode()
                    self.send_response(bad[0])
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                text, calls = stub.replies.pop(0) if stub.replies else ("ok", [])
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for ev in getattr(stub, api)(text, calls):
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(stub.delay)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def problem(self, api: str, body: dict[str, Any]) -> tuple[int, str] | None:
        """Every call needs its result right after it, under the same id."""
        if api == "messages":
            msgs = body["messages"]
            for i, m in enumerate(msgs):
                want = {b["id"] for b in m["content"] if b["type"] == "tool_use"}
                nxt = msgs[i + 1]["content"] if i + 1 < len(msgs) else []
                got = {b["tool_use_id"] for b in nxt if b["type"] == "tool_result"}
                if want != got and (want or m["role"] == "assistant"):
                    return 400, "tool_use ids without tool_result blocks"
                for b in m["content"]:
                    if b["type"] == "thinking" and b["signature"] != "sig-ok":
                        return 400, "Invalid signature in thinking block"
        elif api == "chat":
            open_ids: set[str] = set()
            for m in body["messages"]:
                if m["role"] == "tool":
                    if m["tool_call_id"] not in open_ids:
                        return 400, "tool message without a call"
                    open_ids.discard(m["tool_call_id"])
                elif open_ids:
                    return 400, "calls without responses"
                open_ids |= {c["id"] for c in m.get("tool_calls", [])}
        elif api == "responses":
            calls = [i["call_id"] for i in body["input"] if i.get("type") == "function_call"]
            outs = [i["call_id"] for i in body["input"]
                    if i.get("type") == "function_call_output"]
            if calls != outs:
                return 400, "No tool output found for function call"
        else:
            for c in body["contents"]:
                calls = [p for p in c["parts"] if "functionCall" in p]
                if calls and "thoughtSignature" not in calls[0]:
                    return 400, "Function call is missing a thought_signature"
        return None

    def chat(self, text: str, calls: list[Any]) -> list[dict[str, Any]]:
        out = [{"choices": [{"delta": {"content": w}}]} for w in re.findall(r"\S+\s*", text)]
        out += [{"choices": [{"delta": {"tool_calls": [{"index": i, "id": f"call_{i}",
                 "function": {"name": n, "arguments": json.dumps(a)}}]}}]}
                for i, (n, a) in enumerate(calls)]
        return [*out, {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                                          "prompt_tokens_details": {"cached_tokens": 4}}}]

    def messages(self, text: str, calls: list[Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [
            {"type": "message_start", "message": {"usage": {
                "input_tokens": 6, "cache_read_input_tokens": 4, "output_tokens": 1}}},
            {"type": "content_block_start", "index": 0,
             "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
            {"type": "content_block_delta", "index": 0,
             "delta": {"type": "signature_delta", "signature": "sig-ok"}},
            {"type": "content_block_start", "index": 1,
             "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 1,
             "delta": {"type": "text_delta", "text": text}}]
        for i, (n, a) in enumerate(calls, 2):
            out += [{"type": "content_block_start", "index": i, "content_block": {
                        "type": "tool_use", "id": f"toolu_{i}", "name": n, "input": {}}},
                    {"type": "content_block_delta", "index": i, "delta": {
                        "type": "input_json_delta", "partial_json": json.dumps(a)}}]
        return [*out, {"type": "message_delta", "usage": {"output_tokens": 5},
                       "delta": {"stop_reason": "tool_use" if calls else "end_turn"}}]

    def responses(self, text: str, calls: list[Any]) -> list[dict[str, Any]]:
        items = [{"type": "reasoning", "id": "rs_1", "encrypted_content": "enc"},
                 {"type": "message", "role": "assistant",
                  "content": [{"type": "output_text", "text": text}]},
                 *({"type": "function_call", "call_id": f"fc_{i}", "name": n,
                    "arguments": json.dumps(a)} for i, (n, a) in enumerate(calls))]
        return [{"type": "response.output_text.delta", "delta": text},
                *({"type": "response.output_item.done", "item": i} for i in items),
                {"type": "response.completed", "response": {"usage": {
                    "input_tokens": 10, "output_tokens": 5}}}]

    def gemini(self, text: str, calls: list[Any]) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = [{"text": text}]
        parts += [{"functionCall": {"name": n, "args": a}, "thoughtSignature": "g-sig"}
                  for n, a in calls]
        return [{"candidates": [{"content": {"parts": [p]}}]} for p in parts] + [
            {"candidates": [{"finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5}}]


@pytest.fixture
def stub() -> Iterator[Stub]:
    s = Stub()
    yield s
    s.server.shutdown()
    s.server.server_close()


@pytest.fixture
def make(stub: Stub, tmp_path: Path) -> Callable[..., Engine]:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.py").write_text("x = 1\ny = 2\n")

    def build() -> Engine:
        settings = load_settings(root)
        eng = Engine(settings, Store(settings.db_path), root)
        reg = ModelRegistry({"providers": {
            api: {"base_url": f"{stub.base}/{api[0]}", "local": True}
            for api in ("chat", "messages", "responses", "gemini")}}, "mock")
        for s in SPECS:
            reg.all[s.tier].append(s)
        eng.reg = reg
        eng.wire = Wire(reg, retries=0)
        return eng
    return build


@pytest.fixture
def eng(make: Callable[..., Engine]) -> Engine:
    return make()


def wait(s: Session, seconds: float = 10.0) -> None:
    end = time.time() + seconds
    while s.busy and time.time() < end:
        time.sleep(0.005)
    assert not s.busy, "turn did not finish"


def turn(s: Session, text: str, model: str | None = None) -> list[dict[str, Any]]:
    at = len(s.events)
    s.configure(model)
    s.send(text)
    wait(s)
    return s.events[at:]


def kinds(events: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [e for e in events if e["type"] == kind]


def edit(old: str, new: str) -> tuple[str, dict[str, Any]]:
    return ("edit_file", {"path": "a.py", "old": old, "new": new})
