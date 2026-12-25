"""Conversations of other coding tools on this computer, as neutral events.

Only transcripts are read. Settings, environment files, tokens and logins of the other tool
are never opened: copying those is how a key ends up in a second place unnoticed.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from rce_sentinel.portable import atif
from rce_sentinel.portable.atif import Event, FormatError, seconds

MAX_LOG = 400_000_000
SOURCES = {"claude-code": "Claude Code", "codex": "Codex"}
_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>\s*", re.S)
_COMMAND = re.compile(r"<command-name>\s*(/?[^<\s]+)\s*</command-name>")
_ARGS = re.compile(r"<command-args>(.*?)</command-args>", re.S)
_NOISE = ("<local-command-", "<bash-stdout>", "<bash-stderr>", "Caveat:", "<task-notification>",
          "<environment_context>", "<user_instructions>", "# AGENTS.md instructions",
          "<turn_aborted>", "<permissions instructions>")
_NAME = re.compile(r"[^A-Za-z0-9_-]")


def _rows(path: Path) -> Iterator[dict[str, Any]]:
    if path.suffix == ".zst":
        raise FormatError(f"{path.name} is compressed; unpack it first with: zstd -d")
    if path.stat().st_size > MAX_LOG:
        raise FormatError(f"{path.name} is larger than {MAX_LOG // 1_000_000} MB")
    with path.open("rb") as fh:
        for raw in fh:
            try:
                got = json.loads(raw)
            except ValueError:
                continue   # a line still being written, or damaged
            if isinstance(got, dict):
                yield got


def _parts(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [p for p in content or [] if isinstance(p, dict)]


def _result(content: Any) -> str:
    return "\n".join(str(p["text"]) if "text" in p else
                     f"[{p.get('type', 'item')} not carried over]" for p in _parts(content))


def _rel(path: Any, cwd: str) -> str:
    text = str(path or "")
    return text[len(cwd) + 1:] if cwd and text.startswith(cwd + "/") else text


class _Turns:
    """Collects events and closes a turn when the next one starts."""

    def __init__(self) -> None:
        self.events: list[Event] = []
        self.open = False

    def user(self, ts: float, text: str) -> None:
        self.end(ts)
        self.events.append({"type": "user", "ts": ts, "text": text})

    def work(self, ev: Event) -> None:
        self.events.append(ev)
        self.open = True

    def end(self, ts: float, reason: str = "done") -> None:
        if self.open:
            self.events.append({"type": "done", "ts": ts, "reason": reason})
        self.open = False


# --- Claude Code --------------------------------------------------------------------------
def _claude_call(name: str, a: dict[str, Any], cwd: str) -> tuple[str, dict[str, Any]]:
    """The same call under this harness's tool names, so the next model can repeat it."""
    if name == "Read":
        return "read_file", {"path": _rel(a.get("file_path"), cwd),
                             **{k: a[k] for k in ("offset", "limit") if k in a}}
    if name == "Write":
        return "write_file", {"path": _rel(a.get("file_path"), cwd),
                              "content": a.get("content", "")}
    if name == "Edit":
        return "edit_file", {"path": _rel(a.get("file_path"), cwd), "old": a.get("old_string", ""),
                             "new": a.get("new_string", ""),
                             **({"all": True} if a.get("replace_all") else {})}
    if name == "Bash":
        return "bash", {"command": a.get("command", "")}
    if name == "Grep":
        return "search", {"pattern": a.get("pattern", ""),
                          **({"glob": a["glob"]} if a.get("glob") else {})}
    if name == "Glob":
        return "list_files", {"glob": a.get("pattern", "")}
    return _NAME.sub("_", name)[:64], a


def _claude_text(text: str) -> str:
    text = _REMINDER.sub("", text).strip()
    if m := _COMMAND.search(text):
        args = _ARGS.search(text)
        return f"{m.group(1)} {args.group(1).strip() if args else ''}".strip()
    return "" if text.startswith(_NOISE) else text


def _chain(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The branch that ends at the newest message; earlier, abandoned branches are left out."""
    by_id = {r["uuid"]: r for r in rows if r.get("uuid")}
    talk = [r for r in rows if r.get("type") in ("user", "assistant") and not r.get("isSidechain")]
    if not talk:
        return []
    keep, at = set(), talk[-1]
    while at and at.get("uuid") not in keep:
        keep.add(at.get("uuid"))
        up = at.get("parentUuid") or at.get("logicalParentUuid")
        at = by_id.get(up) if up else None
    ids = {(r.get("message") or {}).get("id") for r in talk
           if r.get("uuid") in keep and r["type"] == "assistant"}
    # Parallel calls hang side by side, so one chain alone would miss some of them.
    return [r for r in talk if r.get("uuid") in keep
            or (r["type"] == "assistant" and (r.get("message") or {}).get("id") in ids - {None})]


def claude_code(path: Path) -> tuple[list[Event], dict[str, Any]]:
    links = ("type", "uuid", "parentUuid", "logicalParentUuid", "aiTitle", "customTitle")
    rows = [r if r.get("type") in ("user", "assistant") else {k: r[k] for k in links if k in r}
            for r in _rows(path) if r.get("uuid") or "title" in str(r.get("type"))]
    title = ""
    for kind, key in (("ai-title", "aiTitle"), ("custom-title", "customTitle")):
        title = next((str(r[key]) for r in reversed(rows)
                      if r.get("type") == kind and r.get(key)), title)
    results = {}
    for r in rows:
        if r.get("type") == "user" and not r.get("isSidechain"):
            for p in _parts((r.get("message") or {}).get("content")):
                if p.get("type") == "tool_result":
                    results[p.get("tool_use_id")] = (r, p)
    t, chain = _Turns(), _chain(rows)
    dropped: dict[str, int] = {}
    group: dict[str, Event] = {}
    for r in chain:
        ts, msg = seconds(r.get("timestamp")) or 0.0, r.get("message") or {}
        cwd = str(r.get("cwd") or "")
        if r["type"] == "user":
            if r.get("isMeta") or r.get("isVisibleInTranscriptOnly"):
                continue
            if r.get("isCompactSummary") and t.events:
                continue   # what it sums up is already here in full
            said = []
            for p in _parts(msg.get("content")):
                if p.get("type") == "text":
                    said.append(_claude_text(str(p.get("text", ""))))
                elif p.get("type") in ("image", "document"):
                    said.append(f"[{p['type']} not carried over]")
                    dropped[p["type"]] = dropped.get(p["type"], 0) + 1
            text = "\n".join(x for x in said if x)
            if text.startswith("[Request interrupted by user"):
                t.end(ts, "stopped")
            elif text:
                t.user(ts, text)
            continue
        if r.get("isApiErrorMessage") or msg.get("model") == "<synthetic>":
            t.end(ts, "error")
            continue
        ev = group.get(str(msg.get("id")))
        if ev is None or not t.open:
            ev = {"type": "assistant", "ts": ts, "text": "", "calls": [],
                  "model": str(msg.get("model") or ""), "stop": "end"}
            group[str(msg.get("id"))] = ev
            t.work(ev)
        for p in _parts(msg.get("content")):
            if p.get("type") == "text" and p.get("text"):
                ev["text"] = f"{ev['text']}\n\n{p['text']}".strip()
            elif p.get("type") == "tool_use":
                name, args = _claude_call(str(p.get("name")), p.get("input") or {}, cwd)
                ev["calls"].append({"id": p["id"], "name": name, "args": args})
                ev["stop"] = "tools"
                if p["id"] in results:
                    t.work(_claude_result(name, args, *results[p["id"]]))
            elif p.get("type") in ("thinking", "redacted_thinking"):
                dropped["thinking"] = dropped.get("thinking", 0) + 1
    out = _settled(t)
    return out, {"from": "claude-code", "id": path.stem, "title": title, "dropped": dropped}


def _claude_result(name: str, args: dict[str, Any], row: dict[str, Any], p: dict[str, Any]
                   ) -> Event:
    text, ok = _result(p.get("content")), not p.get("is_error")
    if name == "bash":
        m = re.match(r"(?:Error: )?Exit code (\d+)\n?", text)
        if m or ok:
            text = f"{text[m.end():] if m else text}\n[exit code {m.group(1) if m else 0}]".lstrip()
    changed = name in ("write_file", "edit_file") and ok
    return {"type": "tool", "ts": seconds(row.get("timestamp")) or 0.0, "call_id": p["tool_use_id"],
            "name": name, "ok": ok, "text": text,
            "touched": [args["path"]] if changed and not args["path"].startswith("/") else []}


def _settled(t: _Turns) -> list[Event]:
    """Close the last turn when it finished; leave it open when a call never came back."""
    done = {e["call_id"] for e in t.events if e["type"] == "tool"}
    asked = [c["id"] for e in t.events if e["type"] == "assistant" for c in e["calls"]]
    last = t.events[-1] if t.events else {}
    if last.get("type") == "assistant" and not last["calls"]:
        t.end(last["ts"])
    elif t.open and set(asked) <= done:
        t.end(last["ts"], "stopped")   # results arrived, but no model ever read them
    return t.events


# --- Codex --------------------------------------------------------------------------------
def _codex_call(p: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    name = str(p.get("name") or "shell")
    raw = p.get("arguments") if "arguments" in p else p.get("input")
    if p.get("type") == "local_shell_call":
        raw = p.get("action") or {}
    try:
        args = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
    except ValueError:
        args = {"input": raw}
    if not isinstance(args, dict):
        args = {"input": args}
    command = args.get("command") or args.get("cmd")
    if command:
        if isinstance(command, list):
            shell = len(command) == 3 and command[1] in ("-lc", "-c")
            command = command[2] if shell else " ".join(map(str, command))
        return "bash", {"command": str(command)}
    return _NAME.sub("_", name)[:64], args


def _codex_output(raw: Any, name: str) -> tuple[str, bool]:
    text, code = raw if isinstance(raw, str) else _result(raw), None
    try:
        got = json.loads(text)
        if isinstance(got, dict) and "output" in got:
            text = str(got["output"])
            code = (got.get("metadata") or {}).get("exit_code")
    except ValueError:
        pass
    if code is None and (m := re.search(r"(?:exited with code|Exit code:?) (-?\d+)", text[:400])):
        code = int(m.group(1))
    if name == "bash" and code is not None:
        text = f"{text}\n[exit code {code}]".lstrip()
    return text, not code


def codex(path: Path) -> tuple[list[Event], dict[str, Any]]:
    t, calls, model, cwd, sid = _Turns(), {}, "", "", path.stem
    dropped: dict[str, int] = {}
    for r in _rows(path):
        ts, p = seconds(r.get("timestamp")) or 0.0, r.get("payload") or {}
        kind, what = r.get("type"), p.get("type")
        if kind == "session_meta":
            cwd, sid = str(p.get("cwd") or ""), str(p.get("id") or sid)
        elif kind == "turn_context":
            model = str(p.get("model") or model)
        elif kind == "event_msg" and what == "turn_aborted":
            t.end(ts, "stopped")
        elif kind != "response_item":
            continue
        elif what == "message":
            text = "\n".join(str(c.get("text", "")) for c in _parts(p.get("content"))
                             if c.get("type") in ("input_text", "output_text", "text"))
            if p.get("role") == "user" and text.strip() and not text.lstrip().startswith(_NOISE):
                t.user(ts, text)
            elif p.get("role") == "assistant" and text.strip():
                t.work({"type": "assistant", "ts": ts, "text": text, "calls": [], "model": model,
                        "stop": "end"})
        elif what in ("function_call", "custom_tool_call", "local_shell_call"):
            name, args = _codex_call(p)
            cid = str(p.get("call_id") or p.get("id") or f"call{len(calls)}")
            calls[cid] = (name, args)
            last = t.events[-1] if t.open and t.events else {}
            if last.get("type") != "assistant":
                last = {"type": "assistant", "ts": ts, "text": "", "calls": [], "model": model}
                t.work(last)
            last["calls"].append({"id": cid, "name": name, "args": args})
            last["stop"] = "tools"
        elif what in ("function_call_output", "custom_tool_call_output") \
                and str(p.get("call_id")) in calls:
            name, args = calls[str(p["call_id"])]
            text, ok = _codex_output(p.get("output"), name)
            patched = re.findall(r"^\*\*\* (?:Add|Update|Delete) File: (.+)$",
                                 str(args.get("input", args.get("patch", ""))), re.M)
            t.work({"type": "tool", "ts": ts, "call_id": str(p["call_id"]), "name": name, "ok": ok,
                    "text": text, "touched": [_rel(x.strip(), cwd) for x in patched] if ok else []})
        elif what == "reasoning":
            dropped["thinking"] = dropped.get("thinking", 0) + 1
    return _settled(t), {"from": "codex", "id": sid, "title": "", "dropped": dropped}


# --- finding them -------------------------------------------------------------------------
READERS = {"claude-code": claude_code, "codex": codex}


def _claude_files(root: Path) -> Iterable[Path]:
    home = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    folder = home / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(root))
    return folder.glob("*.jsonl") if folder.is_dir() else []


def _codex_files(root: Path) -> Iterable[Path]:
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "sessions"
    newest = sorted(home.glob("*/*/*/rollout-*.jsonl"), reverse=True)[:300]
    for path in newest:
        first = next(_rows(path), {})
        if (first.get("payload") or {}).get("cwd") == str(root):
            yield path


def _first_ask(path: Path) -> str:
    """The first thing the user typed; reads only as far as needed."""
    for i, r in enumerate(_rows(path)):
        msg = r.get("message") if r.get("type") == "user" else r.get("payload")
        if i > 400:
            break
        if not isinstance(msg, dict) or msg.get("role") != "user" or r.get("isMeta"):
            continue
        for p in _parts(msg.get("content")):
            if text := _claude_text(str(p.get("text") or "")):
                return " ".join(text.split())[:80]
    return ""


def find(root: Path) -> list[dict[str, Any]]:
    """Conversations other tools held in this folder, newest first."""
    out = []
    for source, files in (("claude-code", _claude_files(root)), ("codex", _codex_files(root))):
        for path in files:
            st = path.stat()
            if ask := _first_ask(path):
                out.append({"source": source, "name": SOURCES[source], "id": path.stem,
                            "title": ask, "updated": st.st_mtime, "size": st.st_size,
                            "path": str(path)})
    return sorted(out, key=lambda r: r["updated"], reverse=True)[:50]


def load(path: Path, source: str = "") -> tuple[list[Event], dict[str, Any]]:
    """Events of any supported file; the kind is worked out from its content when not given."""
    if not source:
        head = next(_rows(path), {})
        if head.get("type") == "meta" or "schema_version" in head:
            source = "atif"
        elif head.get("type") == "session_meta":
            source = "codex"
        else:
            source = "claude-code"
    events, info = atif.read(path.read_text(errors="replace")) if source == "atif" \
        else READERS[source](path)
    if not events:
        raise FormatError(f"no conversation found in {path.name}")
    return events, info
