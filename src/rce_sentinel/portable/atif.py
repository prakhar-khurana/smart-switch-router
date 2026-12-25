"""Read, write and check ATIF v2.0 files (Agent Trajectory Interchange Format).

ATIF v2.0 is an open format for agent runs: one JSON record per line, first a `meta` line,
then the trajectory and its steps. It has no place for what a live handoff needs (what was
checked, how the run broke off, what was tried and ruled out), so that travels in one
extension record, which other ATIF readers skip. See docs/spec/live-handoff.md.

Only the standard library is used, so this file can be copied into another tool.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

SCHEMA = "ATIF-v2.0"
NAMESPACE = "https://github.com/prakhar-khurana/smart-switch-router/live-handoff"
PROFILE = "0.1"

STOPS = {"end": "completed", "tools": "tools", "length": "max_tokens", "refusal": "refused",
         "stopped": "cancelled", "cut": "errored"}
STATUS = {"done": "completed", "stopped": "cancelled", "error": "failed", "limit": "max_steps",
          "length": "failed", "refusal": "failed", "cut": "failed", "crash": "failed"}
_BODY = {"session", "trajectory", "step", "extension"}
_PARTS = {"text": "text", "reasoning": "reasoning", "data": "data", "action": "action_id",
          "image": "source", "audio": "source", "video": "source", "document": "source"}
_EXIT = re.compile(r"\n?\[exit code (-?\d+)\]\s*$")
_WRITES = {"write_file": "create", "edit_file": "edit"}

Record = dict[str, Any]
Event = dict[str, Any]


class FormatError(ValueError):
    pass


def when(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z")


def seconds(stamp: Any) -> float | None:
    try:
        return datetime.fromisoformat(str(stamp)).timestamp()
    except ValueError:
        return None


# --- write ------------------------------------------------------------------------------
def _redacted(field: str, count: int) -> dict[str, Any]:
    return {"modified_fields": {field: {"redactions": [
        {"strategy": "masked", "reason": "secret", "count": count}]}}} if count else {}


def _action(call: dict[str, Any], got: Event | None, answer: Event | None) -> dict[str, Any]:
    args = call.get("args") or {}
    out: dict[str, Any] = {"action_id": call["id"], "type": "tool", "name": call["name"] or "?",
                           "arguments": args}
    if answer:
        out["approval"] = {"decision": "approved" if answer["ok"] else "rejected",
                           "authority": "user", "decision_time": when(answer["ts"]),
                           **({"reason": answer["reason"]} if answer.get("reason") else {})}
    text = (got.get("full") or got["text"]) if got else ""
    if got:
        out["output"] = [{"type": "text", "text": text, **_redacted("text", got.get("cut", 0))}]
        out["end_time"] = when(got["ts"])
        if not got["ok"]:
            out["errored"] = True
    canonical: dict[str, Any] | None = None
    if call["name"] == "bash" and args.get("command"):
        code = _EXIT.search(text[-40:])
        canonical = {"type": "shell_command", "shell_command": {
            "command": str(args["command"]), **({"exit_code": int(code.group(1))} if code else {})}}
    elif call["name"] == "read_file" and args.get("path"):
        canonical = {"type": "file_read", "file_read": {
            "scope": "workspace", "path": str(args["path"])}}
    elif call["name"] in _WRITES and args.get("path"):
        canonical = {"type": "file_write", "file_write": {
            "scope": "workspace", "path": str(args["path"]), "operation": _WRITES[call["name"]]}}
    if canonical:
        out["canonical"] = canonical
    return out


def write(events: list[Event], *, session: str, title: str, state: dict[str, Any],
          agent: dict[str, Any], now: float) -> list[Record]:
    """ATIF records for a conversation; `state` is the live-handoff extension's data."""
    results = {e["call_id"]: e for e in events if e["type"] == "tool"}
    answers = {e["call_id"]: e for e in events if e["type"] == "answer"}
    steps: list[dict[str, Any]] = []
    ended = ""
    for e in events:
        kind, base = e["type"], {"start_time": when(e["ts"])}
        if kind == "user":
            steps.append({"source": "user", **base, "content": [
                {"type": "text", "text": e["text"], **_redacted("text", e.get("cut", 0))}]})
        elif kind == "handoff" and e.get("text"):
            steps.append({"source": "system", **base, "content": [
                {"type": "text", "text": e["text"]}], "extensions": {NAMESPACE: {
                    "kind": "handoff-note", "for_model": e["model"]}}})
        elif kind == "assistant":
            calls = e.get("calls") or []
            content = [{"type": "text", "text": e["text"]}] if e.get("text") else []
            step: dict[str, Any] = {
                "source": "agent", **base, "model": {"name": e["model"] or "unknown",
                    **({"provider": e["family"]} if e.get("family") else {})},
                "content": content + [{"type": "action", "action_id": c["id"]} for c in calls],
                "stop_reason": STOPS.get(e.get("stop", ""), "completed")}
            if calls:
                step["actions"] = [_action(c, results.get(c["id"]), answers.get(c["id"]))
                                   for c in calls]
            got = [results[c["id"]]["ts"] for c in calls if c["id"] in results]
            step["end_time"] = when(max([e["ts"], *got]))
            if e.get("tokens_in"):
                step["metrics"] = {
                    "input_tokens": int(e["tokens_in"]), "output_tokens": int(e["tokens_out"]),
                    "cache_read_tokens": min(int(e.get("cached") or 0), int(e["tokens_in"])),
                    "cost_usd": round(float(e.get("cost") or 0.0), 6), "cost_source": "estimated"}
            steps.append(step)
        elif kind == "done":
            ended = e["reason"]
    for i, step in enumerate(steps, 1):
        step["step_id"] = i
    trajectory: dict[str, Any] = {
        "title": title, "status": STATUS.get(ended, "running"), "agent": agent,
        "ancestor_trajectory_ids": [], "trajectory_depth": 0, "step_count": len(steps)}
    if steps:
        trajectory |= {"first_step_id": 1, "start_time": steps[0]["start_time"],
                       "end_time": max(s.get("end_time", s["start_time"]) for s in steps)}
    ids = {"session_id": session, "trajectory_id": session}
    return [
        {"type": "meta", "meta": {"schema_version": SCHEMA, "document_type": "trajectories",
                                  "create_time": when(now)}},
        {"type": "session", "session_id": session, "session": {"title": title}},
        {"type": "trajectory", **ids, "trajectory": trajectory},
        *({"type": "step", **ids, "step": s} for s in steps),
        {"type": "extension", **ids, "extension": {
            "namespace": NAMESPACE, "data": {"version": PROFILE, **state}}}]


def dump(records: Iterable[Record]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


# --- check ------------------------------------------------------------------------------
def parse(text: str) -> tuple[list[tuple[int, Record]], list[str]]:
    """(numbered records, problems). A broken last line is a crash, not a bad file."""
    rows, bad = [], []
    lines = text.split("\n")
    last = max((i for i, raw in enumerate(lines) if raw.strip()), default=0)
    for i, raw in enumerate(lines):
        if not raw.strip():
            continue
        try:
            got = json.loads(raw)
        except ValueError:
            if i < last or not rows:
                bad.append(f"line {i + 1}: not JSON")
            continue
        if isinstance(got, dict):
            rows.append((i + 1, got))
        else:
            bad.append(f"line {i + 1}: not a JSON object")
    return rows, bad


def problems(text: str) -> list[str]:
    """Everything that breaks ATIF v2.0's rules or the live-handoff profile, by line."""
    rows, out = parse(text)
    if not rows:
        return out or ["the file is empty"]
    first = rows[0][1]
    meta = first.get("meta") or {}
    if first.get("type") != "meta" and str(first.get("schema_version", "")).startswith("ATIF-v1"):
        return ["ATIF v1 file; convert it to v2.0 first"]
    if first.get("type") != "meta":
        return [*out, "line 1: must be a meta record"]
    version = str(meta.get("schema_version", ""))
    if not version.startswith("ATIF-v2."):
        return [*out, f"line 1: unsupported schema_version {version!r}"]
    if meta.get("document_type") != "trajectories":
        return [*out, "line 1: only document_type \"trajectories\" is supported here; consolidate "
                "an events file first"]
    known: dict[str, dict[str, Any]] = {}
    seen_steps: dict[str, int] = {}
    actions: dict[str, set[str]] = {}
    for n, r in rows[1:]:
        kind, tid = r.get("type"), r.get("trajectory_id")

        def say(what: str, n: int = n) -> None:
            out.append(f"line {n}: {what}")

        if kind == "meta":
            say("a second meta record")
        if kind not in _BODY:
            continue   # readers skip record types they do not know
        body = r.get(str(kind))
        if not isinstance(body, dict):
            say(f"{kind} record without a {kind} object")
        elif kind == "trajectory":
            if not tid:
                say("trajectory without trajectory_id")
            elif tid in known:
                say(f"trajectory {tid} appears twice")
            else:
                known[tid] = body
            if not (body.get("agent") or {}).get("name"):
                say("trajectory.agent.name is required")
        elif kind == "step":
            if tid not in known:
                say(f"step before its trajectory record ({tid})")
                continue
            sid = body.get("step_id")
            want = seen_steps.get(tid, int(known[tid].get("first_step_id") or 1) - 1) + 1
            if sid != want:
                say(f"step_id {sid}, expected {want}")
            seen_steps[tid] = sid if isinstance(sid, int) else want
            _check_step(body, actions.setdefault(tid, set()), say)
        elif kind == "extension":
            if not body.get("namespace") or not isinstance(body.get("data"), dict):
                say("extension needs a namespace and a data object")
            elif body["namespace"] == NAMESPACE:
                _check_state(body["data"], known.get(str(tid)), say)
    for tid, body in known.items():
        have = seen_steps.get(tid, int(body.get("first_step_id") or 1) - 1) \
            - int(body.get("first_step_id") or 1) + 1
        if "step_count" in body and body["step_count"] != have:
            out.append(f"trajectory {tid}: step_count {body['step_count']}, found {have}")
    if not known:
        out.append("no trajectory record")
    return out


def _check_step(step: dict[str, Any], used: set[str], say: Any) -> None:
    if step.get("source") not in ("system", "user", "agent"):
        say(f"step.source {step.get('source')!r} is not system, user or agent")
    if step.get("start_time") and seconds(step["start_time"]) is None:
        say("step.start_time is not an RFC 3339 time")
    here = set()
    for a in step.get("actions") or []:
        aid = a.get("action_id")
        if not aid or not a.get("name"):
            say("action needs action_id and name")
        elif aid in used:
            say(f"action_id {aid} is used twice")
        used.add(aid)
        here.add(aid)
        for part in a.get("output") or []:
            if part.get("type") == "action":
                say("an action marker is not allowed in action.output")
            _check_part(part, say)
    for part in step.get("content") or []:
        _check_part(part, say)
        if part.get("type") == "action" and part.get("action_id") not in here:
            say(f"content points at action {part.get('action_id')}, which this step lacks")


def _check_part(part: dict[str, Any], say: Any) -> None:
    key = _PARTS.get(str(part.get("type")))
    if key is None:
        say(f"content part type {part.get('type')!r} is unknown")
    elif [k for k in set(_PARTS.values()) if k in part] != [key]:
        say(f"a {part['type']} part must carry {key} and no other payload")


STATES = ("interrupted", "failing", "unchecked", "checked", "none")
RESULTS = ("passed", "failed", "unclear")
_LISTS = {"checks": ("command", "result", "current"), "files": ("path", "change"),
          "claims": ("text",), "decisions": ("text",), "ruled_out": ("text",),
          "open_issues": ("text",)}


def _check_state(d: dict[str, Any], trajectory: dict[str, Any] | None, say: Any) -> None:
    if not str(d.get("version", "")).startswith("0."):
        say(f"live-handoff version {d.get('version')!r} is not supported")
        return
    if trajectory is None:
        say("live-handoff record must follow its trajectory record")
    if d.get("state") not in STATES:
        say(f"live-handoff state must be one of {', '.join(STATES)}")
    if d.get("state") == "interrupted" and not (d.get("interrupted") or {}).get("reason"):
        say("live-handoff state is interrupted but interrupted.reason is missing")
    for name, need in _LISTS.items():
        for item in d.get(name) or []:
            if not isinstance(item, dict) or any(k not in item for k in need):
                say(f"live-handoff {name} entries need {', '.join(need)}")
                break
    if any(c.get("result") not in RESULTS for c in d.get("checks") or [] if isinstance(c, dict)):
        say(f"live-handoff check results must be one of {', '.join(RESULTS)}")


# --- read -------------------------------------------------------------------------------
def _text(parts: Any) -> str:
    out = []
    for p in parts or []:
        if isinstance(p.get("text"), str):
            out.append(p["text"])
        elif "data" in p:
            out.append(json.dumps(p["data"], ensure_ascii=False))
        elif "source" in p:
            out.append(f"[{p.get('type') or 'file'} not carried over]")
    return "\n".join(out)


def read(text: str) -> tuple[list[Event], dict[str, Any]]:
    """(events, info) of the longest root trajectory. Raises FormatError for a bad file."""
    if bad := problems(text):
        raise FormatError("; ".join(bad[:5]))
    rows = [r for _, r in parse(text)[0]]
    roots = {r["trajectory_id"]: r["trajectory"] for r in rows if r.get("type") == "trajectory"
             and not r["trajectory"].get("parent_trajectory_id")}
    steps: dict[str, list[dict[str, Any]]] = {t: [] for t in roots}
    for r in rows:
        if r.get("type") == "step" and r["trajectory_id"] in steps:
            steps[r["trajectory_id"]].append(r["step"])
    if not steps:
        raise FormatError("no root trajectory")
    tid = max(steps, key=lambda t: len(steps[t]))
    top = roots[tid]
    state = next((r["extension"]["data"] for r in rows if r.get("type") == "extension"
                  and r["extension"].get("namespace") == NAMESPACE
                  and r.get("trajectory_id") == tid), {})
    agent = top.get("agent") or {}
    default = (agent.get("model") or {}).get("name", "")
    out: list[Event] = []
    back = {v: k for k, v in STOPS.items()}
    for s in steps[tid]:
        ts = seconds(s.get("start_time")) or 0.0
        body = _text(p for p in s.get("content") or [] if "action_id" not in p)
        if s["source"] == "system":
            continue   # prompts and notes of the other tool; ours are written afresh
        if s["source"] == "user":
            if out and out[-1]["type"] in ("assistant", "tool"):
                out.append({"type": "done", "ts": ts, "reason": "done"})
            if body.strip():
                out.append({"type": "user", "ts": ts, "text": body})
            continue
        calls = [{"id": a["action_id"], "name": a["name"], "args": a.get("arguments") or {}}
                 for a in s.get("actions") or []]
        out.append({"type": "assistant", "ts": ts, "text": body, "calls": calls,
                    "model": (s.get("model") or {}).get("name") or default,
                    "stop": back.get(s.get("stop_reason", ""), "tools" if calls else "end")})
        for a in s.get("actions") or []:
            if "output" not in a and "errored" not in a:
                continue   # it never finished
            got = _text(a.get("output"))
            code = ((a.get("canonical") or {}).get("shell_command") or {}).get("exit_code")
            if code is not None and not _EXIT.search(got[-40:]):
                got = f"{got}\n[exit code {code}]".lstrip()
            canon = (a.get("canonical") or {}).get("file_write") or {}
            ok = not a.get("errored") and not code
            out.append({"type": "tool", "ts": seconds(a.get("end_time")) or ts, "ok": ok,
                        "call_id": a["action_id"], "name": a["name"], "text": got,
                        "touched": [canon["path"]] if ok and canon.get("path") else []})
    ended = {"cancelled": "stopped", "failed": "error", "max_steps": "limit"}.get(
        top.get("status", ""), "done" if top.get("status") == "completed" else "")
    ended = str((state.get("interrupted") or {}).get("reason") or ended)
    if out and ended and ended != "crash":
        out.append({"type": "done", "ts": out[-1]["ts"], "reason": ended})
    return out, {"from": agent.get("name", "ATIF file"), "id": tid,
                 "title": top.get("title", ""), "state": state}
