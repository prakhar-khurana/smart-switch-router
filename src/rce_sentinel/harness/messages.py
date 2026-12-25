"""The neutral transcript every model reads and writes.

A session is an append-only event log. Messages are derived from it and never edited, so a
model switch cannot lose anything: the next model gets its own rendering of the same log.
Provider-only data (thinking signatures, encrypted reasoning) rides along in `native` and is
replayed only to a model that can read it.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any

CUT = ("stopped", "length", "cut")   # a reply that ends too early
INTERRUPTED = "Interrupted before this tool finished. Nothing is known about its effect."


def new_call_id() -> str:
    """Nine letters or digits: the one id shape every provider accepts."""
    return uuid.uuid4().hex[:9]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]
    native_id: str = ""   # the provider's own id, for native replay
    bad: str = ""         # raw arguments when they were not a JSON object

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "args": self.args,
                "native_id": self.native_id, "bad": self.bad}


@dataclass(frozen=True)
class Msg:
    role: str             # user | assistant | tool
    text: str = ""
    seq: int = 0          # event number; recall ids are "m<seq>"
    calls: tuple[ToolCall, ...] = ()
    call_id: str = ""     # tool results: the call they answer
    name: str = ""
    ok: bool = True
    model: str = ""
    native: dict[str, Any] | None = field(default=None, compare=False)
    note: bool = False    # written by the harness, not by the user
    cut: bool = False     # stopped or cut off before it was finished

    def size(self) -> int:
        return len(self.text) + sum(len(c.name) + len(json.dumps(c.args)) + len(c.bad)
                                    for c in self.calls)


def from_events(events: Iterable[dict[str, Any]]) -> list[Msg]:
    """Messages in order. A call with no result (crash, kill) gets an explicit one."""
    out: list[Msg] = []
    waiting: dict[str, str] = {}
    fresh = -1   # where this turn's harness note sits while no model has answered it

    def settle() -> None:
        for cid, name in waiting.items():
            out.append(Msg("tool", INTERRUPTED, call_id=cid, name=name, ok=False))
        waiting.clear()

    for ev in events:
        kind = ev["type"]
        if kind == "user":
            settle()
            out.append(Msg("user", ev["text"], ev["seq"]))
        elif kind == "assistant":
            settle()
            calls = tuple(ToolCall(**c) for c in ev.get("calls") or [])
            waiting.update({c.id: c.name for c in calls})
            out.append(Msg("assistant", ev.get("text", ""), ev["seq"], calls,
                           model=ev.get("model", ""), native=ev.get("native"),
                           cut=ev.get("stop") in CUT))
            fresh = -1
        elif kind == "done":
            fresh = -1
        elif kind == "handoff" and not ev.get("text"):
            if fresh >= 0:   # the model that note was for failed, and this one needs none
                out.pop(fresh)
            fresh = -1
        elif kind == "handoff":
            settle()
            row = Msg("user", ev["text"], ev["seq"], note=True)
            if fresh >= 0:          # the model it was written for never replied
                out[fresh] = row
            elif out and out[-1].role == "user" and not out[-1].note:
                fresh = len(out) - 1   # facts first, so the user's request stays last
                out.insert(fresh, row)
            else:
                fresh = len(out)
                out.append(row)
        elif kind == "tool" and ev["call_id"] in waiting:
            waiting.pop(ev["call_id"])
            out.append(Msg("tool", ev["text"], ev["seq"], call_id=ev["call_id"],
                           name=ev["name"], ok=ev["ok"]))
    settle()
    return out


def live_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The log as it stands after rewinds. Settings survive; rewound turns do not."""
    out: list[dict[str, Any]] = []
    for ev in events:
        if ev["type"] == "rewind":
            out = [e for e in out if e["seq"] < ev["to"] or e["type"] == "settings"]
        out.append(ev)
    return out


def merge_roles(msgs: Iterable[Msg]) -> list[Msg]:
    """Join neighbouring plain messages of one role; some chat templates need alternation."""
    out: list[Msg] = []
    for m in msgs:
        last = out[-1] if out else None
        if (last and last.role == m.role and m.role != "tool" and not last.calls
                and not m.calls and not last.native and not m.native):
            out[-1] = replace(last, text=f"{last.text}\n\n{m.text}")
        else:
            out.append(m)
    return out
