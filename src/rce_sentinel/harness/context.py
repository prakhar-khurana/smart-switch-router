"""What the next model reads: a view of the transcript, built locally in milliseconds.

    full     the whole transcript, when it fits the model's window. Nothing is left out.
    packed   a signed context pack for the older part, the recent part verbatim, and an
             index of ids. Whatever the pack leaves out can be read back with `recall`.

No model is called to build a view, so a switch never waits on a summary. A pack is frozen
once made (a checkpoint): the prefix stays byte-identical and provider caches keep hitting.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from rce_sentinel.handoff.pack import MAX_ASK_CHARS, ContextPack
from rce_sentinel.harness.messages import Msg, merge_roles
from rce_sentinel.harness.tools import clip
from rce_sentinel.memory.trust import Signer
from rce_sentinel.orchestrator.llm import ModelSpec

CHARS_PER_TOKEN = 3.6     # code runs denser than prose
FILL = 0.85               # share of the window used, for estimate error
TAIL_SHARE = 0.5          # of the budget, kept verbatim after a checkpoint
PACK_SHARE = 0.4
RESULT_SHARE = 0.25       # one tool result, in packed views
REUSE_SHARE = 0.6         # smallest pack taken over from another model, against our budget
INDEX_ROWS = 40


def est(chars: int) -> int:
    return int(chars / CHARS_PER_TOKEN) + 1


def tokens(msgs: list[Msg]) -> int:
    return sum(est(m.size()) + 6 for m in msgs)


@dataclass
class View:
    msgs: list[Msg]
    key: str              # same key, same prefix: thinking blocks may be replayed
    mode: str             # full | packed
    tokens: int
    budget: int
    ms: float
    recallable: int = 0   # messages only reachable through recall
    pack: str = ""
    checkpoint: dict[str, Any] | None = None   # set when a new one was made


def output_room(spec: ModelSpec, cap: int) -> int:
    return min(cap, spec.context_tokens // 4)


def budget_for(spec: ModelSpec, overhead: int, max_output: int, shrink: float = 1.0) -> int:
    """Tokens left for the conversation after the reply, system prompt and tools."""
    window = spec.context_tokens
    if spec.long_above:
        window = min(window, spec.long_above + max_output)   # stay under the price step
    room = int(window * FILL) - output_room(spec, max_output) - overhead
    return max(int(room * shrink), 400)


def _boundary(msgs: list[Msg], room: int, clip_chars: int) -> int:
    """Index of the first message kept verbatim: the longest tail that fits, cut only where
    a user message or a model step starts, so no tool result loses its call."""
    best, used = len(msgs), 0
    for i in range(len(msgs) - 1, -1, -1):
        used += tokens([_clipped(msgs[i], clip_chars)])
        if used > room and best < len(msgs):
            break
        if msgs[i].role != "tool":
            best = i
            if used > room:
                break
    return best


def _clipped(m: Msg, limit: int) -> Msg:
    if m.role != "tool" or len(m.text) <= limit:
        return m
    return replace(m, text=clip(m.text, limit) + f"\n[full output: recall m{m.seq}]")


def _index_row(m: Msg, calls: dict[str, Any]) -> str:
    if m.role == "tool":
        a = calls.get(m.call_id, {})
        what = a.get("path") or a.get("command") or a.get("pattern") or a.get("glob") or ""
        what = " ".join(str(what).split())[:80]
        return f"m{m.seq} {m.name} {what} {'ok' if m.ok else 'failed'}, {len(m.text)} chars"
    return f"m{m.seq} {m.role}, {len(m.text)} chars"


def build_pack(msgs: list[Msg], title: str, session: str, root: Path,
               max_tokens: int, checked: list[str] | None = None) -> str:
    """Pack text for the older part of a session, from the log and the files on disk.

    What a model said it did is kept apart from what the harness saw (`checked`).
    """
    pack = ContextPack(goal=title, session=session)
    turns: list[list[Msg]] = []
    for m in msgs:
        if m.note:
            continue   # said again, up to date, in `checked` and in the newest note
        if m.role == "user" or not turns:
            turns.append([])
        turns[-1].append(m)
    commands: list[str] = []
    issues: list[str] = []
    claims: list[str] = []
    ruled: list[str] = []
    calls = {c.id: c.args for m in msgs for c in m.calls}
    for n, turn in enumerate(turns, 1):
        ask = f"(m{turn[0].seq}) {turn[0].text}" if turn[0].role == "user" else ""
        if len(ask) > MAX_ASK_CHARS:
            tail = f" [cut; full text: recall m{turn[0].seq}]"
            ask = ask[:MAX_ASK_CHARS - len(tail)] + tail
        model = next((m.model for m in reversed(turn) if m.model), "")
        state: dict[str, Any] = {"decisions": [], "plan": [], "done": []}
        written: dict[str, str] = {}
        for m in turn:
            if m.role != "tool" or not m.ok:
                continue
            a = calls.get(m.call_id, {})
            if m.name == "note":
                kind, text = a.get("kind", ""), str(a.get("text", ""))
                if kind == "resolved":
                    issues.clear()
                elif kind == "ruled_out":
                    if text := pack._clean(text):
                        ruled.append(text)
                else:
                    {"decision": state["decisions"], "plan": state["plan"]}.get(
                        kind, issues).append(text)
            elif m.name in ("write_file", "edit_file"):
                f = root / str(a.get("path", ""))
                if f.is_file():
                    written[str(a["path"])] = f.read_bytes().decode(errors="replace")
        commands += [_index_row(m, calls).split(" ", 2)[2] for m in turn if m.name == "bash"]
        said = [m for m in turn if m.role == "assistant" and m.text.strip()]
        if said and (claim := pack._clean(said[-1].text)):
            claims.append(claim + (" [this reply was cut off]" if said[-1].cut else ""))
        pack.update(n, model, {**state, "open_errors": issues}, written, ask)
    pack.verify_decisions(root)
    rows = [_index_row(m, calls) for m in msgs if m.seq and m.role != "user"]
    limit = int(max_tokens * CHARS_PER_TOKEN)
    text = ""
    for level in range(4):   # shed the cheapest detail first
        if level == 1:
            for f in pack.files.values():
                f.interface = []
        if level == 2:
            claims = [c[:120] for c in claims[-6:]]
            pack.plan = []
        if level == 3:
            pack.asks = [a if len(a) < 300 else a[:220] + " [cut; recall it by id]"
                         for a in pack.asks]
        keep = INDEX_ROWS >> level
        parts = [pack.render()]
        if claims:
            parts.append("WHAT EACH TURN REPORTED (the models' own words, not checked):\n"
                         + "\n".join(f"- {c}" for c in claims))
        if ruled:
            parts.append("TRIED AND RULED OUT (do not repeat without a new reason):\n"
                         + "\n".join(f"- {r}" for r in ruled[-12 >> level:]))
        if checked:
            parts.append("CHECKED BY THE HARNESS, up to this point:\n" + "\n".join(checked))
        elif commands:
            parts.append("LAST COMMANDS:\n" + "\n".join(f"- {c}" for c in commands[-8 >> level:]))
        if rows:
            skipped = f" (newest {keep} of {len(rows)})" if len(rows) > keep else ""
            parts.append(f"RECALL INDEX{skipped}; full text with the recall tool:\n"
                         + "\n".join(rows[-keep:]))
        text = "\n".join(parts)
        if len(text) <= limit:
            break
    return clip(text, limit)


def build_view(msgs: list[Msg], checkpoints: list[dict[str, Any]], spec: ModelSpec, *,
               overhead: int, max_output: int, title: str, session: str, root: Path,
               signer: Signer, shrink: float = 1.0,
               checked: Callable[[int], list[str]] | None = None) -> View:
    t0 = time.perf_counter()
    budget = budget_for(spec, overhead, max_output, shrink)

    def view(**kw: Any) -> View:
        return View(budget=budget, ms=(time.perf_counter() - t0) * 1000, **kw)

    total = tokens(msgs)
    if total <= budget:
        return view(msgs=merge_roles(msgs), key="full", mode="full", tokens=total)
    limit = max(int(budget * RESULT_SHARE * CHARS_PER_TOKEN), 400)

    def packed(cp: dict[str, Any]) -> list[Msg]:
        tail = [_clipped(m, limit) for m in msgs[cp["upto"]:]]
        return merge_roles([Msg("user", cp["text"]), *tail])

    def usable(cp: dict[str, Any]) -> bool:
        """A pack made for a much smaller window leaves out what this model could read."""
        if cp.get("made_for") != spec.id and cp.get("room", 0) < budget * REUSE_SHARE:
            return False
        return signer.verify(cp["sig"], "checkpoint", session, cp["upto"], cp["text"])

    fresh = None
    for cp in reversed(checkpoints):
        if usable(cp) and tokens(got := packed(cp)) <= budget:
            break
    else:
        cut = _boundary(msgs, int(budget * TAIL_SHARE), limit)
        seen = checked(max(m.seq for m in msgs[:cut])) if checked and cut else None
        text = build_pack(msgs[:cut], title, session, root, int(budget * PACK_SHARE), seen)
        cp = fresh = {"upto": cut, "text": text, "made_for": spec.id, "room": budget,
                      "sig": signer.sign("checkpoint", session, cut, text)}
        got = packed(cp)
    return view(msgs=got, key=f"cp{cp['upto']}:{limit}", mode="packed", tokens=tokens(got),
                recallable=cp["upto"], pack=cp["text"], checkpoint=fresh)
