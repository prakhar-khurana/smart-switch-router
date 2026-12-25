"""What the harness itself saw: files changed, commands run, and how the last turn ended.

A model's "done, all tests pass" is a claim. The next model needs to know which claims were
checked, whether files changed after the check, and whether the last turn was cut off half
way. All of it is derived from the event log and the files on disk; no model is asked.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any

from rce_sentinel.harness.messages import CUT

# How a turn can end other than "done", in words the next model can use.
ENDINGS = {
    "stopped": "the user stopped it",
    "error": "the model failed",
    "limit": "it reached the session's step or cost limit",
    "length": "the reply hit its output limit",
    "cut": "the connection closed before the reply was complete",
    "refusal": "the model declined to go on",
    "crash": "the app closed while it was running",
}
_LOOK = {"ls", "cat", "head", "tail", "grep", "egrep", "rg", "find", "fd", "pwd", "echo", "printf",
         "which", "type", "wc", "tree", "stat", "file", "env", "date", "cd", "true", "less",
         "diff", "sort", "uniq", "cut", "whoami", "uname", "ps", "du", "df", "sleep", "export",
         "set", "test", "[", "jq", "awk", "sed", "command", "basename", "dirname", "realpath"}
_MOVE = {"mkdir", "rm", "rmdir", "mv", "cp", "touch", "chmod", "chown", "ln", "curl", "wget", "tar",
         "unzip", "kill", "pkill", "docker", "brew", "apt", "apt-get"}
_SETUP = {"install", "add", "i", "ci", "remove", "uninstall", "sync", "init", "create", "update",
          "upgrade"}
_GIT_LOOK = {"status", "log", "diff", "show", "branch", "blame", "ls-files", "rev-parse", "remote",
             "describe", "config"}
_CHECK = re.compile(
    r"(?<![\w-])(py\.?test|tests?|spec|unittest|tox|nox|jest|vitest|mocha|ava|playwright|cypress|"
    r"rspec|phpunit|ctest|check|lint|build|compile|compileall|typecheck|vet|clippy|verify|"
    r"tsc|mypy|pyright|ruff|flake8|pylint|eslint|biome|prettier|rubocop|golangci-lint|"
    r"shellcheck|make|mvn|gradlew?)(?![\w-])", re.I)
_RUNS_CODE = re.compile(r"^(python[\d.]*|node|deno|bun|ruby|php|perl|java|go|cargo|bash|sh|"
                        r"\./\S+)$")
_STATUS = re.compile(r"\[(?:exit code (-?\d+)|(stopped [^\]]+))\]\s*$")
MAX_LIST = 8
STOPPED = "the user stopped the turn"


def status_of(text: str) -> tuple[int | None, str]:
    """(exit code, "") for a finished command, (None, why) for one that was stopped."""
    m = _STATUS.search(text[-200:])
    if not m:
        return None, ""
    return (int(m.group(1)), "") if m.group(1) is not None else (None, m.group(2))


@lru_cache(maxsize=8192)   # asked again for every command at every step
def classify(command: str) -> str:
    """check | run | look | unclear.

    unclear: the exit code belongs to another part of the line than the one that matters,
    as in `pytest | tail` or `pytest || true`, so neither 0 nor 1 proves anything.
    """
    try:
        lex = shlex.shlex(command, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        words = list(lex)
    except ValueError:
        return "unclear"
    parts: list[list[str]] = [[]]
    unclear = "\n" in command.strip()
    for w in words:
        if w == "&&":
            parts.append([])
        elif w and set(w) <= set("|&;()"):
            unclear = unclear or not set(w) <= set("()")
            parts.append([])
        else:
            parts[-1].append(w)
    kinds = [_kind(p) for p in parts if p]
    best = "check" if "check" in kinds else "run" if "run" in kinds else "look"
    if best != "look" and unclear and "pipefail" not in command:
        return "unclear"
    return best


def _kind(words: list[str]) -> str:
    words = [w for w in words if "=" not in w.split("/")[0]] or words   # FOO=1 pytest
    head = words[0].rsplit("/", 1)[-1]
    if head in _LOOK or (head == "git" and len(words) > 1 and words[1] in _GIT_LOOK):
        return "look"
    plain = [w for w in words if not w.startswith("-")]
    if head == "git" or head in _MOVE or _SETUP & set(plain[1:3]):
        return "run"
    if any(_CHECK.search(w) for w in plain[:4]):
        return "check"
    if _RUNS_CODE.match(words[0]) and len(words) > 1 and words[1] not in ("-V", "--version"):
        return "check"   # running the program itself is evidence too
    return "run"


@dataclass
class Check:
    command: str
    ok: bool
    kind: str                 # check | run | unclear
    seq: int
    code: int | None = None
    since: list[str] = field(default_factory=list)   # files changed after it ran
    imported: bool = False    # taken from another tool's log, not seen here


@dataclass
class Evidence:
    changed: list[str] = field(default_factory=list)     # files changed and not taken back
    unchecked: list[str] = field(default_factory=list)   # changed after the last passing check
    checks: list[Check] = field(default_factory=list)    # last run of each command
    ended: str = ""           # key of ENDINGS when the last turn did not finish
    model: str = ""           # who was working then
    cut_reply: bool = False   # its last text stops in the middle
    half: list[str] = field(default_factory=list)        # files the unfinished turn changed
    not_run: list[str] = field(default_factory=list)     # calls it asked for that never ran
    killed: list[str] = field(default_factory=list)      # commands stopped part way
    declined: list[str] = field(default_factory=list)    # refused by the user in that turn
    outside: list[str] = field(default_factory=list)     # changed by something else since
    source: str = ""          # tool an imported conversation came from, until someone replies
    differs: list[str] = field(default_factory=list)     # files not as that tool left them

    @property
    def state(self) -> str:
        """interrupted | failing | unchecked | checked | none: one word for the whole."""
        if self.ended:
            return "interrupted"
        if any(not c.ok and not c.since and c.kind != "unclear" for c in self.checks):
            return "failing"
        if self.changed and self.unchecked:
            return "unchecked"
        return "checked" if any(c.ok and c.kind == "check" for c in self.checks) else "none"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "state": self.state}


def _names(items: list[str], limit: int = MAX_LIST) -> str:
    more = f" and {len(items) - limit} more" if len(items) > limit else ""
    return ", ".join(items[:limit]) + more


def _short(command: str) -> str:
    text = " ".join(command.split())
    return f"`{text[:157]}...`" if len(text) > 160 else f"`{text}`"


def _label(call: dict[str, Any]) -> str:
    a = call.get("args") or {}
    what = a.get("command") or a.get("path") or ""
    return _short(str(what)) if call["name"] == "bash" else f"{call['name']} {what}".strip()


def collect(events: list[dict[str, Any]], live: list[dict[str, Any]], *,
            edits: list[dict[str, Any]], outside: list[str] | None = None,
            running: bool = False) -> Evidence:
    """Evidence from the log. `events` is all of it, `live` what rewinds left standing."""
    out = Evidence(outside=outside or [])
    if events and (came := events[0].get("imported")) and all(
            e.get("imported") for e in live if e["type"] == "assistant"):
        out.source, out.differs = came["from"], came.get("differs") or []
    # Rewound commands still count: their effects on files were not taken back.
    moves = [(e["seq"], e["path"]) for e in edits]
    moves += [(e["seq"], p) for e in events if e["type"] == "tool" for p in e.get("touched") or []]
    # Someone else's edits, seen when a turn started, or seen just now.
    moves += [(e["seq"], p) for e in events if e["type"] == "handoff"
              for p in e.get("outside") or []]
    moves.sort()
    out.changed = list(dict.fromkeys(p for _, p in moves))

    moves += [(float("inf"), p) for p in out.outside]
    calls = {c["id"]: c for e in live if e["type"] == "assistant" for c in e.get("calls") or []}
    last: dict[str, Check] = {}
    for e in live:
        if e["type"] != "tool" or e["name"] != "bash":
            continue
        command = str((calls.get(e["call_id"], {}).get("args") or {}).get("command", ""))
        code, why = status_of(e["text"])
        kind = classify(command) if command else "look"
        if kind == "look" or (code is None and not why):
            continue
        last.pop(command, None)   # keep the order of the latest runs
        last[command] = Check(command, code == 0, kind, e["seq"], code,
                              imported=bool(e.get("imported")))
    for c in last.values():
        c.since = list(dict.fromkeys(p for seq, p in moves if seq > c.seq))
    out.checks = list(last.values())
    proven = max((c.seq for c in out.checks if c.ok and c.kind == "check" and not c.imported),
                 default=0)
    out.unchecked = list(dict.fromkeys(p for seq, p in moves if seq > proven))
    if not running:
        _ending(out, live)
    return out


def _ending(out: Evidence, live: list[dict[str, Any]]) -> None:
    """Fill in how the last turn ended, when it did not end well."""
    work = [i for i, e in enumerate(live) if e["type"] in ("step", "assistant", "tool")]
    ends = [i for i, e in enumerate(live) if e["type"] == "done"]
    if not work:
        return
    if not ends or ends[-1] < work[-1]:
        reason, end = "crash", len(live)
    else:
        reason, end = live[ends[-1]]["reason"], ends[-1]
        ends = ends[:-1]
    if reason not in ENDINGS:
        return
    turn = live[ends[-1] + 1 if ends else 0:end]
    out.ended = reason
    out.model = next((e["model"] for e in reversed(turn) if e.get("model")), "")
    said = [e for e in turn if e["type"] == "assistant"]
    out.cut_reply = bool(said and said[-1].get("stop") in CUT)
    results = {e["call_id"]: e for e in turn if e["type"] == "tool"}
    refused = {e["call_id"] for e in turn if e["type"] == "answer" and not e["ok"]
               and e.get("reason") != STOPPED}
    for call in (c for e in said for c in e.get("calls") or []):
        got, label = results.get(call["id"]), _label(call)
        if call["id"] in refused:
            out.declined.append(label)
        elif got is None and call["name"] == "bash":
            out.killed.append(label)
        elif got is None or got["text"].startswith("not run:"):
            out.not_run.append(label)
        elif status_of(got["text"])[1]:
            out.killed.append(label)
    out.half = list(dict.fromkeys(
        p for e in results.values()
        for p in [*([e["undo"]["path"]] if e.get("undo") else []), *(e.get("touched") or [])]))


def record(ev: Evidence) -> list[str]:
    """The checked facts as lines of text; empty when there is nothing to say."""
    out = []
    now = [c for c in ev.checks if not c.since and not c.imported]
    old = [c for c in ev.checks if c.since and not c.imported]
    for c in now:
        if c.kind == "unclear":
            out.append(f"- {_short(c.command)} ran, but the way it is written hides whether it "
                       "passed. Run it plainly to find out.")
        elif not c.ok:
            code = f"exit code {c.code}" if c.code is not None else "it was stopped"
            out.append(f"- FAILING: {_short(c.command)} ({code}).")
    good = [_short(c.command) for c in now if c.ok and c.kind != "unclear"]
    if good:
        out.append(f"- Passed, and no file has changed since: {_names(good)}.")
    for c in [c for c in old if c.kind == "check"][-4:]:
        word = "passed" if c.ok else "failed"
        out.append(f"- {_short(c.command)} {word}, but {_names(c.since, 5)} changed after that. "
                   "Its result no longer counts.")
    if given := [c for c in ev.checks if c.imported and c.kind != "unclear"]:
        out.append("- Reported by the tool this conversation came from, not seen here: "
                   + "; ".join(f"{_short(c.command)} {'passed' if c.ok else 'failed'}"
                               for c in given[-4:]) + ".")
    if mine := [p for p in ev.unchecked if p not in ev.outside]:
        out.append(f"- Changed with no passing check since: {_names(mine)}.")
    if ev.outside:
        out.append(f"- Changed by something other than this session since the last turn: "
                   f"{_names(ev.outside)}. Read again before you rely on or edit them.")
    return out


def ending(ev: Evidence) -> list[str]:
    """How the last turn broke off, as lines of text."""
    if not ev.ended:
        return []
    out = [f"The last turn did not finish: {ENDINGS[ev.ended]}."]
    if ev.cut_reply:
        out.append("- Its last reply breaks off in the middle. Do not take it as complete.")
    if ev.half and set(ev.half) & set(ev.unchecked):
        out.append(f"- It had already changed: {_names(ev.half)}. The change may be half done.")
    elif ev.half:
        out.append(f"- It had already changed: {_names(ev.half)}. A check passed after that, but "
                   "part of the request may still be open.")
    if ev.killed:
        out.append(f"- Stopped part way, effect unknown: {_names(ev.killed, 4)}.")
    if ev.not_run:
        out.append(f"- Asked for but never run: {_names(ev.not_run, 5)}.")
    if ev.declined:
        out.append(f"- Declined by the user: {_names(ev.declined, 4)}.")
    return out


HEAD = "[Harness note. Written by this program from its own log, not by the user."
TAIL = ("Earlier replies may claim more than this record shows. Where they differ, trust the "
        "record. The user's own messages still decide what to do.]")


def note(ev: Evidence, before: str, after: str, *, middle: bool = False) -> str:
    """The handoff note for the next model, or "" when there is nothing it must know."""
    if not before or (before == after and not (ev.ended or ev.outside or ev.source)):
        return ""   # the same model going on from its own finished work
    facts, broken = record(ev), ending(ev)
    if ev.source:
        broken.insert(0, f"It was imported from {ev.source}, so this program saw none of its work "
                      "happen, and files may have changed since.")
        if ev.differs:
            broken.insert(1, f"- Not as that tool left them, or missing: {_names(ev.differs)}.")
    if not facts and not broken:
        return ""
    out = [HEAD]
    if before != after:
        out.append(f"You are taking over this conversation from {before}"
                   + (", in the middle of a turn. The user's request is still open; go on from "
                      "the last result." if middle else "."))
    out += broken
    if facts:
        out += ["What was actually checked:", *facts]
    if broken:
        out.append("Look at the current files before you go on; do not assume either that the "
                   "work was done or that it was not.")
    return "\n".join([*out, TAIL])
