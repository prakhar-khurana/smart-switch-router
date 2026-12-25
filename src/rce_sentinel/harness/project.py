"""Project instructions: AGENTS.md and CLAUDE.md, read once when a session starts.

Both files are read because projects carry either or both. The text is frozen into the
session, so every model works from the same rules and the prompt prefix never changes.
"""

from __future__ import annotations

import re
from pathlib import Path

from rce_sentinel.harness.secrets import Rules

NAMES = ("AGENTS.md", "CLAUDE.md")
MAX_CHARS = 32_000
MAX_DEPTH = 4
SHORT_SHARE = 0.15   # of a small model's window
_IMPORT = re.compile(r"(?<![\w`])@((?:\./|[\w-]+/)*[\w.-]+\.\w+)")


def _read(root: Path, target: Path, seen: set[Path], depth: int = 0) -> str:
    """One file with its @imports in place; imports outside the workspace are left alone."""
    target = target.resolve()
    if target in seen or depth > MAX_DEPTH or not target.is_relative_to(root) \
            or {".git", ".rce-sentinel"} & set(target.relative_to(root).parts) \
            or not target.is_file() or target.stat().st_size > 1_000_000:
        return ""
    seen.add(target)
    out, fenced = [], False
    for line in target.read_text(errors="replace").splitlines():
        fenced ^= line.lstrip().startswith("```")
        out.append(line)
        if not fenced:
            for rel in _IMPORT.findall(line):
                if body := _read(root, target.parent / rel, seen, depth + 1):
                    out.append(f"[from {rel}]\n{body}\n[end of {rel}]")
    return "\n".join(out).strip()


def instructions(root: Path, files: list[str], rules: Rules) -> dict[str, object]:
    """{"text", "files", "nested", "cut"}: what the project tells an agent to do."""
    root, seen = root.resolve(), set()
    parts, used = [], []
    for name in NAMES:
        body = _read(root, root / name, seen)
        if body and body not in parts:   # one is often a copy of the other
            parts.append(body)
            used.append(name)
    text = "\n\n".join(f"# {n}\n{p}" for n, p in zip(used, parts, strict=True))
    text, cut = rules.clean(text)
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS] + f"\n[cut at {MAX_CHARS} characters; read the file for the rest]"
    nested = [f for f in files if "/" in f and f.rsplit("/", 1)[-1] in NAMES][:20]
    return {"text": text, "files": used, "nested": nested, "cut": cut}


def section(info: dict[str, object], window: int) -> str:
    """The part of the system prompt for a model with this window; short for small ones."""
    text, nested = str(info.get("text") or ""), info.get("nested") or []
    if not text and not nested:
        return ""
    limit = int(window * SHORT_SHARE * 3.6)
    if len(text) > limit:
        text = text[:limit] + "\n[cut to fit this model; read the file for the rest]"
    out = ""
    if text:
        out += ("\n\nThe project's own instructions follow. Keep to them unless the user says "
                f"otherwise.\n<project-instructions>\n{text}\n</project-instructions>")
    if nested:
        out += ("\n\nFolders with instructions of their own; read the file before you change "
                f"anything beside it: {', '.join(map(str, nested))}")
    return out
