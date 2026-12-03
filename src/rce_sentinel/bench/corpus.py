"""Retention corpus: the 12-question A/B set plus replayed real sessions."""

from __future__ import annotations

import itertools
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rce_sentinel.config import TOOL_ROOT

AB_PATH = TOOL_ROOT / "docs" / "ab.json"
AB_EXPECTED = 12  # unique prompts in docs/ab.json
DB_RELPATHS = (".rce-sentinel/sentinel.db", ".rce-sentinel-ui/workspace/.rce-sentinel/sentinel.db")
ROLES = ("user", "assistant", "system")


@dataclass
class Case:
    id: str
    messages: list[dict[str, Any]]
    meta: dict[str, Any] = field(default_factory=dict)


def _validate(msgs: Any, where: str) -> list[dict[str, Any]]:
    if not isinstance(msgs, list) or not msgs:
        raise ValueError(f"{where}: messages must be a non-empty list")
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            raise ValueError(f"{where}: message {i} needs role in {ROLES}")
        if not isinstance(m.get("content"), (str, list)):
            raise ValueError(f"{where}: message {i} content must be str or list")
    return msgs


def _ab_cases(path: Path) -> list[Case]:
    if not path.is_file():
        raise ValueError(f"{path}: ab corpus missing")
    seen: dict[str, None] = {}
    for row in json.loads(path.read_text()):
        seen.setdefault(row["prompt"], None)
    if len(seen) != AB_EXPECTED:
        raise ValueError(f"{path}: expected {AB_EXPECTED} unique prompts, got {len(seen)}")
    return [
        Case(f"ab-{i:02d}", [{"role": "user", "content": p}], {"source": "ab"})
        for i, p in enumerate(seen)
    ]


def _check_record(rec: Any, where: str) -> Case:
    if not isinstance(rec, dict) or "id" not in rec:
        raise ValueError(f"{where}: record needs an id and messages")
    msgs = _validate(rec.get("messages"), f"{where} record {rec['id']!r}")
    return Case(f"sess-{rec['id']}", msgs, {"source": "sessions_file"})


def _file_cases(path: Path) -> list[Case]:
    try:
        text = path.read_text().strip()
    except OSError as e:
        raise ValueError(f"{path}:0: cannot read: {e}") from e
    if not text:
        return []
    recs: list[tuple[int, Any]] = []
    try:
        whole = json.loads(text)
    except ValueError:
        whole = None
        for no, ln in enumerate(text.splitlines(), 1):
            if not ln.strip():
                continue
            try:
                recs.append((no, json.loads(ln)))
            except ValueError as e:
                raise ValueError(f"{path}:{no}: bad JSON: {e}") from e
    if whole is not None:
        if isinstance(whole, dict):
            recs = [(1, whole)]
        elif isinstance(whole, list):
            recs = list(enumerate(whole, 1))
        else:
            raise ValueError(f"{path}:1: top level must be a list or object")
    return [_check_record(r, f"{path}:{no}") for no, r in recs]


def _session_cases(db: Path) -> list[Case]:
    """Replay sessions from an optional conversations table; skip if absent."""
    if not db.is_file():
        return []
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            rows = conn.execute("SELECT session, messages FROM conversations").fetchall()
        finally:
            conn.close()
    except sqlite3.OperationalError as e:
        if "no such table" in str(e):
            return []
        raise ValueError(f"{db}: cannot read sessions: {e}") from e
    except sqlite3.Error as e:
        raise ValueError(f"{db}: cannot read sessions: {e}") from e
    cases = []
    for sid, raw in rows:
        where = f"{db} session {sid!r}"
        try:
            msgs = json.loads(raw)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{where}: bad messages JSON") from e
        cases.append(Case(f"sess-{sid}", _validate(msgs, where), {"source": "db"}))
    return cases


def load_cases(
    n: int | None = None,
    db: Path | None = None,
    sessions_file: Path | None = None,
    repo: Path | None = None,
) -> list[Case]:
    """Round-robin ab, file, db cases so any n mixes sources; ids must be unique."""
    root = Path(repo) if repo else TOOL_ROOT
    groups = [_ab_cases(AB_PATH)]
    groups.append(_file_cases(Path(sessions_file)) if sessions_file else [])
    dbs = [db] if db else [root / p for p in DB_RELPATHS]
    groups.append([c for p in dbs for c in _session_cases(Path(p))])
    cases = [c for c in itertools.chain.from_iterable(itertools.zip_longest(*groups)) if c]
    seen: set[str] = set()
    for c in cases:
        if c.id in seen:
            raise ValueError(f"duplicate case id {c.id!r}")
        seen.add(c.id)
    return cases if n is None else cases[:n]
