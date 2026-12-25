"""What this user does and what works for them: onboarding answers plus graded turns.

Kept in the user's own config folder, shared by all their projects and never uploaded. It
holds task types, model names and results, no prompts and no code. A turn is graded by
the checks it ran, by the user undoing it, or by the user saying whether it worked; the
latest grade of a turn wins. Calibration turns the grades into each model's quality, so
the suggestions move away from the starting estimates as evidence comes in.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from rce_sentinel.memory.store import Store
from rce_sentinel.memory.trust import default_key_path
from rce_sentinel.orchestrator.llm import ModelRegistry
from rce_sentinel.orchestrator.scoring import Profile
from rce_sentinel.preeval.calibrate import Calibration, load_calibration
from rce_sentinel.preeval.select import select_model
from rce_sentinel.preeval.tags import TASK_HELP, TASK_TYPES, Tags, rule_tags

# priority: (cost of a failed answer in $/hour of the user's time, value of a second's wait)
PRIORITIES = {"quality": (200.0, 0.007), "balanced": (50.0, 0.014), "speed": (50.0, 0.06),
              "cost": (12.0, 0.003)}
DEFAULT_WORK = ("edit", "debug", "build", "explain")
MIN_PAIR = 5      # runs per side before a switch test may warn
_TESTS = """CREATE TABLE IF NOT EXISTS switch_tests (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run TEXT, task TEXT, mode TEXT, model_from TEXT,
  model_to TEXT, ok INTEGER, kept INTEGER, facts INTEGER, cost REAL, seconds REAL,
  error TEXT, ts REAL)"""


@dataclass
class Prefs:
    work: list[str] = field(default_factory=list)   # task types, most common first
    priority: str = "balanced"
    local_only: bool = False
    max_usd: float | None = None                    # per session
    asked: bool = False                             # onboarding was answered or skipped

    def __post_init__(self) -> None:
        self.work = [w for w in dict.fromkeys(self.work) if w in TASK_TYPES]
        if self.priority not in PRIORITIES:
            raise ValueError(f"priority must be one of {', '.join(PRIORITIES)}")
        if self.max_usd is not None:
            self.max_usd = float(self.max_usd)
            if not 0 < self.max_usd <= 1000:
                raise ValueError("the session limit must be between 0 and 1000 dollars")
        self.local_only, self.asked = bool(self.local_only), bool(self.asked)


class Personal:
    def __init__(self, folder: Path | None = None):
        self.folder = folder or default_key_path().parent
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "harness-prefs.json"
        self.store = Store(self.folder / "learned.db")
        self.store.execute(_TESTS)
        try:
            raw = json.loads(self.path.read_text())
            self.prefs = Prefs(**{k: v for k, v in raw.items() if k in Prefs().__dict__})
        except (OSError, ValueError, TypeError, AttributeError):
            self.prefs = Prefs()

    def save(self, **change: Any) -> Prefs:
        known = asdict(self.prefs)
        self.prefs = Prefs(**{**known, **{k: v for k, v in change.items() if k in known},
                              "asked": True})
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(asdict(self.prefs), fh, indent=2)
        return self.prefs

    # --- routing -----------------------------------------------------------------------
    def tuned(self, policy: dict[str, Any], profile: Profile) -> tuple[dict[str, Any], Profile]:
        """Policy and profile with this user's priorities in them."""
        hourly, wait = PRIORITIES[self.prefs.priority]
        if self.prefs.priority == "balanced":   # leave policy.yaml in charge
            hourly = float(policy.get("preeval", {}).get("dev_usd_per_hour", hourly))
            wait = profile.value_per_second
        return ({**policy, "preeval": {**policy.get("preeval", {}), "dev_usd_per_hour": hourly}},
                replace(profile, value_per_second=wait,
                        local_only=profile.local_only or self.prefs.local_only))

    def calibration(self, reg: ModelRegistry, project: Store) -> Calibration:
        """This user's graded turns, with speeds measured in this project."""
        return replace(load_calibration(self.store, reg), tps=load_calibration(project, reg).tps)

    # --- learning ----------------------------------------------------------------------
    def used(self, ask: str, turn: str, model: str) -> None:
        """Count one request by kind; the text itself is not kept."""
        tags = rule_tags(ask)
        self.store.execute(
            "INSERT INTO prompt_tags(session_id, source, task_type, level, model, ts) "
            "VALUES (?,?,?,?,?,strftime('%s','now'))",
            (turn, "harness", tags.top_task, tags.level, model))

    def grade(self, ask: str, turn: str, model: str, outcome: str, source: str) -> None:
        tags = rule_tags(ask)
        self.store.record_outcome(model=model, task_type=f"dev:{tags.top_task}",
                                  difficulty=tags.difficulty, outcome=outcome, source=source,
                                  session_id=turn)

    def mix(self) -> dict[str, int]:
        """Kinds of work in the last 200 requests, most common first."""
        rows = self.store.execute(
            "SELECT task_type AS t, COUNT(*) AS n FROM (SELECT task_type FROM prompt_tags WHERE "
            "source='harness' ORDER BY id DESC LIMIT 200) GROUP BY task_type ORDER BY n DESC")
        return {r["t"]: int(r["n"]) for r in rows}

    def favourites(self) -> list[str]:
        """Models of the last 200 requests, most used first."""
        rows = self.store.execute(
            "SELECT model FROM (SELECT model FROM prompt_tags WHERE source='harness' "
            "ORDER BY id DESC LIMIT 200) GROUP BY model ORDER BY COUNT(*) DESC")
        return [r["model"] for r in rows]

    def work(self) -> list[str]:
        """What to suggest for: real use once there is enough of it, else the answers."""
        mix = self.mix()
        real = [t for t, n in mix.items() if n >= 2] if sum(mix.values()) >= 10 else []
        return list(dict.fromkeys([*real, *self.prefs.work, *([] if real or self.prefs.work
                                                              else DEFAULT_WORK)]))[:5]

    def suggestions(self, reg: ModelRegistry, project: Store, policy: dict[str, Any],
                    profile: Profile) -> list[dict[str, Any]]:
        """The model this user's evidence favours, per kind of work, under a tuned policy."""
        cal, out, mix = self.calibration(reg, project), [], self.mix()
        for task in self.work():
            tags = Tags(task={t: 0.93 if t == task else 0.01 for t in TASK_TYPES},
                        difficulty=[0.1, 0.6, 0.25, 0.05], source="personal", confidence=1.0,
                        predicates={"multi_file": 0.3, "multi_target": 0.05, "long_output": 0.1})
            got = select_model(TASK_HELP[task], tags, reg, project, policy, profile,
                               calibration=cal)
            if got.model:
                out.append({"task": task, "what": TASK_HELP[task], "model": got.model.id,
                            "graded": cal.samples(got.model.id, task), "seen": mix.get(task, 0)})
        return out

    # --- switch tests --------------------------------------------------------------------
    def tested(self, task: str, mode: str, a: str, b: str, *, run: str, ok: bool, kept: int,
               facts: int, cost: float, seconds: float, error: str = "") -> None:
        self.store.execute(
            "INSERT INTO switch_tests(run, task, mode, model_from, model_to, ok, kept, facts, "
            "cost, seconds, error, ts) VALUES (?,?,?,?,?,?,?,?,?,?,?,strftime('%s','now'))",
            (run, task, mode, a, b, int(ok), kept, facts, cost, seconds, error[:300]))

    def pairs(self) -> list[dict[str, Any]]:
        """Switch results per ordered pair and mode, against the second model on its own.

        Only a test that would come out this lopsided less than one time in twenty by
        chance is called worse.
        """
        rows = self.store.execute(
            "SELECT model_from AS a, model_to AS b, mode, SUM(ok) AS ok, COUNT(*) AS n, "
            "SUM(kept) AS kept, SUM(facts) AS facts FROM switch_tests WHERE error='' "
            "GROUP BY model_from, model_to, mode ORDER BY model_from, model_to, mode")
        alone = {(r["b"], r["mode"]): r for r in rows if r["a"] == r["b"]}
        out = []
        for r in rows:
            base = alone.get((r["b"], r["mode"]))
            item = {k: r[k] for k in ("a", "b", "mode", "ok", "n", "kept", "facts")}
            if r["a"] != r["b"] and base:
                p = fewer(r["ok"], r["n"], base["ok"], base["n"])
                item |= {"alone_ok": base["ok"], "alone_n": base["n"], "p": round(p, 4),
                         "worse": min(r["n"], base["n"]) >= MIN_PAIR and p < 0.05}
            out.append(item)
        return out

    def warning(self, a: str, b: str) -> str:
        """Said before a switch that this user's own tests found worse; "" otherwise."""
        for r in self.pairs():
            if (r["a"], r["b"]) == (a, b) and r.get("worse"):
                return (f"In your switch tests {b} finished {r['ok']} of {r['n']} tasks after "
                        f"taking over from {a}, and {r['alone_ok']} of {r['alone_n']} on its own")
        return ""


def fewer(ok: int, n: int, base_ok: int, base_n: int) -> float:
    """One-sided Fisher exact test: chance of this few successes if nothing differs."""
    total, good = n + base_n, ok + base_ok
    low = max(0, good - base_n)
    return sum(math.comb(good, k) * math.comb(total - good, n - k)
               for k in range(low, ok + 1)) / math.comb(total, n)
