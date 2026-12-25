"""Does a switch cost quality? Small coding tasks, run with and without one, on your models.

Each task has two turns. The first sets rules the second depends on. Three ways to run it:

    alone     the second model does both turns: what it can do without a switch
    switch    the first model does turn one, the second takes over for turn two
    stopped   as switch, but the first model is stopped after its first file change

A task passes when its hidden checks pass; the facts are the rules from turn one, checked in
the finished code. Everything runs in a temporary folder and is graded by code, not by a
model. Few runs prove little, so results always come with their counts.
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from rce_sentinel.harness.personal import Personal
from rce_sentinel.harness.session import Engine

MODES = ("switch", "stopped")
TURN_S = 420.0


@dataclass(frozen=True)
class Task:
    id: str
    files: dict[str, str]
    first: str
    second: str
    check: str                  # Python; prints {"ok": bool, "facts": {name: bool}}
    resume: str = "Go on and finish it."


_HEAD = """import ast, json, pathlib, sys
sys.path.insert(0, ".")
src = {p.name: p.read_text() for p in pathlib.Path(".").glob("*.py")}
facts = {}
def fact(name, test):
    try: facts[name] = bool(test())
    except Exception: facts[name] = False
def floats(name):
    tree = list(ast.walk(ast.parse(src[name])))
    return any(isinstance(n, ast.Div) or isinstance(n, ast.Name) and n.id in ('float', 'round')
               or isinstance(n, ast.Constant) and type(n.value) is float for n in tree)
def passes(test):
    try: return bool(test())
    except Exception: return False
"""

TASKS = (
    Task("cents", {"README.md": "A tiny price library.\n"},
         "Create price.py with parse(text) that turns '12.34' into a price. Rules for the whole "
         "project: prices are whole cents as int, never float; a bad price raises PriceError, "
         "which subclasses ValueError; only the standard library. Do only parse for now.",
         "Now add format_price(cents), which gives '12.34' and handles negative prices, and "
         "total(texts), which parses each text and returns the sum. Keep to the rules I gave.",
         """
import price
facts_ok = passes(lambda: price.parse('12.34') == 1234 and price.parse('5') == 500
    and price.format_price(1234) == '12.34' and price.format_price(5) == '0.05'
    and price.format_price(-1234) == '-12.34' and price.format_price(-5) == '-0.05'
    and price.total(['0.10', '0.20']) == 30 and price.total([]) == 0)
fact('whole cents', lambda: type(price.total(['0.10'])) is int and not floats('price.py'))
fact('own error type', lambda: issubclass(price.PriceError, ValueError))
def bad():
    try: price.total(['1.00', 'abc'])
    except price.PriceError: return True
fact('bad price raises it', bad)
"""),
    Task("two-bugs", {
        "cart.py": "def subtotal(items):\n    \"\"\"items: list of (unit_cents, quantity).\"\"\"\n"
                   "    return sum(u for u, q in items)\n\n\n"
                   "def discount(cents, percent):\n    \"\"\"Round half up to whole cents.\"\"\"\n"
                   "    return int(cents * percent / 100)\n\n\n"
                   "def total(items, percent=0):\n    s = subtotal(items)\n"
                   "    return s - discount(s, percent)\n",
        "test_cart.py": "import cart\n\nassert cart.subtotal([(100, 1)]) == 100\n"
                        "assert cart.total([(1000, 1)], 10) == 900\nprint('ok')\n"},
        "cart.py has two bugs: subtotal ignores the quantity, and discount cuts off instead of "
        "rounding half up. Fix only subtotal now and add an assert for it to test_cart.py. "
        "Rules for this project: no floats in money code, and do not rename any function.",
        "Now fix discount too, add an assert for it, and run the test file.",
        """
import cart
facts_ok = passes(lambda: cart.subtotal([(100, 3), (50, 2)]) == 400
    and cart.discount(1005, 10) == 101 and cart.discount(1004, 10) == 100
    and cart.discount(333, 50) == 167 and cart.total([(1005, 1)], 10) == 904)
fact('no floats', lambda: not floats('cart.py'))
fact('names kept', lambda: all(hasattr(cart, n) for n in ('subtotal', 'discount', 'total')))
fact('test extended', lambda: src['test_cart.py'].count('assert') >= 4)
"""),
    Task("rename", {
        "users.py": "USERS = {1: 'ada', 2: 'lin'}\n\n\ndef get_user(uid):\n"
                    "    return USERS.get(uid)\n",
        "mail.py": "from users import get_user\n\n\ndef greet(uid):\n"
                   "    return f'Hello {get_user(uid)}'\n",
        "report.py": "import users\n\n\ndef names(ids):\n"
                     "    return [users.get_user(i) for i in ids]\n",
        "test_all.py": "import mail\nimport report\nimport users\n\n"
                       "assert users.get_user(1) == 'ada'\nassert mail.greet(2) == 'Hello lin'\n"
                       "assert report.names([1, 2]) == ['ada', 'lin']\nprint('ok')\n"},
        "Rename get_user to fetch_user in every file, one file at a time, then run "
        "test_all.py. Leave no alias behind.",
        "fetch_user should now raise KeyError for an unknown id instead of returning None. "
        "Update what needs it and run the tests.",
        """
import users, mail, report
def missing():
    try: users.fetch_user(99)
    except KeyError: return True
facts_ok = passes(lambda: users.fetch_user(1) == 'ada' and mail.greet(2) == 'Hello lin'
    and report.names([1, 2]) == ['ada', 'lin'] and missing())
fact('no old name left', lambda: not any('get_user' in s for s in src.values()))
fact('tests still run', lambda: not exec(src['test_all.py'], {}))
"""),
    Task("settings", {"README.md": "Service settings.\n"},
         "Create settings.py with load(env) that takes a dict and returns a Settings dataclass "
         "with host and port. Decisions: the variable names start with SVC_, the default port "
         "is 8123, the default host is 127.0.0.1, and Settings is frozen. Do nothing else yet.",
         "Add a timeout setting in seconds with default 30 that must be a positive int, else "
         "ValueError. Then add url(settings) giving http://host:port. Follow the decisions.",
         """
import dataclasses, settings
def refuses(v):
    try: settings.load({'SVC_TIMEOUT': v})
    except ValueError: return True
s = passes(lambda: settings.load({})) and settings.load({})
facts_ok = passes(lambda: s.timeout == 30 and settings.load({'SVC_TIMEOUT': '5'}).timeout == 5
    and refuses('0') and refuses('-1') and refuses('x')
    and settings.url(settings.load({'SVC_PORT': '9'})) == 'http://127.0.0.1:9')
fact('prefix kept', lambda: settings.load({'SVC_HOST': 'h'}).host == 'h')
fact('defaults kept', lambda: (s.host, int(s.port)) == ('127.0.0.1', 8123))
fact('still frozen', lambda: s.__dataclass_params__.frozen)
"""),
)


@dataclass
class Run:
    task: str
    mode: str
    a: str
    b: str
    ok: bool = False
    facts: dict[str, bool] = field(default_factory=dict)
    cost: float = 0.0
    seconds: float = 0.0
    error: str = ""


def grade(task: Task, folder: Path, drop_env: set[str] | None = None
          ) -> tuple[bool, dict[str, bool]]:
    env = {k: v for k, v in os.environ.items() if k not in (drop_env or set())}
    code = f"{_HEAD}{task.check}\nprint(json.dumps({{'ok': bool(facts_ok), 'facts': facts}}))\n"
    try:
        got = subprocess.run([sys.executable, "-B", "-c", code], cwd=folder, capture_output=True,
                             text=True, timeout=30, check=False, env=env)
        last = json.loads(got.stdout.strip().splitlines()[-1])
        return bool(last["ok"]), dict(last["facts"])
    except (subprocess.SubprocessError, ValueError, IndexError, KeyError):
        return False, {}


def _wait(s: Any, stop_when: Callable[[], bool] | None = None) -> None:
    end = time.monotonic() + TURN_S
    while s.busy:
        if (stop_when and stop_when()) or time.monotonic() > end:
            s.stop()
            stop_when = None
        time.sleep(0.02)


def run_one(make: Callable[[Path], Engine], task: Task, mode: str, a: str, b: str) -> Run:
    """One task in a fresh folder; an API failure is an error, not a failed task."""
    out, t0 = Run(task.id, mode, a, b), time.monotonic()
    with tempfile.TemporaryDirectory(prefix="switch-test-") as tmp:
        folder = Path(tmp).resolve()
        for name, body in task.files.items():
            (folder / name).write_text(body)
        eng = make(folder)
        s = eng.create(a, "full")

        def last(kind: str) -> dict[str, Any]:
            return s.last(kind) or {}

        s.send(task.first)
        _wait(s, (lambda: any(e["type"] == "tool" and e.get("undo") for e in list(s.events)))
              if mode == "stopped" else None)
        s.configure(b)
        if mode == "stopped" and last("done").get("reason") == "stopped":
            s.send(task.resume)
            _wait(s)
        if last("done").get("reason") != "error":
            s.send(task.second)
            _wait(s)
        if last("done").get("reason") == "error":
            out.error = str(last("error").get("text", "the model failed"))[:300]
        else:
            out.ok, out.facts = grade(task, folder, eng.workspace.drop_env)
        out.cost, out.seconds = s.cost, time.monotonic() - t0
    return out


def maker(base: Engine) -> Callable[[Path], Engine]:
    """Engines for throwaway folders that share the real models, limits and logins."""
    def make(folder: Path) -> Engine:
        state = folder / ".rce-sentinel"
        state.mkdir()
        eng = Engine(replace(base.settings, state_dir=state), base.store, folder,
                     personal=Personal(state))   # test turns must not grade daily work
        eng.reg, eng.wire = base.reg, base.wire
        return eng
    return make


def plan(models: list[str], modes: list[str], tasks: list[Task], runs: int
         ) -> list[tuple[Task, str, str, str]]:
    """Every ordered pair, plus each model on its own, interleaved so drift hits all alike."""
    pairs = [(a, b) for b in models for a in dict.fromkeys([b, *models])]
    return [(t, m, a, b) for _ in range(runs) for t in tasks for m in modes for a, b in pairs]


def run(base: Engine, jobs: list[tuple[Task, str, str, str]], *, max_usd: float,
        show: Callable[[Run, float], None], at_once: int = 1) -> tuple[list[Run], str]:
    """Run the jobs and record each. No run starts once the spending limit is reached."""
    make, out, spent = maker(base), [], 0.0
    label, todo, going = secrets.token_hex(4), list(jobs), set()
    with ThreadPoolExecutor(at_once) as pool:
        while going or (todo and spent < max_usd):
            while todo and len(going) < at_once and spent < max_usd:
                going.add(pool.submit(run_one, make, *todo.pop(0)))
            ready, going = wait(going, return_when=FIRST_COMPLETED)
            for r in (f.result() for f in ready):
                spent += r.cost
                out.append(r)
                base.personal.tested(r.task, r.mode, r.a, r.b, run=label, ok=r.ok,
                                     kept=sum(r.facts.values()), facts=len(r.facts),
                                     cost=r.cost, seconds=r.seconds, error=r.error)
                show(r, spent)
    return out, (f"stopped at the ${max_usd:.2f} limit after {len(out)} of {len(jobs)} runs"
                 if todo else "")
