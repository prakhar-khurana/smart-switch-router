"""Learning from daily use, onboarding answers, and the switch tests."""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from rce_sentinel.cli import main
from rce_sentinel.harness import switchlab
from rce_sentinel.harness.personal import Personal, Prefs, fewer
from rce_sentinel.harness.server import make_app
from rce_sentinel.harness.session import Engine
from tests.harness_kit import Stub, edit, kinds, turn


def bash(command: str) -> tuple[str, dict[str, Any]]:
    return ("bash", {"command": command})


def graded(eng: Engine) -> list[tuple[str, str, str]]:
    return [(r["model"], r["outcome"], r["source"]) for r in eng.personal.store.execute(
        "SELECT * FROM outcomes ORDER BY id")]


def test_turns_are_graded_by_their_own_checks(eng: Engine, stub: Stub) -> None:
    s = eng.create("claude-a", "full")
    stub.replies = [("", [edit("x = 1", "x = 3"), bash("python a.py")]), ("ok", [])]
    turn(s, "fix the bug in x")
    stub.replies = [("", [edit("y = 2", "y = 4"), bash("python nope.py")]), ("done!", [])]
    turn(s, "fix y")
    stub.replies = [("", [edit("y = 4", "y = 6")]), ("done!", [])]
    turn(s, "fix y again")                              # nothing checked: no grade
    turn(s, "what is x?")                               # nothing changed: no grade
    assert graded(eng) == [("claude-a", "accepted", "harness"), ("claude-a", "failed", "harness")]
    assert sum(eng.personal.mix().values()) == 4
    row = eng.personal.store.execute("SELECT * FROM prompt_tags LIMIT 1")[0]
    assert "bug in x" not in str(dict(row))             # the text is never kept


def test_the_users_verdict_replaces_the_checks(eng: Engine, stub: Stub) -> None:
    s = eng.create("claude-a", "full")
    with pytest.raises(ValueError, match="no finished turn"):
        s.grade(True)
    stub.replies = [("", [edit("x = 1", "x = 3"), bash("python a.py")]), ("ok", [])]
    turn(s, "fix the bug in x")
    before = eng.personal.calibration(eng.reg, eng.store)
    s.grade(False)
    after = eng.personal.calibration(eng.reg, eng.store)
    assert after.quality["claude-a"] < before.quality["claude-a"]
    assert after.rows == before.rows == 1               # one turn, one piece of evidence
    seq = s.last("user")["seq"]   # type: ignore[index]
    s.rewind(seq)
    assert graded(eng)[-1] == ("claude-a", "rejected", "harness")


def test_a_shared_turn_is_nobodys_evidence(eng: Engine, stub: Stub) -> None:
    s = eng.create("claude-a", "full")
    stub.replies = [("", [edit("x = 1", "x = 3")]), ("partly", [])]
    turn(s, "fix x")
    stub.replies = [("", [bash("python a.py")]), ("ok", [])]
    turn(s, "", "gpt-1")
    assert not graded(eng)


def test_work_taken_over_half_way_is_nobodys_evidence(eng: Engine, stub: Stub) -> None:
    s = eng.create("claude-a", "full")
    stub.replies = [("", [edit("x = 1", "x = 3")])]
    turn(s, "fix the bug in x")
    s.events[-1]["reason"] = "stopped"                  # as if the user had stopped it
    stub.replies = [("", [bash("python a.py")]), ("ok", [])]
    turn(s, "go on", "gpt-1")                           # the check passes on claude-a's edit
    s.grade(True)
    assert not graded(eng) and not kinds(s.events, "grade")[0]["counted"]
    assert sum(eng.personal.mix().values()) == 1        # "go on" is not a kind of work


def test_suggestions_follow_the_evidence(eng: Engine) -> None:
    p = eng.personal
    p.save(work=["debug"], priority="quality")
    first = eng.suggestions()
    assert [r["task"] for r in first] == ["debug"] and first[0]["graded"] == 0
    for i in range(25):
        p.grade("fix the failing test, there is a bug", f"harness:s:{i}", first[0]["model"],
                "rejected", "user")
    then = eng.suggestions()
    assert then[0]["model"] != first[0]["model"]
    for i in range(12):
        p.used("explain how this works?", f"harness:t:{i}", "x")
    assert p.work()[0] == "explain"                     # daily use outranks the answers


def test_answers_are_kept_private_and_checked(tmp_path: Path) -> None:
    p = Personal(tmp_path)
    assert not p.prefs.asked
    p.save(work=["debug", "nonsense"], priority="cost", max_usd=5, junk=1)
    again = Personal(tmp_path).prefs
    assert again == Prefs(work=["debug"], priority="cost", max_usd=5.0, asked=True)
    assert (tmp_path / "harness-prefs.json").stat().st_mode & 0o777 == 0o600
    for bad in ({"priority": "x"}, {"max_usd": 0}, {"max_usd": -1}):
        with pytest.raises(ValueError):
            p.save(**bad)
    (tmp_path / "harness-prefs.json").write_text("[1]")
    assert not Personal(tmp_path).prefs.asked           # damaged answers are asked again


def test_local_only_is_a_wall(eng: Engine, stub: Stub) -> None:
    for tier, rows in eng.reg.all.items():
        eng.reg.all[tier] = [replace(m, egress=True) for m in rows]
    s = eng.create("claude-a", "full")                  # picked before the setting
    eng.set_prefs(local_only=True)
    got = turn(s, "hello")
    assert "keep everything on this computer" in kinds(got, "error")[0]["text"] and not stub.seen
    s.configure(approve="ask")                          # other settings still work
    with pytest.raises(ValueError, match="would send your code"):
        s.configure("gpt-1")
    s.configure("auto")
    assert "no model is available" in kinds(turn(s, "hello"), "error")[0]["text"]
    assert not eng.suggestions() and not stub.seen
    eng.set_prefs(local_only=False)
    s.configure("gpt-1")
    assert kinds(turn(s, "hello"), "done")[0]["reason"] == "done"


# --- switch tests -------------------------------------------------------------------------
SOLVED = {
    "cents": {"price.py": '''import re


class PriceError(ValueError):
    pass


def parse(text):
    m = re.fullmatch(r"(-?)(\\d+)(?:\\.(\\d\\d))?", text)
    if not m:
        raise PriceError(text)
    v = int(m[2]) * 100 + int(m[3] or 0)
    return -v if m[1] else v


def format_price(cents):
    a = abs(cents)
    return f"{'-' if cents < 0 else ''}{a // 100}.{a % 100:02d}"


def total(texts):
    return sum(parse(t) for t in texts)
'''},
    "two-bugs": {"cart.py": '''def subtotal(items):
    return sum(u * q for u, q in items)


def discount(cents, percent):
    return (cents * percent + 50) // 100   # 1/2 rounds up


def total(items, percent=0):
    s = subtotal(items)
    return s - discount(s, percent)
''', "test_cart.py": "import cart\n" + "assert cart.subtotal([(1, 2)]) == 2\n" * 4},
    "rename": {
        "users.py": "USERS = {1: 'ada', 2: 'lin'}\n\n\ndef fetch_user(uid):\n"
                    "    return USERS[uid]\n",
        "mail.py": "from users import fetch_user\n\n\ndef greet(uid):\n"
                   "    return f'Hello {fetch_user(uid)}'\n",
        "report.py": "import users\n\n\ndef names(ids):\n"
                     "    return [users.fetch_user(i) for i in ids]\n",
        "test_all.py": "import users\nassert users.fetch_user(1) == 'ada'\nprint('ok')\n"},
    "settings": {"settings.py": '''from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    timeout: int


def load(env):
    t = int(env.get("SVC_TIMEOUT", 30))
    if t <= 0:
        raise ValueError("timeout")
    return Settings(env.get("SVC_HOST", "127.0.0.1"), int(env.get("SVC_PORT", 8123)), t)


def url(s):
    return f"http://{s.host}:{s.port}"
'''},
}


@pytest.mark.parametrize("task", switchlab.TASKS, ids=lambda t: t.id)
def test_the_graders_can_tell_right_from_wrong(task: switchlab.Task, tmp_path: Path) -> None:
    for name, body in task.files.items():
        (tmp_path / name).write_text(body)
    assert not switchlab.grade(task, tmp_path)[0]       # untouched
    for name, body in SOLVED[task.id].items():
        (tmp_path / name).write_text(body)
    ok, facts = switchlab.grade(task, tmp_path)
    assert ok and len(facts) == task.check.count("\nfact(") and all(facts.values()), facts
    broken = {"cents": ("price.py", "// 100}", "/ 100}"), "two-bugs": ("cart.py", "+ 50", "+ 0"),
              "rename": ("users.py", "USERS[uid]", "USERS.get(uid)"),
              "settings": ("settings.py", "t <= 0", "t < 0")}[task.id]
    f = tmp_path / broken[0]
    f.write_text(f.read_text().replace(broken[1], broken[2]))
    assert not switchlab.grade(task, tmp_path)[0]


def test_switch_runs_are_recorded_apart_from_daily_work(eng: Engine, stub: Stub) -> None:
    task = next(t for t in switchlab.TASKS if t.id == "settings")
    write = ("write_file", {"path": "settings.py", "content": SOLVED["settings"]["settings.py"]})
    jobs = switchlab.plan(["claude-a", "gpt-1"], ["switch", "stopped"], [task], 1)
    assert len(jobs) == 8 and sum(a == b for _, _, a, b in jobs) == 4
    seen = []

    class Endless(list):   # every first turn writes the file, whoever asks
        def pop(self, _: int = 0) -> Any:
            self.n = getattr(self, "n", 0) + 1
            return ("", [write]) if self.n % 2 else ("ok", [])

        def __bool__(self) -> bool:
            return True

    stub.replies = Endless()
    rows, why = switchlab.run(eng, jobs[:4], max_usd=1.0, show=lambda r, _: seen.append(r))
    assert not why and [r.error for r in rows] == [""] * 4 and all(r.ok for r in rows)
    assert len(seen) == 4 and not eng.sessions and not graded(eng) and not eng.personal.mix()
    pairs = eng.personal.pairs()
    assert {(p["a"], p["b"]) for p in pairs} == {(a, b) for _, _, a, b in jobs[:4]}
    stub.fail = {"gpt-1": (500, "boom")}
    row = switchlab.run(eng, [(task, "switch", "claude-a", "gpt-1")], max_usd=1.0,
                        show=lambda *_: None)[0][0]
    assert "boom" in row.error and eng.personal.pairs() == pairs   # errors are not results
    assert switchlab.run(eng, jobs, max_usd=0.0, show=lambda *_: None)[1].startswith("stopped at")


def test_only_a_clear_difference_is_called_worse(eng: Engine) -> None:
    assert fewer(5, 5, 5, 5) == 1.0 and 0.002 < fewer(0, 5, 5, 5) < 0.005

    def add(a: str, b: str, ok: int, n: int) -> None:
        for i in range(n):
            eng.personal.tested("t", "switch", a, b, run="r", ok=i < ok, kept=0, facts=0,
                                cost=0.0, seconds=0.0)

    add("gpt-1", "gpt-1", 4, 4)
    add("claude-a", "gpt-1", 0, 4)
    assert not eng.personal.warning("claude-a", "gpt-1")   # too few runs to say
    add("gpt-1", "gpt-1", 4, 4)
    add("claude-a", "gpt-1", 2, 4)
    assert "finished 2 of 8 tasks" in eng.personal.warning("claude-a", "gpt-1")
    assert not eng.personal.warning("gpt-1", "claude-a")


def test_the_api_tells_the_window_what_is_known(eng: Engine, stub: Stub) -> None:
    server, link = make_app(eng, 0, token="t")
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    base = link.split("/#")[0]

    def call(path: str, body: dict[str, Any] | None = None, want: int = 200) -> dict[str, Any]:
        head = {"X-Harness-Token": "t"}
        res = httpx.get(f"{base}/api/{path}", headers=head) if body is None else \
            httpx.post(f"{base}/api/{path}", headers=head, json=body)
        assert res.status_code == want, res.text
        return dict(res.json())

    try:
        state = call("state")
        assert not state["prefs"]["asked"] and "debug" in state["kinds"]
        assert {r["task"] for r in state["suggested"]} == {"edit", "debug", "build", "explain"}
        for bad in ({"priority": "x"}, {"max_usd": "lots"}, {"work": [{}]}):
            assert "error" in call("prefs", bad, 400)
        state = call("prefs", {"work": ["test"], "max_usd": 0.5})
        assert state["prefs"]["asked"] and state["max_usd"] == 0.5
        assert [r["task"] for r in state["suggested"]] == ["test"]

        s = eng.create("claude-a", "full")
        assert call(f"sessions/{s.id}/context?model=gpt-1")["work"]["state"] == "none"
        call(f"sessions/{s.id}/grade", {"ok": True}, 400)
        stub.replies = [("", [edit("x = 1", "x = 3")]), ("done, all tests pass", [])]
        turn(s, "fix x")
        got = call(f"sessions/{s.id}/context?model=gpt-1")
        assert got["work"]["state"] == "unchecked" and got["work"]["unchecked"] == ["a.py"]
        assert got["from"] == "claude-a" and "Changed with no passing check since" in got["note"]
        assert not call(f"sessions/{s.id}/context?model=claude-a")["note"]
        call(f"sessions/{s.id}/grade", {"ok": "yes"}, 400)
        call(f"sessions/{s.id}/grade", {"ok": True})
        assert kinds(s.events, "grade")[0]["counted"] and graded(eng)[0][1] == "accepted"
        said = kinds(turn(s, "go on", "gpt-1"), "handoff")[0]["text"]
        assert said == got["note"]                      # the preview is what gets sent
    finally:
        server.shutdown()
        server.server_close()


def test_the_switch_test_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = ["--repo", str(tmp_path), "switch-test"]
    assert main([*base, "--report"]) == 0
    assert "no switch tests yet" in capsys.readouterr().out
    for extra, said in ((["--models", "a,b"], "unknown model a, b"),
                        (["--models", "seat/claude-haiku-5-5"], "name two or more")):
        assert main([*base, *extra]) == 2
        assert said in capsys.readouterr().err
    p = Personal()                                      # the same store the command reads
    for i in range(6):
        p.tested("t", "switch", "b", "b", run="r", ok=True, kept=3, facts=3, cost=0, seconds=1)
        p.tested("t", "switch", "a", "b", run="r", ok=i < 1, kept=1, facts=3, cost=0, seconds=1)
    assert main([*base, "--report"]) == 0
    out = capsys.readouterr().out
    assert "1/6" in out and "6/6" in out and "worse\n" in out


def test_runs_side_by_side_respect_the_limit(eng: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    going, most, lock = [0], [0], threading.Lock()

    def fake(make: Any, task: switchlab.Task, mode: str, a: str, b: str) -> switchlab.Run:
        with lock:
            going[0] += 1
            most[0] = max(most[0], going[0])
        time.sleep(0.03)
        with lock:
            going[0] -= 1
        return switchlab.Run(task.id, mode, a, b, ok=True, cost=0.1)

    monkeypatch.setattr(switchlab, "run_one", fake)
    jobs = switchlab.plan(["claude-a", "gpt-1"], ["switch"], list(switchlab.TASKS), 1)
    rows, why = switchlab.run(eng, jobs, max_usd=9, show=lambda *_: None, at_once=3)
    assert len(rows) == len(jobs) == 16 and most[0] == 3 and not why
    rows, why = switchlab.run(eng, jobs, max_usd=0.45, show=lambda *_: None, at_once=3)
    assert 5 <= len(rows) <= 7 and "limit" in why       # at most the ones already going
