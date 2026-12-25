"""Learning from daily use and onboarding answers."""

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from rce_sentinel.harness.personal import Personal, Prefs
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
