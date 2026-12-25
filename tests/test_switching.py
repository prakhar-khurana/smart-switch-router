"""What the next model is told: checked facts, broken-off turns, edits made by others."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from rce_sentinel.harness import evidence, project
from rce_sentinel.harness.secrets import MARK, Rules, config_problem, secret_name
from rce_sentinel.harness.session import Engine
from rce_sentinel.harness.tools import ToolError
from tests.harness_kit import READ, Stub, edit, kinds, spec, turn, wait

GH = "ghp_" + "a1B2c3D4e5" * 4
ANT = "sk-ant-" + "api03-Zx9Yw8Vu7Ts6Rq5Po4"


def bash(command: str) -> tuple[str, dict[str, Any]]:
    return ("bash", {"command": command})


def prompt(stub: Stub) -> str:
    return json.dumps(stub.seen[-1][2], ensure_ascii=False)


def until(test: Callable[[], Any], seconds: float = 10.0) -> None:
    end = time.time() + seconds
    while not test():
        assert time.time() < end, "never happened"
        time.sleep(0.005)


# --- reading commands -------------------------------------------------------------------
@pytest.mark.parametrize(("command", "kind"), [
    ("pytest -q", "check"), ("cd api && uv run pytest tests/test_a.py 2>&1", "check"),
    ("CI=1 npm test", "check"), ("npx tsc --noEmit", "check"), ("python app.py", "check"),
    ("ruff check . && pytest", "check"),
    ("pytest | tail -5", "unclear"), ("pytest || true", "unclear"), ("pytest; echo ok", "unclear"),
    ("pytest &", "unclear"), ("set -o pipefail; pytest | tail", "check"),
    ("echo 'all tests pass'", "look"), ("git status && ls", "look"), ("cat a | grep b", "look"),
    ("npm install jest", "run"), ("rm -rf build", "run"), ("git commit -m 'fix tests'", "run"),
    ("mkdir test", "run"), ('echo "unclosed', "unclear"),
])
def test_only_plain_checks_count_as_proof(command: str, kind: str) -> None:
    assert evidence.classify(command) == kind


# --- claims against checks --------------------------------------------------------------
def test_a_check_stops_counting_once_a_file_changes(eng: Engine, stub: Stub) -> None:
    s = eng.create("claude-a", "full")
    stub.replies = [("", [edit("x = 1", "x = 3")]), ("", [bash("python a.py")]), ("Works.", [])]
    turn(s, "set x to 3")
    assert s.evidence().state == "checked" and not s.evidence().unchecked
    stub.replies = [("", [edit("y = 2", "y = 9")]), ("Done, all tests pass.", [])]
    turn(s, "set y to 9")
    ev = s.evidence()
    assert (ev.state, ev.unchecked, ev.checks[0].since) == ("unchecked", ["a.py"], ["a.py"])
    note = kinds(turn(s, "ready to ship?", "gpt-1"), "handoff")[0]["text"]
    assert "taking over this conversation from claude-a" in note
    assert "`python a.py` passed, but a.py changed after that" in note
    assert "Changed with no passing check since: a.py" in note
    said = prompt(stub)
    assert said.index("Harness note") < said.index("ready to ship?")   # the request comes last


def test_a_command_that_edits_files_counts_as_a_change(eng: Engine, stub: Stub) -> None:
    s = eng.create("claude-a", "full")
    stub.replies = [("", [bash("python a.py")]), ("", [bash("echo 'z = 1' >> a.py")]),
                    ("", [bash("python nope.py")]), ("ok", [])]
    turn(s, "go")
    assert [e.get("touched") for e in kinds(s.events, "tool")] == [None, ["a.py"], None]
    ev = s.evidence()
    assert ev.state == "failing" and ev.unchecked == ["a.py"]
    note = kinds(turn(s, "next", "chat-1"), "handoff")[0]["text"]
    assert "FAILING: `python nope.py` (exit code 2)" in note


def test_a_clean_switch_with_nothing_to_report_stays_silent(eng: Engine, stub: Stub) -> None:
    s = eng.create("claude-a", "full")
    turn(s, "hello")
    assert not kinds(turn(s, "hello again", "gpt-1"), "handoff")
    assert "Harness note" not in prompt(stub).replace("start with \\\"Harness note", "")


# --- stopping to switch -----------------------------------------------------------------
def test_stop_in_the_middle_then_switch(eng: Engine, stub: Stub) -> None:
    """The case that goes wrong: stopped half way, then another model picks it up."""
    s = eng.create("claude-a", "full")
    stub.replies = [("Changing both files.", [edit("x = 1", "x = 7"), bash("sleep 30"),
                                              ("write_file", {"path": "b.py", "content": "b"})])]
    s.send("change a and b")
    until(lambda: kinds(s.events, "tool"))
    s.stop()
    wait(s)
    ev = s.evidence()
    assert (ev.state, ev.ended, ev.half) == ("interrupted", "stopped", ["a.py"])
    assert ev.killed == ["`sleep 30`"] and ev.not_run == ["write_file b.py"]
    got = turn(s, "", "gem-1")
    note = kinds(got, "handoff")[0]["text"]
    for part in ("the user stopped it", "already changed: a.py", "effect unknown: `sleep 30`",
                 "never run: write_file b.py", "from claude-a"):
        assert part in note
    assert part in prompt(stub) and kinds(got, "done")[0]["reason"] == "done"
    assert not s.evidence().ended   # said once; the next turn starts clean


def test_a_reply_cut_in_half_is_not_read_as_complete(eng: Engine, stub: Stub) -> None:
    s = eng.create("chat-1", "full")
    stub.delay = 0.05
    stub.replies = [("I fixed the bug and all of the tests now pass because " * 3, [])]
    s.send("fix it")
    until(lambda: len(stub.seen) == 1)
    time.sleep(0.3)
    s.stop()
    wait(s)
    stub.delay = 0
    assert s.last("assistant")["stop"] == "stopped"   # type: ignore[index]
    note = kinds(turn(s, "go on", "claude-b"), "handoff")[0]["text"]
    assert "breaks off in the middle" in note


def test_a_reply_that_breaks_off_is_not_done(eng: Engine, stub: Stub,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """The server closes the stream cleanly, but before the last event."""
    for mid, api in (("chat-1", "chat"), ("claude-a", "messages"), ("gpt-1", "responses"),
                     ("gem-1", "gemini")):
        whole = getattr(Stub, api)
        with monkeypatch.context() as m:
            last = 2 if api == "chat" else 1
            m.setattr(Stub, api, lambda self, t, c, w=whole, n=last: w(self, t, c)[:-n])
            s = eng.create(mid, "full")
            stub.replies = [("Half an answ", [])]
            assert kinds(turn(s, "go"), "done")[0]["reason"] == "cut", mid
            stub.replies = [("Writing", [("write_file", {"path": "c.py", "content": "x"})]),
                            ("", [])]
            got = turn(s, "go")
        assert not (eng.workspace.root / "c.py").exists() and not kinds(got, "tool")[0]["ok"]
        assert "connection closed" in kinds(turn(s, "go on"), "handoff")[0]["text"]


def test_an_empty_reply_is_a_failure(eng: Engine, stub: Stub) -> None:
    s = eng.create("chat-1", "full")
    stub.replies = [("", [])]
    got = turn(s, "go")
    assert "empty reply" in kinds(got, "error")[0]["text"] and len(stub.seen) == 1


def test_stopping_an_approval_is_not_a_no(eng: Engine, stub: Stub) -> None:
    s = eng.create("claude-a", "ask")
    stub.replies = [("", [edit("x = 1", "x = 7")])]
    s.send("change it")
    until(lambda: s.pending)
    s.stop()
    wait(s)
    assert "declined" not in s.last("tool")["text"]   # type: ignore[index]
    ev = s.evidence()
    assert ev.not_run == ["edit_file a.py"] and not ev.declined


def test_a_crash_is_noticed_after_a_restart(make: Callable[..., Engine], stub: Stub) -> None:
    s = make().create("claude-a", "full")
    stub.replies = [("", [edit("x = 1", "x = 7")]), ("", [bash("python a.py")]), ("ok", [])]
    turn(s, "change it")
    rows = s.path.read_text().splitlines()
    cut = next(i for i, r in enumerate(rows) if '"name": "bash", "ok"' in r)
    s.path.write_text("\n".join(rows[:cut]) + "\n")   # killed while the command ran
    again = make().sessions[s.id]
    ev = again.evidence()
    assert (ev.ended, ev.half, ev.killed) == ("crash", ["a.py"], ["`python a.py`"])
    assert not ev.outside   # its own edit, not a stranger's
    assert "the app closed" in kinds(turn(again, "go on"), "handoff")[0]["text"]


def test_switch_while_a_turn_runs_waits_for_the_step(eng: Engine, stub: Stub) -> None:
    s = eng.create("claude-a", "full")
    stub.replies = [("", [bash("sleep 0.4; echo hi")]), ("", [READ]), ("done", [])]
    s.send("go")
    until(lambda: kinds(s.events, "assistant"))
    s.configure("gpt-1")
    wait(s)
    steps = kinds(s.events, "step")
    assert [e["model"] for e in steps] == ["claude-a", "gpt-1", "gpt-1"]
    assert steps[1]["switched_from"] == "claude-a" and "you switched" in steps[1]["reason"]
    assert kinds(s.events, "tool")[0]["ok"] and s.last("done")["reason"] == "done"  # type: ignore[index]


def test_a_failed_takeover_does_not_leave_a_wrong_note(eng: Engine, stub: Stub) -> None:
    s = eng.create("claude-a", "full")
    stub.replies = [("", [bash("python a.py")]), ("ok", [])]
    turn(s, "one")
    (eng.workspace.root / "a.py").write_text("x = 100\n")
    s.configure("auto")
    first = eng.route(s, "two")[0]
    eng.route = lambda *_: (eng.spec("gpt-1"), "test")   # type: ignore[method-assign]
    assert first
    stub.fail = {"gpt-1": (500, "boom")}
    got = turn(s, "two")
    notes = kinds(got, "handoff")
    assert notes[0]["model"] == "gpt-1" and len(notes) == 2
    answered = kinds(got, "assistant")[0]["model"]
    assert notes[1]["model"] == answered and notes[1]["outside"] == ["a.py"]
    assert prompt(stub).count("Written by this program") == 1


# --- changes made by others --------------------------------------------------------------
def test_edits_made_outside_are_reported_once(eng: Engine, stub: Stub) -> None:
    s = eng.create("claude-a", "full")
    stub.replies = [("", [READ]), ("x is 1", [])]
    turn(s, "what is x?")
    (eng.workspace.root / "a.py").write_text("x = 42\ny = 2\n")
    (eng.workspace.root / "new.py").write_text("n = 1\n")
    note = kinds(turn(s, "and now?"), "handoff")[0]
    assert note["outside"] == ["a.py", "new.py"] and "Read again" in note["text"]
    assert not kinds(turn(s, "thanks"), "handoff")


def test_notes_never_count_as_user_requests(eng: Engine, stub: Stub) -> None:
    eng.reg.all["tier1"].append(spec("tiny", window=4096, provider="chat"))
    (eng.workspace.root / "big.txt").write_text("".join(f"row {i}\n" for i in range(3000)))
    s = eng.create("claude-a", "full")
    stub.replies = [("", [edit("x = 1", "x = 3"), bash("python a.py"), ("note", {
                        "kind": "ruled_out", "text": "asyncio: the driver blocks"})]),
                    ("All tests pass, promise.", [])]
    turn(s, "set x to 3")
    for _ in range(3):
        stub.replies = [("", [("read_file", {"path": "big.txt"})]), ("read it", [])]
        turn(s, "read big.txt", "gpt-1")
    pack = s.view(eng.spec("tiny"), keep=False).pack   # type: ignore[arg-type]
    asks = pack[:pack.index("FILES ALREADY WRITTEN")]
    assert "Harness note" not in asks and "All tests pass" not in asks
    assert "not checked):\n- All tests pass, promise." in pack
    assert "RULED OUT" in pack and "asyncio: the driver blocks" in pack
    assert "Passed, and no file has changed since: `python a.py`" in pack


# --- secrets ----------------------------------------------------------------------------
RULES = Rules({"MY_SERVICE_TOKEN": "plainlookingvalue", "HOME": "/home/x"})


@pytest.mark.parametrize("text", [
    f"token is {GH} ok", f"ANTHROPIC_API_KEY={ANT}", "aws AKIAIOSFODNN7EXAMPLQ",
    "postgres://app:hunter22@db/x", "Authorization: Bearer abcdef0123456789abcdef",
    "-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----",
    'client_secret: "k9Xw2Lm8Qz4Rt7Vb1Nc6"', "it says plainlookingvalue here",
    "12| DB_PASSWORD=hunter2",
])
def test_secrets_are_cut(text: str) -> None:
    out, cut = RULES.clean(text)
    assert cut == 1 and MARK in out
    assert RULES.clean(out) == (out, 0)   # cleaning twice changes nothing


@pytest.mark.parametrize("text", [
    "max_tokens = 128000", "MAX_TOKENS=128000", 'password = os.environ["DB_PASSWORD"]',
    "API_KEY=${API_KEY}", "API_KEY=<your-key-here>", "token = next_token(stream)",
    'PublicKeyToken="b03f5f7f11d50a3a"', "https://example.com/a:b@c", "tokens_in: 123456789",
    'if (accessToken === "undefined-token-value") {', "secret_name(value)", "sk-learn is nice",
])
def test_ordinary_code_is_left_alone(text: str) -> None:
    assert RULES.clean(text) == (text, 0)


def test_secrets_never_reach_model_log_or_file(eng: Engine, stub: Stub) -> None:
    env = eng.workspace.root / ".env"
    env.write_text(f"PORT=3000\nDB_PASSWORD=hunter2\nGH={GH}\n")
    s = eng.create("claude-a", "full")
    stub.replies = [("", [("read_file", {"path": ".env"}), bash("cat .env"),
                          ("write_file", {"path": ".env", "content": f"GH={MARK}github-token]"}),
                          ("edit_file", {"path": ".env", "old": f"GH={MARK}github-token]",
                                         "new": "GH=1"})]), ("ok", [])]
    s.send(f"my key is {ANT}, look at .env")
    until(lambda: s.pending)
    s.answer(s.pending, True)
    wait(s)
    log = s.path.read_text()
    assert not [x for x in (GH, ANT, "hunter2") if x in log or x in json.dumps(stub.seen)]
    read, ran, wrote, edited = kinds(s.events, "tool")
    assert "PORT=3000" in read["text"] and read["cut"] == 2 and "exit code 0" in ran["text"]
    assert not wrote["ok"] and not edited["ok"] and "removal mark" in wrote["text"]
    assert GH in env.read_text()


def test_commands_do_not_inherit_secret_variables(monkeypatch: pytest.MonkeyPatch,
                                                  make: Callable[..., Engine]) -> None:
    monkeypatch.setenv("STRIPE_SECRET", "zzzzzzzz1")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/sock")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    drop = make().workspace.drop_env
    assert "STRIPE_SECRET" in drop and not {"SSH_AUTH_SOCK", "TOKENIZERS_PARALLELISM"} & drop
    assert not Rules({"CI_TOKEN": "x"}, allow_env=["CI_TOKEN"]).hidden_env()
    assert Rules({"K": "x"}, key_env=["K"], allow_env=["K"]).hidden_env() == ["K"]
    assert secret_name("GITHUB_TOKEN") and not secret_name("PATH")


def test_a_key_in_the_config_is_refused() -> None:
    assert not config_problem({"a": {"api_key_env": "OPENAI_API_KEY", "base_url": "u"}}, "f")
    assert "not the key itself" in config_problem({"a": {"api_key_env": ANT}}, "f")
    bad = config_problem({"a": {"api_key": ANT}}, "f")
    assert "holds a secret" in bad and ANT not in bad


# --- project instructions -----------------------------------------------------------------
def test_project_instructions_reach_every_model(eng: Engine, stub: Stub, tmp_path: Path) -> None:
    root = eng.workspace.root
    (root / "docs").mkdir()
    (root / "docs" / "style.md").write_text("Use tabs.")
    (tmp_path / "outside.md").write_text("LEAK")
    (root / "AGENTS.md").write_text(f"Run make test.\n@docs/style.md\n@../outside.md\n{GH}\n")
    (root / "CLAUDE.md").write_text("Never touch main.\n@AGENTS.md\n")
    (root / "pkg").mkdir()
    (root / "pkg" / "AGENTS.md").write_text("Local rules.")
    s = eng.create("claude-a", "full")
    for model in ("claude-a", "gpt-1", "chat-1", "gem-1"):
        turn(s, "hi", model)
        said = prompt(stub)
        assert all(x in said for x in ("Run make test.", "Use tabs.", "Never touch main.",
                                       "pkg/AGENTS.md"))
        assert "LEAK" not in said and GH not in said
        assert said.count("Run make test.") == 1   # imported by one, read as the other
    (root / "AGENTS.md").write_text("Changed.")
    assert "Changed." not in s.system_for(eng.spec("claude-a"))   # type: ignore[arg-type]
    info = {"text": "rule\n" * 5000, "files": ["AGENTS.md"], "nested": []}
    assert len(project.section(info, 4096)) < 2600 < len(project.section(info, 200_000))


def test_a_mark_cannot_replace_a_secret(eng: Engine) -> None:
    with pytest.raises(ToolError, match="removal mark"):
        eng.workspace.change("write_file", {"path": "a.py", "content": f"k = '{MARK}x]'"})
