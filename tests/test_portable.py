"""ATIF v2.0 in and out, checked against the official schema, and imports of other tools' logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rce_sentinel.cli import main
from rce_sentinel.harness import transfer
from rce_sentinel.harness.messages import live_events
from rce_sentinel.harness.session import Engine
from rce_sentinel.portable import atif, importers
from tests.harness_kit import READ, Stub, edit, kinds, turn, wait

OFFICIAL = Path(__file__).parent / "data" / "atif-v2.0"
SPEC = Path(__file__).parents[1] / "docs" / "spec"
GH = "ghp_" + "a1B2c3D4e5" * 4


def official_errors(text: str) -> list[str]:
    jsonschema = pytest.importorskip("jsonschema")
    referencing = pytest.importorskip("referencing")
    docs = [json.loads(p.read_text()) for p in OFFICIAL.glob("*.schema.json")]
    reg = referencing.Registry().with_resources(
        [(d["$id"], referencing.Resource.from_contents(d)) for d in docs])
    top = next(d for d in docs if d["$id"].endswith("atif-record.schema.json"))
    check = jsonschema.Draft202012Validator(
        top, registry=reg, format_checker=jsonschema.FormatChecker())
    return [f"{i}: {e.json_path} {e.message[:200]}" for i, line in enumerate(text.splitlines(), 1)
            for e in check.iter_errors(json.loads(line))]


def busy_session(eng: Engine, stub: Stub) -> Any:
    s = eng.create("claude-a", "full")
    stub.replies = [("Changing x.", [READ, edit("x = 1", "x = 3"), ("note", {
                        "kind": "decision", "text": "keep x an int"})]),
                    ("", [("bash", {"command": "python a.py"})]),
                    ("", [("note", {"kind": "ruled_out", "text": "floats: rounding"})]),
                    ("Done, everything passes.", [])]
    turn(s, "set x to 3")
    stub.replies = [("", [edit("y = 2", "y = 5"), ("bash", {"command": "python nope.py"})]),
                    ("It failed.", [])]
    turn(s, f"now y, my token is {GH}", "gpt-1")
    return s


def test_export_is_valid_by_the_official_schema_and_ours(eng: Engine, stub: Stub) -> None:
    s = busy_session(eng, stub)
    name, text = transfer.export(s)
    assert name.endswith(".atif.jsonl") and not atif.problems(text) and not official_errors(text)
    assert GH not in text and str(eng.workspace.root) not in text and "sig-ok" not in text
    data = json.loads(text.splitlines()[-1])["extension"]["data"]
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(data, json.loads((SPEC / "live-handoff.schema.json").read_text()))
    assert data["state"] == "failing"
    assert [(c["command"], c["result"], c["current"]) for c in data["checks"]] == [
        ("python a.py", "passed", False), ("python nope.py", "failed", True)]
    assert data["ruled_out"][0]["text"] == "floats: rounding"
    assert data["claims"][0]["text"] == "Done, everything passes."
    assert not official_errors((OFFICIAL / "session.atif.jsonl").read_text())   # the check works
    assert official_errors(text.replace('"source": "agent"', '"source": "robot"'))


def test_round_trip_keeps_the_conversation(eng: Engine, stub: Stub) -> None:
    s = busy_session(eng, stub)

    def gist(events: list[dict[str, Any]]) -> list[Any]:
        out = []
        for e in live_events(events):
            if e["type"] == "user":
                out.append(("user", e["text"]))
            elif e["type"] == "assistant":
                out.append((e["model"], e["text"], [(c["name"], c["args"]) for c in e["calls"]]))
            elif e["type"] == "tool":
                out.append((e["name"], e["ok"],
                            e["text"].replace(str(eng.workspace.root), ".")))
        return out

    t = eng.adopt(*atif.read(transfer.export(s)[1]))
    assert gist(t.events) == gist(s.events)
    ev = t.evidence()
    assert ev.source == "smart-switch-router" and all(c.imported for c in ev.checks)
    same = eng.adopt(*atif.read(transfer.export(s)[1]))
    last = [e["model"] for e in same.events if e["type"] == "assistant"][-1]
    note = kinds(turn(same, "go on", last), "handoff")[0]["text"]   # even for the same model
    assert "imported from smart-switch-router" in note and "taking over" not in note
    assert "Not as that tool left them" not in note
    text = transfer.export(s)[1]
    (eng.workspace.root / "a.py").write_text("x = 99\n")
    moved = eng.adopt(*atif.read(text))
    assert moved.evidence().differs == ["a.py"]
    assert "Not as that tool left them, or missing: a.py" in kinds(
        turn(moved, "go on", last), "handoff")[0]["text"]
    for model in ("claude-b", "chat-1", "gem-1", "gpt-1"):   # every vendor accepts it
        got = turn(t, "go on", model)
        assert kinds(got, "done")[0]["reason"] == "done", kinds(got, "error")
    first = kinds(t.events, "handoff")[0]["text"]
    assert "imported from smart-switch-router" in first and "not seen here" in first
    assert not t.evidence().source


def test_the_example_in_the_spec_is_valid() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    text = (SPEC / "live-handoff.md").read_text()
    example = json.loads(text.split("```json\n")[1].split("```")[0])
    schema = json.loads((SPEC / "live-handoff.schema.json").read_text())
    jsonschema.Draft202012Validator(schema).validate(example["extension"]["data"])
    head = [{"type": "meta", "meta": {"schema_version": "ATIF-v2.0",
                                      "document_type": "trajectories"}},
            {"type": "trajectory", "trajectory_id": "s1", "trajectory": {"agent": {"name": "x"}}}]
    assert not atif.problems(atif.dump([*head, example]))


def test_paths_in_a_foreign_file_stay_inside_the_project(eng: Engine) -> None:
    (eng.workspace.root.parent / "secret.txt").write_text("x")
    files = [{"path": p, "change": "modified", "sha256": "0" * 64}
             for p in ("../secret.txt", "/etc/hosts", "a.py", "gone.py")]
    assert eng._differs({"files": files}) == ["a.py", "gone.py"]


def test_a_stopped_turn_survives_the_trip(eng: Engine, stub: Stub) -> None:
    s = eng.create("claude-a", "full")
    stub.replies = [("", [edit("x = 1", "x = 3"), ("bash", {"command": "sleep 20"})])]
    s.send("change x")
    while not kinds(s.events, "tool"):
        pass
    s.stop()
    wait(s)
    text = transfer.export(s)[1]
    assert not official_errors(text)
    data = json.loads(text.splitlines()[-1])["extension"]["data"]
    assert data["interrupted"]["reason"] == "stopped" and data["interrupted"]["changed"] == ["a.py"]
    assert eng.adopt(*atif.read(text)).evidence().ended == "stopped"
    page = transfer.export(s, "md")[1]
    assert "the user stopped it" in page and "Stopped part way, effect unknown: `sleep 20`" in page


def test_handoff_page_separates_checks_from_claims(eng: Engine, stub: Stub) -> None:
    page = transfer.export(busy_session(eng, stub), "md")[1]
    checked, reported = page.index("## Checked"), page.index("## Reported by the models")
    assert checked < page.index("`python a.py` passed; since then a.py changed") < reported
    assert page.index("Done, everything passes.") > reported and GH not in page
    assert "a.py (modified, no passing check since)" in page


@pytest.mark.parametrize(("change", "problem"), [
    (lambda r: r.pop(0), "must be a meta record"),
    (lambda r: r[0]["meta"].update(schema_version="ATIF-v3.0"), "unsupported schema_version"),
    (lambda r: r[4]["step"].update(step_id=9), "expected 2"),
    (lambda r: r.pop(2), "step before its trajectory"),
    (lambda r: r[4]["step"]["actions"][0].pop("name"), "action needs"),
    (lambda r: r[4]["step"]["content"].append({"type": "action", "action_id": "zz"}), "lacks"),
    (lambda r: r[3]["step"]["content"][0].update(data={}), "no other payload"),
    (lambda r: r[-1]["extension"]["data"].update(state="fine"), "state must be one of"),
    (lambda r: r[-1]["extension"]["data"]["checks"][0].pop("result"), "checks entries need"),
])
def test_broken_files_are_named_and_refused(eng: Engine, stub: Stub, change: Any,
                                            problem: str) -> None:
    rows = [json.loads(x) for x in transfer.export(busy_session(eng, stub))[1].splitlines()]
    change(rows)
    text = atif.dump(rows)
    assert any(problem in p for p in atif.problems(text)), atif.problems(text)
    with pytest.raises(atif.FormatError):
        atif.read(text)


def test_unknown_records_and_a_torn_last_line_are_tolerated(eng: Engine, stub: Stub) -> None:
    lines = transfer.export(busy_session(eng, stub))[1].splitlines()
    text = "\n".join([*lines[:3], '{"type": "future", "x": 1}', *lines[3:], '{"type": "st'])
    assert not atif.problems(text) and atif.read(text)[0]
    events, info = atif.read((OFFICIAL / "session.atif.jsonl").read_text())   # another tool's file
    assert info["from"] == "claude-code" and [e["type"] for e in events] == [
        "user", "assistant", "tool", "assistant", "done"]
    assert events[2]["text"].endswith("[exit code 0]")


# --- other tools' logs --------------------------------------------------------------------
def claude_rows(cwd: str) -> list[dict[str, Any]]:
    n = iter(range(1, 99))
    rows: list[dict[str, Any]] = []

    def row(kind: str, content: Any, parent: str | None, **more: Any) -> str:
        uid = f"u{next(n)}"
        msg = {"role": kind, "content": content, **more.pop("msg", {})}
        rows.append({"type": kind, "uuid": uid, "parentUuid": parent, "cwd": cwd,
                     "timestamp": f"2026-12-20T10:00:{len(rows):02d}.000Z", "message": msg, **more})
        return uid

    def use(tid: str, name: str, **args: Any) -> list[dict[str, Any]]:
        return [{"type": "tool_use", "id": tid, "name": name, "input": args}]

    def result(tid: str, text: Any, bad: bool = False) -> list[dict[str, Any]]:
        return [{"type": "tool_result", "tool_use_id": tid, "content": text, "is_error": bad}]

    opus = {"msg": {"id": "m1", "model": "claude-opus-5-6"}}
    a = row("user", "<system-reminder>hidden</system-reminder>fix the tests", None)
    row("assistant", [{"type": "text", "text": "abandoned"}], a, msg={"id": "m0", "model": "x"})
    b = row("assistant", [{"type": "thinking", "thinking": "hmm"},
                          {"type": "text", "text": "Looking."}], a, **opus)
    c = row("assistant", use("t1", "Read", file_path=f"{cwd}/a.py", limit=5), b, **opus)
    d = row("assistant", use("t2", "Bash", command="pytest", description="run"), c, **opus)
    row("user", result("t1", "1\tx = 1"), c)           # a side branch: parallel results
    e = row("user", result("t2", "Exit code 1\n1 failed", True), d)
    f = row("assistant", use("t3", "Edit", file_path=f"{cwd}/a.py", old_string="1",
                             new_string="2"), e, msg={"id": "m2", "model": "claude-opus-5-6"})
    g = row("user", result("t3", [{"type": "text", "text": "ok"}, {"type": "image"}]), f)
    row("user", "sidechain", g, isSidechain=True)
    h = row("user", "meta", g, isMeta=True)
    i = row("assistant", [{"type": "text", "text": f"All fixed. key {GH}"}], h,
            msg={"id": "m3", "model": "claude-opus-5-6"})
    j = row("user", "<command-name>/review</command-name><command-args>now</command-args>", i)
    k = row("assistant", use("t4", "mcp__x.y__do", q=1), j,
            msg={"id": "m4", "model": "claude-opus-5-6"})
    row("user", [{"type": "text", "text": "[Request interrupted by user]"}], k)
    return rows


def write_log(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_claude_code_log(eng: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = eng.workspace.root
    slug = "".join(ch if ch.isalnum() else "-" for ch in str(root))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    write_log(tmp_path / "claude" / "projects" / slug / "abc.jsonl", [
        *claude_rows(str(root)), {"type": "custom-title", "customTitle": "My title"}])
    (tmp_path / "claude" / "settings.json").write_text(json.dumps({"env": {"T": GH}}))
    found = importers.find(root)
    assert [(r["source"], r["title"]) for r in found] == [("claude-code", "fix the tests")]
    events, info = importers.load(Path(found[0]["path"]))
    assert info["title"] == "My title" and info["dropped"] == {"thinking": 1}
    assert [e["type"] for e in events] == [
        "user", "assistant", "tool", "tool", "assistant", "tool", "assistant", "done",
        "user", "assistant", "done"]
    assert [(c["name"], c["args"]) for c in events[1]["calls"]] == [
        ("read_file", {"path": "a.py", "limit": 5}), ("bash", {"command": "pytest"})]
    assert "abandoned" not in json.dumps(events) and events[3]["text"] == "1 failed\n[exit code 1]"
    assert events[-1]["reason"] == "stopped" and events[8]["text"] == "/review now"
    s = eng.adopt(events, info)
    assert GH not in s.path.read_text() and s.path.stat().st_mode & 0o777 == 0o600
    ev = s.evidence()
    assert (ev.ended, ev.changed, ev.checks[0].since) == ("stopped", ["a.py"], ["a.py"])
    for model in ("claude-b", "gpt-1", "chat-1", "gem-1"):
        assert kinds(turn(s, "go on", model), "done")[0]["reason"] == "done"


def test_codex_log(eng: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = eng.workspace.root
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))

    def item(payload: dict[str, Any], kind: str = "response_item") -> dict[str, Any]:
        return {"timestamp": "2026-12-20T10:00:00Z", "type": kind, "payload": payload}

    def say(role: str, text: str) -> dict[str, Any]:
        part = "output_text" if role == "assistant" else "input_text"
        return item({"type": "message", "role": role, "content": [{"type": part, "text": text}]})

    write_log(tmp_path / "codex" / "sessions" / "2026" / "12" / "20" / "rollout-1.jsonl", [
        item({"id": "cx1", "cwd": str(root)}, "session_meta"),
        item({"model": "gpt-6.1-sol"}, "turn_context"),
        say("user", "<environment_context>x</environment_context>"), say("user", "add a test"),
        item({"type": "reasoning", "encrypted_content": "zz"}),
        item({"type": "function_call", "name": "shell", "call_id": "c1",
              "arguments": json.dumps({"command": ["bash", "-lc", "pytest -q"]})}),
        item({"type": "function_call_output", "call_id": "c1", "output": json.dumps(
            {"output": "1 passed", "metadata": {"exit_code": 0}})}),
        item({"type": "custom_tool_call", "name": "apply_patch", "call_id": "c2",
              "input": "*** Begin Patch\n*** Update File: a.py\n*** End Patch"}),
        item({"type": "custom_tool_call_output", "call_id": "c2", "output": "Exit code: 0\nok"}),
        say("assistant", "Added."), item({"type": "turn_aborted"}, "event_msg")])
    found = importers.find(root)
    assert [(r["source"], r["title"]) for r in found] == [("codex", "add a test")]
    events, info = importers.load(Path(found[0]["path"]))
    assert info["id"] == "cx1" and [e["type"] for e in events] == [
        "user", "assistant", "tool", "assistant", "tool", "assistant", "done"]
    assert events[1]["calls"][0]["args"] == {"command": "pytest -q"}
    assert events[2]["text"] == "1 passed\n[exit code 0]" and events[4]["touched"] == ["a.py"]
    assert events[1]["model"] == "gpt-6.1-sol"
    s = eng.adopt(events, info)
    assert kinds(s.events, "assistant")[0]["family"] == "openai"
    assert kinds(turn(s, "go on", "claude-b"), "done")[0]["reason"] == "done"


def test_command_line(eng: Engine, stub: Stub, tmp_path: Path,
                      capsys: pytest.CaptureFixture[str]) -> None:
    s, root = busy_session(eng, stub), str(eng.workspace.root)
    out = tmp_path / "x.atif.jsonl"
    assert main(["handoff", "export", s.id, "--folder", root, "-o", str(out)]) == 0
    assert main(["handoff", "export", s.id, "--folder", root, "-o", str(out)]) == 2   # exists
    assert main(["handoff", "check", str(out)]) == 0
    assert main(["handoff", "import", str(out), "--folder", root]) == 0
    assert "imported as session" in capsys.readouterr().out
    eng.rescan()
    assert len(eng.sessions) == 2
    out.write_text("{}\n")
    assert main(["handoff", "check", str(out)]) == 1
    assert main(["handoff", "import", "codex:nope", "--folder", root]) == 2
