import hashlib
import json
import sqlite3

import pytest

from rce_sentinel.bench.corpus import AB_EXPECTED, Case, load_cases


def _msgs():
    return [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]


def _jsonl(tmp_path, ids):
    f = tmp_path / "s.jsonl"
    f.write_text("\n".join(json.dumps({"id": i, "messages": _msgs()}) for i in ids))
    return f


def _db(tmp_path, sid="x", msgs=None):
    db = tmp_path / "s.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE conversations (session TEXT, messages TEXT)")
    c.execute("INSERT INTO conversations VALUES (?, ?)", (sid, json.dumps(msgs or _msgs())))
    c.commit()
    c.close()
    return db


def _ab(cases):
    return [c for c in cases if c.meta["source"] == "ab"]


def test_ab_cases_count_constant(tmp_path):
    ab = _ab(load_cases(db=tmp_path / "none.db"))
    assert len(ab) == AB_EXPECTED == 12
    assert isinstance(ab[0], Case)
    assert ab[0].messages[0]["role"] == "user"


def test_n_limits(tmp_path):
    assert len(load_cases(3, db=tmp_path / "none.db")) == 3


def test_n_includes_session_cases(tmp_path):
    got = load_cases(4, sessions_file=_jsonl(tmp_path, ["a", "b"]), db=_db(tmp_path))
    sources = {c.meta["source"] for c in got}
    assert sources == {"ab", "sessions_file", "db"}


def test_db_cases_and_unmodified(tmp_path):
    db = _db(tmp_path)
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    assert "sess-x" in [c.id for c in load_cases(db=db)]
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


def test_missing_db_and_table_skipped(tmp_path):
    assert len(load_cases(db=tmp_path / "none.db")) == 12
    empty = tmp_path / "e.db"
    sqlite3.connect(empty).close()
    assert len(load_cases(db=empty)) == 12


def test_corrupt_db_raises(tmp_path):
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"not a sqlite file" * 100)
    with pytest.raises(ValueError, match=r"bad\.db"):
        load_cases(db=bad)


def test_db_record_validated(tmp_path):
    with pytest.raises(ValueError, match="session 'x'"):
        load_cases(db=_db(tmp_path, msgs=[{"role": "user"}]))


def test_repo_param_finds_db(tmp_path):
    d = tmp_path / ".rce-sentinel"
    d.mkdir()
    _db(d).rename(d / "sentinel.db")
    assert "sess-x" in [c.id for c in load_cases(repo=tmp_path)]


def test_sessions_file_jsonl_and_array(tmp_path):
    got = load_cases(sessions_file=_jsonl(tmp_path, ["a", "b"]), db=tmp_path / "n.db")
    assert {"sess-a", "sess-b"} <= {c.id for c in got}
    f = tmp_path / "s.json"
    f.write_text(json.dumps([{"id": "z", "messages": _msgs()}]))
    assert "sess-z" in [c.id for c in load_cases(sessions_file=f, db=tmp_path / "n.db")]


def test_sessions_file_pretty_single_object(tmp_path):
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"id": "p", "messages": _msgs()}, indent=2))
    assert "sess-p" in [c.id for c in load_cases(sessions_file=f, db=tmp_path / "n.db")]


def test_sessions_file_errors(tmp_path):
    kw = {"db": tmp_path / "n.db"}
    with pytest.raises(ValueError, match=r"missing\.json:0"):
        load_cases(sessions_file=tmp_path / "missing.json", **kw)
    f = tmp_path / "s.jsonl"
    f.write_text(json.dumps({"id": "a", "messages": _msgs()}) + "\n{oops\n")
    with pytest.raises(ValueError, match=r"s\.jsonl:2"):
        load_cases(sessions_file=f, **kw)
    f.write_text("42")
    with pytest.raises(ValueError, match=r"s\.jsonl:1"):
        load_cases(sessions_file=f, **kw)


def test_sessions_file_bad_records(tmp_path):
    f = tmp_path / "s.json"
    for bad, name in [
        ({"id": "bad", "messages": []}, "bad"),
        ({"id": "x", "messages": [{"role": "user"}]}, "x"),
        ({"id": "r", "messages": [{"role": "tool", "content": "c"}]}, "r"),
        ({"id": "c", "messages": [{"role": "user", "content": 5}]}, "c"),
    ]:
        f.write_text(json.dumps([bad]))
        with pytest.raises(ValueError, match=name):
            load_cases(sessions_file=f, db=tmp_path / "n.db")


def test_duplicate_ids(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(sessions_file=_jsonl(tmp_path, ["a", "a"]), db=tmp_path / "n.db")
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(sessions_file=_jsonl(tmp_path, ["x"]), db=_db(tmp_path, "x"))
