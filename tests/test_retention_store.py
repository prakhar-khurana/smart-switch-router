"""retention_runs table: insert-only eval log, tested on a temp DB."""

from rce_sentinel.memory.store import Store


def _store(tmp_path):
    return Store(tmp_path / "t.db")


def test_insert_and_list(tmp_path):
    s = _store(tmp_path)
    rid = s.insert_retention_run(case_id="c1", variant="stub", input_tokens=10,
                                 output_tokens=5, cache_read=3, cache_write=2, cost=0.01,
                                 latency_s=1.5, kept=0.92, new_errors=0)
    rows = s.list_retention_runs()
    assert rid == rows[0]["id"] and len(rows) == 1
    assert rows[0]["kept"] == 0.92 and rows[0]["cache_write"] == 2
    assert rows[0]["ts"] > 0


def test_filters(tmp_path):
    s = _store(tmp_path)
    s.insert_retention_run(case_id="a", variant="x")
    s.insert_retention_run(case_id="b", variant="y")
    assert [r["case_id"] for r in s.list_retention_runs(variant="y")] == ["b"]
    assert s.list_retention_runs(since=1e12) == []
    assert len(s.list_retention_runs(since=0)) == 2


def test_insert_only_api(tmp_path):
    s = _store(tmp_path)
    names = [n for n in dir(s) if "retention" in n]
    assert sorted(names) == ["insert_retention_run", "list_retention_runs"]


def test_migrates_existing_db(tmp_path):
    _store(tmp_path).insert_retention_run(case_id="a", variant="x")
    assert len(_store(tmp_path).list_retention_runs()) == 1
