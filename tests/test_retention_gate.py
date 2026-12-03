"""Retention gate maths and the retention command."""

from types import SimpleNamespace

import pytest

from rce_sentinel import cli
from rce_sentinel.bench.retention import gate


def r(points, kept, errs=0):
    return {"case_id": "cx", "points": points, "kept": kept, "new_errors": errs}


def test_empty_fails():
    ok, s = gate([])
    assert not ok and s["kept_rate"] == 0.0


def test_zero_points_fails():
    assert not gate([r(0, 1.0)])[0]


def test_boundary_090_passes():
    assert gate([r(10, 0.9)])[0]


def test_just_below_fails():
    assert not gate([r(100, 0.89)])[0]


def test_any_new_error_fails():
    assert not gate([r(10, 1.0, 1)])[0]


def test_errors_allowed_when_raised():
    assert gate([r(10, 1.0, 1)], max_new_errors=1)[0]


def test_pools_by_points():
    ok, s = gate([r(10, 1.0), r(10, 0.8)])
    assert ok and s["points"] == 20 and abs(s["kept_rate"] - 0.9) < 1e-9


@pytest.fixture
def cli_env(monkeypatch):
    from rce_sentinel.bench import judge_retention
    side = {"input_tokens": 5, "output_tokens": 2, "cache_read": 1, "cache_write": 0,
            "cost": 0.1}
    calls = {}

    def setup(outcomes, n=None):
        it = iter(outcomes)

        def fake_pair(case, b, v, **kw):
            calls["judge"] = kw.get("judge")
            o = next(it)
            if isinstance(o, Exception):
                raise o
            return {**o, "baseline": side, "variant": side}

        monkeypatch.setattr("rce_sentinel.bench.retention.make_ask",
                            lambda **k: calls.setdefault("asks", []).append(k) or "ASK")
        monkeypatch.setattr(judge_retention, "_default_call",
                            lambda j=None: calls.setdefault("built", []).append(j) or "CALL")
        monkeypatch.setattr("rce_sentinel.bench.corpus.load_cases",
                            lambda n=None, **kw: calls.update(load=kw) or [
                                SimpleNamespace(id=f"c{i}") for i in range(len(outcomes))])
        monkeypatch.setattr("rce_sentinel.bench.retention.run_pair", fake_pair)
        monkeypatch.setattr(cli, "load_settings",
                            lambda root: SimpleNamespace(db_path=":memory:"))
        monkeypatch.setattr(cli, "_root", lambda p: (None, False))
        monkeypatch.setattr("rce_sentinel.memory.store.Store", lambda p: None)
        monkeypatch.setattr(judge_retention, "judge", lambda *a, **k: k)
        return calls

    return setup


def test_cli_pass(cli_env, capsys):
    cli_env([r(10, 1.0), r(10, 0.9)])
    code = cli.main(["retention", "--variant", "baseline"])
    out = capsys.readouterr().out
    assert code == 0 and "PASS" in out and "95%" in out


def test_cli_fail(cli_env, capsys):
    cli_env([r(10, 0.5), r(10, 0.9)])
    assert cli.main(["retention", "--variant", "baseline"]) == 1


def test_cli_errored_case_fails_but_continues(cli_env, capsys):
    from rce_sentinel.bench.judge_retention import ProviderError
    cli_env([ProviderError("boom"), r(10, 1.0)])
    code = cli.main(["retention", "--variant", "baseline"])
    out = capsys.readouterr().out
    assert code == 1 and "c0" in out and "errored" in out and "ProviderError" in out
    assert "1 cases, 1 errored" in out


def test_cli_unknown_transform(cli_env, capsys):
    cli_env([])
    code = cli.main(["retention", "--variant", "nope"])
    err = capsys.readouterr().err
    assert code == 2 and "nope" in err and "baseline" in err


def test_cli_judge_passthrough(cli_env):
    calls = cli_env([r(10, 1.0)])
    cli.main(["retention", "--variant", "baseline", "--judge", "j1", "--model", "m1"])
    assert calls["judge"]("a", "b") == {"call": "CALL", "judge_id": "j1"}
    assert calls["built"] == ["j1"]


def test_cli_builds_judge_once_and_passes_sessions(cli_env):
    calls = cli_env([r(10, 1.0), r(10, 1.0)])
    cli.main(["retention", "--variant", "baseline", "--sessions", "s.json"])
    assert len(calls["built"]) == 1 and calls["load"]["sessions_file"] == "s.json"


def test_cli_ask_error_counts_failed(cli_env, capsys):
    cli_env([OSError("net"), r(10, 1.0)])
    code = cli.main(["retention", "--variant", "baseline"])
    out = capsys.readouterr().out
    assert code == 1 and "errored" in out and "provider-reported" in out


def test_cli_ask_built_once(cli_env):
    calls = cli_env([r(10, 1.0), r(10, 1.0)])
    cli.main(["retention", "--variant", "baseline", "--model", "m1"])
    assert calls["asks"] == [{"model": "m1"}]


def test_cli_ask_unavailable_exits_1(cli_env, monkeypatch, capsys):
    cli_env([r(10, 1.0)])

    def boom(**k):
        raise RuntimeError("model unavailable: x")
    monkeypatch.setattr("rce_sentinel.bench.retention.make_ask", boom)
    assert cli.main(["retention", "--variant", "baseline"]) == 1
    assert "model unavailable" in capsys.readouterr().err


def test_cli_repo_passthrough(cli_env, tmp_path):
    calls = cli_env([r(10, 1.0)])
    cli.main(["--repo", str(tmp_path), "retention", "--variant", "baseline"])
    assert str(calls["load"]["repo"]) == str(tmp_path)


def test_cli_load_error_exits_2(cli_env, monkeypatch, capsys):
    cli_env([r(10, 1.0)])

    def bad(n=None, **kw):
        raise ValueError("duplicate case id x")
    monkeypatch.setattr("rce_sentinel.bench.corpus.load_cases", bad)
    assert cli.main(["retention", "--variant", "baseline"]) == 2
    assert "duplicate case id" in capsys.readouterr().err


def test_cli_any_exception_caught_and_table_prints(cli_env, capsys):
    cli_env([RuntimeError("weird"), r(10, 1.0)])
    code = cli.main(["retention", "--variant", "baseline"])
    out = capsys.readouterr().out
    assert code == 1 and "RuntimeError: weird" in out and "gate: FAIL" in out


def test_cli_store_not_opened_on_failed_checks(cli_env, monkeypatch):
    from rce_sentinel.bench.judge_retention import ProviderError
    cli_env([r(10, 1.0)])
    opened = []
    monkeypatch.setattr("rce_sentinel.memory.store.Store", lambda p: opened.append(p))

    def bad(j=None):
        raise ProviderError("no judge model available")
    monkeypatch.setattr("rce_sentinel.bench.judge_retention._default_call", bad)
    assert cli.main(["retention", "--variant", "baseline", "--judge", "zzz"]) == 2
    assert opened == []


def test_cli_case_lines_verbose_and_failing(cli_env, capsys):
    cli_env([r(10, 1.0), r(10, 0.5)])
    cli.main(["retention", "--variant", "baseline"])
    out = capsys.readouterr().out
    assert out.count("FAILING") == 1 and out.count("points 10") == 1
    cli_env([r(10, 1.0), r(10, 0.5)])
    cli.main(["retention", "--variant", "baseline", "--verbose"])
    assert capsys.readouterr().out.count("points 10") == 2


def test_cli_baseline_help_mentions_normal(capsys):
    with pytest.raises(SystemExit):
        cli.main(["retention", "--help"])
    assert "messages untouched" in capsys.readouterr().out
