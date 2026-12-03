from types import SimpleNamespace

from rce_sentinel.bench import retention as r


def _case():
    return SimpleNamespace(id="c1", messages=[{"role": "user", "content": "hi"}], meta={})


def test_run_pair_copies_and_persists():
    case, seen, rows = _case(), [], []

    def ask(msgs):
        seen.append(len(msgs))
        return f"ans{len(msgs)}", {"input": 10 * len(msgs), "output": 2,
                                   "cache_read": 1, "cache_write": 3}, 0.5, 1.5

    def drop(msgs):
        msgs.append({"role": "user", "content": "x"})
        return msgs

    store = SimpleNamespace(insert_retention_run=lambda **k: rows.append(k))
    judge = lambda a, b: {"points": ["a", "b", "c", "d"], "kept": 0.75, "new_errors": 1}  # noqa: E731
    out = r.run_pair(case, None, drop, ask=ask, judge=judge, store=store)
    assert case.messages == [{"role": "user", "content": "hi"}]
    assert seen == [1, 2]
    assert out["baseline"]["input_tokens"] == 10 and out["variant"]["input_tokens"] == 20
    assert out["points"] == 4 and out["kept"] == 0.75 and out["new_errors"] == 1
    assert rows[0]["case_id"] == "c1" and rows[0]["input_tokens"] == 20
    assert rows[0]["variant"] == "drop" and rows[0]["latency_s"] == 1.5


def test_canary_multi_turn():
    cans = [SimpleNamespace(id="a", pattern="ALPHA"), SimpleNamespace(id="b", pattern="BETA")]
    ask = lambda m: ("ALPHA here", {}, 0, 0)  # noqa: E731
    found = r.multi_turn_canary([], ["q1", "q2"], cans, ask=ask)
    assert found == {"a": True, "b": False}
    assert r.canary_score(found) == 0.5 and r.canary_score({}) == 0.0


def test_canary_retention_direct():
    cans = [SimpleNamespace(id="a", pattern=r"fo+"), SimpleNamespace(id="b", pattern="zz")]
    assert r.canary_retention(["x", "foo"], cans) == {"a": True, "b": False}
    assert r.canary_retention([], cans) == {"a": False, "b": False}


def test_registry_name_variant(monkeypatch):
    from rce_sentinel.context import registry
    monkeypatch.setattr(registry, "get", lambda n: lambda m: [*m, {"role": "user", "content": n}],
                        raising=False)
    lens = []
    ask = lambda m: (lens.append(len(m)) or "t", {}, 0.0, 0.0)  # noqa: E731
    r.run_pair(_case(), None, "stub", ask=ask, judge=lambda a, b: {"points": [], "kept": 1.0,
                                                                  "new_errors": 0})
    assert lens == [1, 2]


def test_default_ask_usage_and_cost():
    from rce_sentinel.orchestrator.llm import LLMResult, ModelSpec
    spec = ModelSpec(id="m", provider="p", family="f", tier="t", price_in=2.0,
                     price_out=10.0, price_cached_in=0.2)
    reg = SimpleNamespace(all={"t": [spec]}, is_available=lambda s: True)
    prov = SimpleNamespace(complete=lambda *a, **k: LLMResult(
        "hi", 1000, 100, 400, 2500.0, "m"))
    import rce_sentinel.handoff.session as hs
    orig = hs.TIERS
    hs.TIERS = ("t",)
    try:
        text, usage, cost, lat = r.default_ask([{"role": "user", "content": "q"}],
                                               model="m", registry=reg, provider=prov)
    finally:
        hs.TIERS = orig
    assert text == "hi" and usage["cache_read"] == 400 and usage["input"] == 1000
    assert abs(cost - (600 * 2.0 + 400 * 0.2 + 100 * 10.0) / 1e6) < 1e-12 and lat == 2.5


def test_run_pair_into_gate():
    ask = lambda m: ("t", {"input": 1}, 0.1, 0.1)  # noqa: E731
    j = lambda a, b: {"points": ["a", "b", "c", "d"], "kept": 1.0, "new_errors": 0}  # noqa: E731
    res = [r.run_pair(_case(), None, None, ask=ask, judge=j)]
    ok, info = r.gate(res)
    assert ok and info["kept_rate"] == 1.0
    j2 = lambda a, b: {"points": ["a", "b"], "kept": 0.5, "new_errors": 0}  # noqa: E731
    assert not r.gate([r.run_pair(_case(), None, None, ask=ask, judge=j2)])[0]


def _reg(avail):
    from rce_sentinel.orchestrator.llm import ModelSpec
    specs = [ModelSpec(id=i, provider="p", family="f", tier="t", price_in=1.0,
                       price_out=1.0, price_cached_in=1.0)
             for i in ("seat/claude-haiku-5-5", "claude-haiku-5-5")]
    return SimpleNamespace(all={"t": specs}, is_available=lambda s: s.id in avail)


def test_make_ask_availability_and_seat(monkeypatch):
    import rce_sentinel.handoff.session as hs
    from rce_sentinel.orchestrator.llm import LLMResult
    monkeypatch.setattr(hs, "TIERS", ("t",))
    used = []
    prov = SimpleNamespace(complete=lambda spec, *a, **k: used.append(spec.id) or LLMResult(
        "x", 1, 1, 0, 1.0, "m"))
    r.make_ask(registry=_reg({"seat/claude-haiku-5-5", "claude-haiku-5-5"}),
               provider=prov)([{"role": "user", "content": "q"}])
    assert used == ["seat/claude-haiku-5-5"]
    import pytest
    with pytest.raises(RuntimeError, match="model unavailable"):
        r.make_ask(registry=_reg(set()), provider=prov)


def test_flatten_keeps_tool_history():
    msgs = [{"role": "assistant", "content": [
                {"type": "tool_use", "name": "Read", "input": {"path": "a.py"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "content": [{"type": "text", "text": "L1"},
                                                    {"type": "text", "text": "L2"}]}]}]
    out = r._flatten(msgs)
    assert '[tool_use Read {"path": "a.py"}]' in out
    assert "L1\nL2" in out and "{'type'" not in out


def test_run_pair_bad_points():
    import pytest
    with pytest.raises(ValueError, match="points"):
        r.run_pair(_case(), None, None, ask=lambda m: ("t", {}, 0.0, 0.0),
                   judge=lambda a, b: {"points": "x", "kept": 1.0, "new_errors": 0})
