import copy

import pytest

from rce_sentinel.context import get, names, register


def test_baseline_returns_equal_new_list():
    msgs = [{"role": "user", "content": "hi"}]
    out = get("baseline")(msgs)
    assert out == msgs
    assert out is not msgs


def test_register_and_no_mutation():
    register("drop_first", lambda m: m[1:])
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    snap = copy.deepcopy(msgs)
    assert get("drop_first")(msgs) == snap[1:]
    assert msgs == snap
    assert "drop_first" in names()


def test_unknown_raises():
    with pytest.raises(KeyError):
        get("nope")
