"""Retention eval: replay a case with and without a transform, judge what survives."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable, Iterable
from typing import Any

DEFAULT_MODEL = "claude-haiku-5-5"  # an id in config/models.yaml
SYSTEM = "You are a senior software engineer. Continue the conversation helpfully."

Ask = Callable[[list[dict]], tuple[str, dict, float, float]]


# --- run_pair (M3) ---

def _block_text(b: Any) -> str:
    """One content block as text, keeping tool_use and tool_result detail."""
    if not isinstance(b, dict):
        return str(b)
    if b.get("type") == "tool_use":
        return f"[tool_use {b.get('name')} {json.dumps(b.get('input', {}), sort_keys=True)}]"
    if b.get("type") == "tool_result":
        c = b.get("content", "")
        body = "\n".join(_block_text(x) for x in c) if isinstance(c, list) else str(c)
        return f"[tool_result]\n{body}"
    return b.get("text") or str(b.get("content", ""))


def _flatten(messages: list[dict]) -> str:
    """Render messages as one transcript; providers take a single user string."""
    parts = []
    for m in messages:
        c = m.get("content", "")
        if isinstance(c, list):
            c = "\n".join(_block_text(b) for b in c)
        parts.append(f"[{m.get('role', 'user')}]\n{c}")
    return "\n\n".join(parts)


def make_ask(model: str = DEFAULT_MODEL, registry: Any = None, provider: Any = None, *,
             max_tokens: int = 1024, timeout: float = 300.0) -> Ask:
    """Build registry and provider once; return ask(messages) -> (text, usage, cost, secs).

    usage cache_read/cache_write are provider-reported only, not a cache-hit measurement;
    cache_write is 0 when the provider does not report it.
    """
    from rce_sentinel.handoff.session import find_model
    if registry is None:
        from pathlib import Path

        from rce_sentinel.config import load_settings
        from rce_sentinel.orchestrator.llm import ModelRegistry
        st = load_settings(Path.cwd())
        registry = ModelRegistry(st.models, st.provider_mode)
    if provider is None:
        from rce_sentinel.orchestrator.llm import make_provider
        provider = make_provider(registry)
    cands = [f"seat/{model}", model] if "/" not in model else [model]
    specs = [sp for sp in (find_model(registry, c) for c in cands) if sp is not None]
    if not specs:
        raise ValueError(f"model {model!r} not in models.yaml")
    spec = next((sp for sp in specs if registry.is_available(sp)), None)
    if spec is None:
        raise RuntimeError(f"model unavailable: {specs[-1].id}")

    def ask(messages: list[dict]) -> tuple[str, dict, float, float]:
        res = provider.complete(spec, SYSTEM, _flatten(messages), max_tokens=max_tokens,
                                timeout=timeout)
        cost = res.cost if res.cost is not None else spec.cost(
            res.tokens_in, res.tokens_out, res.cached_tokens)
        usage = {"input": res.tokens_in, "output": res.tokens_out,
                 "cache_read": res.cached_tokens, "cache_write": 0}
        return res.text, usage, cost, res.latency_ms / 1000.0

    return ask


def default_ask(messages: list[dict], *, model: str = DEFAULT_MODEL, registry: Any = None,
                provider: Any = None, max_tokens: int = 1024, timeout: float = 300.0
                ) -> tuple[str, dict, float, float]:
    """Thin wrapper over make_ask; rebuilds state each call, so prefer make_ask."""
    return make_ask(model, registry, provider, max_tokens=max_tokens,
                    timeout=timeout)(messages)


def _transform(fn: Callable | str | None, messages: list[dict]) -> list[dict]:
    """Apply a transform (callable or registry name) to a copy of messages."""
    msgs = copy.deepcopy(messages)
    if fn is None:
        return msgs
    if isinstance(fn, str):
        from rce_sentinel.context import registry
        fn = registry.get(fn)
    return fn(msgs)


def _metrics(ask: Ask, messages: list[dict]) -> dict[str, Any]:
    text, usage, cost, latency = ask(messages)
    return {"text": text, "input_tokens": usage.get("input", 0),
            "output_tokens": usage.get("output", 0),
            "cache_read": usage.get("cache_read", 0),
            "cache_write": usage.get("cache_write", 0),
            "cost": cost, "latency_s": latency}


def run_pair(case: Any, baseline: Callable | str | None, variant: Callable | str | None,
             *, ask: Ask | None = None, judge: Callable | None = None,
             store: Any = None) -> dict[str, Any]:
    """Ask baseline and variant, judge variant against baseline, persist if stored."""
    ask = ask or default_ask
    if judge is None:
        from rce_sentinel.bench.judge_retention import judge as judge_fn
        judge = judge_fn
    base = _metrics(ask, _transform(baseline, case.messages))
    var = _metrics(ask, _transform(variant, case.messages))
    verdict = judge(base["text"], var["text"])
    pts = verdict.get("points", [])
    if not isinstance(pts, list | int) or isinstance(pts, bool):
        raise ValueError(f"judge points must be list or int, got {type(pts).__name__}")
    out = {"case_id": case.id, "baseline": base, "variant": var,
           "points": len(pts) if isinstance(pts, list) else int(pts),
           "kept": float(verdict.get("kept", 0.0)),
           "new_errors": int(verdict.get("new_errors", 0))}
    if store is not None:
        vname = variant if isinstance(variant, str) else getattr(variant, "__name__", "variant")
        store.insert_retention_run(
            case_id=case.id, variant=vname, input_tokens=var["input_tokens"],
            output_tokens=var["output_tokens"], cache_read=var["cache_read"],
            cache_write=var["cache_write"], cost=var["cost"],
            latency_s=var["latency_s"], kept=out["kept"], new_errors=out["new_errors"])
    return out


# --- canary (M5) ---

def canary_retention(replies: Iterable[str], canaries: Iterable[Any]) -> dict[str, bool]:
    """Chat-reply variant of handoff/session.py _score; same regex rule, no files."""
    later = "\n".join(replies)
    return {c.id: bool(re.search(c.pattern, later)) for c in canaries}


def canary_score(found: dict[str, bool]) -> float:
    """Fraction of canaries retained; 0.0 when none."""
    return sum(found.values()) / len(found) if found else 0.0


def multi_turn_canary(messages: list[dict], user_turns: list[str], canaries: Iterable[Any],
                      *, ask: Ask | None = None) -> dict[str, bool]:
    """Ask later user turns on the history; check canaries in the replies."""
    ask = ask or default_ask
    msgs = copy.deepcopy(messages)
    replies = []
    for turn in user_turns:
        msgs.append({"role": "user", "content": turn})
        text = ask(msgs)[0]
        msgs.append({"role": "assistant", "content": text})
        replies.append(text)
    return canary_retention(replies, canaries)


# gate

def gate(results: list[dict], min_kept: float = 0.90,
         max_new_errors: int = 0) -> tuple[bool, dict]:
    """Pass if pooled kept rate meets min_kept and new errors stay within limit."""
    points = sum(r.get("points", 0) for r in results)
    kept = sum(r.get("kept", 0.0) * r.get("points", 0) for r in results)
    errors = sum(r.get("new_errors", 0) for r in results)
    rate = kept / points if points else 0.0
    ok = bool(results) and points > 0 and rate >= min_kept - 1e-9 and errors <= max_new_errors
    return ok, {"cases": len(results), "points": points, "kept": kept,
                "kept_rate": rate, "new_errors": errors, "min_kept": min_kept,
                "max_new_errors": max_new_errors}
