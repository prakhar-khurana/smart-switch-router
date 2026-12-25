"""Every model the harness can use: models.yaml, harness.yaml, and local models found live."""

from __future__ import annotations

import os
import re
from typing import Any

from rce_sentinel.config import Settings, find_config, load_yaml
from rce_sentinel.orchestrator.llm import TIERS, ModelRegistry, ModelSpec

LOCAL_WINDOW = 4096   # Ollama's default; past it, it drops the oldest text silently


def merged_config(settings: Settings) -> tuple[dict[str, Any], dict[str, Any]]:
    """(models config with the harness models added, session limits)."""
    extra = load_yaml(find_config("harness.yaml", settings.repo_root))
    base = settings.models
    tiers = {t: [*(base.get("tiers", {}).get(t) or []), *(extra.get("tiers", {}).get(t) or [])]
             for t in TIERS}
    providers = {**base.get("providers", {}), **(extra.get("providers") or {})}
    return {**base, "providers": providers, "tiers": tiers}, extra.get("session") or {}


def make_registry(cfg: dict[str, Any], mode: str) -> ModelRegistry:
    reg = ModelRegistry(cfg, "mock" if mode == "mock" else "auto")
    if mode != "mock":
        discover(reg)
    return reg


def discover(reg: ModelRegistry) -> list[str]:
    """Add chat models a local server has but no config lists."""
    known = {m.id for t in TIERS for m in reg.all[t]}
    window = int(os.environ.get("OLLAMA_CONTEXT_LENGTH") or LOCAL_WINDOW)
    added = []
    for name, p in reg.providers.items():
        if not p.get("local") or p.get("gateway"):
            continue
        ids = reg._local_models(name)
        for mid in sorted(ids - known):
            twin = mid.removesuffix(":latest")
            if "embed" in mid or (mid != twin and any(i.startswith(twin + ":") and i != mid
                                                      for i in ids)):
                continue
            family = re.split(r"[\d.:/_-]", mid.rsplit("/", 1)[-1])[0] or name
            reg.all["tier1"].append(ModelSpec(
                id=mid, provider=name, family=family, tier="tier1", price_in=0.0,
                price_out=0.0, price_cached_in=0.0, context_tokens=window, uses=("dev",),
                egress=mid.endswith(("-cloud", ":cloud")), quality=0.25, tps=25))
            added.append(mid)
    return added


def refresh(reg: ModelRegistry) -> None:
    """Probe again: a server was started, a key was added, a login came back."""
    reg._local_up.clear()
    reg._reach.clear()
    reg._down.clear()
    if reg.mode != "mock":
        discover(reg)


def why_not(reg: ModelRegistry, spec: ModelSpec) -> str:
    """Short reason a model cannot be used now; "" when it can."""
    if reg.is_available(spec):
        return ""
    p = reg.providers.get(spec.provider, {})
    if reg.local_only and spec.egress:
        return "you chose to keep everything on this computer"
    if reg.is_down(spec):
        return f"refused with HTTP {reg.down_status.get(spec.id, 0)}"
    if p.get("local"):
        return f"not served by {spec.provider}"
    if p.get("kind") == "claude-cli":
        return reg.unreachable(spec.provider) or "claude CLI not found"
    key = p.get("api_key_env", "")
    if key and not os.environ.get(key):
        return f"set {key}"
    return reg.unreachable(spec.provider) or "not available"


def listing(reg: ModelRegistry) -> list[dict[str, Any]]:
    out = []
    for tier in TIERS:
        for m in reg.all[tier]:
            if "dev" not in m.uses:
                continue
            why = why_not(reg, m)
            out.append({"id": m.id, "provider": m.provider, "family": m.family, "tier": tier,
                        "window": m.context_tokens, "price_in": m.price_in,
                        "price_out": m.price_out, "local": not m.egress,
                        "available": not why, "why": why})
    return out
