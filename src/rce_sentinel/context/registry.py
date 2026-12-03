"""Transform registry. A transform maps a message list to a NEW list, never mutating."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

Messages = list[dict[str, Any]]
Transform = Callable[[Messages], Messages]

_REGISTRY: dict[str, Transform] = {}


def register(name: str, fn: Transform) -> None:
    """Add or replace a transform under name."""
    _REGISTRY[name] = fn


def get(name: str) -> Transform:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown transform {name!r}; known: {names()}") from None


def names() -> list[str]:
    return sorted(_REGISTRY)


def _baseline(messages: Messages) -> Messages:
    """Shallow copy: message dicts are shared, so callers deep-copy first."""
    return list(messages)


register("baseline", _baseline)
