"""Secret rules: what must never reach a model, a log, an export or a command.

    read    secret values are cut out of tool output, messages and imports before anything
            is stored or sent; a mark with the rule's name takes their place
    write   text that carries such a mark is refused, or it would overwrite the real value
    run     commands do not inherit environment variables whose names look secret
    config  a key written into harness.yaml is an error; only variable names belong there

Pattern matching finds known shapes and long random-looking values. It is a safety net, not
proof that text holds no secret.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

MARK = "[secret removed: "
_NAME = (r"(?:SECRET|TOKEN|PASSWORD|PASSWD|PASSPHRASE|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY|"
         r"SIGNING_?KEY|ENCRYPTION_?KEY|AUTH_?KEY|MASTER_?KEY|CREDENTIALS?)")
_ENV_NAME = re.compile(rf"(?:^|_){_NAME}(?:_|S?$)", re.I)
_HARMLESS = re.compile(r"^(SSH_AUTH_SOCK|TOKENIZERS_PARALLELISM|.*PUBLIC.*|.*_(PATH|FILE|DIR|"
                       r"SOCK|HELPER|PROVIDER|TTL|EXPIRY|LENGTH|LIMIT|COUNT|NAME|ID|URL|URI|"
                       r"TYPE|VERSION|ARN))$", re.I)

# (rule name, pattern). A group named v is the value; without one the whole match goes.
RULES: list[tuple[str, re.Pattern[str]]] = [(name, re.compile(rx, flags)) for name, rx, flags in (
    ("private-key", r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?"
                    r"(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----|\Z)", 0),
    ("anthropic-key", r"\bsk-ant-[A-Za-z0-9_-]{16,}", 0),
    ("openai-key", r"\bsk-(?:proj-|svcacct-|admin-|or-v1-)?[A-Za-z0-9_-]{20,}", 0),
    ("aws-key-id", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b", 0),
    ("github-token", r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})", 0),
    ("gitlab-token", r"\bglpat-[A-Za-z0-9_-]{20,}", 0),
    ("slack-token", r"\bx(?:ox[abeoprs]|app)-[A-Za-z0-9-]{10,}", 0),
    ("google-key", r"\bAIza[0-9A-Za-z_-]{35}|\bya29\.[0-9A-Za-z_-]{20,}", 0),
    ("stripe-key", r"\b(?:[sr]k_(?:live|test)|whsec)_[A-Za-z0-9]{16,}", 0),
    ("package-token", r"\b(?:npm_[A-Za-z0-9]{36}|pypi-[A-Za-z0-9_-]{50,}|hf_[A-Za-z0-9]{30,})", 0),
    ("sendgrid-key", r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}", 0),
    ("jwt", r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{10,}", 0),
    ("url-password", r"\b[a-z][a-z0-9+.-]{1,20}://[^\s:/@\"']{0,200}:"
                     r"(?P<v>[^\s/@\"'{}$<>]{3,})@", re.I),
    ("bearer-token", r"\bauthorization\b[\"']?\s*[:=]\s*[\"']?(?:bearer|basic|token)\s+"
                     r"(?P<v>[A-Za-z0-9._~+/=-]{16,})", re.I),
)]
# name = value, in env files, shell, code and JSON. The value is judged separately.
# Every repeat is bounded and starts at a word edge, so huge outputs stay linear.
_ASSIGN = re.compile(r"(?<![A-Za-z0-9_-])(?P<name>[A-Za-z0-9_-]{0,60}?" + _NAME
                     + r"[A-Za-z0-9_-]{0,40})[\"']?[ \t]{0,20}(?::=|=>|[:=])[ \t]{0,20}"
                     r"(?P<q>[\"']?)(?P<v>[^\s\"',;]{6,})(?P=q)", re.I)
_LINE_START = re.compile(r"^(?:\d+\| ?|[^\s:]+:\d+:)?\s*(?:export\s+|ENV\s+)?$")
_PLACEHOLDER = re.compile(r"^(?:[<$%{(\[].*|.*[(){}<>\[\]].*|x+|\*+|\.+|(?:your|my|the|some|change|"
                          r"example|dummy|fake|test|todo|none|null|true|false|undefined|process|"
                          r"os|env|self|config|settings|string|str|sentinel)\b.*|.*example.*)$",
                          re.I)


def _random(value: str) -> bool:
    """Long, mixed and spread out: the look of a generated key, not of a word or a name."""
    if len(value) < 16 or not (re.search(r"\d", value) and re.search(r"[A-Za-z]", value)):
        return False
    n = len(value)
    return -sum(c / n * math.log2(c / n) for c in Counter(value).values()) >= 3.3


def secret_name(name: str) -> bool:
    """True for variable names such as STRIPE_SECRET or MY_API_KEY."""
    return bool(_ENV_NAME.search(name)) and not _HARMLESS.match(name)


class Rules:
    """The rules bound to this machine: its environment, and what the user chose to allow."""

    def __init__(self, env: Mapping[str, str] | None = None, *, key_env: Iterable[str] = (),
                 allow_env: Iterable[str] = ()):
        self.env = os.environ if env is None else env
        self.key_env = set(key_env)            # provider keys: never passed on, even if allowed
        self.allow = set(allow_env) - self.key_env

    def hidden_env(self) -> list[str]:
        """Names of variables kept away from commands."""
        return sorted(k for k in self.env
                      if k in self.key_env or (secret_name(k) and k not in self.allow))

    def clean(self, text: str, *, secret_file: bool = False) -> tuple[str, int]:
        """(text without secrets, how many were cut). secret_file judges values strictly."""
        if not text:
            return text, 0
        cut = 0

        def swap(rule: str, m: re.Match[str]) -> str:
            nonlocal cut
            whole, value = m.group(0), m.groupdict().get("v")
            if (value or whole).startswith(MARK[:-1]):
                return whole
            cut += 1
            mark = f"{MARK}{rule}]"
            if value is None:
                return mark
            at = m.start("v") - m.start(0)
            return whole[:at] + mark + whole[at + len(value):]

        for name in {*self.key_env, *(k for k in self.env if secret_name(k))}:
            value = self.env.get(name, "")
            if len(value) >= 8 and value in text:   # exact values, whatever their shape
                cut += text.count(value)
                text = text.replace(value, f"{MARK}{name}]")
        for rule, rx in RULES:
            text = rx.sub(lambda m, rule=rule: swap(rule, m), text)

        def assigned(m: re.Match[str]) -> str:
            name, value = m.group("name"), m.group("v")
            line = text[text.rfind("\n", 0, m.start()) + 1:m.start()]
            env_line = name.isupper() and _LINE_START.match(line) and m.group(0)[len(name)] == "="
            if (_HARMLESS.match(name) or _PLACEHOLDER.match(value)
                    or (value.isdigit() and "PASS" not in name.upper())
                    or not (secret_file or env_line or _random(value))):
                return m.group(0)
            return swap(name[-40:], m)

        return _ASSIGN.sub(assigned, text), cut

    def clean_all(self, node: Any) -> tuple[Any, int]:
        """The same for every string inside a JSON value."""
        if isinstance(node, str):
            return self.clean(node)
        if isinstance(node, list):
            rows = [self.clean_all(x) for x in node]
            return [r for r, _ in rows], sum(c for _, c in rows)
        if isinstance(node, dict):
            total, out = 0, {}
            for k, v in node.items():
                out[k], c = self.clean_all(v)
                total += c
            return out, total
        return node, 0


def restores_a_mark(before: str | None, after: str) -> bool:
    """True when a write would put a removal mark where the real secret belongs."""
    return after.count(MARK) > (before or "").count(MARK)


def config_problem(providers: dict[str, dict[str, Any]], source: Path | str) -> str:
    """Why this provider list breaks the config rule; "" when it does not."""
    for name, p in providers.items():
        for key, value in (p or {}).items():
            if key == "api_key_env":
                if value and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(value)):
                    return (f"{source}: providers.{name}.api_key_env must be the name of an "
                            "environment variable, not the key itself")
            elif _ENV_NAME.search(str(key)) and value:
                return (f"{source}: providers.{name}.{key} holds a secret. Put it in an "
                        "environment variable and name that variable in api_key_env")
    return ""
