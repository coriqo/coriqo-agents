"""Scrub secrets from any text the runner shows or stores.

Two sources of secret values: every field the connector's spec marks
`airbyte_secret` (matched by field name, at any depth, including `oneOf`
branches), and a name heuristic (password, secret, token, key...) so a connector
whose spec forgets a flag still does not leak. Each value is also scrubbed in
its JSON-escaped and URL-quoted forms, which is how a stack trace or a
connection string tends to print it.

Values under MIN_SECRET_LEN characters are not scrubbed: replacing a one- or
two-character value would mangle every line and hide nothing. That is a known
limit of this approach, not a guarantee for very short secrets.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable
from urllib.parse import quote

REDACTED = "[redacted]"
MIN_SECRET_LEN = 4
SWEEP_MIN_LEN = 8
_PLAIN_KEYS = {"host", "hostname", "port", "database", "db", "schema", "username", "user", "ssl", "ssl_mode", "replication_method"}
_NAME_HINT = re.compile(r"(pass(word|phrase)?|secret|token|api[_-]?key|private[_-]?key|credential|auth)", re.I)


def secret_field_names(spec: dict[str, Any] | None) -> set[str]:
    """Names of every property the spec marks `airbyte_secret`, at any depth."""
    names: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            props = node.get("properties")
            if isinstance(props, dict):
                for name, sub in props.items():
                    if isinstance(sub, dict) and sub.get("airbyte_secret") is True:
                        names.add(str(name))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(spec or {})
    return names


def secret_values(config: Any, secret_names: Iterable[str] = ()) -> set[str]:
    """Every string, number-as-string or nested value held under a secret-named key."""
    names = set(secret_names)
    found: set[str] = set()

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            for v in value.values():
                collect(v)
        elif isinstance(value, list):
            for v in value:
                collect(v)
        elif isinstance(value, bool) or value is None:
            return
        else:
            found.add(str(value))

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in names or _NAME_HINT.search(str(key)):
                    collect(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    def sweep(node: Any) -> None:
        """Fallback for a secret in an unflagged field (a URL, a params string)."""
        if isinstance(node, dict):
            for key, value in node.items():
                if str(key).lower() not in _PLAIN_KEYS:
                    sweep(value)
        elif isinstance(node, list):
            for item in node:
                sweep(item)
        elif isinstance(node, str) and len(node) >= SWEEP_MIN_LEN:
            found.add(node)

    walk(config)
    sweep(config)
    return found


class Redactor:
    def __init__(self, secrets: Iterable[str] = ()):
        forms: set[str] = set()
        for s in secrets:
            if len(s) < MIN_SECRET_LEN:
                continue
            forms.update({s, json.dumps(s)[1:-1], quote(s, safe=""), quote(s)})
        # Longest first so a secret that contains another is not half-replaced.
        self._forms = sorted((f for f in forms if len(f) >= MIN_SECRET_LEN), key=len, reverse=True)

    @classmethod
    def for_config(cls, config: Any, spec: dict[str, Any] | None = None) -> "Redactor":
        return cls(secret_values(config, secret_field_names(spec)))

    @property
    def longest(self) -> int:
        """Length of the longest form this redactor replaces (0 when it has none)."""
        return len(self._forms[0]) if self._forms else 0

    def __call__(self, text: str) -> str:
        for form in self._forms:
            if form in text:
                text = text.replace(form, REDACTED)
        return text
