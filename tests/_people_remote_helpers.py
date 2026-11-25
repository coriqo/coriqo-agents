"""Shared plumbing for the Entra ID, Okta and Google Workspace reader tests: recorded-response fixtures served
through an injectable httpx transport, a fake clock so no test sleeps, and the redaction assertion.

No test here touches the network or a live tenant; the fixtures are hand-written from the documented shapes."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import httpx

FIXTURES = Path(__file__).parent / "fixtures" / "people"
TODAY = "2026-11-12"


def fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def reply(body: Any = None, status: int = 200, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(status, json=body if body is not None else {}, headers=headers or {})


class FakeUpstream:
    """An httpx transport that records every request and answers with `handler(request)`."""

    def __init__(self, handler: Callable[[httpx.Request], httpx.Response]) -> None:
        self.handler = handler
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._answer)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.handler(request)

    def count(self, text: str) -> int:
        return sum(text in str(r.url) for r in self.requests)

    def hosts(self) -> set[str]:
        return {r.url.host for r in self.requests}


class FakeTime:
    """A clock that moves one second per reading and a sleep that only records, so the tests never wait."""

    def __init__(self) -> None:
        self.sleeps: list[float] = []
        self._now = 0.0

    def clock(self) -> float:
        self._now += 1.0
        return self._now

    def options(self) -> dict[str, Any]:
        return {"sleep": self.sleeps.append, "clock": self.clock, "wall": lambda: 1_800_000_000.0, "rng": lambda: 0.5}


def assert_no_secret(value: Any, *secrets: str) -> None:
    """None of `secrets` appears anywhere in `value` (a snapshot, a message, an exception)."""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    for secret in secrets:
        assert secret not in text, "a credential leaked"
