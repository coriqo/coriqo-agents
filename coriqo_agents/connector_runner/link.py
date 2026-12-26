"""The runner's signed connection to Coriqo: timeouts, bounded retries, a circuit breaker.

Outbound HTTPS only. Every request is signed with the enrolled device key through the existing
`runner.uploader.ExecutionUploader` (the same scheme `runner/signing.py` documents). Proxy settings
(`HTTPS_PROXY`, `NO_PROXY`) are honoured by httpx; a TLS-inspecting proxy's CA goes in `ca_bundle`.

Retries follow `.claude/rules/upstream-etiquette.md`: network errors, 429 and 502/503/504 are retried
a bounded number of times with exponential backoff, jitter and `Retry-After`; any other 4xx is
answered as-is, never retried. After `breaker_threshold` consecutive calls that failed even after
their retries, the breaker opens and calls fail at once until the cool-off ends.
"""
from __future__ import annotations

import random
import time
from typing import Any, Callable, Optional

import httpx

from ..runner.signing import DeviceSigner
from ..runner.uploader import ExecutionUploader

PREFIX = "/api/v1/agent-runtime/runner/connect"
POLL_HEADER = "X-Coriqo-Poll-Interval"
BACKOFF_HEADER = "X-Coriqo-Poll-Backoff-Max"
_RETRY_STATUS = {429, 502, 503, 504}


class LinkError(Exception):
    """Coriqo could not be reached, or kept answering with a server error."""


class BreakerOpen(LinkError):
    """Too many calls failed in a row; the runner is waiting before it tries Coriqo again."""

    def __init__(self, resume_in: float):
        super().__init__(f"Calls to Coriqo failed repeatedly; the runner pauses {int(resume_in)} more seconds before trying again.")
        self.resume_in = resume_in


def retry_after_seconds(resp: httpx.Response) -> Optional[float]:
    raw = resp.headers.get("Retry-After")
    try:
        return max(0.0, float(raw)) if raw is not None else None
    except ValueError:
        return None


class CoriqoLink:
    def __init__(
        self, base_url: str, signer: DeviceSigner, tenant_slug: str, *,
        timeout: float = 30.0, ca_bundle: Optional[str] = None,
        transport: Optional[httpx.BaseTransport] = None,
        max_attempts: int = 4, backoff_base: float = 1.0, backoff_max: float = 60.0,
        breaker_threshold: int = 5, breaker_cooldown: float = 60.0,
        sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
    ):
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=httpx.Timeout(timeout, connect=min(timeout, 10.0)),
            verify=ca_bundle or True, transport=transport, trust_env=True,
        )
        self._up = ExecutionUploader(base_url=base_url, signer=signer, tenant_slug=tenant_slug, http_client=self._http)
        self.max_attempts, self.backoff_base, self.backoff_max = max_attempts, backoff_base, backoff_max
        self.breaker_threshold, self.breaker_cooldown = breaker_threshold, breaker_cooldown
        self._sleep, self._clock, self._rng = sleep, clock, rng
        self._failures = 0
        self._open_until = 0.0
        self.poll_interval: Optional[float] = None
        self.backoff_ceiling: Optional[float] = None

    def close(self) -> None:
        self._http.close()

    def _delay(self, attempt: int, resp: Optional[httpx.Response]) -> float:
        ceiling = self.backoff_ceiling or self.backoff_max
        exp = min(ceiling, self.backoff_base * (2 ** attempt))
        delay = exp * (0.5 + self._rng() / 2)  # jitter: 50 to 100 percent of the step
        hinted = retry_after_seconds(resp) if resp is not None else None
        return min(ceiling, max(delay, hinted)) if hinted is not None else delay

    def _note_timing(self, resp: httpx.Response) -> None:
        for header, attr in ((POLL_HEADER, "poll_interval"), (BACKOFF_HEADER, "backoff_ceiling")):
            try:
                value = float(resp.headers[header])
            except (KeyError, ValueError):
                continue
            if value > 0:
                setattr(self, attr, value)

    def request(self, method: str, path: str, body: Optional[dict[str, Any]] = None) -> httpx.Response:
        """One signed call, answered as-is (any status the server chose), retried only for transient failures."""
        now = self._clock()
        if now < self._open_until:
            raise BreakerOpen(self._open_until - now)
        last: Optional[httpx.Response] = None
        error = ""
        for attempt in range(self.max_attempts):
            try:
                last = self._up.request(method, PREFIX + path, body)
                error = ""
            except RuntimeError as exc:
                last, error = None, str(exc)
            if last is not None and last.status_code not in _RETRY_STATUS and last.status_code < 500:
                self._failures = 0
                self._note_timing(last)
                return last
            if attempt + 1 < self.max_attempts:
                self._sleep(self._delay(attempt, last))
        self._failures += 1
        if self._failures >= self.breaker_threshold:
            self._open_until = self._clock() + self.breaker_cooldown
            self._failures = 0
        what = error or (f"Coriqo answered {last.status_code}" if last is not None else "no answer")
        raise LinkError(f"Coriqo could not be reached after {self.max_attempts} tries ({what}).")
