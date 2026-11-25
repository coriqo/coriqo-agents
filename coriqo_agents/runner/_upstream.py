"""One small, polite HTTP client for the runner's readers of a customer's systems.

A reader of Entra ID, Okta or Google Workspace runs on the customer's machine with the
customer's own credentials. It must never overwhelm the system it reads (upstream
etiquette, founder rule 2026-11-07), so every call here has:

- a connect and read timeout;
- bounded retries (408, 429, 500, 502, 503, 504 and network errors only) with exponential
  backoff, jitter and `Retry-After` (or Okta's `x-rate-limit-reset`) honoured; a wait longer
  than `max_retry_after_seconds` is not slept through, the call stops and says so;
- a request-rate cap and a total request cap per host;
- a circuit breaker: after `breaker_threshold` failed attempts in a row on one host, every
  later call to it fails at once and says why;
- a host allow-list, https only, no redirects, so a paging link cannot send a credential
  to another host.

Credentials never appear in a raised message: errors name the host, the status and the
fix, never a response body, a header or a URL query. Secrets given to the client are also
scrubbed from any text it raises.

Every limit is a field of `UpstreamLimits`, set from the job's task with these defaults.
Pure stdlib plus httpx; the transport, sleep, clocks and random source are injectable, so
tests run with recorded responses and no network.
"""
from __future__ import annotations

import email.utils
import os
import random
import re
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import urlsplit

import httpx

USER_AGENT = "coriqo-runner (people reader; read-only; https://coriqo.com)"
RETRYABLE = frozenset({408, 429, 500, 502, 503, 504})


class UpstreamError(Exception):
    """A call to a customer's system failed. The message is safe to show and to log."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class UpstreamDenied(UpstreamError):
    """401 or 403: the credential is wrong, expired, or lacks a permission."""


class UpstreamStopped(UpstreamError):
    """The client stopped on purpose: circuit open, request cap reached, or a wait too long."""


class CredentialsError(Exception):
    """A credential is missing or unreadable. Names the variable, never a value."""


class LimitsError(ValueError):
    """A limit in the job's task is unknown or outside its allowed range."""


#: name -> (default, minimum, maximum). Ceilings keep a typo from becoming an outage.
_LIMITS: dict[str, tuple[float, float, float]] = {
    "timeout_seconds": (20.0, 1.0, 120.0),
    "connect_timeout_seconds": (5.0, 1.0, 30.0),
    "max_attempts": (4, 1, 6),
    "backoff_base_seconds": (1.0, 0.0, 30.0),
    "backoff_max_seconds": (30.0, 0.0, 120.0),
    "max_retry_after_seconds": (60.0, 0.0, 600.0),
    "requests_per_second": (5.0, 0.1, 20.0),
    "max_requests_per_host": (2000, 1, 20000),
    "breaker_threshold": (5, 1, 20),
    "max_pages": (200, 1, 2000),
    "page_size": (200, 1, 1000),
    "max_detail_calls": (1000, 0, 10000),
}


@dataclass(frozen=True)
class UpstreamLimits:
    """The etiquette limits of one run. `page_size` is a request; each reader also
    caps it at its vendor's own maximum. `max_detail_calls` bounds the one-call-per-group
    and one-call-per-user lookups a reader makes."""

    timeout_seconds: float = 20.0
    connect_timeout_seconds: float = 5.0
    max_attempts: int = 4
    backoff_base_seconds: float = 1.0
    backoff_max_seconds: float = 30.0
    max_retry_after_seconds: float = 60.0
    requests_per_second: float = 5.0
    max_requests_per_host: int = 2000
    breaker_threshold: int = 5
    max_pages: int = 200
    page_size: int = 200
    max_detail_calls: int = 1000

    @classmethod
    def from_task(cls, given: Mapping[str, Any] | None) -> "UpstreamLimits":
        """Defaults with the task's overrides. An unknown name or an out-of-range value raises
        `LimitsError` naming the limit and its range; nothing is clamped in silence."""
        given = dict(given or {})
        unknown = sorted(set(given) - set(_LIMITS))
        if unknown:
            raise LimitsError(f"unknown limit {unknown[0]!r}; the limits are {', '.join(sorted(_LIMITS))}")
        values: dict[str, Any] = {}
        for name, raw in given.items():
            default, low, high = _LIMITS[name]
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise LimitsError(f"limit {name!r} must be a number, not {raw!r}")
            if not low <= raw <= high:
                raise LimitsError(f"limit {name!r} is {raw}; it must be between {low:g} and {high:g}")
            values[name] = int(raw) if isinstance(default, int) else float(raw)
        return cls(**values)

    def describe(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def read_secret(name: str, environ: Mapping[str, str], *, what: str) -> str:
    """The secret in env var `name`, or in the file whose path is in `name_FILE`. Never echoes a value."""
    value = environ.get(name, "").strip()
    if value:
        return value
    path = environ.get(f"{name}_FILE", "").strip()
    if path:
        try:
            value = Path(path).read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise CredentialsError(
                f"{what}: the file named by {name}_FILE could not be read ({exc.__class__.__name__}). "
                "Check the path and that this process may read it.") from None
        if value:
            return value
        raise CredentialsError(f"{what}: the file named by {name}_FILE is empty.")
    raise CredentialsError(f"{what} is not set. Put it in the environment variable {name}, or put the path "
                           f"of a file that holds it in {name}_FILE. It is never written to the snapshot or a log.")


_BEARER = re.compile(r"(?i)\b(bearer|ssws)\s+[A-Za-z0-9._~+/=-]{6,}")


class UpstreamClient:
    """GET (and the token POST) with the limits above. One client per run; state is per host."""

    def __init__(
        self, *, hosts: Iterable[str], limits: UpstreamLimits | None = None, secrets: Iterable[str] = (),
        transport: httpx.BaseTransport | None = None, sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.hosts = frozenset(h.lower() for h in hosts)
        self.limits = limits or UpstreamLimits()
        self._secrets = {s for s in secrets if s}
        self._sleep, self._clock, self._wall, self._rng = sleep, clock, wall, rng
        self._state: dict[str, dict[str, float]] = {}
        self.request_count = 0
        self._http = httpx.Client(
            transport=transport, follow_redirects=False, headers={"User-Agent": USER_AGENT},
            timeout=httpx.Timeout(self.limits.timeout_seconds, connect=self.limits.connect_timeout_seconds),
        )

    def wall_time(self) -> float:
        """Seconds since the epoch, from the injectable wall clock (used to time a signed token)."""
        return self._wall()

    def close(self) -> None:
        self._http.close()

    def add_secret(self, value: str) -> None:
        if value:
            self._secrets.add(value)

    def redact(self, text: str) -> str:
        for secret in sorted(self._secrets, key=len, reverse=True):
            text = text.replace(secret, "[redacted]")
        return _BEARER.sub(r"\1 [redacted]", text)

    def _fail(self, cls: type[UpstreamError], message: str, status: int | None = None) -> UpstreamError:
        return cls(self.redact(message), status=status)

    def _host_state(self, host: str) -> dict[str, float]:
        return self._state.setdefault(host, {"count": 0, "failures": 0, "last": -1e9})

    def _retry_delay(self, attempt: int, response: httpx.Response | None) -> tuple[float, float | None]:
        """(seconds to wait, the vendor's own ask or None). Equal jitter on the exponential step."""
        step = min(self.limits.backoff_max_seconds, self.limits.backoff_base_seconds * 2 ** (attempt - 1))
        wait = step * (0.5 + self._rng() / 2)
        asked: float | None = None
        if response is not None:
            raw = response.headers.get("retry-after")
            if raw:
                if raw.strip().isdigit():
                    asked = float(raw.strip())
                else:
                    try:
                        asked = max(0.0, email.utils.parsedate_to_datetime(raw).timestamp() - self._wall())
                    except (TypeError, ValueError):
                        asked = None
            elif response.headers.get("x-rate-limit-reset", "").strip().isdigit():
                asked = max(0.0, float(response.headers["x-rate-limit-reset"]) - self._wall())
        return (max(wait, asked) if asked is not None else wait), asked

    def request(
        self, method: str, url: str, *, params: Mapping[str, Any] | None = None, headers: Mapping[str, str] | None = None,
        data: Mapping[str, str] | None = None,
    ) -> tuple[Any, httpx.Headers]:
        """(parsed JSON, response headers). Raises `UpstreamError` (or a subclass) with a redacted message."""
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        if parts.scheme != "https" or host not in self.hosts:
            raise self._fail(UpstreamStopped, f"refused a request to {host or 'an unlisted host'}: the reader "
                             f"sends only to {', '.join(sorted(self.hosts))}, over https.")
        state = self._host_state(host)
        last_problem = "no answer"
        for attempt in range(1, self.limits.max_attempts + 1):
            if state["failures"] >= self.limits.breaker_threshold:
                raise self._fail(UpstreamStopped, f"stopped calling {host}: {self.limits.breaker_threshold} calls in a "
                                 f"row failed (last: {last_problem}). Nothing more was sent. Check the host is "
                                 "reachable and the credential is valid, then run again.")
            if state["count"] >= self.limits.max_requests_per_host:
                raise self._fail(UpstreamStopped, f"stopped calling {host}: the cap of {self.limits.max_requests_per_host} "
                                 "requests for this run was reached. Raise max_requests_per_host in the task if the "
                                 "tenant is large, or narrow what is read.")
            gap = 1.0 / self.limits.requests_per_second - (self._clock() - state["last"])
            if gap > 0:
                self._sleep(gap)
            state["last"] = self._clock()
            state["count"] += 1
            self.request_count += 1
            response: httpx.Response | None = None
            try:
                response = self._http.request(method, url, params=params, headers=headers, data=data)
            except httpx.HTTPError as exc:
                last_problem = f"{type(exc).__name__}"
            else:
                status = response.status_code
                if status < 300:
                    state["failures"] = 0
                    try:
                        return response.json(), response.headers
                    except ValueError:
                        raise self._fail(UpstreamError, f"{host} answered with something that is not JSON.",
                                         status) from None
                last_problem = f"HTTP {status}"
                if status not in RETRYABLE:
                    if status in (401, 403):
                        raise self._fail(UpstreamDenied, f"{host} refused the credential (HTTP {status}): it is wrong, "
                                         "expired, or lacks a permission.", status)
                    raise self._fail(UpstreamError, f"{host} answered HTTP {status}.", status)
            state["failures"] += 1
            if attempt == self.limits.max_attempts:
                break
            delay, asked = self._retry_delay(attempt, response)
            if asked is not None and asked > self.limits.max_retry_after_seconds:
                raise self._fail(UpstreamStopped, f"{host} asked to wait {asked:.0f} seconds ({last_problem}), more "
                                 f"than the limit of {self.limits.max_retry_after_seconds:g}. Nothing more was sent; "
                                 "run again later, or raise max_retry_after_seconds in the task.",
                                 response.status_code if response is not None else None)
            self._sleep(delay)
        raise self._fail(UpstreamError, f"{host} did not answer after {self.limits.max_attempts} attempts "
                         f"(last: {last_problem}).", None)

    def get(self, url: str, *, params: Mapping[str, Any] | None = None, headers: Mapping[str, str] | None = None):
        return self.request("GET", url, params=params, headers=headers)


def paginate(
    client: UpstreamClient, first_url: str, *, params: Mapping[str, Any] | None, headers: Mapping[str, str] | None,
    items: Callable[[Any], list[Any]], next_page: Callable[[Any, httpx.Headers, str], tuple[str | None, Mapping[str, Any] | None]],
    max_pages: int | None = None,
) -> tuple[list[Any], bool]:
    """(items, complete). Follows `next_page(data, headers, url) -> (url or None, params)` for at most
    `max_pages` pages (default: the client's cap). `complete` is False when more pages remained: the caller must
    treat the list as unusable for any check that needs every record, never as the whole truth."""
    limit = max_pages or client.limits.max_pages
    out: list[Any] = []
    url, query, seen = first_url, params, set()
    for _ in range(limit):
        data, response_headers = client.get(url, params=query, headers=headers)
        out.extend(items(data))
        url, query = next_page(data, response_headers, url)
        if not url:
            return out, True
        key = (url, tuple(sorted((query or {}).items())))
        if key in seen:
            return out, False
        seen.add(key)
    return out, False


def env(environ: Mapping[str, str] | None = None) -> Mapping[str, str]:
    return os.environ if environ is None else environ
