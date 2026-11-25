"""The shared polite HTTP client (`runner/_upstream.py`): timeouts, bounded retries with backoff, jitter and
Retry-After, request caps, the circuit breaker, the host allow-list and redaction."""
from __future__ import annotations

import httpx
import pytest

from _people_remote_helpers import FakeTime, FakeUpstream, reply
from coriqo_agents.runner._upstream import (
    CredentialsError, LimitsError, UpstreamClient, UpstreamDenied, UpstreamError, UpstreamLimits, UpstreamStopped,
    paginate, read_secret,
)

URL = "https://api.example.test/things"


def client(handler, *, time: FakeTime | None = None, secrets=(), **limits) -> tuple[UpstreamClient, FakeUpstream, FakeTime]:
    time = time or FakeTime()
    upstream = FakeUpstream(handler)
    return (UpstreamClient(hosts=["api.example.test"], limits=UpstreamLimits(**limits), secrets=secrets,
                           transport=upstream.transport, **time.options()), upstream, time)


def test_defaults_carry_a_timeout_and_a_retry_ceiling_and_the_client_applies_them():
    limits = UpstreamLimits()
    assert limits.timeout_seconds > 0 and limits.connect_timeout_seconds > 0 and 1 <= limits.max_attempts <= 6
    http, _, _ = client(lambda r: reply({"ok": 1}))
    assert http._http.timeout.read == limits.timeout_seconds and http._http.timeout.connect == limits.connect_timeout_seconds
    assert http._http.follow_redirects is False and "coriqo" in http._http.headers["user-agent"].lower()


def test_backoff_is_exponential_with_jitter_and_bounded_by_the_attempt_ceiling():
    http, upstream, time = client(lambda r: reply({}, 503), max_attempts=4, backoff_base_seconds=1.0)
    with pytest.raises(UpstreamError, match="after 4 attempts"):
        http.get(URL)
    assert len(upstream.requests) == 4
    assert time.sleeps == [0.75, 1.5, 3.0]  # base * 2^n * (0.5 + rng/2) with rng 0.5: it doubles, and never exceeds the ceiling


def test_retry_after_seconds_and_http_date_are_honoured_and_a_long_wait_is_not_slept_through():
    answers = iter([reply({}, 429, {"Retry-After": "9"}), reply({}, 503, {"Retry-After": "Wed, 15 Jan 2027 08:00:10 GMT"}),
                    reply({"ok": True})])
    http, _, time = client(lambda r: next(answers), backoff_base_seconds=0.0)
    http._wall = lambda: 1_800_000_000.0  # 2027-01-15 08:00:00 UTC
    assert http.get(URL)[0] == {"ok": True}
    assert time.sleeps[0] == 9.0 and time.sleeps[1] == 10.0
    http, upstream, _ = client(lambda r: reply({}, 429, {"Retry-After": "601"}), max_retry_after_seconds=600)
    with pytest.raises(UpstreamStopped, match="asked to wait 601 seconds"):
        http.get(URL)
    assert len(upstream.requests) == 1


def test_only_408_429_and_5xx_and_network_errors_are_retried():
    http, upstream, _ = client(lambda r: reply({}, 404))
    with pytest.raises(UpstreamError) as exc:
        http.get(URL)
    assert exc.value.status == 404 and len(upstream.requests) == 1
    http, upstream, _ = client(lambda r: reply({}, 401))
    with pytest.raises(UpstreamDenied):
        http.get(URL)
    assert len(upstream.requests) == 1

    def drop(request):
        raise httpx.ConnectTimeout("timed out", request=request)
    http, upstream, _ = client(drop)
    with pytest.raises(UpstreamError, match="ConnectTimeout"):
        http.get(URL)
    assert len(upstream.requests) == 4


def test_the_breaker_opens_after_repeated_failures_and_stays_open():
    http, upstream, _ = client(lambda r: reply({}, 500), max_attempts=3, breaker_threshold=4)
    with pytest.raises(UpstreamError):
        http.get(URL)  # three failures
    with pytest.raises(UpstreamStopped, match="stopped calling api.example.test"):
        http.get(URL)  # the fourth opens it
    sent = len(upstream.requests)
    with pytest.raises(UpstreamStopped):
        http.get(URL)
    assert len(upstream.requests) == sent == 4  # nothing more leaves once it is open


def test_a_success_resets_the_failure_count():
    answers = iter([reply({}, 500), reply({}, 500), reply({"ok": 1}), reply({}, 500), reply({}, 500), reply({"ok": 2})])
    http, _, _ = client(lambda r: next(answers), breaker_threshold=3)
    assert http.get(URL)[0] == {"ok": 1} and http.get(URL)[0] == {"ok": 2}


def test_the_request_cap_per_host_stops_the_run():
    http, upstream, _ = client(lambda r: reply({"ok": 1}), max_requests_per_host=3)
    for _ in range(3):
        http.get(URL)
    with pytest.raises(UpstreamStopped, match="cap of 3 requests"):
        http.get(URL)
    assert len(upstream.requests) == 3


def test_requests_are_paced_by_the_rate_cap():
    time = FakeTime()
    time.clock = lambda: 0.0  # no time passes between calls
    http, _, _ = client(lambda r: reply({"ok": 1}), time=time, requests_per_second=2.0)
    http._clock = time.clock
    http.get(URL)
    http.get(URL)
    assert 0.5 in time.sleeps


def test_only_https_to_listed_hosts_and_no_redirects():
    http, upstream, _ = client(lambda r: reply({"ok": 1}))
    for bad in ("http://api.example.test/x", "https://elsewhere.test/x"):
        with pytest.raises(UpstreamStopped, match="refused a request"):
            http.get(bad)
    assert not upstream.requests
    http, _, _ = client(lambda r: httpx.Response(302, headers={"location": "https://elsewhere.test/"}))
    with pytest.raises(UpstreamError, match="HTTP 302"):
        http.get(URL)


def test_errors_never_carry_a_secret_a_body_or_a_query():
    secret = "super-secret-credential-123"
    http, _, _ = client(lambda r: reply({"error": f"bad {secret}"}, 401), secrets=[secret])
    with pytest.raises(UpstreamDenied) as exc:
        http.get(URL, params={"api_key": secret})
    assert secret not in str(exc.value) and "api_key" not in str(exc.value) and "bad" not in str(exc.value)
    assert http.redact(f"Authorization: Bearer abcdef123456 and {secret}") == "Authorization: Bearer [redacted] and [redacted]"
    assert http.redact("SSWS 00abcdefghijk") == "SSWS [redacted]"


def test_a_non_json_answer_is_an_error():
    http, _, _ = client(lambda r: httpx.Response(200, text="<html>login</html>"))
    with pytest.raises(UpstreamError, match="not JSON"):
        http.get(URL)


def test_paginate_returns_whether_it_read_every_page():
    pages = {"https://api.example.test/p1": ({"v": [1], "next": "https://api.example.test/p2"}),
             "https://api.example.test/p2": ({"v": [2], "next": None})}
    http, _, _ = client(lambda r: reply(pages[str(r.url)]))
    args = dict(params=None, headers=None, items=lambda d: d["v"], next_page=lambda d, h, u: (d["next"], None))
    assert paginate(http, "https://api.example.test/p1", **args) == ([1, 2], True)
    assert paginate(http, "https://api.example.test/p1", max_pages=1, **args) == ([1], False)


def test_limits_from_a_task_are_validated():
    assert UpstreamLimits.from_task({"max_pages": 5}).max_pages == 5 and UpstreamLimits.from_task(None) == UpstreamLimits()
    for bad in ({"max_attempts": 99}, {"nope": 1}, {"page_size": "big"}, {"timeout_seconds": 0}, {"max_pages": True}):
        with pytest.raises(LimitsError):
            UpstreamLimits.from_task(bad)


def test_secrets_come_from_the_environment_or_a_file_and_the_error_names_the_variable_only(tmp_path):
    assert read_secret("X_TOKEN", {"X_TOKEN": " abc "}, what="the token") == "abc"
    path = tmp_path / "t"
    path.write_text("from-file\n")
    assert read_secret("X_TOKEN", {"X_TOKEN_FILE": str(path)}, what="the token") == "from-file"
    with pytest.raises(CredentialsError, match="X_TOKEN_FILE"):
        read_secret("X_TOKEN", {}, what="the token")
    with pytest.raises(CredentialsError, match="could not be read"):
        read_secret("X_TOKEN", {"X_TOKEN_FILE": str(tmp_path / "missing")}, what="the token")
