"""The connector runner program against a fake Coriqo (httpx MockTransport, no network) and a fake `docker`."""
from __future__ import annotations

import json
import logging

import httpx
import pytest

from _connector_runner_helpers import (
    CATALOG_LINE, CONFIG, DIGEST, IMAGE, SPEC_LINE, FakeDocker, log_line, record_line, state_line, status_line,
    trace_error_line,
)
from coriqo_agents.connector_runner import StateStore, row_hash
from coriqo_agents.connector_runner.link import BreakerOpen, CoriqoLink, LinkError
from coriqo_agents.connector_runner.serve import poll_once, serve
from coriqo_agents.connector_runner.settings import RunnerSettings, SettingsError, SourceSetup
from coriqo_agents.connector_runner.worker import Worker, clean_event, compute_job_hash, stream_hashes
from coriqo_agents.runner.manifest import canonical_bytes
from coriqo_agents.runner.signing import DeviceSigner

pytest.importorskip("cryptography")

GOOD = [f"airbyte/source-postgres@{DIGEST}"]
P = "/api/v1/agent-runtime/runner/connect"


class FakeCoriqo:
    """Records every request; answers by path. `fail` maps a path suffix to a status."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.jobs: list[dict] = []
        self.fail: dict[str, int] = {}
        self.public: dict = {}
        self.headers: dict[str, str] = {}

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        path = req.url.path.removeprefix(P)
        for suffix, status in self.fail.items():
            if path.endswith(suffix):
                return httpx.Response(status, json={"detail": "no"}, headers=self.headers)
        if path == "/jobs/next":
            return httpx.Response(200, json=self.jobs.pop(0), headers=self.headers) if self.jobs else httpx.Response(204, headers=self.headers)
        if path.endswith("/config_public"):
            return httpx.Response(200, json={"config_public": self.public})
        return httpx.Response(200, json={"ok": True})

    def sent(self, suffix: str) -> list[dict]:
        return [json.loads(r.content) for r in self.requests if r.url.path.endswith(suffix) and r.method == "POST"]

    def order(self) -> list[str]:
        return [r.url.path.rsplit("/", 1)[-1] for r in self.requests if r.url.path.endswith(("batches", "result"))]


def make_job(**over) -> dict:
    job = {
        "job_id": "run-1", "kind": "connector_sync", "attempt": 1, "lease_seconds": 1800, "source_id": "src-1",
        "connector_key": "postgres", "airbyte_source_type": "source-postgres", "image_ref": IMAGE,
        "streams": [{"name": "spike_items", "sync_mode": "incremental"}], "payload_mode": "rows",
        "caps": {"max_rows_per_stream": 100000, "max_bytes": 268435456, "max_seconds": 1500},
        "config_ref": "source:src-1", "issued_at": "2026-11-27T00:00:00Z",
    }
    job.update(over)
    job["job_hash"] = compute_job_hash(job)
    return job


READ_OK = {"lines": [record_line("spike_items", {"id": i, "name": f"n{i}"}) for i in (1, 2, 3)] + [state_line("spike_items", 3)]}


def rig(tmp_path, monkeypatch, commands=None, digests=GOOD, **settings_over):
    cmds = {"spec": {"lines": [SPEC_LINE]}, "discover": {"lines": [CATALOG_LINE]}, "check": {"lines": [status_line(True)]},
            "read": READ_OK, **(commands or {})}
    docker = FakeDocker(tmp_path, monkeypatch, {"repo_digests": digests, "commands": cmds})
    cfg = tmp_path / "pg.json"
    cfg.write_text(json.dumps(CONFIG))
    settings = RunnerSettings(
        "https://coriqo.test", "acme", tmp_path / "k.pem", tmp_path / "state",
        {"src-1": SourceSetup("src-1", IMAGE, config_file=str(cfg))}, host_label="vm-1", **settings_over,
    )
    coriqo = FakeCoriqo()
    signer = DeviceSigner.generate()
    link = CoriqoLink("https://coriqo.test", signer, "acme", transport=httpx.MockTransport(coriqo), sleep=lambda s: None)
    worker = Worker(settings, link, signer, StateStore(settings.state_dir), {})
    return worker, coriqo, docker, signer


def verify_signed(body: dict, signer: DeviceSigner) -> None:
    signed = {k: v for k, v in body.items() if k != "signature"}
    signer.private_key.public_key().verify(bytes.fromhex(body["signature"]), canonical_bytes(signed))


def test_sync_sends_signed_batches_then_result_and_commits_state(tmp_path, monkeypatch):
    worker, coriqo, docker, signer = rig(tmp_path, monkeypatch)
    job = make_job()
    assert worker.handle(job) == "succeeded"
    assert coriqo.order() == ["batches", "result"]
    (batch,) = coriqo.sent("batches")
    assert batch["stream"] == "spike_items" and batch["seq"] == 0
    rec = batch["records"][0]
    assert rec["row_sha256"] == row_hash({"id": 1, "name": "n1"}) and rec["record_id"] == "1" and rec["row"] == {"id": 1, "name": "n1"}
    assert batch["batch_sha256"] and len(batch["records"]) == 3
    (result,) = coriqo.sent("result")
    verify_signed(result, signer)
    assert result["job_hash"] == job["job_hash"] and result["status"] == "succeeded"
    assert result["image_digest"] == DIGEST and result["protocol_version"] == "0.2.0"
    assert result["environment"] == {"kind": "customer_runner", "host_label": "vm-1"}
    lines = {f"{r['record_id']}:{r['row_sha256']}" for r in batch["records"]}
    stream = result["streams"][0]
    assert stream["stream_hash"] == stream_hashes(lines, {"1", "2", "3"})[0] and stream["records"] == 3
    assert stream["state_hash"].startswith("sha256:")
    assert StateStore(tmp_path / "state").load("src-1", "public", "spike_items")["stream"]["stream_state"]["cursors"] == {"id": 3}


def test_events_carry_only_statuses_and_counts():
    assert clean_event({"status": "running", "row": {"x": 1}, "records": 5, "detail": "secret"}) == {"status": "running", "records": 5}
    assert clean_event({"status": "weird"})["status"] == "failed"


def test_image_not_pinned_is_refused_and_nothing_runs(tmp_path, monkeypatch):
    worker, coriqo, docker, _ = rig(tmp_path, monkeypatch)
    other = "airbyte/source-postgres@sha256:" + "cd" * 32
    assert worker.handle(make_job(image_ref=other)) == "refused"
    (result,) = coriqo.sent("result")
    assert result["status"] == "refused" and result["reason"] == "image not pinned on this runner"
    assert docker.calls("run") == []


def test_job_hash_mismatch_is_refused(tmp_path, monkeypatch):
    worker, coriqo, docker, _ = rig(tmp_path, monkeypatch)
    job = make_job()
    job["caps"] = {"max_rows_per_stream": 10**9}
    assert worker.handle(job) == "refused"
    assert coriqo.sent("result")[0]["failure"]["code"] == "job_hash_mismatch" and docker.calls("run") == []


def test_unacknowledged_batch_keeps_the_cursor(tmp_path, monkeypatch):
    worker, coriqo, _, _ = rig(tmp_path, monkeypatch)
    coriqo.fail["batches"] = 422
    assert worker.handle(make_job()) == "failed"
    assert coriqo.sent("result")[0]["failure"]["code"] == "batch_not_acknowledged"
    assert StateStore(tmp_path / "state").load("src-1", "public", "spike_items") is None


def test_rejected_result_keeps_the_cursor(tmp_path, monkeypatch):
    worker, coriqo, _, _ = rig(tmp_path, monkeypatch)
    coriqo.fail["result"] = 409
    worker.handle(make_job())
    assert StateStore(tmp_path / "state").load("src-1", "public", "spike_items") is None


def test_row_cap_stops_the_stream_and_holds_the_cursor(tmp_path, monkeypatch):
    worker, coriqo, _, _ = rig(tmp_path, monkeypatch)
    worker.handle(make_job(caps={"max_rows_per_stream": 2, "max_bytes": 10**9, "max_seconds": 100}))
    stream = coriqo.sent("result")[0]["streams"][0]
    assert stream["records"] == 2 and stream["stopped_by_cap"] == "rows" and stream["state_hash"] is None
    assert StateStore(tmp_path / "state").load("src-1", "public", "spike_items") is None


def test_byte_cap_stops_the_read(tmp_path, monkeypatch):
    worker, coriqo, _, _ = rig(tmp_path, monkeypatch)
    worker.handle(make_job(caps={"max_rows_per_stream": 100, "max_bytes": 30, "max_seconds": 100}))
    stream = coriqo.sent("result")[0]["streams"][0]
    assert stream["stopped_by_cap"] == "bytes" and stream["records"] < 3


def test_wall_clock_is_the_smaller_of_cap_and_lease(tmp_path, monkeypatch):
    worker, _, _, _ = rig(tmp_path, monkeypatch)
    seen = {}

    def factory(image, **kw):
        seen.update(kw)
        from coriqo_agents.connector_runner import AirbyteDockerDriver
        return AirbyteDockerDriver(image, **kw)

    worker.driver_factory = factory
    worker.handle(make_job(lease_seconds=300, caps={"max_seconds": 1500}))
    assert seen["timeout_s"] == 270 and seen["memory"] == "512m"


def test_hashes_only_sends_no_rows(tmp_path, monkeypatch):
    worker, coriqo, _, _ = rig(tmp_path, monkeypatch)
    worker.handle(make_job(payload_mode="hashes_only"))
    assert all("row" not in r for r in coriqo.sent("batches")[0]["records"])
    assert coriqo.sent("result")[0]["payload_mode"] == "hashes_only"


def test_state_lost_reads_nothing_until_resume(tmp_path, monkeypatch):
    worker, coriqo, docker, _ = rig(tmp_path, monkeypatch)
    streams = [{"name": "spike_items", "sync_mode": "incremental", "last_state_hash": "sha256:" + "11" * 32}]
    assert worker.handle(make_job(streams=streams)) == "state_lost"
    assert coriqo.sent("batches") == [] and [c for c in docker.calls("run") if c["cmd"] == "read"] == []
    assert coriqo.sent("result")[0]["status"] == "state_lost"
    assert worker.handle(make_job(streams=streams, resume_after_state_lost=True)) == "succeeded"
    stream = coriqo.sent("result")[-1]["streams"][0]
    assert stream["state_lost"] and stream["full_reread"] and stream["sync_mode"] == "full_refresh"


def test_planted_secret_never_reaches_events_results_or_logs(tmp_path, monkeypatch, caplog):
    secret = CONFIG["password"]
    bad = {"read": {"lines": [log_line("ERROR", f"login failed for {secret}"), trace_error_line(f"bad {secret}", internal=secret)],
                    "stderr": f"auth {secret}\n", "rc": 1}}
    worker, coriqo, _, _ = rig(tmp_path, monkeypatch, bad)
    caplog.set_level(logging.DEBUG)
    assert worker.handle(make_job()) == "failed"
    wire = b"".join(r.content for r in coriqo.requests).decode()
    assert secret not in wire and CONFIG["api_blob"] not in wire
    assert secret not in caplog.text
    assert all(set(e) <= {"status", "code", "stream", "records", "batches", "bytes", "seconds", "streams", "at"}
               for body in coriqo.sent("events") for e in body["events"])


def _mounted(docker):
    return json.loads(docker.calls("run")[-1]["mounts"]["/secrets/config.json"]["content"])


def test_config_public_is_ignored_unless_the_customer_allows_keys(tmp_path, monkeypatch):
    worker, coriqo, docker, _ = rig(tmp_path, monkeypatch)
    coriqo.public = {"schema": "other"}
    worker.handle(make_job())
    assert "schema" not in _mounted(docker) and not [r for r in coriqo.requests if r.url.path.endswith("config_public")]


def test_config_public_merges_only_allowed_scalars_and_refuses_the_rest(tmp_path, monkeypatch):
    worker, coriqo, docker, _ = rig(tmp_path, monkeypatch)
    src = worker.settings.sources["src-1"]
    worker.settings.sources["src-1"] = SourceSetup(src.source_id, src.image, src.config_file, None,
                                                   ("schema", "host", "ssl_mode", "nested", "other"))
    coriqo.public = {"schema": "public", "host": "evil.example", "ssl_mode": "disable", "nested": {"a": 1}, "tunnel_host": "x",
                     "jdbc_url_params": "a=b", "password": "p", "unlisted": "v", "port": 1}
    worker.handle(make_job())
    mounted = _mounted(docker)
    assert mounted["schema"] == "public" and mounted["host"] == CONFIG["host"] and mounted["password"] == CONFIG["password"]
    for bad in ("ssl_mode", "nested", "tunnel_host", "jdbc_url_params", "unlisted"):
        assert bad not in mounted
    assert mounted["port"] == 5432
    events = [e for b in coriqo.sent("events") for e in b["events"] if e.get("code") == "config_public_refused"]
    assert events and "evil.example" not in json.dumps(events) and "host" in events[0]["streams"]


def test_check_job_runs_check_then_discover_and_reads_no_rows(tmp_path, monkeypatch):
    worker, coriqo, docker, signer = rig(tmp_path, monkeypatch)
    assert worker.handle(make_job(kind="connector_check", streams=[], lease_seconds=120)) == "succeeded"
    (result,) = coriqo.sent("result")
    verify_signed(result, signer)
    assert result["ok"] and result["streams"][0]["name"] == "spike_items" and coriqo.sent("batches") == []
    assert [c["cmd"] for c in docker.calls("run")] == ["spec", "check", "discover"]


def test_failed_check_says_why_and_skips_discover(tmp_path, monkeypatch):
    worker, coriqo, docker, _ = rig(tmp_path, monkeypatch, {"check": {"lines": [status_line(False, "State code: 28P01; password authentication failed")]}})
    assert worker.handle(make_job(kind="connector_check", streams=[])) == "failed"
    result = coriqo.sent("result")[0]
    assert result["ok"] is False and "password" in result["message"].lower()
    assert "discover" not in [c["cmd"] for c in docker.calls("run")]


def test_breaker_pauses_a_source_after_three_failed_syncs(tmp_path, monkeypatch):
    bad = {"read": {"lines": [], "rc": 1}}
    worker, coriqo, _, _ = rig(tmp_path, monkeypatch, bad)
    for _ in range(3):
        assert worker.handle(make_job()) == "failed"
    assert worker.handle(make_job()) == "paused_by_breaker"
    assert "resumes_at" in coriqo.sent("result")[-1]


def test_unknown_source_is_refused_with_the_fix(tmp_path, monkeypatch):
    worker, coriqo, _, _ = rig(tmp_path, monkeypatch)
    assert worker.handle(make_job(config_ref="source:other")) == "refused"
    assert "runner settings" in coriqo.sent("result")[0]["failure"]["message"]


# ---- link and loop ------------------------------------------------------------------------

def _link(handler, **kw):
    sleeps: list[float] = []
    link = CoriqoLink("https://coriqo.test", DeviceSigner.generate(), "acme", transport=httpx.MockTransport(handler),
                      sleep=sleeps.append, rng=lambda: 1.0, **kw)
    return link, sleeps


def test_retry_after_is_honoured_and_requests_are_signed():
    calls = []

    def handler(req):
        calls.append(req)
        return httpx.Response(429, headers={"Retry-After": "7"}) if len(calls) == 1 else httpx.Response(200, json={})

    link, sleeps = _link(handler)
    assert link.request("POST", "/jobs/next", {}).status_code == 200
    assert sleeps == [7.0] and "X-Coriqo-Signature" in calls[0].headers and calls[0].headers["X-Tenant-Slug"] == "acme"


def test_client_errors_are_not_retried():
    calls = []
    link, sleeps = _link(lambda r: (calls.append(r), httpx.Response(403))[1])
    assert link.request("POST", "/jobs/next", {}).status_code == 403 and len(calls) == 1 and sleeps == []


def test_breaker_opens_after_repeated_failures_then_recovers():
    now = [0.0]
    link, sleeps = _link(lambda r: httpx.Response(503), breaker_threshold=2, breaker_cooldown=60, max_attempts=2)
    link._clock = lambda: now[0]
    for _ in range(2):
        with pytest.raises(LinkError):
            link.request("POST", "/jobs/next", {})
    with pytest.raises(BreakerOpen):
        link.request("POST", "/jobs/next", {})
    now[0] = 61.0
    with pytest.raises(LinkError) as exc:
        link.request("POST", "/jobs/next", {})
    assert not isinstance(exc.value, BreakerOpen)


def test_idle_poll_follows_the_interval_header_with_jitter(tmp_path, monkeypatch):
    worker, coriqo, _, _ = rig(tmp_path, monkeypatch)
    coriqo.headers = {"X-Coriqo-Poll-Interval": "20", "X-Coriqo-Poll-Backoff-Max": "90"}
    waits: list[float] = []
    serve(worker, sleep=waits.append, rng=lambda: 0.5, max_polls=2)
    assert waits == [20.0, 20.0] and not coriqo.sent("result")


def test_poll_runs_a_job_and_backs_off_when_coriqo_is_down(tmp_path, monkeypatch):
    worker, coriqo, _, _ = rig(tmp_path, monkeypatch)
    coriqo.jobs.append(make_job())
    assert poll_once(worker) is True and poll_once(worker) is False
    coriqo.fail["next"] = 503
    waits: list[float] = []
    serve(worker, sleep=waits.append, rng=lambda: 0.5, max_polls=3)
    assert waits[0] < waits[1] <= 60 * 1.0 + 1


def test_settings_refuse_plain_http_and_tag_only_images(tmp_path, monkeypatch):
    monkeypatch.delenv("CORIQO_ALLOW_HTTP", raising=False)
    base = {"base_url": "http://x", "tenant": "t", "device_key": "k", "state_dir": "s", "sources": {}}
    f = tmp_path / "s.json"
    f.write_text(json.dumps(base))
    with pytest.raises(SettingsError, match="https"):
        RunnerSettings.load(f)
    f.write_text(json.dumps({**base, "base_url": "https://x", "sources": {"a": {"image": "airbyte/source-postgres:3.8.7"}}}))
    with pytest.raises(Exception, match="pinned by digest"):
        RunnerSettings.load(f)
