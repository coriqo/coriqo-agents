"""`runner serve`: the dial-out loop against a fake Coriqo.

Pins: one signed poll per interval with jitter, the interval and back-off the server states, Retry-After and
back-off on errors, the bundle fetched once per hash and refused on a hash mismatch, `run_native` called as
`listen` calls it, and the events the runner posts.
"""
from __future__ import annotations

import json
from pathlib import Path

from coriqo_agents.runner import native, serve

SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "native_vm"
TEMPLATE = {"protocol": {"validators": [{"id": "x", "version": "1"}]}}
HASH = serve.canonical_hash(TEMPLATE)
BUNDLE = {"id": "p1", "version": "1", "template": TEMPLATE, "bundle_hash": HASH}
JOB = {"job_id": "run1", "task": "native", "campaign_id": "camp1", "protocol_id": "p1",
       "protocol_version": "1", "bundle_hash": HASH, "lease_seconds": 900, "attempt": 1}


class Resp:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.text = json.dumps(body)

    def json(self):
        return self._body


class FakeCoriqo:
    """Answers job polls from a script, serves the bundle, and records every call and event."""

    def __init__(self, polls, bundle=BUNDLE, events_status=200):
        self.polls, self.bundle, self.events_status = list(polls), bundle, events_status
        self.calls: list[tuple[str, str]] = []
        self.events: list[dict] = []

    def request(self, method, path, body=None):
        self.calls.append((method, path))
        if path.endswith("/jobs/next"):
            nxt = self.polls.pop(0) if self.polls else Resp(204)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt
        if "/bundles/" in path:
            return Resp(200, self.bundle)
        if path.endswith("/events"):
            self.events.extend(body["events"])
            return Resp(self.events_status, {"accepted": len(body["events"])})
        raise AssertionError(path)

    def kinds(self):
        return [e["kind"] for e in self.events]


def _server(fake, tmp_path, **kw):
    slept: list[float] = []
    server = serve.Server(
        uploader=fake, evidence_dir=tmp_path / "ev", bundle_dir=tmp_path / "bundles", base_url="https://c",
        tenant="t", device_key=tmp_path / "k.pem", log=lambda m: None, sleep=slept.append, rng=lambda: 0.5, **kw)
    server.slept = slept
    return server


def test_an_idle_runner_sends_one_request_per_interval_with_jitter(tmp_path):
    fake = FakeCoriqo([Resp(204, headers={"X-Coriqo-Poll-Interval": "30"})] * 3)
    server = _server(fake, tmp_path)
    server.serve_forever(max_polls=3)
    assert len(fake.calls) == 3 and all(c == ("POST", "/api/v1/agent-runtime/runner/jobs/next") for c in fake.calls)
    assert server.slept == [33.0, 33.0]  # 30 s from the server, plus 20 percent times the jitter draw 0.5


def test_errors_back_off_exponentially_to_the_stated_maximum_and_honour_retry_after(tmp_path):
    hdr = {"X-Coriqo-Poll-Interval": "10", "X-Coriqo-Poll-Backoff-Max": "60"}
    fake = FakeCoriqo([RuntimeError("down"), Resp(500, headers=hdr), Resp(429, headers={**hdr, "Retry-After": "45"}),
                       Resp(500, headers=hdr), Resp(204, headers=hdr)])
    server = _server(fake, tmp_path)
    server.serve_forever(max_polls=5)
    # 20 s, 40 s, then the 60 s cap twice (Retry-After 45 is lower than the cap).
    assert server.slept[0] == 20 * 1.1
    assert server.slept[1] == 40 * 1.1
    assert server.slept[2] == 60 * 1.1
    assert server.slept[3] == 60 * 1.1


def test_retry_after_longer_than_the_back_off_wins(tmp_path):
    fake = FakeCoriqo([Resp(429, headers={"Retry-After": "120"})])
    server = _server(fake, tmp_path)
    server.serve_forever(max_polls=2)
    assert server.slept == [120 * 1.1]


def test_a_revoked_key_says_what_to_check_and_keeps_backing_off(tmp_path):
    logs = []
    fake = FakeCoriqo([Resp(403)])
    server = _server(fake, tmp_path)
    server._log = logs.append
    server.serve_forever(max_polls=2)
    assert any("revoked or not bound" in m for m in logs)


def test_a_job_runs_through_run_native_and_reports_its_events(tmp_path):
    ran = {}

    def fake_run(**kw):
        ran.update(kw)
        kw["on_event"]("started", "Running 1 checks on this machine.", {"checks": 1})
        kw["on_event"]("check_done", "x: PASS", {"check_id": "x", "status": "PASS"})
        kw["on_event"]("evidence_kept", "0 evidence records kept on this machine.", {"count": 0, "custody": "runner"})
        kw["on_event"]("uploaded", "Uploaded 1 signed results.", {"count": 1, "pass": 1})
        return 0
    fake = FakeCoriqo([Resp(200, JOB)])
    server = _server(fake, tmp_path, run=fake_run, environment_kind="vm", image_digest="sha256:abc")
    server.serve_forever(max_polls=1)
    assert ran["execution_id"] == "run1" and ran["bundle"] == BUNDLE and ran["evidence_upload"] == "hashes"
    assert ran["evidence_dir"] == tmp_path / "ev"
    assert fake.kinds() == ["bundle_ready", "started", "check_done", "evidence_kept", "uploaded", "finished"]
    assert all(e["execution_id"] == "run1" and e["attempt"] == 1 for e in fake.events)
    assert fake.events[0]["detail"]["image_digest"] == "sha256:abc"


def test_the_bundle_is_fetched_once_per_hash(tmp_path):
    fake = FakeCoriqo([Resp(200, JOB), Resp(200, {**JOB, "job_id": "run2"})])
    server = _server(fake, tmp_path, run=lambda **kw: 0)
    server.serve_forever(max_polls=2)
    assert [c for c in fake.calls if "/bundles/" in c[1]] == [("GET", f"/api/v1/agent-runtime/runner/bundles/{HASH}")]


def test_a_bundle_that_does_not_match_the_job_hash_is_refused_and_reported(tmp_path):
    ran = []
    tampered = {**BUNDLE, "template": {"protocol": {"validators": [{"id": "evil", "version": "1"}]}}}
    fake = FakeCoriqo([Resp(200, JOB)], bundle=tampered)
    server = _server(fake, tmp_path, run=lambda **kw: ran.append(kw) or 0)
    server.serve_forever(max_polls=1)
    assert ran == [] and fake.kinds() == ["error"]
    assert "does not match" in fake.events[0]["message"]
    assert not (tmp_path / "bundles" / f"{HASH}.json").exists()


def test_a_bundle_stating_a_different_hash_is_refused():
    other = {**BUNDLE, "bundle_hash": "0" * 64}
    try:
        serve.check_bundle(other, HASH)
    except serve.BundleRefused:
        return
    raise AssertionError("a bundle claiming another hash was accepted")


def test_a_failed_run_reports_an_error_and_the_loop_goes_on(tmp_path):
    fake = FakeCoriqo([Resp(200, JOB), Resp(204)])
    server = _server(fake, tmp_path, run=lambda **kw: 2)
    server.serve_forever(max_polls=2)
    assert fake.kinds() == ["bundle_ready", "error"]
    assert fake.events[-1]["detail"] == {"exit_code": 2}
    assert len(fake.calls) == 5  # poll, bundle, bundle_ready events, error event, poll


def test_a_crashing_run_does_not_stop_the_loop(tmp_path):
    def boom(**kw):
        raise ValueError("boom")
    fake = FakeCoriqo([Resp(200, JOB), Resp(204)])
    _server(fake, tmp_path, run=boom).serve_forever(max_polls=2)
    assert fake.kinds()[-1] == "error"


def test_a_job_with_an_unsafe_id_or_another_task_is_not_run(tmp_path):
    ran = []
    for bad in ({**JOB, "job_id": "../x"}, {**JOB, "task": "people.joiner_leaver"}, {**JOB, "bundle_hash": "nope"},
                {**JOB, "attempt": None}):
        fake = FakeCoriqo([Resp(200, bad)])
        _server(fake, tmp_path, run=lambda **kw: ran.append(kw) or 0).serve_forever(max_polls=1)
    assert ran == []


def test_a_refused_event_post_never_stops_a_run(tmp_path):
    fake = FakeCoriqo([Resp(200, JOB)], events_status=400)
    server = _server(fake, tmp_path, run=lambda **kw: 0)
    server.serve_forever(max_polls=1)
    assert len(fake.events) >= 2  # the runner kept posting and finished


def test_run_native_reports_started_each_check_evidence_kept_and_uploaded(tmp_path, monkeypatch):
    seen = []

    class Up:
        def __init__(self, **kw):
            pass

        def upload_manifest(self, *a):
            pass

        def upload_results(self, *a):
            pass
    monkeypatch.setattr(native, "ExecutionUploader", Up)
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    key = tmp_path / "k.pem"
    key.write_bytes(Ed25519PrivateKey.generate().private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    from coriqo_agents.runner.validators import VALIDATOR_REGISTRY
    ids = sorted(VALIDATOR_REGISTRY)[:2]
    bundle = {"id": "b", "version": "1", "bundle_hash": "h",
              "template": {"protocol": {"validators": [{"id": i, "version": "1.0.0"} for i in ids]}}}
    code = native.run_native(
        execution_id="r1", bundle=bundle, evidence_dir=SAMPLE / "evidence-defects", base_url="https://c", tenant="t",
        device_key=key, keep_dir=tmp_path / "kept", out=open(tmp_path / "o", "w"),
        on_event=lambda k, m, d: seen.append((k, d)))
    assert code == 0
    kinds = [k for k, _ in seen]
    assert kinds[0] == "started" and kinds.count("check_done") == 2 and kinds[-2:] == ["evidence_kept", "uploaded"]
    assert all(set(d) <= {"check_id", "status"} for k, d in seen if k == "check_done")
    assert seen[-1][1]["count"] == 2


# -- live per-check events (follow-up 1) ---------------------------------------------------------------------

class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _sink(fake, clock, rng=lambda: 0.0):
    return serve.EventSink(fake, {"job_id": "run1", "attempt": 1}, lambda m: None, clock=clock, rng=rng)


def test_check_events_go_out_while_the_run_goes_on_but_not_one_request_per_check():
    fake, clock = FakeCoriqo([]), Clock()
    sink = _sink(fake, clock)
    sink.add("started", "go")
    posts = lambda: len([c for c in fake.calls if c[1].endswith("/events")])  # noqa: E731
    assert posts() == 1
    for name in "abc":
        sink.add("check_done", name)  # inside the gap after the last post: held back
    assert posts() == 1
    clock.now += serve.EventSink.LIVE_GAP
    sink.add("check_done", "d")
    assert posts() == 2 and len(fake.events) == 5  # the held ones travel with the next post
    sink.flush()
    assert len(fake.events) == 5


def test_live_posting_is_capped_per_job_and_the_last_flush_still_sends_the_rest():
    fake, clock = FakeCoriqo([]), Clock()
    sink = _sink(fake, clock)
    for i in range(serve.EventSink.LIVE_POSTS_MAX + 10):
        clock.now += serve.EventSink.LIVE_GAP
        sink.add("check_done", f"c{i}")
    assert len(fake.calls) == serve.EventSink.LIVE_POSTS_MAX
    assert len(fake.events) == serve.EventSink.LIVE_POSTS_MAX
    sink.flush()
    assert len(fake.events) == serve.EventSink.LIVE_POSTS_MAX + 10  # nothing lost


def test_a_busy_coriqo_pauses_live_posting_with_backoff_and_keeps_the_events():
    fake, clock = FakeCoriqo([], events_status=503), Clock()
    sink = _sink(fake, clock)
    sink.add("check_done", "a")
    assert len(fake.calls) == 1
    for i in range(3):  # still inside the pause: no further request
        clock.now += 1
        sink.add("check_done", f"b{i}")
    assert len(fake.calls) == 1
    fake.events.clear()
    fake.events_status = 200
    clock.now += serve.EventSink.BACKOFF_BASE + 1
    sink.add("check_done", "z")
    assert len(fake.calls) == 2
    assert [e["message"] for e in fake.events] == ["a", "b0", "b1", "b2", "z"]  # none lost


def test_a_connection_error_keeps_the_events_for_the_next_post():
    class Down(FakeCoriqo):
        def request(self, method, path, body=None):
            self.calls.append((method, path))
            raise RuntimeError("no route")
    fake, clock = Down([]), Clock()
    sink = _sink(fake, clock)
    sink.add("check_done", "a")
    clock.now += 500
    sink.add("check_done", "b")
    assert len(fake.calls) == 2 and len(sink._pending) == 2


def test_engine_reports_each_check_as_it_finishes_not_after_all_of_them(tmp_path):
    seen = []
    native.run_native(
        execution_id="e", bundle=json.loads((SAMPLE / "bundle-all-49.json").read_text()),
        evidence_dir=SAMPLE / "evidence", check=True, out=open("/dev/null", "w"),
        on_event=lambda kind, msg, detail: seen.append(kind))
    assert seen[0] == "started" and seen.count("check_done") == 49


def test_a_job_that_requires_coriqo_held_evidence_is_run_with_full_upload(tmp_path):
    ran = {}
    fake = FakeCoriqo([Resp(200, {**JOB, "require_evidence_upload": True})])
    _server(fake, tmp_path, run=lambda **kw: ran.update(kw) or 0).serve_forever(max_polls=1)
    assert ran["evidence_upload"] == "full"
    ran.clear()
    _server(FakeCoriqo([Resp(200, JOB)]), tmp_path, run=lambda **kw: ran.update(kw) or 0).serve_forever(max_polls=1)
    assert ran["evidence_upload"] == "hashes"  # unset stays today's default


def test_a_job_that_carries_task_params_hands_them_to_the_run(tmp_path):
    ran = {}
    params = {"people.joiner_leaver": {"leaver_window_days": 5, "access_before_start_days": 0}}
    _server(FakeCoriqo([Resp(200, {**JOB, "task_params": params})]), tmp_path,
            run=lambda **kw: ran.update(kw) or 0).serve_forever(max_polls=1)
    assert ran["task_params"] == params
    ran.clear()
    _server(FakeCoriqo([Resp(200, JOB)]), tmp_path, run=lambda **kw: ran.update(kw) or 0).serve_forever(max_polls=1)
    assert "task_params" not in ran  # a job without them runs as before


def test_task_params_from_the_job_win_over_a_file_in_the_evidence_folder(tmp_path):
    from coriqo_agents.runner import native
    (tmp_path / "task_params.json").write_text('{"people.joiner_leaver": {"leaver_window_days": 9}}')
    given = {"people.joiner_leaver": {"leaver_window_days": 2}}
    assert native.build_context(execution_id="x", evidence_dir=tmp_path, task_params=given).configuration["task_params"] == given
    assert native.build_context(execution_id="x", evidence_dir=tmp_path).configuration["task_params"] == {
        "people.joiner_leaver": {"leaver_window_days": 9}}
