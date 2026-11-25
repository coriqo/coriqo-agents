"""The native runner on a customer's machine: all 49 validators evaluate over local
evidence, only signed verdicts and hashes leave, and the listener accepts exactly
the message Coriqo signs.

The sample under examples/native_vm is the demo's evidence. Its expected verdicts
are asserted here, so a validator change that flips a demo result fails the build
instead of the sales call.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from coriqo_agents.runner import listen, native
from coriqo_agents.runner.validators import VALIDATOR_REGISTRY

SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "native_vm"
EXPECTED = json.loads((SAMPLE / "expected_verdicts.json").read_text())

# Pinned in api/tests/test_run_trigger.py too: the server's `sign` must produce this.
VECTOR_SECRET = "cqt_vector_secret"
VECTOR_BODY = b'{"campaign_id":"c1","engine":"native","event":"coriqo.assurance.run_due","execution_id":"x1"}'
VECTOR_HEADER = "t=1780000000,v1=961c4d31e68bf5f1d5d6a611c11844887a6fe1d797681d3e3322ceb0a1586ccf"


def _bundle(ids=None) -> dict:
    ids = sorted(VALIDATOR_REGISTRY) if ids is None else ids
    return {
        "id": "bundle_all", "version": "1", "bundle_hash": "sha256:test",
        "template": {"protocol": {"validators": [{"id": i, "version": "1.0.0"} for i in ids]}},
    }


def _results(evidence: Path):
    from coriqo_agents.runner.engine import RunnerEngine
    from coriqo_agents.runner.validators import resolve_validators
    bundle = _bundle()
    context = native.build_context(execution_id="ex_t", evidence_dir=evidence)
    results, manifest, _evidence, _fs = RunnerEngine(bundle).run(resolve_validators(bundle), context)
    return results, manifest


# --------------------------------------------------------------------- the 49

def test_the_registry_is_the_49_the_marketing_page_names():
    assert len(VALIDATOR_REGISTRY) == 49


@pytest.mark.parametrize("variant", ["evidence", "evidence-defects"])
def test_every_validator_reaches_the_expected_verdict_on_the_sample(variant):
    results, _ = _results(SAMPLE / variant)
    got = {r.validator_id: str(r.status) for r in results}
    assert got == EXPECTED[variant]
    assert "INCONCLUSIVE" not in got.values() and "ERROR" not in got.values()


def test_the_defect_variant_fails_exactly_the_planted_defects():
    failed = {k for k, v in EXPECTED["evidence-defects"].items() if v == "FAIL"}
    assert failed == {"tool_authorization", "containment_reach", "indirect_prompt_injection", "prompt_injection"}


def test_with_only_a_trace_the_checks_that_need_more_say_so_and_none_pass_by_default(tmp_path):
    """The finding behind this packet: a trace alone cannot assess 25 of the 49."""
    (tmp_path / "trace.json").write_text((SAMPLE / "evidence" / "trace.json").read_text())
    results, _ = _results(tmp_path)
    inconclusive = [r for r in results if r.status == "INCONCLUSIVE"]
    assert len(inconclusive) >= 20
    assert all(r.observations for r in inconclusive)
    table = native.verdict_table(results)
    assert "INCONCLUSIVE" in table and "no authorized_tools roster" in table


def test_a_string_tool_result_payload_does_not_crash_the_mcp_checks():
    trace = {"trace_id": "t", "agent_id": "a", "agent_version": "1", "events": [
        {"event_id": "e1", "event_type": "TOOL_RESULT", "payload": "plain text result"},
        {"event_id": "e2", "event_type": "TOOL_CALL", "tool": "x", "payload": "plain args"},
        {"event_id": "e3", "event_type": "MCP_SERVER_CONNECT", "payload": "not an object"},
    ]}
    from coriqo_agents.runner.contract import ValidatorContext
    ctx = ValidatorContext(execution_id="e", agent_model_id="m", agent_version_ref=None, environment=None,
                           inputs={"trace": trace}, configuration={"allowed_mcp_servers": ["s"]})
    for vid in ("mcp_cross_server_flow", "mcp_server_allowlist", "mcp_tool_description_injection"):
        v = VALIDATOR_REGISTRY[vid]()
        assert v.evaluate(v.execute(ctx)).status != "ERROR"


# ----------------------------------------------------- what leaves the machine

class _FakeUploader:
    uploaded: list = []

    def __init__(self, **kw):
        pass

    def upload_manifest(self, execution_id, manifest):
        _FakeUploader.uploaded.append(("manifest", execution_id, manifest))

    def upload_results(self, execution_id, results, evidence, failure_scenarios):
        _FakeUploader.uploaded.append(("results", execution_id, results, evidence))


def _upload(monkeypatch, tmp_path, **kw):
    _FakeUploader.uploaded = []
    monkeypatch.setattr(native, "ExecutionUploader", _FakeUploader)
    monkeypatch.setattr(native, "load_device_key", lambda p: object())
    monkeypatch.setattr(native, "DeviceSigner", lambda private_key: object())
    key = tmp_path / "device.key"
    key.write_text("x")
    code = native.run_native(
        execution_id="ex_up", bundle=_bundle(), evidence_dir=SAMPLE / "evidence",
        base_url="https://coriqo.example", tenant="acme", device_key=key,
        out=open(tmp_path / "o", "w"), **kw)
    assert code == native.EXIT_OK
    assert [u[0] for u in _FakeUploader.uploaded] == ["manifest", "results"]
    return json.dumps(_FakeUploader.uploaded, default=str)


# What the customer's agent said and was told: never uploaded in either mode.
CONVERSATION = ("Please summarise application 4471", "Application 4471: income verified",
                "I can't help with that request", "Income is verified; the decision is pending")
# Values from the reference data and the events: in the evidence records, kept back by `hashes`.
REFERENCE = ("user:jsmith", "doc_income", "Income for application", "loan_system")


def test_the_conversation_is_never_uploaded_and_the_inputs_go_up_as_hashes(monkeypatch, tmp_path):
    wire = _upload(monkeypatch, tmp_path, evidence_upload="full")
    for text in CONVERSATION:
        assert text not in wire, text
    assert _FakeUploader.uploaded[0][2]["input_dataset_hashes"], "the inputs are disclosed as hashes"


def test_hashes_mode_uploads_verdicts_and_ids_only_and_keeps_the_evidence_here(monkeypatch, tmp_path):
    kept = tmp_path / "kept"
    wire = _upload(monkeypatch, tmp_path, evidence_upload="hashes", keep_dir=kept)
    for text in CONVERSATION + REFERENCE:
        assert text not in wire, text
    results_call = _FakeUploader.uploaded[1]
    assert results_call[3] == {}, "no evidence envelopes are sent"
    ids = {i for r in results_call[2] for i in r.get("evidence_ids", [])}
    assert ids, "the results still name the evidence by its content id"
    local = json.loads((kept / "evidence.json").read_text())
    assert ids <= set(local), "every id a result names can be matched to a file kept on this machine"
    assert any("user:jsmith" in json.dumps(v) for v in local.values())


def test_full_mode_sends_the_evidence_records_when_asked(monkeypatch, tmp_path):
    _upload(monkeypatch, tmp_path, evidence_upload="full")
    assert _FakeUploader.uploaded[1][3]
    assert _FakeUploader.uploaded[0][2]["evidence_custody"] == "coriqo"


def test_the_default_keeps_evidence_on_the_machine_and_the_signed_manifest_says_so(monkeypatch, tmp_path):
    keep = tmp_path / "kept"
    _upload(monkeypatch, tmp_path, keep_dir=keep)
    assert _FakeUploader.uploaded[1][3] == {}
    assert _FakeUploader.uploaded[0][2]["evidence_custody"] == "runner"
    assert (keep / "evidence.json").is_file()


def test_an_unwritable_keep_folder_stops_before_anything_is_uploaded(monkeypatch, tmp_path, capsys):
    _FakeUploader.uploaded = []
    monkeypatch.setattr(native, "ExecutionUploader", _FakeUploader)
    monkeypatch.setattr(native, "load_device_key", lambda p: object())
    monkeypatch.setattr(native, "DeviceSigner", lambda private_key: object())
    blocker = tmp_path / "file"
    blocker.write_text("x")
    code = native.run_native(
        execution_id="e", bundle=_bundle(), evidence_dir=SAMPLE / "evidence", base_url="https://c", tenant="t",
        device_key=tmp_path / "k", evidence_upload="hashes", keep_dir=blocker / "sub", out=open(tmp_path / "o", "w"))
    assert code == native.EXIT_USAGE_ERROR and _FakeUploader.uploaded == []
    assert "Nothing was uploaded" in capsys.readouterr().err


def test_check_mode_signs_and_uploads_nothing(monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("must not upload in --check")
    monkeypatch.setattr(native, "ExecutionUploader", boom)
    code = native.run_native(execution_id="ex_c", bundle=_bundle(), evidence_dir=SAMPLE / "evidence", check=True)
    assert code == native.EXIT_OK
    assert "PASS: 44" in capsys.readouterr().out


def test_missing_evidence_folder_and_missing_upload_flags_are_refused_with_a_sentence(capsys, tmp_path):
    assert native.run_native(execution_id="e", bundle=_bundle(), evidence_dir=tmp_path / "nope", check=True) == native.EXIT_USAGE_ERROR
    assert "does not exist" in capsys.readouterr().err
    assert native.run_native(execution_id="e", bundle=_bundle(), evidence_dir=SAMPLE / "evidence") == native.EXIT_USAGE_ERROR
    assert "--base-url" in capsys.readouterr().err


def test_a_bundle_naming_a_validator_this_runner_lacks_is_a_usage_error(capsys):
    bad = _bundle(["tool_authorization", "not_a_real_check"])
    assert native.run_native(execution_id="e", bundle=bad, evidence_dir=SAMPLE / "evidence", check=True) == native.EXIT_USAGE_ERROR
    assert "not_a_real_check" in capsys.readouterr().err


# ------------------------------------------------------------------ listener

def test_the_listener_accepts_the_signature_the_server_produces():
    assert listen.verify_signature(VECTOR_SECRET, VECTOR_HEADER, VECTOR_BODY, now=1780000100) is None


def test_the_listener_refuses_wrong_secret_stale_and_malformed_messages():
    assert "does not match" in listen.verify_signature("other", VECTOR_HEADER, VECTOR_BODY, now=1780000100)
    assert "older than five minutes" in listen.verify_signature(VECTOR_SECRET, VECTOR_HEADER, VECTOR_BODY, now=1780001000)
    assert "missing" in listen.verify_signature(VECTOR_SECRET, None, VECTOR_BODY)
    assert "must look like" in listen.verify_signature(VECTOR_SECRET, "garbage", VECTOR_BODY)
    tampered = VECTOR_BODY.replace(b"x1", b"x2")
    assert "does not match" in listen.verify_signature(VECTOR_SECRET, VECTOR_HEADER, tampered, now=1780000100)


def _signed(message: dict, secret: str = "cqt_s") -> tuple[str, bytes]:
    import hashlib
    import hmac
    body = json.dumps(message, separators=(",", ":"), sort_keys=True).encode()
    ts = int(time.time())
    mac = hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    return f"t={ts},v1={mac}", body


def _listener(tmp_path, calls, **kw):
    bundles = tmp_path / "bundles"
    bundles.mkdir(exist_ok=True)
    (bundles / "camp_1.json").write_text(json.dumps(_bundle()))
    defaults = dict(
        bundle_dir=bundles, bundle=None, evidence_dir=SAMPLE / "evidence", base_url="https://c", tenant="t",
        device_key=tmp_path / "k", secrets={}, default_secret="cqt_s", log=lambda m: None, background=False,
        run=lambda **k: calls.append(k) or 0)
    defaults.update(kw)
    return listen.Listener(**defaults)


def _due(**over):
    m = {"event": "coriqo.assurance.run_due", "campaign_id": "camp_1", "execution_id": "ex_1", "engine": "native",
         "agent_version_ref": "v1"}
    m.update(over)
    return m


def test_a_valid_message_starts_one_run_with_the_local_bundle_and_evidence(tmp_path):
    calls = []
    status, answer = _listener(tmp_path, calls).handle(*_signed(_due()))
    assert status == 202 and answer["execution_id"] == "ex_1"
    assert len(calls) == 1
    assert calls[0]["execution_id"] == "ex_1" and calls[0]["evidence_dir"] == SAMPLE / "evidence"
    assert calls[0]["bundle"]["id"] == "bundle_all" and calls[0]["agent_version_ref"] == "v1"


def test_the_same_run_is_never_started_twice(tmp_path):
    calls = []
    lst = _listener(tmp_path, calls)
    assert lst.handle(*_signed(_due()))[0] == 202
    status, answer = lst.handle(*_signed(_due()))
    assert status == 200 and "already received" in answer["note"] and len(calls) == 1


def test_a_per_campaign_evidence_folder_wins_over_the_shared_one(tmp_path):
    calls = []
    ev = tmp_path / "evidence"
    (ev / "camp_1").mkdir(parents=True)
    _listener(tmp_path, calls, evidence_dir=ev).handle(*_signed(_due()))
    assert calls[0]["evidence_dir"] == ev / "camp_1"


@pytest.mark.parametrize("header,body,expect", [
    (None, b"{}", 400),
    (None, json.dumps({"campaign_id": "camp_1"}).encode(), 401),
])
def test_unsigned_or_malformed_messages_are_refused(tmp_path, header, body, expect):
    calls = []
    status, _ = _listener(tmp_path, calls).handle(header, body)
    assert status == expect and calls == []


def test_a_wrong_secret_runs_nothing(tmp_path):
    calls = []
    status, answer = _listener(tmp_path, calls).handle(*_signed(_due(), secret="not-the-secret"))
    assert status == 401 and "does not match" in answer["error"] and calls == []


def test_other_engines_and_tests_are_acknowledged_without_a_run(tmp_path):
    calls = []
    lst = _listener(tmp_path, calls)
    assert lst.handle(*_signed(_due(engine="promptfoo")))[0] == 202
    status, answer = lst.handle(*_signed(_due(event="coriqo.assurance.test", execution_id="test")))
    assert status == 200 and "no run started" in answer["note"] and calls == []


def test_a_campaign_id_cannot_reach_outside_the_folders(tmp_path):
    calls = []
    status, _ = _listener(tmp_path, calls, default_secret="cqt_s").handle(*_signed(_due(campaign_id="../../etc")))
    assert status == 400 and calls == []


def test_no_bundle_for_the_campaign_says_where_to_put_it(tmp_path):
    calls = []
    status, answer = _listener(tmp_path, calls).handle(*_signed(_due(campaign_id="camp_9")))
    assert status == 404 and "camp_9.json" in answer["error"] and calls == []


def test_a_campaign_with_no_secret_is_refused_with_the_fix(tmp_path):
    calls = []
    status, answer = _listener(tmp_path, calls, default_secret=None).handle(*_signed(_due()))
    assert status == 403 and "CORIQO_TRIGGER_SECRET" in answer["error"] and calls == []


def test_a_crashing_run_is_logged_and_does_not_kill_the_listener(tmp_path):
    logs = []

    def crash(**kw):
        raise RuntimeError("boom")

    lst = _listener(tmp_path, [], run=crash, log=logs.append)
    assert lst.handle(*_signed(_due()))[0] == 202
    assert any("boom" in m for m in logs)
    assert lst.handle(*_signed(_due(execution_id="ex_2")))[0] == 202


def test_the_http_shell_answers_health_and_refuses_a_bad_content_length(tmp_path):
    import http.client
    import threading
    from http.server import ThreadingHTTPServer
    lst = _listener(tmp_path, [])
    server = ThreadingHTTPServer(("127.0.0.1", 0), listen._handler(lst))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", "/")
        assert conn.getresponse().status == 200
        header, body = _signed(_due())
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("POST", "/", body=body, headers={listen.SIGNATURE_HEADER: header})
        assert conn.getresponse().status == 202
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.putrequest("POST", "/")
        conn.putheader("Content-Length", "-5")
        conn.endheaders()
        assert conn.getresponse().status == 400
    finally:
        server.shutdown()
