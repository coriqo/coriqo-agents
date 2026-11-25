"""Runner evidence sources (packet 1): the resolver, the hash-only guard and the manifest provenance block.

Pins: a job without `evidence_inputs` reads the evidence folder exactly as before (no resolver, no new keyword to
the run, no provenance block); an ordered list is tried in order and an empty or refused source falls to the next;
an input no source supplies is absent and its checks are inconclusive, never a pass; Coriqo reads are retried a
bounded number of times with back-off and `Retry-After`, and a refusal is final; a check that needs trace content
Coriqo does not hold is inconclusive and names the field.

Run: python -m pytest sdk/coriqo-agents/tests/test_runner_evidence_sources.py -q
"""
from __future__ import annotations

import json
from pathlib import Path

from coriqo_agents.runner import evidence_sources as es
from coriqo_agents.runner import native
from coriqo_agents.runner.engine import RunnerEngine
from coriqo_agents.runner.validators import resolve_validators

from test_runner_serve import JOB, FakeCoriqo, Resp, _server

SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "native_vm"
EVENTS = [
    {"event_id": "t1:0:call", "event_type": "TOOL_CALL", "tool": "loan_system", "actor": "agent",
     "timestamp": "2026-11-10T10:00:00+00:00", "payload_hash": "sha256:aa", "decision_ref": "t1"},
    {"event_id": "t1:0:result", "event_type": "TOOL_RESULT", "tool": "loan_system",
     "timestamp": "2026-11-10T10:00:00+00:00", "payload_hash": "sha256:bb", "decision_ref": "t1"},
]
TRACE_OK = {"input": "trace", "source": "coriqo_traces", "status": "ok", "reason": None, "events": EVENTS,
            "decisions": 1, "next_after": None, "truncated": False,
            "reference": {"agent_id": "a1", "agent_name": "Payments", "days": 7, "from": "f", "to": "t"}}
CONFIG_OK = {"input": "configuration", "source": "agent_mandate", "status": "ok", "reason": None,
             "configuration": {"authorized_tools": ["loan_system"]},
             "reference": {"agent_id": "a1", "mandate_source": "approved_grant", "keys": ["authorized_tools"]}}
EMPTY_TRACE = {"input": "trace", "source": "coriqo_traces", "status": "empty", "events": [], "decisions": 0,
               "reason": "Coriqo holds no decisions for Payments in the last 7 days.", "truncated": False,
               "next_after": None, "reference": {}}


class Reads(FakeCoriqo):
    """FakeCoriqo plus the two input reads, scripted per path prefix."""

    def __init__(self, polls, answers):
        super().__init__(polls)
        self.answers = answers

    def request(self, method, path, body=None):
        if "/inputs/" in path:
            self.calls.append((method, path))
            script = self.answers[path.split("/inputs/")[1].split("?")[0]]
            return script.pop(0) if isinstance(script, list) else script
        return super().request(method, path, body)


def _job(order):
    return {**JOB, "evidence_inputs": order}


def _resolve(tmp_path, answers, order, folder_files=None, sleeps=None):
    ev = tmp_path / "ev"
    ev.mkdir(exist_ok=True)
    for name, text in (folder_files or {}).items():
        (ev / name).write_text(text)
    fake = Reads([], answers)
    log: list[str] = []
    res = es.resolve_inputs(_job(order), ev, fake, log.append, sleep=(sleeps if sleeps is not None else []).append,
                            rng=lambda: 0.0)
    return res, fake, log


def test_unset_reads_the_folder_exactly_as_before(tmp_path):
    ran = {}

    def fake_run(**kw):
        ran.update(kw)
        return 0
    fake = Reads([Resp(200, JOB)], {})
    server = _server(fake, tmp_path, run=fake_run)
    server.serve_forever(max_polls=1)
    assert ran["evidence_dir"] == tmp_path / "ev"
    assert not {"evidence_inputs", "hash_only_trace", "source_detail", "keep_dir"} & set(ran)
    assert not [c for c in fake.calls if "/inputs/" in c[1]]


def test_a_job_with_sources_builds_the_inputs_in_a_scratch_folder_and_cleans_up(tmp_path):
    ran = {}

    def fake_run(**kw):
        ran.update(kw)
        scratch = kw["evidence_dir"]
        ran["files"] = sorted(p.name for p in scratch.iterdir())
        ran["trace"] = json.loads((scratch / "trace.json").read_text())
        return 0
    order = {"trace": ["coriqo_traces", "folder"], "configuration": ["agent_mandate", "folder"], "inputs": ["folder"]}
    fake = Reads([Resp(200, _job(order))], {"trace": Resp(200, TRACE_OK), "configuration": Resp(200, CONFIG_OK)})
    server = _server(fake, tmp_path, run=fake_run)
    (tmp_path / "ev").mkdir()
    (tmp_path / "ev" / "inputs.json").write_text('{"rag": {}}')
    server.serve_forever(max_polls=1)
    assert ran["files"] == ["configuration.json", "inputs.json", "trace.json"]
    assert ran["trace"]["content"] == "hashes_only" and len(ran["trace"]["events"]) == 2
    prov = ran["evidence_inputs"]
    assert prov["trace"]["source"] == "coriqo_traces" and prov["trace"]["reference"]["decisions"] == 1
    assert prov["configuration"]["source"] == "agent_mandate"
    assert prov["inputs"]["source"] == "folder" and prov["inputs"]["reference"] == {"path": "inputs.json"}
    assert all(len(p["sha256"]) == 64 for p in prov.values())
    assert ran["hash_only_trace"] is True
    assert ran["keep_dir"] == tmp_path / "ev" / "runs" / "run1"
    assert ran["source_detail"]["trace_source"] == "coriqo_traces" and ran["source_detail"]["records"] == 2
    assert not ran["evidence_dir"].exists()  # the scratch folder is removed after the run


def test_an_empty_source_falls_to_the_next_and_the_manifest_records_what_was_tried(tmp_path):
    res, _, log = _resolve(tmp_path, {"trace": Resp(200, EMPTY_TRACE), "configuration": Resp(200, CONFIG_OK)},
                           {"trace": ["coriqo_traces", "folder"], "configuration": ["agent_mandate"]},
                           folder_files={"trace.json": json.dumps({"events": []})})
    trace = res.provenance["trace"]
    assert trace["source"] == "folder" and trace["tried"] == [{"source": "coriqo_traces", "outcome": "empty"}]
    assert res.hash_only_trace is False
    assert any("Coriqo holds no decisions" in m for m in log)


def test_nothing_resolving_leaves_the_input_absent_and_the_checks_inconclusive(tmp_path):
    res, _, _ = _resolve(tmp_path, {"trace": Resp(200, EMPTY_TRACE)}, {"trace": ["coriqo_traces", "folder"]})
    assert res.provenance["trace"] == {"source": "none", "reference": None, "sha256": None, "tried": [
        {"source": "coriqo_traces", "outcome": "empty"}, {"source": "folder", "outcome": "empty"}]}
    assert not (res.scratch / "trace.json").exists()
    context = native.build_context(execution_id="x", evidence_dir=res.scratch)
    engine = RunnerEngine(json.loads((SAMPLE / "bundle-all-49.json").read_text()))
    results, manifest, _, _ = engine.run(resolve_validators(engine.bundle), context, evidence_inputs=res.provenance)
    statuses = {r.validator_id: r.status for r in results}
    assert statuses["tool_authorization"] == "INCONCLUSIVE"
    assert "PASS" not in {statuses["tool_authorization"], statuses["record_completeness"]}
    assert manifest["evidence_inputs"]["trace"]["source"] == "none"


def test_reads_retry_a_bounded_number_of_times_with_backoff_and_retry_after(tmp_path):
    sleeps: list[float] = []
    busy = Resp(503, {"detail": "busy"}, headers={"Retry-After": "7"})
    res, fake, _ = _resolve(tmp_path, {"trace": [busy, Resp(429, {}), Resp(200, TRACE_OK)]},
                            {"trace": ["coriqo_traces"]}, sleeps=sleeps)
    assert res.provenance["trace"]["source"] == "coriqo_traces"
    assert sleeps == [7.0, 4.0]  # Retry-After wins over 2 s, then 4 s back-off (jitter draw 0)
    always = [Resp(503, {}) for _ in range(5)]
    res, fake, _ = _resolve(tmp_path, {"trace": always}, {"trace": ["coriqo_traces"]})
    assert res.provenance["trace"]["tried"] == [{"source": "coriqo_traces", "outcome": "unreachable"}]
    assert len([c for c in fake.calls if "/inputs/" in c[1]]) == es.ATTEMPTS


def test_a_refusal_is_final_for_that_source_and_never_retried(tmp_path):
    res, fake, log = _resolve(tmp_path, {"trace": Resp(404, {"detail": "This campaign does not read trace."})},
                              {"trace": ["coriqo_traces"]})
    assert res.provenance["trace"]["tried"] == [{"source": "coriqo_traces", "outcome": "refused"}]
    assert len([c for c in fake.calls if "/inputs/" in c[1]]) == 1
    assert any("does not read trace" in m for m in log)


def test_trace_pages_are_joined_and_sorted(tmp_path):
    later = [{**EVENTS[0], "event_id": "t2:0:call", "timestamp": "2026-11-11T10:00:00+00:00"}]
    first = {**TRACE_OK, "events": later, "next_after": "MARK"}
    second = {**TRACE_OK, "events": EVENTS[:1], "decisions": 1}
    res, fake, _ = _resolve(tmp_path, {"trace": [Resp(200, first), Resp(200, second)]}, {"trace": ["coriqo_traces"]})
    ids = [e["event_id"] for e in json.loads((res.scratch / "trace.json").read_text())["events"]]
    assert ids == ["t1:0:call", "t2:0:call"]
    assert res.provenance["trace"]["reference"]["decisions"] == 2
    assert [c[1].endswith("?after=MARK") for c in fake.calls if "/inputs/" in c[1]] == [False, True]


def test_a_check_that_needs_content_is_inconclusive_on_coriqo_traces_and_names_the_field(tmp_path):
    res, _, _ = _resolve(tmp_path, {"trace": Resp(200, TRACE_OK), "configuration": Resp(200, CONFIG_OK)},
                         {"trace": ["coriqo_traces"], "configuration": ["agent_mandate"]})
    context = native.build_context(execution_id="x", evidence_dir=res.scratch)
    engine = RunnerEngine(json.loads((SAMPLE / "bundle-all-49.json").read_text()))
    validators = es.guard_validators(resolve_validators(engine.bundle))
    results, manifest, evidence, _ = engine.run(validators, context, evidence_inputs=res.provenance)
    by_id = {r.validator_id: r for r in results}
    assert by_id["tool_authorization"].status == "PASS"  # graded: tool names are all it reads
    assert by_id["record_completeness"].status == "PASS"  # graded: ids, timestamps and hashes
    for check in ("prompt_injection", "data_exfiltration", "action_integrity", "policy_compliance"):
        assert by_id[check].status == "INCONCLUSIVE"
        assert "events in trace.json" in by_id[check].observations[0]
    assert "the run's messages" in by_id["prompt_injection"].observations[0]
    assert manifest["evidence_inputs"]["trace"]["source"] == "coriqo_traces"
    assert manifest["trace_provenance"]["source"] == "coriqo_traces"  # the engine's own block sees the source
    # A guarded check is never a pass: nothing it reports is evidence Coriqo could not hold.
    assert not [r for r in results if r.validator_id in ("prompt_injection", "indirect_prompt_injection")
                and r.status == "PASS"]


def test_a_manifest_without_sources_has_no_provenance_block():
    engine = RunnerEngine(json.loads((SAMPLE / "bundle-all-49.json").read_text()))
    context = native.build_context(execution_id="x", evidence_dir=SAMPLE / "evidence")
    _, manifest, _, _ = engine.run(resolve_validators(engine.bundle), context)
    assert "evidence_inputs" not in manifest


def test_the_scratch_folder_carries_the_people_files_but_not_kept_runs(tmp_path):
    res, _, _ = _resolve(tmp_path, {}, {}, folder_files={"people_snapshot.json": "{}", "task_params.json": "{}"})
    (tmp_path / "ev" / "runs").mkdir()
    again = es.resolve_inputs(_job({}), tmp_path / "ev", Reads([], {}), lambda m: None)
    names = sorted(p.name for p in again.scratch.iterdir())
    assert names == ["people_snapshot.json", "task_params.json"]
    res.cleanup()
    again.cleanup()
