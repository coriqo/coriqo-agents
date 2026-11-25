"""The people checks over a snapshot: each returns pass, fail and inconclusive where it should, the
boundary days fall on the right side, the demo folder gives its expected verdicts, and the catalogue
says truthfully what each check needs."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from coriqo_agents.runner import capabilities, native
from coriqo_agents.runner import validator_catalogue as vc
from coriqo_agents.runner.contract import ValidatorContext
from coriqo_agents.runner.engine import RunnerEngine
from coriqo_agents.runner.people import NOT_BUILT, PEOPLE_CATALOGUE, PEOPLE_REGISTRY, snapshot_hash
from coriqo_agents.runner.people.checks import JoinerLeaverCheck, TrainingCompletionCheck, params_hash
from coriqo_agents.runner.validators import VALIDATOR_REGISTRY, resolve_validators

SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "people_snapshot"
EXPECTED = json.loads((SAMPLE / "expected_verdicts.json").read_text())
JL, TC = "people.joiner_leaver", "people.training_completion"


def _snapshot(**over) -> dict:
    snapshot = {
        "format": "coriqo-people-snapshot", "format_version": 1, "as_of": "2026-11-12",
        "people": [
            {"email": "leaver@example.test", "start_date": "2022-01-03", "end_date": "2026-10-30"},
            {"email": "joiner@example.test", "start_date": "2026-11-02", "end_date": None},
        ],
        "access_grants": [
            {"email": "leaver@example.test", "system": "ledger", "granted_at": "2022-01-03", "revoked_at": "2026-10-31"},
            {"email": "joiner@example.test", "system": "ledger", "granted_at": "2026-11-02", "revoked_at": None},
        ],
        "training": [
            {"email": "joiner@example.test", "course": "Security awareness", "due_at": "2026-12-02", "completed_at": None},
        ],
    }
    snapshot.update(over)
    return snapshot


def _run(check_cls, snapshot, params=None):
    check = check_cls()
    config = {"task_params": {check.validator_id: params}} if params is not None else {}
    context = ValidatorContext(execution_id="x", agent_model_id="", agent_version_ref=None, environment=None,
                               configuration=config, inputs={} if snapshot is None else {"people_snapshot": snapshot})
    raw = check.execute(context)
    return check.evaluate(raw), check.produce_evidence(raw)


def _grant(snapshot, i, **fields):
    snapshot = copy.deepcopy(snapshot)
    snapshot["access_grants"][i].update(fields)
    return snapshot


# ------------------------------------------------------------------ joiner and leaver

def test_joiner_leaver_passes_when_access_goes_on_the_last_day_of_the_window_and_starts_on_the_start_day():
    result, evidence = _run(JoinerLeaverCheck, _snapshot())
    assert result.status == "PASS" and result.score == 1.0
    assert "2 access grants tested; none broke the rules" in result.observations[0]
    assert [e["type"] for e in evidence] == ["people_snapshot"]


@pytest.mark.parametrize("revoked, status", [
    ("2026-10-30", "PASS"), ("2026-10-31", "PASS"),   # same day and the last day of a 1-day window
    ("2026-11-01", "FAIL"),                            # one day past the window
])
def test_the_leaver_window_boundary(revoked, status):
    result, evidence = _run(JoinerLeaverCheck, _grant(_snapshot(), 0, revoked_at=revoked))
    assert result.status == status
    if status == "FAIL":
        assert [e["kind"] for e in evidence[1:]] == ["removed_late"] and evidence[1]["days_late"] == 1


def test_the_window_is_a_parameter_from_the_task():
    late = _grant(_snapshot(), 0, revoked_at="2026-11-02")
    assert _run(JoinerLeaverCheck, late)[0].status == "FAIL"
    assert _run(JoinerLeaverCheck, late, {"leaver_window_days": 3})[0].status == "PASS"
    assert _run(JoinerLeaverCheck, _grant(_snapshot(), 0, revoked_at="2026-10-30"), {"leaver_window_days": 0})[0].status == "PASS"
    assert _run(JoinerLeaverCheck, _grant(_snapshot(), 0, revoked_at="2026-10-31"), {"leaver_window_days": 0})[0].status == "FAIL"


def test_access_still_active_is_a_failure_only_once_the_window_has_passed():
    active = _grant(_snapshot(), 0, revoked_at=None)
    result, evidence = _run(JoinerLeaverCheck, active)
    assert result.status == "FAIL" and evidence[1]["kind"] == "still_active" and evidence[1]["days_late"] == 12
    # the last day of the window is 2026-10-31: the same grant, looked at that day, is not yet late
    assert _run(JoinerLeaverCheck, {**active, "as_of": "2026-10-31"})[0].status == "PASS"
    assert _run(JoinerLeaverCheck, {**active, "as_of": "2026-11-01"})[0].status == "FAIL"


def test_a_future_end_date_is_not_a_leaver_yet():
    snapshot = _snapshot()
    snapshot["people"][0]["end_date"] = "2026-12-31"
    snapshot["access_grants"][0]["revoked_at"] = None
    assert _run(JoinerLeaverCheck, snapshot)[0].status == "PASS"


@pytest.mark.parametrize("granted, status", [("2026-11-02", "PASS"), ("2026-11-01", "FAIL")])
def test_access_given_before_the_start_date_boundary(granted, status):
    result, evidence = _run(JoinerLeaverCheck, _grant(_snapshot(), 1, granted_at=granted))
    assert result.status == status
    if status == "FAIL":
        assert evidence[1]["kind"] == "given_before_start" and evidence[1]["days_early"] == 1


def test_days_of_early_access_are_a_parameter():
    early = _grant(_snapshot(), 1, granted_at="2026-10-30")
    assert _run(JoinerLeaverCheck, early)[0].status == "FAIL"
    assert _run(JoinerLeaverCheck, early, {"access_before_start_days": 3})[0].status == "PASS"


def test_a_grant_that_matches_no_person_is_an_exception_not_dropped():
    snapshot = _snapshot()
    snapshot["access_grants"].append({"email": "Stranger@example.test", "system": "crm", "granted_at": "2025-01-01", "revoked_at": None})
    result, evidence = _run(JoinerLeaverCheck, snapshot)
    assert result.status == "FAIL" and evidence[1]["kind"] == "no_matching_person"
    assert "1 access grant matching no person in the people list" in result.observations[0]


def test_the_email_join_ignores_case():
    snapshot = _snapshot()
    snapshot["access_grants"][0]["email"] = "LEAVER@Example.test"
    assert _run(JoinerLeaverCheck, snapshot)[0].status == "PASS"


def test_what_crosses_the_wire_has_counts_and_hashes_but_no_person_or_system():
    snapshot = _grant(_snapshot(), 0, revoked_at=None)
    result, evidence = _run(JoinerLeaverCheck, snapshot)
    text = json.dumps(result.to_dict())
    assert "example.test" not in text and "ledger" not in text
    assert snapshot_hash(snapshot)[:19] in text and params_hash(evidence[0]["parameters"])[:19] in text
    assert evidence[1]["email"] == "leaver@example.test"  # the people are in the evidence, which stays on the machine


@pytest.mark.parametrize("drop, field", [
    (("people", 0, "end_date"), "people[].end_date"),
    (("people", 0, "start_date"), "people[].start_date"),
    (("access_grants", 0, "revoked_at"), "access_grants[].revoked_at"),
    (("access_grants", 0, "granted_at"), "access_grants[].granted_at"),
    (("access_grants", 0, "system"), "access_grants[].system"),
])
def test_a_missing_field_is_inconclusive_and_names_it(drop, field):
    snapshot = copy.deepcopy(_snapshot())
    collection, index, key = drop
    snapshot[collection][index].pop(key)
    result, evidence = _run(JoinerLeaverCheck, snapshot)
    assert result.status == "INCONCLUSIVE" and evidence == []
    assert any(o.startswith(field) for o in result.observations), result.observations


def test_no_snapshot_a_missing_collection_and_no_as_of_are_inconclusive():
    assert _run(JoinerLeaverCheck, None)[0].observations[0].startswith("no people snapshot was provided")
    no_grants = _snapshot()
    del no_grants["access_grants"]
    assert "access_grants is not in the snapshot" in _run(JoinerLeaverCheck, no_grants)[0].observations[0]
    no_day = _snapshot()
    del no_day["as_of"]
    assert _run(JoinerLeaverCheck, no_day)[0].status == "INCONCLUSIVE"
    empty = _snapshot(access_grants=[])
    assert _run(JoinerLeaverCheck, empty)[0].status == "INCONCLUSIVE"


# ------------------------------------------------------------------ training completion

def _training(rows, people=None, **over):
    snapshot = _snapshot(training=rows, **over)
    if people is not None:
        snapshot["people"] = people
    return snapshot


def _person(n, **fields):
    return {"email": f"p{n}@example.test", "start_date": "2024-01-02", "end_date": None, **fields}


def _row(n, due="2026-09-30", done="2026-09-01", course="Security awareness"):
    return {"email": f"p{n}@example.test", "course": course, "due_at": due, "completed_at": done}


def test_training_passes_when_everyone_completed_by_the_due_date_including_the_due_date_itself():
    snapshot = _training([_row(1, done="2026-09-30"), _row(2)], [_person(1), _person(2)])
    result, _ = _run(TrainingCompletionCheck, snapshot)
    assert result.status == "PASS" and result.score == 1.0
    assert "2 of 2 required courses were completed on time (100.0%, threshold 100%)" in result.observations[0]


def test_training_fails_for_a_late_completion_an_overdue_course_and_a_person_never_assigned():
    snapshot = _training([_row(1, done="2026-10-01"), _row(2, done=None)], [_person(1), _person(2), _person(3)])
    result, evidence = _run(TrainingCompletionCheck, snapshot)
    assert result.status == "FAIL"
    assert sorted(e["kind"] for e in evidence[1:]) == ["completed_late", "not_assigned", "overdue"]
    assert result.observations[0].startswith("0 of 3 required courses")


def test_a_course_due_today_is_not_overdue_and_one_due_tomorrow_is_not_counted():
    due_today = _training([_row(1, due="2026-11-12", done=None)], [_person(1)])
    result, _ = _run(TrainingCompletionCheck, due_today)
    assert result.status == "NOT_APPLICABLE" and "nothing to test" in result.observations[0]
    due_yesterday = _training([_row(1, due="2026-11-11", done=None)], [_person(1)])
    assert _run(TrainingCompletionCheck, due_yesterday)[0].status == "FAIL"


@pytest.mark.parametrize("threshold, status", [(75, "PASS"), (80, "FAIL"), (100, "FAIL")])
def test_the_threshold_boundary_is_exact(threshold, status):
    rows = [_row(1), _row(2), _row(3), _row(4, done=None)]
    people = [_person(n) for n in (1, 2, 3, 4)]
    result, _ = _run(TrainingCompletionCheck, _training(rows, people), {"completion_threshold_percent": threshold})
    assert result.status == status and result.score == 0.75


def test_leavers_out_of_scope_people_and_new_joiners_are_not_in_the_denominator():
    people = [_person(1), _person(2, status="leaver"), _person(3, in_scope=False),
              _person(4, end_date="2026-10-01"), _person(5, start_date="2026-11-01"), _person(6, start_date="2026-10-13")]
    result, evidence = _run(TrainingCompletionCheck, _training([_row(1)], people))
    # p5 started 11 days ago: inside the 30-day grace. p6 started exactly 30 days ago: the grace has ended.
    assert result.status == "FAIL"
    assert [(e["email"], e["kind"]) for e in evidence[1:]] == [("p6@example.test", "not_assigned")]
    assert result.observations[0].startswith("1 of 2 required courses")


def test_the_new_joiner_grace_is_a_parameter():
    people = [_person(1), _person(2, start_date="2026-10-01")]
    snapshot = _training([_row(1)], people)
    assert _run(TrainingCompletionCheck, snapshot)[1][1]["kind"] == "not_assigned"
    assert _run(TrainingCompletionCheck, snapshot, {"new_joiner_grace_days": 60})[0].status == "PASS"


def test_required_courses_limit_what_is_tested_and_a_missing_course_fails():
    rows = [_row(1), _row(1, course="Phishing basics", due="2026-09-30", done=None)]
    people = [_person(1)]
    assert _run(TrainingCompletionCheck, _training(rows, people), {"required_courses": ["Security awareness"]})[0].status == "PASS"
    result, evidence = _run(TrainingCompletionCheck, _training(rows, people), {"required_courses": ["Security awareness", "Data handling"]})
    assert result.status == "FAIL" and {(e["course"], e["kind"]) for e in evidence[1:]} == {("Data handling", "not_assigned")}


def test_a_person_who_completed_one_of_two_records_for_a_course_counts_as_completed():
    rows = [_row(1, done=None), _row(1, done="2026-09-02")]
    assert _run(TrainingCompletionCheck, _training(rows, [_person(1)]))[0].status == "PASS"


@pytest.mark.parametrize("field", ["due_at", "completed_at", "course", "email"])
def test_training_with_a_missing_field_is_inconclusive_and_names_it(field):
    snapshot = _training([_row(1)], [_person(1)])
    snapshot["training"][0].pop(field)
    result, _ = _run(TrainingCompletionCheck, snapshot)
    assert result.status == "INCONCLUSIVE" and any(o.startswith(f"training[].{field}") for o in result.observations)


def test_training_with_no_due_date_value_is_inconclusive():
    snapshot = _training([_row(1, due=None)], [_person(1)])
    result, _ = _run(TrainingCompletionCheck, snapshot)
    assert result.status == "INCONCLUSIVE" and "training[].due_at has no value" in result.observations[0]


def test_training_without_a_snapshot_or_training_records_is_inconclusive():
    assert _run(TrainingCompletionCheck, None)[0].status == "INCONCLUSIVE"
    snapshot = _snapshot()
    del snapshot["training"]
    assert "training is not in the snapshot" in _run(TrainingCompletionCheck, snapshot)[0].observations[0]


# ------------------------------------------------------------------ parameters

@pytest.mark.parametrize("params, text", [
    ({"leaver_window": 2}, "unknown parameter 'leaver_window'"),
    ({"leaver_window_days": -1}, "parameter 'leaver_window_days' must be a number from 0 to 365"),
    ({"leaver_window_days": "1"}, "must be a number"),
    ({"leaver_window_days": True}, "must be a number"),
])
def test_a_bad_or_misspelt_parameter_is_an_error_not_a_silent_default(params, text):
    result, evidence = _run(JoinerLeaverCheck, _snapshot(), params)
    assert result.status == "ERROR" and text in result.observations[0] and evidence == []


def test_training_parameters_are_checked_too():
    assert _run(TrainingCompletionCheck, _snapshot(), {"completion_threshold_percent": 101})[0].status == "ERROR"
    assert _run(TrainingCompletionCheck, _snapshot(), {"required_courses": []})[0].status == "ERROR"
    assert _run(TrainingCompletionCheck, _snapshot(), {"required_courses": "all"})[0].status == "ERROR"


def test_unset_parameters_reproduce_the_spec_defaults():
    result, evidence = _run(JoinerLeaverCheck, _snapshot())
    assert evidence[0]["parameters"] == {"leaver_window_days": 1, "access_before_start_days": 0}
    _, evidence = _run(TrainingCompletionCheck, _snapshot())
    assert evidence[0]["parameters"] == {"completion_threshold_percent": 100, "required_courses": None, "new_joiner_grace_days": 30}


def test_the_evaluation_is_deterministic():
    for cls in (JoinerLeaverCheck, TrainingCompletionCheck):
        a, ea = _run(cls, _snapshot())
        b, eb = _run(cls, _snapshot())
        assert a.to_dict() == b.to_dict() and ea == eb


# ------------------------------------------------------------------ the demo folder

def _demo(variant: str):
    bundle = json.loads((SAMPLE / "bundle-people.json").read_text())
    context = native.build_context(execution_id="ex_t", evidence_dir=SAMPLE / variant)
    results, manifest, evidence, _ = RunnerEngine(bundle).run(resolve_validators(bundle), context, evidence_custody="runner")
    return results, manifest, evidence


@pytest.mark.parametrize("variant", sorted(EXPECTED))
def test_the_demo_folder_reaches_the_expected_verdicts(variant):
    results, _, _ = _demo(variant)
    assert {r.validator_id: str(r.status) for r in results} == EXPECTED[variant]


def test_the_demo_covers_pass_fail_and_inconclusive_for_each_check():
    for check in (JL, TC):
        assert {EXPECTED[v][check] for v in EXPECTED} == {"PASS", "FAIL", "INCONCLUSIVE"}


def test_the_fail_demo_fails_for_the_planted_reasons():
    results, _, evidence = _demo("evidence-defects")
    kinds = sorted(json.loads(e["raw_json"])["kind"] for e in evidence.values() if e["kind"] == "people_exception")
    assert kinds == ["completed_late", "given_before_start", "no_matching_person", "overdue", "removed_late", "still_active"]


def test_the_incomplete_demo_names_the_columns_to_add():
    results, _, _ = _demo("evidence-incomplete")
    said = {r.validator_id: " ".join(r.observations) for r in results}
    assert "people[].end_date" in said[JL] and "access_grants[].revoked_at" in said[JL]
    assert "training[].due_at" in said[TC]
    table = native.verdict_table(results)
    assert "could not be assessed: people[].end_date is absent from every record" in table


def test_the_manifest_hashes_the_snapshot_and_the_run_is_repeatable():
    _, manifest, _ = _demo("evidence")
    assert "people_snapshot" in json.dumps(manifest)
    again = _demo("evidence")[1]
    assert json.dumps(manifest["input_dataset_hashes"], sort_keys=True) == json.dumps(again["input_dataset_hashes"], sort_keys=True)


def test_a_csv_error_in_the_evidence_folder_is_a_usage_error_naming_the_column(tmp_path):
    (tmp_path / "people").mkdir()
    (tmp_path / "people" / "people.csv").write_text("work_email\nx\n")
    with pytest.raises(native.NativeUsageError, match="people.csv: the column 'email' is missing"):
        native.load_evidence(tmp_path)


def test_a_folder_with_no_people_files_leaves_the_agent_checks_untouched(tmp_path):
    _, configuration, inputs = native.load_evidence(tmp_path)
    assert "people_snapshot" not in inputs and "task_params" not in configuration


# ------------------------------------------------------------------ registry and catalogue

def test_the_people_checks_are_listed_apart_from_the_49():
    assert len(VALIDATOR_REGISTRY) == 49 and len(vc.CATALOGUE) == 49
    assert set(PEOPLE_REGISTRY) == {e["id"] for e in PEOPLE_CATALOGUE} == {JL, TC}
    assert not set(PEOPLE_REGISTRY) & set(VALIDATOR_REGISTRY)
    assert vc.summary()["checks"] == 49


def test_a_bundle_naming_a_people_check_resolves_and_an_unknown_one_still_fails():
    bundle = {"template": {"protocol": {"validators": [{"id": JL}]}}}
    assert [type(v) for v in resolve_validators(bundle)] == [JoinerLeaverCheck]
    with pytest.raises(KeyError, match="no registered implementation"):
        resolve_validators({"template": {"protocol": {"validators": [{"id": "people.nope"}]}}})


def test_every_catalogue_entry_is_well_formed():
    for e in PEOPLE_CATALOGUE:
        assert e["family"] == "people" and e["needs"] and e["from_trace_alone"] is False
        for n in e["needs"]:
            assert n["file"] == "people_snapshot.json" and n["path"] and n["holds"] and "example" in n
            assert n["if_missing"] == "INCONCLUSIVE"
        text = " ".join([e["name"], e["tests"]] + [n["holds"] for n in e["needs"]])
        assert "—" not in text and " - " not in text and "_" not in text


@pytest.mark.parametrize("check_cls", [JoinerLeaverCheck, TrainingCompletionCheck])
def test_removing_each_declared_need_makes_the_check_inconclusive_and_the_full_snapshot_does_not(check_cls):
    """The catalogue's needs are the check's needs: it is assessable with all of them and not with any one gone."""
    entry = vc.PEOPLE_BY_ID[check_cls.validator_id]
    snapshot = _snapshot(training=[_row(1)], people=[_person(1)])
    snapshot["people"] = [_person(1, start_date="2026-01-05")]
    snapshot["access_grants"] = [{"email": "p1@example.test", "system": "ledger", "granted_at": "2026-01-05", "revoked_at": None}]
    assert _run(check_cls, snapshot)[0].status != "INCONCLUSIVE"
    for need in entry["needs"]:
        broken = copy.deepcopy(snapshot)
        if need["path"] == "as_of":
            del broken["as_of"]
        else:
            collection, field = need["path"].split("[].")
            for record in broken[collection]:
                record.pop(field)
        assert _run(check_cls, broken)[0].status == "INCONCLUSIVE", need["path"]


def test_the_capability_report_and_the_verdict_table_carry_the_people_needs():
    block = capabilities.report()
    assert block["people_checks"] == [JL, TC]
    needs = block["validator_needs"][JL]
    assert {"people[].end_date", "access_grants[].revoked_at"} <= {n["path"] for n in needs}
    assert all(set(n) == {"file", "path", "holds", "if_missing"} for n in needs)
    assert vc.describe_needs(TC).startswith("needs as_of in people_snapshot.json")
    assert vc.catalogue_hash() == capabilities.report()["validator_catalogue_hash"]


def test_pii_scan_is_listed_as_not_built_with_the_reason():
    assert "pii.scan" in NOT_BUILT and "does not say" in NOT_BUILT["pii.scan"]
    assert "pii.scan" not in PEOPLE_REGISTRY
