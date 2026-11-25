"""The coriqo-people-snapshot format: what makes a snapshot valid, what a check says is missing,
and that the published JSON Schema is the one the code describes."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from coriqo_agents.runner.people import snapshot as ps

SPEC = Path(__file__).resolve().parents[3] / "docs" / "specs" / "coriqo-people-snapshot-1.schema.json"


def _good() -> dict:
    return {
        "format": ps.FORMAT, "format_version": 1, "as_of": "2026-11-12", "source": "test",
        "people": [{"email": "a@example.test", "start_date": "2026-01-05", "end_date": None, "in_scope": True,
                    "roles": ["analyst"]}],
        "access_grants": [{"email": "a@example.test", "system": "ledger", "granted_at": "2026-01-05", "revoked_at": None}],
        "training": [{"email": "a@example.test", "course": "Security awareness", "due_at": "2026-06-30",
                      "completed_at": "2026-06-01"}],
    }


def test_a_good_snapshot_has_no_problems():
    assert ps.validate_snapshot(_good()) == []


@pytest.mark.skipif(not SPEC.exists(), reason="the published schema lives in the Coriqo repository, not in the standalone package")
def test_the_published_schema_is_the_one_the_code_describes():
    assert json.loads(SPEC.read_text()) == ps.json_schema(), (
        "regenerate docs/specs/coriqo-people-snapshot-1.schema.json from coriqo_agents.runner.people.snapshot.json_schema()")


@pytest.mark.parametrize("mutate, path, text", [
    (lambda s: s.pop("as_of"), "as_of", "is missing"),
    (lambda s: s.update(as_of="12/11/2026"), "as_of", "not a date"),
    (lambda s: s.update(format_version=2), "format_version", "must be 1"),
    (lambda s: s.update(format="other"), "format", "coriqo-people-snapshot"),
    (lambda s: s["people"][0].pop("email"), "people[0].email", "required and missing"),
    (lambda s: s["people"][0].update(email=None), "people[0].email", "must have a value"),
    (lambda s: s["people"][0].update(start_date="05/01/2026"), "people[0].start_date", "YYYY-MM-DD"),
    (lambda s: s["people"][0].update(in_scope="yes"), "people[0].in_scope", "boolean"),
    (lambda s: s["people"][0].update(status="gone"), "people[0].status", "active, leaver, on_leave"),
    (lambda s: s["people"][0].update(in_scope=None), "people[0].in_scope", "cannot be null"),
    (lambda s: s.update(people={"a": 1}), "people", "list of records"),
    (lambda s: s["access_grants"].append("x"), "access_grants[1]", "object"),
    (lambda s: s["training"][0].pop("course"), "training[0].course", "required and missing"),
])
def test_each_way_to_break_the_format_names_the_field(mutate, path, text):
    snapshot = _good()
    mutate(snapshot)
    problems = ps.validate_snapshot(snapshot)
    assert any(p["path"] == path and text in p["problem"] for p in problems), problems


def test_a_snapshot_that_is_not_an_object_is_refused():
    assert ps.validate_snapshot([])[0]["problem"].startswith("the snapshot must be")


def test_dates_accept_a_date_or_an_iso_date_time_and_nothing_else():
    assert str(ps.parse_date("2026-11-12")) == "2026-11-12"
    assert str(ps.parse_date("2026-11-12T08:30:00Z")) == "2026-11-12"
    for bad in ("2026-13-01", "12/11/2026", "2026-11-1", "", None, 20261112, "2026-11-12x"):
        assert ps.parse_date(bad) is None, bad


def test_the_snapshot_hash_ignores_key_order_and_changes_with_content():
    a = _good()
    b = json.loads(json.dumps(a)[::1])
    b = dict(reversed(list(b.items())))
    assert ps.snapshot_hash(a) == ps.snapshot_hash(b)
    c = copy.deepcopy(a)
    c["people"][0]["email"] = "b@example.test"
    assert ps.snapshot_hash(a) != ps.snapshot_hash(c)
    assert ps.snapshot_hash(a).startswith("sha256:")


# ---- what a check says is missing

NEEDS = [("snapshot", "as_of"), ("people", "end_date"), ("access_grants", "revoked_at")]


def test_nothing_is_missing_when_nullable_fields_are_present_and_null():
    assert ps.missing_for_check(_good(), NEEDS) == []


def test_a_field_absent_from_every_record_is_named_with_its_collection():
    snapshot = _good()
    snapshot["people"][0].pop("end_date")
    assert ps.missing_for_check(snapshot, NEEDS) == ["people[].end_date is absent from every record (first at row 1)"]


def test_a_field_absent_from_some_records_says_how_many():
    snapshot = _good()
    snapshot["people"].append({"email": "b@example.test"})
    assert ps.missing_for_check(snapshot, NEEDS) == ["people[].end_date is absent from 1 of 2 records (first at row 2)"]


def test_a_collection_that_is_not_in_the_snapshot_or_is_empty_is_named():
    snapshot = _good()
    del snapshot["access_grants"]
    snapshot["people"] = []
    got = ps.missing_for_check(snapshot, NEEDS)
    assert "people is empty, so people[].end_date cannot be read" in got
    assert "access_grants is not in the snapshot, so access_grants[].revoked_at cannot be read" in got


def test_a_field_that_must_have_a_value_rejects_null_but_a_nullable_one_does_not():
    snapshot = _good()
    snapshot["access_grants"][0]["granted_at"] = None
    assert ps.missing_for_check(snapshot, [("access_grants", "granted_at")]) == []
    assert ps.missing_for_check(snapshot, [("access_grants", "granted_at!")]) == [
        "access_grants[].granted_at has no value in 1 of 1 records (first at row 1)"]


def test_a_wrong_as_of_or_a_bad_date_value_is_reported():
    snapshot = _good()
    snapshot["as_of"] = "soon"
    snapshot["people"][0]["end_date"] = "31/12/2026"
    got = ps.missing_for_check(snapshot, NEEDS)
    assert "as_of 'soon' is not a date; use YYYY-MM-DD" in got
    assert "people[].end_date is not a valid date in 1 records (first at row 1)" in got


def test_a_snapshot_that_is_not_an_object_is_named_by_the_missing_report():
    assert ps.missing_for_check(None, NEEDS) == ["the people snapshot is not a JSON object"]
