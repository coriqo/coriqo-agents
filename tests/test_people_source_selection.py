"""`runner native --people-source entra|okta|google|csv`: how the runner picks the reader and hands it the
non-secret settings. The readers themselves are replaced here; their own tests are test_people_reader_*.py."""
from __future__ import annotations

import json

import pytest

from coriqo_agents.runner import native
from coriqo_agents.runner.people import READERS, SnapshotReadError
from coriqo_agents.runner.people.snapshot import FORMAT, FORMAT_VERSION

SNAPSHOT = {"format": FORMAT, "format_version": FORMAT_VERSION, "as_of": "2026-11-12", "source": "okta",
            "people": [{"email": "a@example.test"}]}


@pytest.fixture
def seen(monkeypatch):
    calls = []

    def fake(source, **_):
        calls.append(source)
        return SNAPSHOT
    monkeypatch.setitem(READERS, "okta", fake)
    return calls


def test_the_flag_selects_a_live_reader_with_the_settings_file(tmp_path, seen):
    (tmp_path / "people_source.json").write_text(json.dumps({"domain": "example.okta.com", "limits": {"max_pages": 3}}))
    _, _, inputs = native.load_evidence(tmp_path, "okta")
    assert inputs["people_snapshot"] == SNAPSHOT
    assert seen == [{"domain": "example.okta.com", "limits": {"max_pages": 3}, "reader": "okta"}]


def test_the_settings_file_alone_can_name_the_reader(tmp_path, seen):
    (tmp_path / "people_source.json").write_text(json.dumps({"reader": "okta", "domain": "example.okta.com"}))
    assert native.load_evidence(tmp_path)[2]["people_snapshot"] == SNAPSHOT and len(seen) == 1


def test_no_flag_and_no_settings_leave_csv_behaviour_alone(tmp_path, seen):
    assert "people_snapshot" not in native.load_evidence(tmp_path)[2] and seen == []
    (tmp_path / "people_snapshot.json").write_text(json.dumps(SNAPSHOT))
    assert native.load_evidence(tmp_path, "csv")[2]["people_snapshot"] == SNAPSHOT and seen == []


def test_an_unknown_source_is_refused_naming_the_choices(tmp_path):
    with pytest.raises(native.NativeUsageError, match="csv, entra, okta, google"):
        native.load_evidence(tmp_path, "workday")


def test_a_reader_failure_becomes_a_usage_error_with_the_fix(tmp_path, monkeypatch):
    def refuse(source, **_):
        raise SnapshotReadError(["okta: the API token could not be read. Set CORIQO_OKTA_API_TOKEN."])
    monkeypatch.setitem(READERS, "okta", refuse)
    with pytest.raises(native.NativeUsageError, match=r"(?s)the okta people source could not be read.*CORIQO_OKTA_API_TOKEN"):
        native.load_evidence(tmp_path, "okta")


def test_the_flag_is_on_the_command_line():
    parser = native.build_parser()
    args = parser.parse_args(["--execution", "e", "--bundle", "b", "--evidence-dir", "d", "--people-source", "google"])
    assert args.people_source == "google"
    with pytest.raises(SystemExit):
        parser.parse_args(["--execution", "e", "--bundle", "b", "--evidence-dir", "d", "--people-source", "workday"])
