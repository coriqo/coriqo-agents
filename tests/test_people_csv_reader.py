"""The CSV reader: CSV exports in a folder become a snapshot on this machine, and every
problem names the file, row and column to fix."""
from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from coriqo_agents.runner.people import SnapshotReadError, read_csv_folder, read_snapshot, validate_snapshot

PEOPLE = "email,start_date,end_date,in_scope,roles\nAda.Okafor@Example.test,2026-01-05,,true,analyst;approver\n"
GRANTS = "email,system,granted_at,revoked_at\nada.okafor@example.test,ledger,2026-01-05,\n"


def _folder(tmp_path: Path, **files: str) -> Path:
    for name, text in files.items():
        (tmp_path / f"{name}.csv").write_text(text, encoding="utf-8")
    return tmp_path


def test_csv_exports_become_a_valid_snapshot(tmp_path):
    (tmp_path / "snapshot.json").write_text(json.dumps({"as_of": "2026-11-12", "source": "hr export"}))
    snapshot = read_csv_folder(_folder(tmp_path, people=PEOPLE, access_grants=GRANTS))
    assert validate_snapshot(snapshot) == []
    assert snapshot["as_of"] == "2026-11-12" and snapshot["source"] == "hr export"
    person = snapshot["people"][0]
    assert person["email"] == "ada.okafor@example.test"  # lowercased: the join key
    assert person["end_date"] is None  # an empty cell in a nullable column says "no value"
    assert person["in_scope"] is True and person["roles"] == ["analyst", "approver"]
    assert snapshot["access_grants"][0]["revoked_at"] is None
    assert "training" not in snapshot  # a file that was not supplied is not an empty collection


def test_it_opens_no_network_connection(tmp_path, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("the reader touched the network")
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    read_csv_folder(_folder(tmp_path, people=PEOPLE), as_of="2026-11-12")


def test_the_reader_is_deterministic_for_a_given_as_of(tmp_path):
    folder = _folder(tmp_path, people=PEOPLE, access_grants=GRANTS)
    assert read_csv_folder(folder, as_of="2026-11-12") == read_csv_folder(folder, as_of="2026-11-12")


def test_without_an_as_of_it_uses_today_and_says_so(tmp_path):
    snapshot = read_csv_folder(_folder(tmp_path, people=PEOPLE))
    assert any("as_of was not given" in n for n in snapshot["reader_notes"])


def test_headers_match_without_regard_to_case_spaces_hyphens_or_a_byte_order_mark(tmp_path):
    text = "﻿Email,Start Date,End-Date\nada@example.test,2026-01-05,2026-10-30\n"
    snapshot = read_csv_folder(_folder(tmp_path, people=text), as_of="2026-11-12")
    assert snapshot["people"][0]["end_date"] == "2026-10-30"


def test_a_missing_required_column_is_named_with_a_suggestion(tmp_path):
    with pytest.raises(SnapshotReadError) as err:
        read_csv_folder(_folder(tmp_path, people="work_email,start_date\nada@example.test,2026-01-05\n"), as_of="2026-11-12")
    assert "people.csv: the column 'email' is missing" in str(err.value)
    assert "rename it to 'email'" in str(err.value)


def test_a_bad_date_names_the_file_row_and_column(tmp_path):
    text = "email,end_date\nada@example.test,\nbo@example.test,31/12/2026\n"
    with pytest.raises(SnapshotReadError) as err:
        read_csv_folder(_folder(tmp_path, people=text), as_of="2026-11-12")
    assert "people.csv row 3, column 'end_date': '31/12/2026' is not a date. Write it as YYYY-MM-DD" in str(err.value)


def test_a_bad_yes_no_and_a_blank_required_cell_name_their_column(tmp_path):
    text = "email,in_scope\nada@example.test,maybe\n,true\n"
    with pytest.raises(SnapshotReadError) as err:
        read_csv_folder(_folder(tmp_path, people=text), as_of="2026-11-12")
    assert "people.csv row 2, column 'in_scope': 'maybe' is not yes or no" in str(err.value)
    assert "people.csv row 3, column 'email': a value is required" in str(err.value)


def test_every_problem_is_listed_not_just_the_first(tmp_path):
    folder = _folder(tmp_path, people="work_email\nx\n", training="email\nx@example.test\n")
    with pytest.raises(SnapshotReadError) as err:
        read_csv_folder(folder, as_of="2026-11-12")
    assert len(err.value.problems) >= 2
    assert "people.csv" in str(err.value) and "training.csv: the column 'course' is missing" in str(err.value)


def test_an_unknown_column_is_ignored_but_listed_with_a_suggestion(tmp_path):
    snapshot = read_csv_folder(_folder(tmp_path, access_grants="email,system,revoked\nada@example.test,ledger,2026-01-01\n"),
                               as_of="2026-11-12")
    assert "revoked_at" not in snapshot["access_grants"][0]  # absent, so a check will say INCONCLUSIVE
    assert any("column 'revoked' is not part of the format and was ignored (did you mean 'revoked_at'?)" in n
               for n in snapshot["reader_notes"])


def test_a_stray_csv_file_is_listed_with_a_suggestion(tmp_path):
    snapshot = read_csv_folder(_folder(tmp_path, people=PEOPLE, trainings="email,course\nx,y\n"), as_of="2026-11-12")
    assert any("trainings.csv was not read (did you mean training.csv?)" in n for n in snapshot["reader_notes"])


def test_an_empty_folder_a_missing_folder_and_an_empty_file_say_what_to_do(tmp_path):
    with pytest.raises(SnapshotReadError, match="has no people.csv"):
        read_csv_folder(tmp_path, as_of="2026-11-12")
    with pytest.raises(SnapshotReadError, match="is not a folder"):
        read_csv_folder(tmp_path / "nope")
    with pytest.raises(SnapshotReadError, match="people.csv is empty"):
        read_csv_folder(_folder(tmp_path, people=""), as_of="2026-11-12")


def test_a_bad_as_of_is_named(tmp_path):
    (tmp_path / "snapshot.json").write_text(json.dumps({"as_of": "yesterday"}))
    with pytest.raises(SnapshotReadError, match="as_of 'yesterday' is not a date"):
        read_csv_folder(_folder(tmp_path, people=PEOPLE))


def test_read_snapshot_takes_a_folder_or_a_json_file_and_nothing_else(tmp_path):
    (tmp_path / "csv").mkdir()
    folder = _folder(tmp_path / "csv", people=PEOPLE)
    assert read_snapshot(folder, as_of="2026-11-12")["people"]
    path = tmp_path / "s.json"
    path.write_text(json.dumps(read_snapshot(folder, as_of="2026-11-12")))
    assert read_snapshot(path)["people"][0]["email"] == "ada.okafor@example.test"
    path.write_text(json.dumps({"format": "coriqo-people-snapshot", "format_version": 1}))
    with pytest.raises(SnapshotReadError, match="as_of: is missing"):
        read_snapshot(path)
    path.write_text("{not json")
    with pytest.raises(SnapshotReadError, match="could not be read as JSON"):
        read_snapshot(path)
    with pytest.raises(SnapshotReadError, match="neither a folder"):
        read_snapshot(tmp_path / "x.txt")
