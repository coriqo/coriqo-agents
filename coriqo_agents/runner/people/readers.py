"""Readers that turn a source into a `coriqo-people-snapshot`, on this machine.

The contract every reader meets:

    read_snapshot(source) -> snapshot

`source` is a folder of CSV exports or a snapshot JSON file. A reader reads local
files, opens no network connection and raises `SnapshotReadError` with one
sentence per problem, each naming the file, the row and the column to fix. A
reader for a system of record (Entra ID, Okta, Google Workspace) is a function
registered in `READERS`; no check changes. Those three take a mapping of non-secret
settings instead of a path, read over the network with the customer's own
credentials from the environment, and are described in `_remote.py`.

CSV folder layout, one file per collection, every file optional:

    people.csv  access_grants.csv  accounts.csv  training.csv  policy_acknowledgements.csv
    snapshot.json   optional: {"as_of": "2026-11-12", "source": "csv"}

Column names are the field names of `snapshot.COLLECTIONS`, matched without regard
to case, spaces or hyphens. A column the format does not know is listed in the
snapshot's `reader_notes`, never dropped without saying so. A column that is
absent leaves the field out of every record, so a check that needs it says
INCONCLUSIVE naming it. An empty cell in a nullable column is `null`: the source
says there is no value. Lists (roles, groups) are separated by semicolons.
When `snapshot.json` gives no `as_of`, the reader uses today's date and says so
in `reader_notes`; a reproducible run names the day.
"""
from __future__ import annotations

import csv
import difflib
import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Callable, Mapping

from .errors import MAX_ERRORS, SnapshotReadError  # noqa: F401  (re-exported: callers import it from here)
from .reader_entra import read_entra
from .reader_google import read_google
from .reader_okta import read_okta
from .snapshot import (
    BOOL, COLLECTIONS, DATE, FORMAT, FORMAT_VERSION, LIST, STRING, parse_date, validate_snapshot,
)

_TRUE = {"true", "yes", "y", "1"}
_FALSE = {"false", "no", "n", "0"}


def _norm(header: str) -> str:
    return re.sub(r"[\s\-]+", "_", header.strip().lstrip("﻿").lower())


def _cell(kind: str, raw: str, where: str, problems: list[str]) -> Any:
    text = raw.strip()
    if kind == STRING:
        return text
    if kind == DATE:
        if parse_date(text) is None:
            problems.append(f"{where}: {text!r} is not a date. Write it as YYYY-MM-DD, for example 2026-12-31.")
            return None
        return text[:10]
    if kind == BOOL:
        low = text.lower()
        if low in _TRUE:
            return True
        if low in _FALSE:
            return False
        problems.append(f"{where}: {text!r} is not yes or no. Write true or false.")
        return None
    return [part.strip() for part in text.split(";") if part.strip()]


def _read_collection(path: Path, name: str, notes: list[str], problems: list[str]) -> list[dict[str, Any]] | None:
    fields = COLLECTIONS[name]
    try:
        handle = path.open(newline="", encoding="utf-8-sig")
    except OSError as exc:
        problems.append(f"{path.name} could not be opened: {exc}.")
        return None
    with handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            problems.append(f"{path.name} is empty. Put the column names in the first row.")
            return None
        columns: dict[int, str] = {}
        for index, raw in enumerate(header):
            key = _norm(raw)
            if key in fields:
                if key in columns.values():
                    problems.append(f"{path.name}: column '{key}' appears twice. Remove one.")
                columns[index] = key
            elif key:
                close = difflib.get_close_matches(key, fields, n=1, cutoff=0.6)
                hint = f" (did you mean '{close[0]}'?)" if close else ""
                notes.append(f"{path.name}: column '{raw.strip()}' is not part of the format and was ignored{hint}.")
        found = set(columns.values())
        for field, (_, required, _, meaning) in fields.items():
            if required and field not in found:
                close = difflib.get_close_matches(field, [_norm(h) for h in header], n=1, cutoff=0.5)
                hint = f" It looks like '{close[0]}' is the same thing: rename it to '{field}'." if close else ""
                problems.append(f"{path.name}: the column '{field}' is missing ({meaning}).{hint}")
        records: list[dict[str, Any]] = []
        for row_number, row in enumerate(reader, start=2):
            if not any(cell.strip() for cell in row):
                continue
            record: dict[str, Any] = {}
            for index, field in columns.items():
                kind, required, nullable, _ = fields[field]
                raw = row[index] if index < len(row) else ""
                where = f"{path.name} row {row_number}, column '{field}'"
                if not raw.strip():
                    if required:
                        problems.append(f"{where}: a value is required.")
                    elif kind == LIST:
                        record[field] = []
                    elif nullable:
                        record[field] = None
                    # A blank cell in a column that cannot be null leaves the field out: the source does not say.
                    continue
                value = _cell(kind, raw, where, problems)
                record[field] = value.lower() if field == "email" and isinstance(value, str) else value
            records.append(record)
    return records


def read_csv_folder(folder: str | Path, *, as_of: str | None = None) -> dict[str, Any]:
    """The snapshot for the CSV exports in `folder`. Raises `SnapshotReadError`."""
    folder = Path(folder)
    if not folder.is_dir():
        raise SnapshotReadError([f"{folder} is not a folder. Put the CSV exports in one folder."])
    problems: list[str] = []
    notes: list[str] = []
    meta: dict[str, Any] = {}
    meta_path = folder / "snapshot.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("it must be a JSON object")
        except (OSError, ValueError) as exc:
            problems.append(f"snapshot.json could not be read: {exc}.")
            meta = {}
    day = as_of or meta.get("as_of")
    if day is None:
        day = date.today().isoformat()
        notes.append("as_of was not given, so today's date was used. Add snapshot.json with the day the exports "
                     "describe to make the run repeatable.")
    elif parse_date(day) is None:
        problems.append(f"as_of {day!r} is not a date. Write it as YYYY-MM-DD.")
    snapshot: dict[str, Any] = {
        "format": FORMAT, "format_version": FORMAT_VERSION, "as_of": str(day)[:10],
        "source": str(meta.get("source") or "csv"),
    }
    for name in COLLECTIONS:
        path = folder / f"{name}.csv"
        if path.is_file():
            records = _read_collection(path, name, notes, problems)
            if records is not None:
                snapshot[name] = records
    csvs = {p.name for p in folder.glob("*.csv")}
    for stray in sorted(csvs - {f"{n}.csv" for n in COLLECTIONS}):
        close = difflib.get_close_matches(stray[:-4], COLLECTIONS, n=1, cutoff=0.6)
        notes.append(f"{stray} was not read" + (f" (did you mean {close[0]}.csv?)" if close else
                                                  f"; the files read are {', '.join(n + '.csv' for n in COLLECTIONS)}") + ".")
    if not any(name in snapshot for name in COLLECTIONS) and not problems:
        problems.append(f"{folder} has no people.csv, access_grants.csv, accounts.csv, training.csv or "
                        "policy_acknowledgements.csv.")
    if notes:
        snapshot["reader_notes"] = notes
    if problems:
        raise SnapshotReadError(problems)
    leftover = validate_snapshot(snapshot)
    if leftover:
        raise SnapshotReadError([f"{p['path']}: {p['problem']}" for p in leftover])
    return snapshot


def read_json_file(path: str | Path, **_: Any) -> dict[str, Any]:
    """A snapshot someone produced themselves, checked against the format."""
    path = Path(path)
    try:
        snapshot = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SnapshotReadError([f"{path.name} could not be read as JSON: {exc}."]) from exc
    problems = validate_snapshot(snapshot)
    if problems:
        raise SnapshotReadError([f"{p['path']}: {p['problem']}" for p in problems])
    return snapshot


#: Reader name -> function. A local reader takes a path; a reader of a customer system (entra, okta, google) takes
#: a mapping of non-secret settings and reads its credentials from the environment. Both return a snapshot.
READERS: dict[str, Callable[..., dict[str, Any]]] = {
    "csv": read_csv_folder, "json": read_json_file, "entra": read_entra, "okta": read_okta, "google": read_google,
}
REMOTE_READERS = ("entra", "okta", "google")


def read_snapshot(source: str | Path | Mapping[str, Any], **options: Any) -> dict[str, Any]:
    """The reader contract: a folder of CSV exports, a snapshot JSON file, or a mapping that names a reader of a
    customer system (`{"reader": "okta", "domain": ...}`) in, a snapshot out."""
    if isinstance(source, Mapping):
        name = source.get("reader")
        if name not in REMOTE_READERS:
            raise SnapshotReadError([f"reader {name!r} is not one of {', '.join(REMOTE_READERS)}."])
        return READERS[name](source, **options)
    source = Path(source)
    if source.is_dir():
        return READERS["csv"](source, **options)
    if source.is_file() and source.suffix.lower() == ".json":
        return READERS["json"](source, **options)
    raise SnapshotReadError([f"{source} is neither a folder of CSV exports nor a snapshot .json file."])
