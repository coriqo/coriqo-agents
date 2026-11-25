"""The `coriqo-people-snapshot` format, version 1.

One snapshot is what an HR export, an identity provider export and a training
export say about the same people at one moment. Every `people.*` check reads this
shape and nothing else, so a new source (a CSV folder today; Entra ID, Okta or
Google Workspace later) only needs a reader that returns a snapshot.

A snapshot is a JSON object:

    {
      "format": "coriqo-people-snapshot",
      "format_version": 1,
      "as_of": "2026-11-12",            the day the exports describe
      "source": "csv",                  where it came from
      "people": [...], "access_grants": [...], "accounts": [...],
      "training": [...], "policy_acknowledgements": [...]
    }

A collection that is absent means "this source was not supplied". A field that is
absent from a record means "this source does not say". A field that is present
and `null` means "the source says there is no value" (a person with no end date
has not left). The checks lean on that difference: an absent field makes a check
INCONCLUSIVE naming the field, a `null` is data.

Pure stdlib. No clock, no network: `as_of` is part of the snapshot, so the same
snapshot always gives the same verdict.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from typing import Any

FORMAT = "coriqo-people-snapshot"
FORMAT_VERSION = 1

# Field kinds. "date" accepts YYYY-MM-DD or an ISO 8601 date-time; only the date counts.
STRING, DATE, BOOL, LIST = "string", "date", "boolean", "list of strings"

#: collection -> {field: (kind, required_by_format, nullable, meaning)}
#: `required_by_format` fields must be on every record for the snapshot to be valid at all.
#: Every other field is optional in the format; a check that needs it says so.
COLLECTIONS: dict[str, dict[str, tuple[str, bool, bool, str]]] = {
    "people": {
        "email": (STRING, True, False, "work email, lowercase; the key every other collection joins on"),
        "employee_id": (STRING, False, True, "the HR system's id for the person"),
        "status": (STRING, False, False, "active, leaver or on_leave"),
        "start_date": (DATE, False, True, "first day of employment"),
        "end_date": (DATE, False, True, "last day of employment; null while the person is still employed"),
        "manager_email": (STRING, False, True, "work email of the line manager"),
        "department": (STRING, False, True, "department or team"),
        "in_scope": (BOOL, False, False, "false for people the control does not cover, such as contractors; default true"),
        "roles": (LIST, False, False, "roles held"),
        "groups": (LIST, False, False, "groups the person belongs to"),
    },
    "access_grants": {
        "email": (STRING, True, False, "work email of the person holding the access"),
        "system": (STRING, True, False, "the application or system the access is to"),
        "access_level": (STRING, False, True, "role or permission level granted"),
        "granted_at": (DATE, False, True, "the day the access was granted"),
        "revoked_at": (DATE, False, True, "the day the access was removed; null while it is still active"),
    },
    "accounts": {
        "email": (STRING, True, False, "work email of the account holder"),
        "source": (STRING, True, False, "the identity provider or application the account is in"),
        "active": (BOOL, False, False, "whether the account can sign in"),
        "deactivated_at": (DATE, False, True, "the day the account was deactivated"),
        "mfa_enrolled": (BOOL, False, False, "whether multi-factor authentication is enrolled"),
        "last_sign_in": (DATE, False, True, "the most recent sign-in"),
    },
    "training": {
        "email": (STRING, True, False, "work email of the person assigned the course"),
        "course": (STRING, True, False, "the course name"),
        "assigned_at": (DATE, False, True, "the day the course was assigned"),
        "due_at": (DATE, False, True, "the day the course must be completed by"),
        "completed_at": (DATE, False, True, "the day it was completed; null while it is not"),
    },
    "policy_acknowledgements": {
        "email": (STRING, True, False, "work email of the person"),
        "policy": (STRING, True, False, "the policy name"),
        "version": (STRING, False, True, "the policy version acknowledged"),
        "acknowledged_at": (DATE, False, True, "the day it was acknowledged; null while it is not"),
    },
}

STATUSES = ("active", "leaver", "on_leave")


def parse_date(value: Any) -> date | None:
    """A date from `YYYY-MM-DD` or an ISO 8601 date-time. None when it is neither."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if len(text) < 10 or (len(text) > 10 and text[10] not in "T "):
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _kind_ok(kind: str, value: Any) -> bool:
    if kind == STRING:
        return isinstance(value, str)
    if kind == DATE:
        return parse_date(value) is not None
    if kind == BOOL:
        return isinstance(value, bool)
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def validate_snapshot(snapshot: Any) -> list[dict[str, str]]:
    """Every way `snapshot` breaks the format, each as `{path, problem}`. An empty
    list means the snapshot is valid. Missing optional fields are not problems
    here; `missing_for_check` reports those against what one check needs."""
    problems: list[dict[str, str]] = []

    def add(path: str, problem: str) -> None:
        problems.append({"path": path, "problem": problem})

    if not isinstance(snapshot, dict):
        return [{"path": "(snapshot)", "problem": "the snapshot must be a JSON object"}]
    if snapshot.get("format") != FORMAT:
        add("format", f"must be \"{FORMAT}\"")
    if snapshot.get("format_version") != FORMAT_VERSION:
        add("format_version", f"must be {FORMAT_VERSION}; this runner reads version {FORMAT_VERSION} only")
    if "as_of" not in snapshot:
        add("as_of", "is missing: add the day the exports describe, as YYYY-MM-DD")
    elif parse_date(snapshot["as_of"]) is None:
        add("as_of", f"{snapshot['as_of']!r} is not a date; use YYYY-MM-DD")
    for name, fields in COLLECTIONS.items():
        if name not in snapshot:
            continue
        records = snapshot[name]
        if not isinstance(records, list):
            add(name, "must be a list of records")
            continue
        for i, record in enumerate(records):
            if not isinstance(record, dict):
                add(f"{name}[{i}]", "must be an object")
                continue
            for field, (kind, required, nullable, _) in fields.items():
                path = f"{name}[{i}].{field}"
                if field not in record:
                    if required:
                        add(path, "is required and missing")
                    continue
                value = record[field]
                if value is None:
                    if required:
                        add(path, "must have a value")
                    elif not nullable:
                        add(path, "cannot be null; leave the field out if the source does not say")
                    continue
                if not _kind_ok(kind, value):
                    add(path, f"{value!r} is not a valid {kind}" + ("; use YYYY-MM-DD" if kind == DATE else ""))
            if name == "people" and "status" in record and record["status"] is not None \
                    and record["status"] not in STATUSES:
                add(f"{name}[{i}].status", f"{record['status']!r} is not one of {', '.join(STATUSES)}")
    return problems


def json_schema() -> dict[str, Any]:
    """The format as a JSON Schema (draft 2020-12), published at docs/specs/coriqo-people-snapshot-1.schema.json
    so a customer can produce a snapshot themselves. A test keeps the file equal to this."""
    def field_schema(kind: str, nullable: bool, meaning: str) -> dict[str, Any]:
        base: dict[str, Any] = {
            STRING: {"type": "string"},
            DATE: {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}([T ].*)?$", "format": "date"},
            BOOL: {"type": "boolean"},
            LIST: {"type": "array", "items": {"type": "string"}},
        }[kind]
        if nullable:
            base = {**base, "type": [base["type"], "null"]}
        return {**base, "description": meaning}

    defs: dict[str, Any] = {}
    properties: dict[str, Any] = {
        "format": {"const": FORMAT}, "format_version": {"const": FORMAT_VERSION},
        "as_of": {"type": "string", "format": "date", "description": "the day the exports describe"},
        "source": {"type": "string", "description": "where the snapshot came from, such as csv"},
        "reader_notes": {"type": "array", "items": {"type": "string"},
                         "description": "what the reader ignored or assumed"},
    }
    for name, fields in COLLECTIONS.items():
        defs[name] = {
            "type": "object",
            "required": [f for f, (_, required, _, _) in fields.items() if required],
            "properties": {f: field_schema(kind, nullable, meaning) for f, (kind, _, nullable, meaning) in fields.items()},
        }
        properties[name] = {"type": "array", "items": {"$ref": f"#/$defs/{name}"}}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://coriqo.com/specs/coriqo-people-snapshot-1.schema.json",
        "title": "coriqo-people-snapshot, format version 1", "type": "object",
        "required": ["format", "format_version", "as_of"],
        "properties": properties, "$defs": defs,
    }


def snapshot_hash(snapshot: dict[str, Any]) -> str:
    """sha256 over the snapshot's canonical JSON. This is the evidence hash a result records."""
    blob = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(blob).hexdigest()


def missing_for_check(snapshot: Any, needs: list[tuple[str, str]], *, limit: int = 6) -> list[str]:
    """What a check cannot do without, as sentences that name the field.

    `needs` is `[(collection, field), ...]`; `("snapshot", "as_of")` is the day.
    A whole collection that is absent, a field absent from some records and a
    value that is not a date each give one sentence naming `collection[].field`.
    A nullable field that is present and null is data, not missing, unless the
    check needs a value: write the field as `"start_date!"`."""
    if not isinstance(snapshot, dict):
        return ["the people snapshot is not a JSON object"]
    out: list[str] = []
    for collection, raw_field in needs:
        field, must_have_value = raw_field.rstrip("!"), raw_field.endswith("!")
        if collection == "snapshot":
            if field not in snapshot:
                out.append(f"{field} is missing from the snapshot: add the day the exports describe, as YYYY-MM-DD")
            elif parse_date(snapshot[field]) is None:
                out.append(f"{field} {snapshot[field]!r} is not a date; use YYYY-MM-DD")
            continue
        records = snapshot.get(collection)
        label = f"{collection}[].{field}"
        if not isinstance(records, list):
            out.append(f"{collection} is not in the snapshot, so {label} cannot be read")
            continue
        if not records:
            out.append(f"{collection} is empty, so {label} cannot be read")
            continue
        kind = COLLECTIONS[collection][field][0]
        dicts = [(i, r) for i, r in enumerate(records) if isinstance(r, dict)]
        absent = [i for i in range(len(records)) if not isinstance(records[i], dict) or field not in records[i]]
        no_value = [i for i, r in dicts if must_have_value and field in r and r[field] in (None, "")]
        bad = [i for i, r in dicts if r.get(field) not in (None, "") and not _kind_ok(kind, r[field])]
        if absent:
            where = "every record" if len(absent) == len(records) else f"{len(absent)} of {len(records)} records"
            out.append(f"{label} is absent from {where} (first at row {absent[0] + 1})")
        if no_value:
            out.append(f"{label} has no value in {len(no_value)} of {len(records)} records (first at row {no_value[0] + 1})")
        if bad:
            out.append(f"{label} is not a valid {kind} in {len(bad)} records (first at row {bad[0] + 1})")
    return out[:limit]
