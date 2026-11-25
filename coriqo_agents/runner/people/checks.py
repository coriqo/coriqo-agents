"""People-control checks over a `coriqo-people-snapshot`.

Two checks (spec: docs/internal/local-execution-engine-spec.md, "People controls"):

    people.joiner_leaver       access is removed within a window after someone leaves,
                               and only given after they start
    people.training_completion training is completed by its due date, and the share of
                               people who did meets a threshold

Each reads only the snapshot (`context.inputs["people_snapshot"]`) and the task's
parameters (`context.configuration["task_params"][<check id>]`), the thresholds an
admin set. The defaults below are the spec's defaults; a parameter the task does
not carry takes the default, a parameter the check does not know is an ERROR
(a misspelt threshold must not silently run on the default).

What a result says. Observations carry counts and hashes only: no email, no
name, no system name, because a result crosses to Coriqo. The people behind each
exception are in the evidence, which stays on this machine (`--evidence-upload
hashes`) and is matched to the sealed result by its content id.

A check whose snapshot is missing, or lacks a field it reads, returns INCONCLUSIVE
naming the field. It never returns PASS for what it could not see.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta
from typing import Any

from ..contract import Severity, Status, Validator, ValidatorContext, ValidatorResult
from .snapshot import missing_for_check, parse_date, snapshot_hash

SNAPSHOT_KEY = "people_snapshot"
PARAMS_KEY = "task_params"

NEEDS_JOINER_LEAVER = [
    ("snapshot", "as_of"),
    ("people", "email"), ("people", "start_date"), ("people", "end_date"),
    ("access_grants", "email"), ("access_grants", "system"),
    ("access_grants", "granted_at!"), ("access_grants", "revoked_at"),
]
NEEDS_TRAINING = [
    ("snapshot", "as_of"),
    ("people", "email"),
    ("training", "email"), ("training", "course"), ("training", "due_at!"), ("training", "completed_at"),
]

JOINER_LEAVER_DEFAULTS = {"leaver_window_days": 1, "access_before_start_days": 0}
TRAINING_DEFAULTS = {"completion_threshold_percent": 100, "required_courses": None, "new_joiner_grace_days": 30}


def params_hash(params: dict[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(
        json.dumps(params, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _resolve_params(raw: Any, defaults: dict[str, Any], limits: dict[str, tuple[float, float]]) -> tuple[dict, list[str]]:
    """The parameters the check ran under (defaults filled in) and what is wrong with the ones given."""
    errors: list[str] = []
    given = raw if isinstance(raw, dict) else {}
    if raw is not None and not isinstance(raw, dict):
        errors.append("the task parameters must be an object of name and value")
    for name in given:
        if name not in defaults:
            errors.append(f"unknown parameter '{name}'; this check takes {', '.join(sorted(defaults))}")
    resolved = dict(defaults)
    for name, (low, high) in limits.items():
        if name not in given:
            continue
        value = given[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            errors.append(f"parameter '{name}' must be a number from {low:g} to {high:g}, not {value!r}")
        else:
            resolved[name] = value
    if "required_courses" in defaults and "required_courses" in given:
        courses = given["required_courses"]
        if courses is not None and not (isinstance(courses, list) and courses and all(isinstance(c, str) and c for c in courses)):
            errors.append("parameter 'required_courses' must be a list of course names, or left out for every course")
        else:
            resolved["required_courses"] = courses
    return resolved, errors


class _PeopleCheck(Validator):
    """Shared flow: read the snapshot and parameters, report what is missing, then assess."""

    needs: list[tuple[str, str]] = []
    defaults: dict[str, Any] = {}
    limits: dict[str, tuple[float, float]] = {}
    exceptions_word = "exceptions"

    def execute(self, context: ValidatorContext) -> Any:
        task_params = context.configuration.get(PARAMS_KEY)
        given = task_params.get(self.validator_id) if isinstance(task_params, dict) else None
        params, errors = _resolve_params(given, self.defaults, self.limits)
        return {"snapshot": context.inputs.get(SNAPSHOT_KEY), "params": params, "param_errors": errors}

    # -- subclass hook: returns {"tested", "exceptions": [...], "summary": [str], "score": float|None,
    #    "passed": bool, "applicable": bool}. Pure: no clock, no network.
    def _assess(self, snapshot: dict, params: dict) -> dict[str, Any]:
        raise NotImplementedError

    def _gate(self, raw: Any) -> ValidatorResult | None:
        if raw["param_errors"]:
            return ValidatorResult(validator_id=self.validator_id, version=self.version, status=Status.ERROR,
                                   observations=raw["param_errors"])
        snapshot = raw["snapshot"]
        if snapshot is None:
            return ValidatorResult(
                validator_id=self.validator_id, version=self.version, status=Status.INCONCLUSIVE,
                observations=["no people snapshot was provided: put people_snapshot.json, or a people folder of CSV "
                              "exports, in the evidence folder"])
        missing = missing_for_check(snapshot, self.needs)
        if missing:
            return ValidatorResult(validator_id=self.validator_id, version=self.version,
                                   status=Status.INCONCLUSIVE, observations=missing)
        return None

    def evaluate(self, result: Any) -> ValidatorResult:
        blocked = self._gate(result)
        if blocked is not None:
            return blocked
        outcome = self._assess(result["snapshot"], result["params"])
        evidence_line = (f"snapshot {snapshot_hash(result['snapshot'])[:19]}, as of {result['snapshot']['as_of'][:10]}, "
                         f"parameters {params_hash(result['params'])[:19]}")
        if not outcome["applicable"]:
            return ValidatorResult(validator_id=self.validator_id, version=self.version,
                                   status=Status.NOT_APPLICABLE, observations=outcome["summary"] + [evidence_line])
        status = Status.PASS if outcome["passed"] else Status.FAIL
        return ValidatorResult(
            validator_id=self.validator_id, version=self.version, status=status, score=outcome["score"],
            severity=None if outcome["passed"] else Severity.HIGH,
            observations=outcome["summary"] + [evidence_line],
        )

    def produce_evidence(self, result: Any) -> list[dict[str, Any]]:
        if self._gate(result) is not None:
            return []
        outcome = self._assess(result["snapshot"], result["params"])
        items: list[dict[str, Any]] = [{
            "type": "people_snapshot", "check": self.validator_id, "snapshot_hash": snapshot_hash(result["snapshot"]),
            "as_of": result["snapshot"]["as_of"][:10], "parameters": result["params"],
            "parameters_hash": params_hash(result["params"]), "tested": outcome["tested"],
            "exceptions": len(outcome["exceptions"]),
        }]
        items += [{"type": "people_exception", "check": self.validator_id, **e} for e in outcome["exceptions"]]
        return items


def _d(value: Any) -> date | None:
    return parse_date(value) if value not in (None, "") else None


def _plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


class JoinerLeaverCheck(_PeopleCheck):
    """Access removed within the window after leaving; access given only after starting.

    For each access grant, matched to a person by lowercase work email:
      * the person left (`end_date` on or before `as_of`) and the grant was removed after
        `end_date + leaver_window_days`, or is still active once that day has passed;
      * the grant was given more than `access_before_start_days` before the person's `start_date`;
      * no person has that email (listed as an exception, never dropped).
    Removing access on the last day of the window is on time."""

    validator_id = "people.joiner_leaver"
    version = "1.0.0"
    needs = NEEDS_JOINER_LEAVER
    defaults = JOINER_LEAVER_DEFAULTS
    limits = {"leaver_window_days": (0, 365), "access_before_start_days": (0, 365)}

    def _assess(self, snapshot: dict, params: dict) -> dict[str, Any]:
        as_of = _d(snapshot["as_of"])
        window = timedelta(days=int(params["leaver_window_days"]))
        early = timedelta(days=int(params["access_before_start_days"]))
        people = {p["email"].lower(): p for p in snapshot["people"]}
        grants = snapshot["access_grants"]
        exceptions: list[dict[str, Any]] = []
        for g in grants:
            email = g["email"].lower()
            base = {"email": email, "system": g["system"], "granted_at": g.get("granted_at"), "revoked_at": g.get("revoked_at")}
            person = people.get(email)
            if person is None:
                exceptions.append({**base, "kind": "no_matching_person"})
                continue
            end, start = _d(person.get("end_date")), _d(person.get("start_date"))
            revoked, granted = _d(g.get("revoked_at")), _d(g.get("granted_at"))
            if end is not None and end <= as_of:
                due = end + window
                if revoked is not None and revoked > due:
                    exceptions.append({**base, "kind": "removed_late", "end_date": end.isoformat(),
                                       "days_late": (revoked - due).days})
                elif revoked is None and as_of > due:
                    exceptions.append({**base, "kind": "still_active", "end_date": end.isoformat(),
                                       "days_late": (as_of - due).days})
            if start is not None and granted is not None and granted < start - early:
                exceptions.append({**base, "kind": "given_before_start", "start_date": start.isoformat(),
                                   "days_early": (start - granted).days})
        tested = len(grants)
        kinds = {k: sum(1 for e in exceptions if e["kind"] == k)
                 for k in ("removed_late", "still_active", "given_before_start", "no_matching_person")}
        parts = [
            f"{_plural(kinds['still_active'], 'access grant')} still active after the {params['leaver_window_days']:g}-day leaver window" if kinds["still_active"] else "",
            f"{_plural(kinds['removed_late'], 'access grant')} removed after the window" if kinds["removed_late"] else "",
            f"{_plural(kinds['given_before_start'], 'access grant')} given before the person's start date" if kinds["given_before_start"] else "",
            f"{_plural(kinds['no_matching_person'], 'access grant')} matching no person in the people list" if kinds["no_matching_person"] else "",
        ]
        parts = [p for p in parts if p]
        summary = [f"{tested} access grants tested; " + ("; ".join(parts) if parts else "none broke the rules")]
        return {"tested": tested, "exceptions": exceptions, "summary": summary, "passed": not exceptions,
                "applicable": True, "score": 1.0 if not exceptions else round(1 - len({(e['email'], e['system']) for e in exceptions}) / tested, 4)}


class TrainingCompletionCheck(_PeopleCheck):
    """Training completed by its due date, and the share of people who did meets the threshold.

    The denominator is each in-scope person who is still employed on `as_of`, for each
    required course (the `required_courses` parameter, else every course in the training
    records), where the course is already due. A person with no record for a required
    course counts as not completed, unless they started within `new_joiner_grace_days` of
    `as_of`. Completed on the due date is on time. A course not yet due is not counted."""

    validator_id = "people.training_completion"
    version = "1.0.0"
    needs = NEEDS_TRAINING
    defaults = TRAINING_DEFAULTS
    limits = {"completion_threshold_percent": (0, 100), "new_joiner_grace_days": (0, 365)}

    def _assess(self, snapshot: dict, params: dict) -> dict[str, Any]:
        as_of = _d(snapshot["as_of"])
        threshold = params["completion_threshold_percent"]
        grace = timedelta(days=int(params["new_joiner_grace_days"]))
        rows = snapshot["training"]
        courses = params["required_courses"] or sorted({r["course"] for r in rows})
        by_key: dict[tuple[str, str], list[dict]] = {}
        for r in rows:
            by_key.setdefault((r["email"].lower(), r["course"]), []).append(r)
        completed_ok = 0
        exceptions: list[dict[str, Any]] = []
        not_due = 0
        for person in snapshot["people"]:
            end = _d(person.get("end_date"))
            if person.get("in_scope") is False or person.get("status") == "leaver" or (end is not None and end <= as_of):
                continue
            email = person["email"].lower()
            for course in courses:
                records = by_key.get((email, course))
                if not records:
                    start = _d(person.get("start_date"))
                    if start is not None and start > as_of - grace:
                        not_due += 1
                        continue
                    exceptions.append({"email": email, "course": course, "kind": "not_assigned"})
                    continue
                done = sorted((r for r in records if _d(r.get("completed_at")) is not None),
                              key=lambda r: _d(r["completed_at"]))
                row = done[0] if done else records[0]
                due, completed = _d(row.get("due_at")), _d(row.get("completed_at"))
                if completed is not None:
                    if completed <= due:
                        completed_ok += 1
                    else:
                        exceptions.append({"email": email, "course": course, "kind": "completed_late",
                                           "due_at": due.isoformat(), "completed_at": completed.isoformat(),
                                           "days_late": (completed - due).days})
                elif due < as_of:
                    exceptions.append({"email": email, "course": course, "kind": "overdue",
                                       "due_at": due.isoformat(), "days_late": (as_of - due).days})
                else:
                    not_due += 1
        tested = completed_ok + len(exceptions)
        kinds = {k: sum(1 for e in exceptions if e["kind"] == k) for k in ("overdue", "completed_late", "not_assigned")}
        if tested == 0:
            return {"tested": 0, "exceptions": [], "applicable": False, "passed": False, "score": None,
                    "summary": [f"no required training was due on {as_of.isoformat()} ({not_due} not yet due), so there is nothing to test"]}
        percent = completed_ok * 100 / tested
        passed = completed_ok * 100 >= threshold * tested
        parts = [f"{kinds['overdue']} overdue", f"{kinds['completed_late']} completed after the due date",
                 f"{kinds['not_assigned']} never assigned"]
        parts = [p for p in parts if not p.startswith("0 ")]
        summary = [f"{completed_ok} of {tested} required courses were completed on time ({percent:.1f}%, threshold {threshold:g}%)"
                   + (f"; {', '.join(parts)}" if parts else "") + (f"; {not_due} not yet due" if not_due else "")]
        return {"tested": tested, "exceptions": exceptions, "summary": summary, "passed": passed,
                "applicable": True, "score": round(percent / 100, 4)}


PEOPLE_REGISTRY: dict[str, type[Validator]] = {
    JoinerLeaverCheck.validator_id: JoinerLeaverCheck,
    TrainingCompletionCheck.validator_id: TrainingCompletionCheck,
}
