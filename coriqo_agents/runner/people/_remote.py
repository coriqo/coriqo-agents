"""What every reader of a customer's system (Entra ID, Okta, Google Workspace) shares.

A remote reader is `read_x(source, *, environ=None, transport=None, today=None, ...) -> snapshot`:

- `source` is a mapping of non-secret settings from the job's task (`people_source.json` in the
  evidence folder). Secrets are never in it: a key that looks like one is refused. Each setting may
  also come from an environment variable named in the reader's spec.
- Credentials come from the environment (`NAME`, or `NAME_FILE` holding a path), are never written to
  the snapshot, a note, an event or an exception message.
- Every call goes through `_upstream.UpstreamClient` (timeouts, retries, caps, circuit breaker).
- A collection or field the credential may not read, or that the API does not return, is left
  OUT of the snapshot and `reader_notes` names the permission that would fill it. Nothing is
  defaulted, so a check says INCONCLUSIVE naming the field and never passes on what was not seen.
- A list that must be complete to be true (a person's groups, an app's users) is left out
  whole when the page or request cap stopped the read, never kept partial.

Not run against a live tenant: the readers are tested against recorded fixtures only.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from .._upstream import CredentialsError, LimitsError, UpstreamClient, UpstreamDenied, UpstreamError, UpstreamLimits, paginate
from .errors import SnapshotReadError
from .snapshot import FORMAT, FORMAT_VERSION, parse_date, validate_snapshot

_SECRET_KEY = re.compile(r"(?i)secret|token|password|passwd|private|credential|api_?key|assertion")


def parse_config(source: Any, *, reader: str, keys: Mapping[str, str], required: tuple[str, ...] = (),
                 flags: tuple[str, ...] = (), environ: Mapping[str, str]) -> dict[str, Any]:
    """The reader's settings. `keys` maps a setting to the env var that fills it when the task omits it;
    `flags` are booleans that default to true. Everything else (`reader`, `limits`) is shared.
    Raises `SnapshotReadError` with one sentence per problem."""
    problems: list[str] = []
    given = dict(source) if isinstance(source, Mapping) else {}
    known = set(keys) | set(flags) | {"reader", "limits"}
    for name in sorted(given):
        if _SECRET_KEY.search(name):
            problems.append(f"{name!r} looks like a secret. Put it in an environment variable (see the setup page), "
                            "never in the task or a file next to the evidence.")
        elif name not in known:
            problems.append(f"unknown setting {name!r} for the {reader} reader; the settings are {', '.join(sorted(known))}.")
    config: dict[str, Any] = {}
    for name, var in keys.items():
        value = given.get(name) or environ.get(var, "").strip()
        if value:
            config[name] = str(value)
        elif name in required:
            problems.append(f"{name} is not set. Add it to people_source.json or the environment variable {var}.")
    for name in flags:
        value = given.get(name, True)
        if not isinstance(value, bool):
            problems.append(f"{name!r} must be true or false.")
        config[name] = value
    try:
        config["limits"] = UpstreamLimits.from_task(given.get("limits"))
    except LimitsError as exc:
        problems.append(str(exc) + ".")
    if problems:
        raise SnapshotReadError(problems)
    return config


class Run:
    """One live read: the client, the notes, and the helpers that turn a refusal into a note."""

    def __init__(self, reader: str, client: UpstreamClient, today: str | None = None) -> None:
        self.reader, self.client, self.notes = reader, client, []
        self.today = today or datetime.now(timezone.utc).date().isoformat()

    def note(self, text: str) -> None:
        self.notes.append(text)

    def required(self, label: str, fn: Callable[[], Any]) -> Any:
        """A read the snapshot cannot exist without. Any failure stops the run, with the fix."""
        try:
            return fn()
        except (UpstreamError, CredentialsError) as exc:
            raise SnapshotReadError([f"{self.reader}: {label} could not be read. {exc}"]) from None

    def optional(self, label: str, fix: str, fn: Callable[[], Any]) -> Any:
        """A read that adds fields. A refusal or failure leaves them out and says what would fill them."""
        try:
            return fn()
        except UpstreamDenied as exc:
            self.note(f"{label} was not read: {exc} {fix}")
        except UpstreamError as exc:
            self.note(f"{label} was not read: {exc}")
        return None

    def pages(self, url: str, params: Mapping[str, Any] | None, headers: Mapping[str, str] | None, items, next_page,
              label: str) -> tuple[list[Any], bool]:
        records, complete = paginate(self.client, url, params=params, headers=headers, items=items, next_page=next_page)
        if not complete:
            self.note(f"{label}: stopped at {self.client.limits.max_pages} pages, so it is incomplete and was left out. "
                      "Raise max_pages in the task if the tenant is large.")
        return records, complete

    def each(self, label: str, fix: str, container_ids: list[str],
             read: Callable[[str], tuple[list[Any], bool]]) -> dict[str, list[Any]] | None:
        """container id -> its members, from one call per container. All or nothing: too many containers
        (over max_detail_calls), a refusal or a member list cut off at the page cap leaves the whole thing out,
        because a partial list of who holds access can hide a person."""
        budget = self.client.limits.max_detail_calls
        if len(container_ids) > budget:
            self.note(f"{label} were not read: there are {len(container_ids)} and max_detail_calls is {budget}, so a "
                      "complete answer is not possible. Raise max_detail_calls in the task if the tenant is large.")
            return None
        found: dict[str, list[Any]] = {}
        for container_id in container_ids:
            result = self.optional(label, fix, lambda cid=container_id: read(cid))
            if result is None:
                return None
            members, complete = result
            if not complete:
                self.note(f"{label}: one list was cut off at the page cap, so {label} were left out.")
                return None
            found[container_id] = members
        return found

    def memberships(self, label: str, fix: str, containers: list[tuple[str, str]],
                    members_of: Callable[[str], tuple[list[str], bool]]) -> dict[str, list[str]] | None:
        """user id -> sorted names of the groups or roles holding it (`containers` is [(id, name)])."""
        found = self.each(label, fix, [cid for cid, _ in containers], members_of)
        if found is None:
            return None
        held: dict[str, set[str]] = {}
        for cid, name in containers:
            for user_id in found[cid]:
                held.setdefault(user_id, set()).add(name)
        return {k: sorted(v) for k, v in held.items()}

    def finish(self, source_name: str, collections: Mapping[str, list[dict[str, Any]]]) -> dict[str, Any]:
        snapshot: dict[str, Any] = {"format": FORMAT, "format_version": FORMAT_VERSION, "as_of": self.today,
                                    "source": source_name, **collections}
        self.note("this reader read the live system once, on the as_of day; reading again on the same day can differ.")
        snapshot["reader_notes"] = self.notes
        leftover = validate_snapshot(snapshot)
        if leftover:
            raise SnapshotReadError([f"{p['path']}: {p['problem']}" for p in leftover])
        return snapshot


def email_of(*candidates: Any) -> str | None:
    """The first candidate that looks like an email address, lowercased."""
    for value in candidates:
        if isinstance(value, str) and "@" in value.strip() and " " not in value.strip():
            return value.strip().lower()
    return None


def day_of(value: Any) -> str | None:
    """YYYY-MM-DD from an API timestamp; None for anything that is not a real date, and for the
    1970 epoch some APIs return for 'never'."""
    parsed = parse_date(value)
    return None if parsed is None or parsed.year <= 1970 else parsed.isoformat()


def unique_by_email(run: Run, label: str, rows: list[tuple[str, dict[str, Any]]]) -> list[tuple[str, dict[str, Any]]]:
    """Rows are (vendor user id, record). The email is the join key, so two accounts sharing one cannot be
    read safely: dropping either could hide a leaver whose access is still active behind a current account.
    The read fails and names the vendor ids (never the email) so the owner can fix the source."""
    first: dict[str, str] = {}
    clashes: list[str] = []
    for user_id, record in rows:
        other = first.setdefault(record["email"], user_id)
        if other != user_id:
            clashes.append(f"{other} and {user_id}")
    if clashes:
        shown = "; ".join(clashes[:10]) + (f"; and {len(clashes) - 10} more" if len(clashes) > 10 else "")
        raise SnapshotReadError([f"{label}: {len(clashes)} accounts share an email with another account, so "
                                 f"they cannot be told apart. Give each a unique email in the source, then run "
                                 f"again. Vendor ids: {shown}."])
    return rows


def build_people(rows: list[tuple[str, dict[str, Any]]], groups: dict[str, list[str]] | None,
                 roles: dict[str, list[str]] | None) -> list[dict[str, Any]]:
    """People records from (vendor id, record) rows. `groups` and `roles` are added to every person
    (empty list when nobody holds one) or to no one when they were not read."""
    out = []
    for user_id, record in rows:
        person = dict(record)
        if groups is not None:
            person["groups"] = groups.get(user_id, [])
        if roles is not None:
            person["roles"] = roles.get(user_id, [])
        out.append(person)
    return out
