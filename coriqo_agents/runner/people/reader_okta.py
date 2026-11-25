"""Okta reader: users, groups, application assignments, enrolled MFA factors.

NOT RUN AGAINST A LIVE TENANT. Tested against recorded responses written by hand from the
documented shapes (tests/fixtures/people/okta_*.json). The fields each mapping depends on:

users          GET /api/v1/users (limit 200), then GET /api/v1/users?filter=status eq "DEPROVISIONED"
               because the default list leaves deprovisioned users out; paging by the Link header (rel="next")
               id, status, activated, statusChanged, lastLogin, profile.email, profile.login,
               profile.employeeNumber, profile.department              (okta.users.read)
               https://developer.okta.com/docs/api/openapi/okta-management/management/tag/User/
groups         GET /api/v1/groups, then GET /api/v1/groups/{id}/users?limit=1000   (okta.groups.read)
               id, type, profile.name; the built-in Everyone group (type BUILT_IN) is not read
               https://developer.okta.com/docs/api/openapi/okta-management/management/tag/Group/
app access     GET /api/v1/apps?filter=status eq "ACTIVE", then GET /api/v1/apps/{id}/users?limit=500
               (okta.apps.read)  app id, label; app user id, created, status
               https://developer.okta.com/docs/api/openapi/okta-management/management/tag/ApplicationUsers/
MFA factors    GET /api/v1/users/{id}/factors, once per user that is not deprovisioned   (okta.users.read)
               factorType, status; enrolled = any factor whose status is ACTIVE and whose factorType is not
               in weak_factor_types (default: question)
               https://developer.okta.com/docs/api/openapi/okta-management/management/tag/UserFactor/

Snapshot mapping:
  people[].email            profile.email, else profile.login when it holds an @
  people[].employee_id      profile.employeeNumber     people[].department   profile.department
  people[].groups           group profile.name list
  accounts[]                source "okta"; active from status (ACTIVE, PASSWORD_EXPIRED, RECOVERY, LOCKED_OUT are
                            true; DEPROVISIONED, SUSPENDED, STAGED, PROVISIONED are false; any other status is
                            left out); deactivated_at = statusChanged day, only when status is DEPROVISIONED;
                            last_sign_in = lastLogin day (left out when null); mfa_enrolled as above
  access_grants[]           one per application assignment: system = app label, granted_at = the assignment's
                            created day, revoked_at = null. Okta lists current assignments only, so a removed
                            assignment is not in the snapshot; null means "assigned now". Group-based
                            assignments appear with the user (scope GROUP) as Okta returns them.
Not mapped: people.status, start_date, end_date, manager_email, in_scope, roles (Okta administrator roles need
another scope and call), access_grants[].access_level. Okta OAuth 2.0 service apps are not implemented: use an
API token (SSWS) of a read-only administrator, or hand over an access token you issued yourself.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

from .._upstream import UpstreamClient, env as _env, read_secret
from ._remote import Run, build_people, day_of, email_of, parse_config, unique_by_email
from .errors import SnapshotReadError

SOURCE = "okta"
KEYS = {"domain": "CORIQO_OKTA_DOMAIN", "auth_scheme": "CORIQO_OKTA_AUTH_SCHEME"}
FLAGS = ("include_groups", "include_apps", "include_mfa")
_DOMAIN = re.compile(r"^(?=.{4,253}$)([A-Za-z0-9-]+\.)+[A-Za-z]{2,}$")
_NEXT = re.compile(r'<([^>]+)>\s*;\s*rel="next"', re.I)
ACTIVE = {"ACTIVE", "PASSWORD_EXPIRED", "RECOVERY", "LOCKED_OUT"}
INACTIVE = {"DEPROVISIONED", "SUSPENDED", "STAGED", "PROVISIONED"}
DEFAULT_WEAK_FACTORS = ("question",)
PAGE_MAX = {"users": 200, "groups": 1000, "group_users": 1000, "apps": 200, "app_users": 500}


def _next(_data: Any, headers: Any, _url: str) -> tuple[str | None, None]:
    for value in headers.get_list("link"):
        found = _NEXT.search(value)
        if found:
            return found.group(1), None
    return None, None


def _items(data: Any) -> list[Any]:
    return data if isinstance(data, list) else []


def read_okta(source: Mapping[str, Any] | None = None, *, environ: Mapping[str, str] | None = None,
              transport=None, today: str | None = None, **client_options: Any) -> dict[str, Any]:
    """The snapshot of an Okta org. `source` holds the settings (domain, auth_scheme, include_* flags,
    weak_factor_types, limits); the token comes from the environment. Raises `SnapshotReadError`."""
    environ = _env(environ)
    given = dict(source or {})
    weak = given.pop("weak_factor_types", list(DEFAULT_WEAK_FACTORS))
    config = parse_config(given, reader=SOURCE, keys=KEYS, required=("domain",), flags=FLAGS, environ=environ)
    domain = config["domain"].lower().removeprefix("https://").rstrip("/")
    scheme = config.get("auth_scheme", "SSWS")
    problems = []
    if not _DOMAIN.match(domain):
        problems.append(f"domain {domain!r} is not a host name such as example.okta.com.")
    if scheme not in ("SSWS", "Bearer"):
        problems.append("auth_scheme must be SSWS (an API token) or Bearer (an access token you issued).")
    if not isinstance(weak, list) or not all(isinstance(w, str) for w in weak):
        problems.append("weak_factor_types must be a list of Okta factor types, such as [\"question\"].")
    if problems:
        raise SnapshotReadError(problems)
    client = UpstreamClient(hosts=[domain], limits=config["limits"], transport=transport, **client_options)
    run = Run(SOURCE, client, today)
    try:
        token = run.required("the API token", lambda: read_secret(
            "CORIQO_OKTA_API_TOKEN" if scheme == "SSWS" else "CORIQO_OKTA_ACCESS_TOKEN", environ, what="the Okta token"))
        client.add_secret(token)
        headers = {"Authorization": f"{scheme} {token}", "Accept": "application/json"}
        base = f"https://{domain}/api/v1"
        size = config["limits"].page_size

        def listing(path: str, kind: str, label: str, query: Mapping[str, Any] | None = None):
            return run.pages(f"{base}{path}", {**(query or {}), "limit": min(size, PAGE_MAX[kind])}, headers, _items, _next, label)

        active, complete = run.required("the users", lambda: listing("/users", "users", "users"))
        gone, complete2 = run.required("the deprovisioned users", lambda: listing(
            "/users", "users", "deprovisioned users", {"filter": 'status eq "DEPROVISIONED"'}))
        if not (complete and complete2):
            raise SnapshotReadError(["okta: the user list is incomplete (page cap reached), and a partial people "
                                     "list could hide a leaver. Raise max_pages in the task."])
        rows, accounts, status_of, no_email = [], {}, {}, 0
        for user in active + gone:
            if not isinstance(user, dict) or not isinstance(user.get("id"), str) or user["id"] in status_of:
                continue
            profile = user.get("profile") if isinstance(user.get("profile"), dict) else {}
            email = email_of(profile.get("email"), profile.get("login"))
            if email is None:
                no_email += 1
                continue
            status = user.get("status")
            status_of[user["id"]] = status
            person: dict[str, Any] = {"email": email}
            for field, key in (("employee_id", "employeeNumber"), ("department", "department")):
                if isinstance(profile.get(key), str) and profile[key]:
                    person[field] = profile[key]
            account: dict[str, Any] = {"email": email, "source": SOURCE}
            if status in ACTIVE or status in INACTIVE:
                account["active"] = status in ACTIVE
            if status == "DEPROVISIONED" and day_of(user.get("statusChanged")):
                account["deactivated_at"] = day_of(user["statusChanged"])
            if day_of(user.get("lastLogin")):
                account["last_sign_in"] = day_of(user["lastLogin"])
            rows.append((user["id"], person))
            accounts[user["id"]] = account
        rows = unique_by_email(run, "users", rows)
        accounts = {uid: accounts[uid] for uid, _ in rows}
        email_by_id = {uid: p["email"] for uid, p in rows}
        if no_email:
            run.note(f"users: {no_email} had neither profile.email nor a profile.login with an @ and were left out.")
        run.note("not read: start and end dates, manager, administrator roles, access level of an assignment.")

        groups = None
        if config["include_groups"]:
            fix = "Grant the API token's role, or the OAuth scope, okta.groups.read, and run again."
            listed = run.optional("groups", fix, lambda: listing("/groups", "groups", "groups"))
            if listed and listed[1]:
                named = [(g["id"], (g.get("profile") or {}).get("name") or g["id"]) for g in listed[0]
                         if isinstance(g, dict) and "id" in g and g.get("type") != "BUILT_IN"]

                def group_member_ids(gid: str) -> tuple[list[str], bool]:
                    users, done = run.pages(f"{base}/groups/{gid}/users", {"limit": min(size, PAGE_MAX["group_users"])},
                                            headers, _items, _next, "group members")
                    return [u["id"] for u in users if isinstance(u, dict) and isinstance(u.get("id"), str)], done

                groups = run.memberships("groups", fix, named, group_member_ids)
        grants: list[dict[str, Any]] | None = None
        if config["include_apps"]:
            fix = "Grant the API token's role, or the OAuth scope, okta.apps.read, and run again."
            listed = run.optional("application assignments", fix, lambda: listing(
                "/apps", "apps", "applications", {"filter": 'status eq "ACTIVE"'}))
            if listed and listed[1]:
                apps = [a for a in listed[0] if isinstance(a, dict) and isinstance(a.get("id"), str)]
                per_app = run.each("application assignments", fix, [a["id"] for a in apps], lambda aid: run.pages(
                    f"{base}/apps/{aid}/users", {"limit": min(size, PAGE_MAX["app_users"])}, headers, _items, _next,
                    "application users"))
                if per_app is not None:
                    grants, unmatched = [], 0
                    for app in apps:
                        for assigned in per_app[app["id"]]:
                            email = email_by_id.get(assigned.get("id")) if isinstance(assigned, dict) else None
                            if email is None:
                                unmatched += 1
                                continue
                            grant: dict[str, Any] = {"email": email, "system": app.get("label") or app.get("name") or app["id"],
                                                     "revoked_at": None}
                            if day_of(assigned.get("created")):
                                grant["granted_at"] = day_of(assigned["created"])
                            grants.append(grant)
                    if unmatched:
                        run.note(f"application assignments: {unmatched} were for users not in the user list and were left out.")
                    run.note("application assignments: current assignments only, so revoked_at is null for every grant "
                             "and a removed assignment is not shown. Group-based assignments are listed as Okta returns them.")
        if config["include_mfa"]:
            fix = "Grant the API token's role, or the OAuth scope, okta.users.read, and run again."
            candidates = [uid for uid in accounts if status_of[uid] in ACTIVE | {"SUSPENDED", "PROVISIONED", "STAGED"}]
            budget = config["limits"].max_detail_calls
            if len(candidates) > budget:
                run.note(f"MFA factors were read for {budget} of {len(candidates)} users (max_detail_calls); the rest "
                         "have no mfa_enrolled. Raise max_detail_calls in the task for a full read.")
            for uid in candidates[:budget]:
                found = run.optional("MFA factors", fix, lambda u=uid: run.pages(f"{base}/users/{u}/factors", None, headers, _items, _next, "MFA factors"))
                if found is None:
                    break
                if found[1]:
                    accounts[uid]["mfa_enrolled"] = any(
                        isinstance(f, dict) and f.get("status") == "ACTIVE" and f.get("factorType") not in weak
                        for f in found[0])
        collections: dict[str, Any] = {"people": build_people(rows, groups, None), "accounts": [accounts[u] for u, _ in rows]}
        if grants is not None:
            collections["access_grants"] = grants
        return run.finish(SOURCE, collections)
    finally:
        client.close()
