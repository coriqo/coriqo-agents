"""Microsoft Entra ID reader: users, group and directory-role membership, MFA registration.

NOT RUN AGAINST A LIVE TENANT. Tested against recorded responses written by hand from the
documented shapes (tests/fixtures/people/entra_*.json). The fields each mapping depends on:

users           GET /v1.0/users?$select=id,mail,userPrincipalName,accountEnabled,userType,employeeId,
                employeeHireDate,department                      (User.Read.All)
                https://learn.microsoft.com/graph/api/user-list
last sign-in    GET /v1.0/users?$select=id,signInActivity        (AuditLog.Read.All; Entra ID P1 or P2)
                signInActivity.lastSuccessfulSignInDateTime, else lastSignInDateTime
                https://learn.microsoft.com/graph/api/resources/signinactivity
MFA             GET /v1.0/reports/authenticationMethods/userRegistrationDetails   (AuditLog.Read.All)
                value[].id (the user id), value[].isMfaRegistered
                https://learn.microsoft.com/graph/api/authenticationmethodsroot-list-userregistrationdetails
groups          GET /v1.0/groups?$select=id,displayName, then GET /v1.0/groups/{id}/members?$select=id
                (GroupMember.Read.All); direct members only; each member's @odata.type must be user
                https://learn.microsoft.com/graph/api/group-list-members
directory roles GET /v1.0/directoryRoles, then GET /v1.0/directoryRoles/{id}/members?$select=id
                (RoleManagement.Read.Directory); only roles that are activated in the tenant, and
                active assignments only (an eligible, not-yet-activated assignment is not listed)
                https://learn.microsoft.com/graph/api/directoryrole-list-members

Snapshot mapping:
  people[].email           mail, else userPrincipalName when it holds an @
  people[].employee_id     employeeId        people[].start_date  employeeHireDate
  people[].department      department        people[].groups      group displayName list
  people[].roles           directory role displayName list
  accounts[]               source "entra"; active = accountEnabled; mfa_enrolled = isMfaRegistered;
                           last_sign_in = the signInActivity day
Not mapped, and left out (a check that needs one says INCONCLUSIVE naming it): people.status,
people.end_date (Entra has no end date in v1.0 without a licence-gated property), people.manager_email
(one call per user), people.in_scope, accounts.deactivated_at, access_grants. Intune devices are not
mapped: the snapshot has no device collection.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

from .._upstream import UpstreamClient, UpstreamError, read_secret, env as _env
from .errors import SnapshotReadError
from ._remote import Run, build_people, day_of, email_of, parse_config, unique_by_email
from .snapshot import parse_date

GRAPH = "https://graph.microsoft.com/v1.0"
LOGIN_HOST = "login.microsoftonline.com"
SOURCE = "entra"
KEYS = {"tenant_id": "CORIQO_ENTRA_TENANT_ID", "client_id": "CORIQO_ENTRA_CLIENT_ID"}
FLAGS = ("include_groups", "include_roles", "include_mfa", "include_last_sign_in")
_TENANT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{1,252}$")
GRAPH_MAX_PAGE = 999


def _next(data: Any, _headers: Any, _url: str) -> tuple[str | None, None]:
    return (data.get("@odata.nextLink") if isinstance(data, dict) else None), None


def _items(data: Any) -> list[Any]:
    return data.get("value", []) if isinstance(data, dict) and isinstance(data.get("value"), list) else []


def _token(run: Run, config: Mapping[str, Any], environ: Mapping[str, str]) -> str:
    """A bearer token: the one in CORIQO_ENTRA_ACCESS_TOKEN, else client credentials with the client secret."""
    if environ.get("CORIQO_ENTRA_ACCESS_TOKEN") or environ.get("CORIQO_ENTRA_ACCESS_TOKEN_FILE"):
        token = run.required("the access token", lambda: read_secret("CORIQO_ENTRA_ACCESS_TOKEN", environ, what="the access token"))
        run.client.add_secret(token)
        return token
    secret = run.required("the client secret", lambda: read_secret("CORIQO_ENTRA_CLIENT_SECRET", environ, what="the client secret"))
    run.client.add_secret(secret)
    for name in ("tenant_id", "client_id"):
        if name not in config:
            raise SnapshotReadError([f"{name} is not set. Add it to people_source.json or {KEYS[name]}."])
    try:
        data, _ = run.client.request(
            "POST", f"https://{LOGIN_HOST}/{config['tenant_id']}/oauth2/v2.0/token",
            data={"client_id": config["client_id"], "client_secret": secret, "grant_type": "client_credentials",
                  "scope": "https://graph.microsoft.com/.default"})
    except UpstreamError as exc:  # the message is already redacted
        status = getattr(exc, "status", None)
        hint = ("check the tenant id, the client id, that the client secret has not expired and that it is the "
                "secret's value, not its id" if status in (400, 401) else "check the machine can reach Microsoft")
        raise SnapshotReadError([f"Entra ID did not issue a token ({exc}). To fix: {hint}."]) from None
    token = data.get("access_token") if isinstance(data, dict) else None
    if not isinstance(token, str) or not token:
        raise SnapshotReadError(["Entra ID answered without an access token. Check the app registration."])
    run.client.add_secret(token)
    return token


def read_entra(source: Mapping[str, Any] | None = None, *, environ: Mapping[str, str] | None = None,
               transport=None, today: str | None = None, **client_options: Any) -> dict[str, Any]:
    """The snapshot of an Entra ID tenant. `source` holds the settings (tenant_id, client_id, include_* flags,
    limits); secrets come from the environment. Raises `SnapshotReadError`."""
    environ = _env(environ)
    config = parse_config(source, reader=SOURCE, keys=KEYS, flags=FLAGS, environ=environ)
    tenant = config.get("tenant_id", "")
    if tenant and not _TENANT.match(tenant):
        raise SnapshotReadError([f"tenant_id {tenant!r} is not a tenant id or domain name."])
    limits = config["limits"]
    client = UpstreamClient(hosts=["graph.microsoft.com", LOGIN_HOST], limits=limits, transport=transport, **client_options)
    run = Run(SOURCE, client, today)
    try:
        headers = {"Authorization": f"Bearer {_token(run, config, environ)}", "Accept": "application/json"}
        top = str(min(limits.page_size, GRAPH_MAX_PAGE))

        def listing(path: str, select: str | None, label: str, paged: bool = True):
            # /directoryRoles and its members do not accept $top, so they are read without it.
            query = {k: v for k, v in (("$select", select), ("$top", top if paged else None)) if v}
            return run.pages(f"{GRAPH}{path}", query, headers, _items, _next, label)

        raw, complete = run.required("the users", lambda: listing(
            "/users", "id,mail,userPrincipalName,accountEnabled,userType,employeeId,employeeHireDate,department", "users"))
        if not complete:
            raise SnapshotReadError(["entra: the user list is incomplete (page cap reached), and a partial people "
                                     "list could hide a leaver. Raise max_pages in the task."])
        rows, accounts_by_id, no_email, guests = [], {}, 0, 0
        for user in raw:
            if not isinstance(user, dict) or not isinstance(user.get("id"), str):
                continue
            email = email_of(user.get("mail"), user.get("userPrincipalName"))
            if email is None:
                no_email += 1
                continue
            guests += user.get("userType") == "Guest"
            person: dict[str, Any] = {"email": email}
            if isinstance(user.get("employeeId"), str) and user["employeeId"]:
                person["employee_id"] = user["employeeId"]
            if parse_date(user.get("employeeHireDate")):
                person["start_date"] = day_of(user["employeeHireDate"])
            if isinstance(user.get("department"), str) and user["department"]:
                person["department"] = user["department"]
            account: dict[str, Any] = {"email": email, "source": SOURCE}
            if isinstance(user.get("accountEnabled"), bool):
                account["active"] = user["accountEnabled"]
            rows.append((user["id"], person))
            accounts_by_id[user["id"]] = account
        rows = unique_by_email(run, "users", rows)
        accounts_by_id = {uid: accounts_by_id[uid] for uid, _ in rows}
        if no_email:
            run.note(f"users: {no_email} had neither mail nor a userPrincipalName with an @ and were left out.")
        if guests:
            run.note(f"users: {guests} are guests (userType Guest). They are in the snapshot and in scope; "
                     "in_scope is not set.")
        run.note("not read: manager (one call per user), end date, account deactivation date, application "
                 "assignments, Intune devices (the snapshot has no device collection).")

        if config["include_mfa"]:
            reg = run.optional(
                "MFA registration", "Grant the application permission AuditLog.Read.All (the tenant needs Entra ID P1 "
                "or P2 for this report) and run again.",
                lambda: listing("/reports/authenticationMethods/userRegistrationDetails", None, "MFA registration"))
            if reg and reg[1]:
                by_id = {r.get("id"): r.get("isMfaRegistered") for r in reg[0] if isinstance(r, dict)}
                for uid, account in accounts_by_id.items():
                    if isinstance(by_id.get(uid), bool):
                        account["mfa_enrolled"] = by_id[uid]
        if config["include_last_sign_in"]:
            sign = run.optional(
                "last sign-in", "Grant the application permission AuditLog.Read.All (Entra ID P1 or P2) and run again.",
                lambda: listing("/users", "id,signInActivity", "last sign-in"))
            if sign and sign[1]:
                for item in sign[0]:
                    activity = item.get("signInActivity") if isinstance(item, dict) else None
                    if isinstance(activity, dict) and item.get("id") in accounts_by_id:
                        day = day_of(activity.get("lastSuccessfulSignInDateTime") or activity.get("lastSignInDateTime"))
                        if day:
                            accounts_by_id[item["id"]]["last_sign_in"] = day

        def members(path: str, paged: bool = True):
            def read(container_id: str) -> tuple[list[str], bool]:
                found, done = listing(f"{path}/{container_id}/members", "id", "members", paged)
                return [m["id"] for m in found if isinstance(m, dict) and isinstance(m.get("id"), str)
                        and str(m.get("@odata.type", "#microsoft.graph.user")).endswith(".user")], done
            return read

        groups = roles = None
        if config["include_groups"]:
            listed = run.optional(
                "groups", "Grant the application permission GroupMember.Read.All and run again.",
                lambda: listing("/groups", "id,displayName", "groups"))
            if listed and listed[1]:
                groups = run.memberships(
                    "groups", "Grant the application permission GroupMember.Read.All and run again.",
                    [(g["id"], g.get("displayName") or g["id"]) for g in listed[0] if isinstance(g, dict) and "id" in g],
                    members("/groups"))
                run.note("groups: direct members only; a member of a nested group is not listed under the outer group.")
        if config["include_roles"]:
            fix = "Grant the application permission RoleManagement.Read.Directory and run again."
            listed = run.optional("directory roles", fix, lambda: listing("/directoryRoles", "id,displayName", "directory roles", False))
            if listed and listed[1]:
                roles = run.memberships(
                    "directory roles", fix,
                    [(g["id"], g.get("displayName") or g["id"]) for g in listed[0] if isinstance(g, dict) and "id" in g],
                    members("/directoryRoles", False))
                run.note("directory roles: active assignments of activated roles only; a Privileged Identity "
                         "Management eligible assignment is not listed.")
        return run.finish(SOURCE, {
            "people": build_people(rows, groups, roles),
            "accounts": [accounts_by_id[uid] for uid, _ in rows],
        })
    finally:
        client.close()
