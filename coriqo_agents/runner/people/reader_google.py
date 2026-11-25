"""Google Workspace reader: users, groups, 2-step verification state, administrator roles.

NOT RUN AGAINST A LIVE TENANT. Tested against recorded responses written by hand from the
documented shapes (tests/fixtures/people/google_*.json). The fields each mapping depends on:

users        GET https://admin.googleapis.com/admin/directory/v1/users?customer=my_customer&maxResults=500
             &projection=basic            scope admin.directory.user.readonly
             id, primaryEmail, suspended, archived, isEnrolledIn2Sv, isAdmin, lastLoginTime,
             externalIds[type=organization].value, relations[type=manager].value, organizations[].department
             https://developers.google.com/workspace/admin/directory/reference/rest/v1/users/list
groups       GET .../groups?customer=my_customer&maxResults=200, then GET .../groups/{id}/members?maxResults=200
             scopes admin.directory.group.readonly and admin.directory.group.member.readonly
             groups[].id, name; members[].id, type (only USER is used)
             https://developers.google.com/workspace/admin/directory/reference/rest/v1/groups/list
admin roles  GET .../customer/my_customer/roles?maxResults=100 and .../roleassignments?maxResults=200
             scope admin.directory.rolemanagement.readonly
             roles[].roleId, roleName; roleassignments[].roleId, assignedTo (the user id)
             https://developers.google.com/workspace/admin/directory/reference/rest/v1/roleAssignments/list

Snapshot mapping:
  people[].email         primaryEmail          people[].employee_id   externalIds organization value
  people[].manager_email relations manager     people[].department    first organization department
  people[].groups        group name list       people[].roles         admin role name list
  accounts[]             source "google"; active = not suspended and not archived; mfa_enrolled = isEnrolledIn2Sv;
                         last_sign_in = lastLoginTime day (left out for the 1970 epoch Google uses for "never")
Not mapped: people.status, start_date, end_date, in_scope, accounts.deactivated_at (Google gives no suspension
date), access_grants, deleted users (the default list leaves them out).

Credentials: a service account key with domain-wide delegation, impersonating a named administrator, or an access
token you issued yourself. Signing the service account assertion needs `cryptography` (the runner extra).
"""
from __future__ import annotations

import base64
import json
import re
from typing import Any, Mapping

from .._upstream import UpstreamClient, UpstreamError, env as _env, read_secret
from ._remote import Run, build_people, day_of, email_of, parse_config, unique_by_email
from .errors import SnapshotReadError

SOURCE = "google"
ADMIN = "https://admin.googleapis.com/admin/directory/v1"
TOKEN_URL = "https://oauth2.googleapis.com/token"  # fixed: never taken from the key file
SCOPE_BASE = "https://www.googleapis.com/auth/admin.directory."
KEYS = {"customer_id": "CORIQO_GOOGLE_CUSTOMER_ID", "admin_email": "CORIQO_GOOGLE_ADMIN_EMAIL"}
FLAGS = ("include_groups", "include_roles")
_CUSTOMER = re.compile(r"^(my_customer|C[0-9a-z]{3,30})$")
USER_FIELDS = ("nextPageToken,users(id,primaryEmail,suspended,archived,isEnrolledIn2Sv,isAdmin,lastLoginTime,"
               "externalIds,relations,organizations)")


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _signed_assertion(info: Mapping[str, Any], admin_email: str, scopes: list[str], now: int) -> str:
    try:
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import padding
    except ImportError:
        raise SnapshotReadError(["signing the Google service account assertion needs the runner extra: "
                                 "pip install 'coriqo-agents[runner]'."]) from None
    claims = {"iss": info["client_email"], "sub": admin_email, "scope": " ".join(scopes), "aud": TOKEN_URL,
              "iat": now, "exp": now + 3000}
    signing_input = (_b64(json.dumps({"alg": "RS256", "typ": "JWT"}).encode()) + "." + _b64(json.dumps(claims).encode()))
    try:
        key = serialization.load_pem_private_key(info["private_key"].encode(), password=None)
        signature = key.sign(signing_input.encode("ascii"), padding.PKCS1v15(), hashes.SHA256())
    except (ValueError, TypeError, AttributeError):
        raise SnapshotReadError(["the service account key could not be used to sign: the private_key in the key "
                                 "file is not a valid RSA key. Download a new key file."]) from None
    return signing_input + "." + _b64(signature)


def _token(run: Run, config: Mapping[str, Any], environ: Mapping[str, str], scopes: list[str]) -> str:
    if environ.get("CORIQO_GOOGLE_ACCESS_TOKEN") or environ.get("CORIQO_GOOGLE_ACCESS_TOKEN_FILE"):
        token = run.required("the access token", lambda: read_secret("CORIQO_GOOGLE_ACCESS_TOKEN", environ, what="the access token"))
        run.client.add_secret(token)
        return token
    raw = run.required("the service account key", lambda: read_secret(
        "CORIQO_GOOGLE_SERVICE_ACCOUNT_JSON", environ, what="the service account key (the JSON key file's text)"))
    run.client.add_secret(raw)
    try:
        info = json.loads(raw)
        if not (isinstance(info, dict) and isinstance(info.get("client_email"), str) and isinstance(info.get("private_key"), str)):
            raise ValueError
    except ValueError:
        raise SnapshotReadError(["the service account key is not the JSON key file Google issues (it needs "
                                 "client_email and private_key)."]) from None
    for secret in (info["private_key"], info.get("private_key_id")):
        run.client.add_secret(secret or "")
    if "admin_email" not in config:
        raise SnapshotReadError(["admin_email is not set. Name the administrator the service account acts as, in "
                                 "people_source.json or CORIQO_GOOGLE_ADMIN_EMAIL."])
    assertion = _signed_assertion(info, config["admin_email"], scopes, int(run.client.wall_time()))
    run.client.add_secret(assertion)
    try:
        data, _ = run.client.request("POST", TOKEN_URL, data={
            "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer", "assertion": assertion})
    except UpstreamError as exc:
        hint = ("check domain-wide delegation lists exactly these scopes for the service account's client id, that "
                "admin_email is an administrator, and that the key has not been deleted" if exc.status in (400, 401, 403)
                else "check the machine can reach Google")
        raise SnapshotReadError([f"Google did not issue a token ({exc}). To fix: {hint}."]) from None
    token = data.get("access_token") if isinstance(data, dict) else None
    if not isinstance(token, str) or not token:
        raise SnapshotReadError(["Google answered without an access token."])
    run.client.add_secret(token)
    return token


def _paged(base: Mapping[str, Any]):
    """next_page for Google's pageToken: the same URL with the token added to the same query."""
    def next_page(data: Any, _headers: Any, url: str) -> tuple[str | None, Mapping[str, Any] | None]:
        token = data.get("nextPageToken") if isinstance(data, dict) else None
        return (url, {**base, "pageToken": token}) if token else (None, None)
    return next_page


def read_google(source: Mapping[str, Any] | None = None, *, environ: Mapping[str, str] | None = None,
                transport=None, today: str | None = None, **client_options: Any) -> dict[str, Any]:
    """The snapshot of a Google Workspace domain. `source` holds the settings (admin_email, customer_id,
    include_* flags, limits); credentials come from the environment. Raises `SnapshotReadError`."""
    environ = _env(environ)
    config = parse_config(source, reader=SOURCE, keys=KEYS, flags=FLAGS, environ=environ)
    customer = config.get("customer_id", "my_customer")
    if not _CUSTOMER.match(customer):
        raise SnapshotReadError([f"customer_id {customer!r} is not my_customer or a Google customer id (starts with C)."])
    limits = config["limits"]
    scopes = [SCOPE_BASE + "user.readonly"]
    if config["include_groups"]:
        scopes += [SCOPE_BASE + "group.readonly", SCOPE_BASE + "group.member.readonly"]
    if config["include_roles"]:
        scopes.append(SCOPE_BASE + "rolemanagement.readonly")
    client = UpstreamClient(hosts=["admin.googleapis.com", "oauth2.googleapis.com"], limits=limits,
                            transport=transport, **client_options)
    run = Run(SOURCE, client, today)
    try:
        headers = {"Authorization": f"Bearer {_token(run, config, environ, scopes)}", "Accept": "application/json"}

        def listing(path: str, key: str, label: str, size_max: int, query: Mapping[str, Any]):
            base = {**query, "maxResults": min(limits.page_size, size_max)}
            return run.pages(f"{ADMIN}{path}", base, headers,
                             lambda data: data.get(key, []) if isinstance(data, dict) and isinstance(data.get(key), list) else [],
                             _paged(base), label)

        raw, complete = run.required("the users", lambda: listing(
            "/users", "users", "users", 500,
            {"customer": customer, "projection": "basic", "fields": USER_FIELDS}))
        if not complete:
            raise SnapshotReadError(["google: the user list is incomplete (page cap reached), and a partial people "
                                     "list could hide a leaver. Raise max_pages in the task."])
        rows, accounts, no_email = [], {}, 0
        for user in raw:
            if not isinstance(user, dict) or not isinstance(user.get("id"), str):
                continue
            email = email_of(user.get("primaryEmail"))
            if email is None:
                no_email += 1
                continue
            person: dict[str, Any] = {"email": email}
            ext = next((e.get("value") for e in user.get("externalIds") or [] if isinstance(e, dict) and e.get("type") == "organization"), None)
            if isinstance(ext, str) and ext:
                person["employee_id"] = ext
            manager = email_of(next((r.get("value") for r in user.get("relations") or []
                                     if isinstance(r, dict) and r.get("type") == "manager"), None))
            if manager:
                person["manager_email"] = manager
            department = next((o.get("department") for o in user.get("organizations") or []
                               if isinstance(o, dict) and o.get("department")), None)
            if isinstance(department, str):
                person["department"] = department
            account: dict[str, Any] = {"email": email, "source": SOURCE}
            if isinstance(user.get("suspended"), bool):
                account["active"] = not (user["suspended"] or user.get("archived") is True)
            if isinstance(user.get("isEnrolledIn2Sv"), bool):
                account["mfa_enrolled"] = user["isEnrolledIn2Sv"]
            if day_of(user.get("lastLoginTime")):
                account["last_sign_in"] = day_of(user["lastLoginTime"])
            rows.append((user["id"], person))
            accounts[user["id"]] = account
        rows = unique_by_email(run, "users", rows)
        if no_email:
            run.note(f"users: {no_email} had no primaryEmail and were left out.")
        if not any("mfa_enrolled" in a for a in accounts.values()):
            run.note("accounts[].mfa_enrolled: the API returned no isEnrolledIn2Sv for any user, so it is left out.")
        run.note("not read: start and end dates, account suspension date, deleted users, application access.")

        groups = roles = None
        if config["include_groups"]:
            fix = ("Add the scopes admin.directory.group.readonly and admin.directory.group.member.readonly to the "
                   "service account's domain-wide delegation and run again.")
            listed = run.optional("groups", fix, lambda: listing("/groups", "groups", "groups", 200, {"customer": customer}))
            if listed and listed[1]:
                def member_ids(gid: str) -> tuple[list[str], bool]:
                    found, done = listing(f"/groups/{gid}/members", "members", "group members", 200, {})
                    return [m["id"] for m in found if isinstance(m, dict) and m.get("type") == "USER"
                            and isinstance(m.get("id"), str)], done
                groups = run.memberships("groups", fix, [(g["id"], g.get("name") or g.get("email") or g["id"])
                                                         for g in listed[0] if isinstance(g, dict) and "id" in g], member_ids)
        if config["include_roles"]:
            fix = "Add the scope admin.directory.rolemanagement.readonly to the delegation and run again."
            defs = run.optional("admin roles", fix, lambda: listing(f"/customer/{customer}/roles", "items", "admin roles", 100, {}))
            given = run.optional("admin roles", fix, lambda: listing(
                f"/customer/{customer}/roleassignments", "items", "admin role assignments", 200, {}))
            if defs and given and defs[1] and given[1]:
                names = {str(r.get("roleId")): r.get("roleName") for r in defs[0] if isinstance(r, dict)}
                roles = {}
                for a in given[0]:
                    name = names.get(str(a.get("roleId"))) if isinstance(a, dict) else None
                    if name and isinstance(a.get("assignedTo"), str):
                        roles.setdefault(a["assignedTo"], set()).add(name)
                roles = {k: sorted(v) for k, v in roles.items()}
        return run.finish(SOURCE, {"people": build_people(rows, groups, roles),
                                   "accounts": [accounts[u] for u, _ in rows]})
    finally:
        client.close()
