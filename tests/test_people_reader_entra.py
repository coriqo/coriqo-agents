"""The Entra ID reader, against hand-written Microsoft Graph responses (tests/fixtures/people/entra.json).
Not a live tenant. Covers the mapping, paging, 429 with Retry-After, a missing permission, a bad token
(and that no credential leaks) and the circuit breaker."""
from __future__ import annotations

import json
from typing import Callable

import pytest

from _people_remote_helpers import TODAY, FakeTime, FakeUpstream, assert_no_secret, fixture, reply
from coriqo_agents.runner.people import READERS, SnapshotReadError, missing_for_check, read_snapshot, validate_snapshot
from coriqo_agents.runner.people.reader_entra import read_entra

FX = fixture("entra")
SECRET = "entra-secret-value-0001"
ENV = {"CORIQO_ENTRA_TENANT_ID": "contoso-test.onmicrosoft.com", "CORIQO_ENTRA_CLIENT_ID": "client-id-1",
       "CORIQO_ENTRA_CLIENT_SECRET": SECRET}


def graph(hook: Callable | None = None) -> FakeUpstream:
    def handle(request):
        early = hook(request) if hook else None
        if early is not None:
            return early
        path, query = request.url.path, dict(request.url.params)
        if path.endswith("/oauth2/v2.0/token"):
            return reply(FX["token"])
        if path == "/v1.0/users":
            if "signInActivity" in query.get("$select", ""):
                return reply(FX["sign_in"])
            return reply(FX["users_page2"] if "$skiptoken" in query else FX["users_page1"])
        if path.endswith("/userRegistrationDetails"):
            return reply(FX["mfa"])
        if path == "/v1.0/groups":
            return reply(FX["groups"])
        if path == "/v1.0/directoryRoles":
            return reply(FX["roles"])
        kind, _, rest = path.removeprefix("/v1.0/").partition("/")
        members = FX["group_members"] if kind == "groups" else FX["role_members"]
        return reply(members[rest.removesuffix("/members")])
    return FakeUpstream(handle)


def run(upstream: FakeUpstream, source=None, **extra):
    return read_entra(source or {}, environ=ENV, transport=upstream.transport, today=TODAY, **(FakeTime().options() | extra))


def test_it_maps_users_groups_roles_and_mfa_and_is_a_valid_snapshot():
    upstream = graph()
    snapshot = run(upstream)
    assert validate_snapshot(snapshot) == [] and snapshot["as_of"] == TODAY and snapshot["source"] == "entra"
    people = {p["email"]: p for p in snapshot["people"]}
    assert sorted(people) == ["ada.okafor@example.test", "ben.ito@example.test", "guest.auditor@partner.test"]
    ada = people["ada.okafor@example.test"]
    assert (ada["employee_id"], ada["start_date"], ada["department"]) == ("E-100", "2024-02-05", "Finance")
    assert ada["groups"] == ["All staff", "Finance Approvers"] and ada["roles"] == []
    assert people["ben.ito@example.test"]["roles"] == ["Global Reader"]
    assert "employee_id" not in people["ben.ito@example.test"]  # the API said null: absent, not guessed
    accounts = {a["email"]: a for a in snapshot["accounts"]}
    assert accounts["ada.okafor@example.test"] == {"email": "ada.okafor@example.test", "source": "entra", "active": True,
                                                  "mfa_enrolled": True, "last_sign_in": "2026-11-10"}
    assert accounts["ben.ito@example.test"]["active"] is False and accounts["ben.ito@example.test"]["mfa_enrolled"] is False
    assert "last_sign_in" not in accounts["ben.ito@example.test"]
    assert "mfa_enrolled" not in accounts["guest.auditor@partner.test"]  # not in the report: absent
    notes = " ".join(snapshot["reader_notes"])
    assert "1 are guests" in notes and "1 had neither mail" in notes and "Intune" in notes
    assert upstream.hosts() == {"graph.microsoft.com", "login.microsoftonline.com"}
    assert all(r.headers.get("authorization") in (None, "Bearer fake-entra-access-token-0001") for r in upstream.requests)
    assert_no_secret(snapshot, SECRET, "fake-entra-access-token-0001")


def test_it_is_registered_and_selected_by_name():
    assert READERS["entra"] is read_entra
    snapshot = read_snapshot({"reader": "entra"}, environ=ENV, transport=graph().transport, today=TODAY, **FakeTime().options())
    assert snapshot["source"] == "entra"


def test_it_follows_paging_and_stops_at_the_page_cap_without_a_partial_list():
    upstream = graph()
    run(upstream)
    assert upstream.count("skiptoken=PAGE2") == 1  # page two came from the nextLink, once
    with pytest.raises(SnapshotReadError, match="incomplete"):
        run(graph(), {"limits": {"max_pages": 1}})  # a partial people list could hide a leaver


def test_a_429_waits_for_retry_after_then_succeeds():
    seen = {"n": 0}

    def hook(request):
        if request.url.path == "/v1.0/users" and "signInActivity" not in str(request.url) and seen["n"] == 0:
            seen["n"] += 1
            return reply({"error": {"code": "TooManyRequests"}}, 429, {"Retry-After": "7"})

    clock = FakeTime()
    snapshot = read_entra({}, environ=ENV, transport=graph(hook).transport, today=TODAY, **clock.options())
    assert seen["n"] == 1 and 7.0 in clock.sleeps and len(snapshot["people"]) == 3
    with pytest.raises(SnapshotReadError, match="asked to wait 3600 seconds"):
        read_entra({}, environ=ENV, today=TODAY, **FakeTime().options(), transport=graph(
            lambda r: reply({}, 429, {"Retry-After": "3600"}) if r.url.path == "/v1.0/users" else None).transport)


def test_a_missing_permission_leaves_the_field_out_and_names_the_permission():
    def hook(request):
        if "userRegistrationDetails" in request.url.path or "signInActivity" in request.url.params.get("$select", ""):
            return reply({"error": {"code": "Authorization_RequestDenied"}}, 403)
        if request.url.path == "/v1.0/groups":
            return reply({}, 403)
    snapshot = run(graph(hook))
    assert validate_snapshot(snapshot) == []
    assert all("mfa_enrolled" not in a and "last_sign_in" not in a for a in snapshot["accounts"])
    assert all("groups" not in p for p in snapshot["people"]) and all("roles" in p for p in snapshot["people"])
    notes = " ".join(snapshot["reader_notes"])
    assert "AuditLog.Read.All" in notes and "GroupMember.Read.All" in notes
    assert missing_for_check(snapshot, [("accounts", "mfa_enrolled")])  # a check says INCONCLUSIVE naming it


def test_a_rejected_or_expired_token_is_refused_with_a_fix_and_no_credential_in_the_message():
    echo = {"error": "invalid_client", "error_description": f"secret {SECRET} is expired"}
    with pytest.raises(SnapshotReadError) as exc:
        run(graph(lambda r: reply(echo, 401) if r.url.path.endswith("/token") else None))
    assert "did not issue a token" in str(exc.value) and "expired" in str(exc.value)
    assert_no_secret(str(exc.value), SECRET)
    expired = "eyJhbGciOiJSUzI1NiJ9.expired-token-0002"
    with pytest.raises(SnapshotReadError) as exc:
        read_entra({}, environ={"CORIQO_ENTRA_ACCESS_TOKEN": expired}, today=TODAY, **FakeTime().options(),
                   transport=graph(lambda r: reply({"error": {"message": f"token {expired} expired"}}, 401)).transport)
    assert "refused the credential" in str(exc.value)
    assert_no_secret(str(exc.value), expired)
    with pytest.raises(SnapshotReadError, match="CORIQO_ENTRA_CLIENT_SECRET"):
        read_entra({}, environ={k: v for k, v in ENV.items() if k != "CORIQO_ENTRA_CLIENT_SECRET"}, today=TODAY)


def test_the_secret_can_come_from_a_file_and_never_from_the_task(tmp_path):
    path = tmp_path / "secret.txt"
    path.write_text(SECRET + "\n")
    env = {k: v for k, v in ENV.items() if k != "CORIQO_ENTRA_CLIENT_SECRET"} | {"CORIQO_ENTRA_CLIENT_SECRET_FILE": str(path)}
    assert read_entra({}, environ=env, transport=graph().transport, today=TODAY, **FakeTime().options())["people"]
    with pytest.raises(SnapshotReadError, match="looks like a secret"):
        read_entra({"client_secret": "x"}, environ=ENV, today=TODAY)


def test_the_circuit_breaker_stops_a_failure_loop():
    upstream = graph(lambda r: reply({}, 500) if "userRegistrationDetails" in r.url.path or "signInActivity" in r.url.params.get("$select", "")
                     or r.url.path.startswith("/v1.0/groups") or r.url.path.startswith("/v1.0/directoryRoles") else None)
    snapshot = run(upstream)
    after_users = [r for r in upstream.requests if r.url.host == "graph.microsoft.com"
                   and (r.url.path != "/v1.0/users" or "signInActivity" in r.url.params.get("$select", ""))]
    assert len(after_users) <= 5  # four attempts, then the fifth failure opens the breaker and nothing more is sent
    assert "stopped calling graph.microsoft.com" in " ".join(snapshot["reader_notes"])
    assert all("mfa_enrolled" not in a for a in snapshot["accounts"])
    assert json.dumps(snapshot)  # still a usable snapshot, with the gaps named


def test_a_task_limit_out_of_range_is_refused_not_clamped():
    with pytest.raises(SnapshotReadError, match="requests_per_second"):
        read_entra({"limits": {"requests_per_second": 500}}, environ=ENV)
    with pytest.raises(SnapshotReadError, match="unknown limit"):
        read_entra({"limits": {"turbo": 1}}, environ=ENV)
