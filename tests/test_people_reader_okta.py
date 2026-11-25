"""The Okta reader, against hand-written Okta Management API responses (tests/fixtures/people/okta.json).
Not a live org. Covers the mapping, Link-header paging, 429 with Retry-After, a missing scope, a bad token
(and that no credential leaks) and the circuit breaker."""
from __future__ import annotations

from typing import Callable

import pytest

from _people_remote_helpers import TODAY, FakeTime, FakeUpstream, assert_no_secret, fixture, reply
from coriqo_agents.runner.people import READERS, SnapshotReadError, missing_for_check, read_snapshot, validate_snapshot
from coriqo_agents.runner.people.reader_okta import read_okta

FX = fixture("okta")
TOKEN = "00fake-okta-ssws-token-0001"
ENV = {"CORIQO_OKTA_DOMAIN": "example.okta.com", "CORIQO_OKTA_API_TOKEN": TOKEN}
NEXT = {"Link": '<https://example.okta.com/api/v1/users?after=PAGE2&limit=200>; rel="next", '
                '<https://example.okta.com/api/v1/users?limit=200>; rel="self"'}


def okta(hook: Callable | None = None) -> FakeUpstream:
    def handle(request):
        early = hook(request) if hook else None
        if early is not None:
            return early
        path, query = request.url.path.removeprefix("/api/v1/"), dict(request.url.params)
        if path == "users":
            if "filter" in query:
                return reply(FX["users_deprovisioned"])
            return reply(FX["users_page2"]) if "after" in query else reply(FX["users_page1"], headers=NEXT)
        if path == "groups":
            return reply(FX["groups"])
        if path == "apps":
            return reply(FX["apps"])
        kind, ident, tail = path.split("/")
        table = {"groups": FX["group_users"], "apps": FX["app_users"], "users": FX["factors"]}[kind]
        return reply(table.get(ident, []))
    return FakeUpstream(handle)


def run(upstream: FakeUpstream, source=None, **extra):
    return read_okta(source or {}, environ=ENV, transport=upstream.transport, today=TODAY, **(FakeTime().options() | extra))


def test_it_maps_users_groups_app_assignments_and_factors_and_is_a_valid_snapshot():
    upstream = okta()
    snapshot = run(upstream)
    assert validate_snapshot(snapshot) == [] and snapshot["source"] == "okta" and snapshot["as_of"] == TODAY
    people = {p["email"]: p for p in snapshot["people"]}
    assert sorted(people) == ["ada.okafor@example.test", "ben.ito@example.test", "cy.moreau@example.test"]
    assert people["ada.okafor@example.test"]["groups"] == ["Finance"] and people["ben.ito@example.test"]["groups"] == []
    assert (people["ada.okafor@example.test"]["employee_id"], people["ada.okafor@example.test"]["department"]) == ("E-100", "Finance")
    accounts = {a["email"]: a for a in snapshot["accounts"]}
    assert accounts["ada.okafor@example.test"] == {"email": "ada.okafor@example.test", "source": "okta", "active": True,
                                                  "last_sign_in": "2026-11-10", "mfa_enrolled": True}
    assert accounts["ben.ito@example.test"]["active"] is True  # PASSWORD_EXPIRED can still recover: treated as active
    assert accounts["ben.ito@example.test"]["mfa_enrolled"] is False  # only a security question: not MFA
    assert "last_sign_in" not in accounts["ben.ito@example.test"]  # lastLogin null: absent
    gone = accounts["cy.moreau@example.test"]
    assert gone["active"] is False and gone["deactivated_at"] == "2026-09-30" and "mfa_enrolled" not in gone
    assert snapshot["access_grants"] == [{"email": "ada.okafor@example.test", "system": "Ledger",
                                           "granted_at": "2024-02-06", "revoked_at": None}]
    notes = " ".join(snapshot["reader_notes"])
    assert "1 were for users not in the user list" in notes and "current assignments only" in notes
    assert upstream.hosts() == {"example.okta.com"} and upstream.count("/groups/g0/") == 0  # Everyone is not read
    assert upstream.count("/users/u3/factors") == 0  # a deprovisioned user has no factors to ask for
    assert all(r.headers["authorization"] == f"SSWS {TOKEN}" for r in upstream.requests)
    assert_no_secret(snapshot, TOKEN)


def test_it_is_registered_and_selected_by_name():
    assert READERS["okta"] is read_okta
    assert read_snapshot({"reader": "okta"}, environ=ENV, transport=okta().transport, today=TODAY, **FakeTime().options())["source"] == "okta"


def test_it_follows_the_link_header_and_never_keeps_a_partial_user_list():
    upstream = okta()
    run(upstream)
    assert upstream.count("after=PAGE2") == 1 and all("limit=" in str(r.url) for r in upstream.requests if r.url.path.endswith("/users"))
    with pytest.raises(SnapshotReadError, match="incomplete"):
        run(okta(), {"limits": {"max_pages": 1}})


def test_a_429_uses_okta_reset_header_or_retry_after():
    seen = {"n": 0}

    def hook(request):
        if request.url.path == "/api/v1/groups" and seen["n"] == 0:
            seen["n"] += 1
            return reply({"errorCode": "E0000047"}, 429, {"x-rate-limit-reset": "1800000012"})
    clock = FakeTime()
    snapshot = read_okta({}, environ=ENV, transport=okta(hook).transport, today=TODAY, **clock.options())
    assert 12.0 in clock.sleeps and snapshot["people"][0]["groups"]
    with pytest.raises(SnapshotReadError, match="asked to wait 900 seconds"):
        run(okta(lambda r: reply({}, 429, {"Retry-After": "900"}) if r.url.path == "/api/v1/users" else None))


def test_a_missing_scope_leaves_the_field_out_and_names_it():
    snapshot = run(okta(lambda r: reply({"errorCode": "E0000006"}, 403) if r.url.path.startswith(("/api/v1/apps", "/api/v1/groups")) else None))
    assert validate_snapshot(snapshot) == [] and "access_grants" not in snapshot
    assert all("groups" not in p for p in snapshot["people"])
    notes = " ".join(snapshot["reader_notes"])
    assert "okta.apps.read" in notes and "okta.groups.read" in notes
    assert missing_for_check(snapshot, [("access_grants", "granted_at!")])


def test_mfa_is_left_out_when_factors_are_refused():
    snapshot = run(okta(lambda r: reply({}, 403) if r.url.path.endswith("/factors") else None))
    assert all("mfa_enrolled" not in a for a in snapshot["accounts"]) and "okta.users.read" in " ".join(snapshot["reader_notes"])


def test_the_detail_budget_leaves_the_rest_absent_and_says_so():
    snapshot = run(okta(), {"limits": {"max_detail_calls": 1}})
    assert "access_grants" in snapshot and snapshot["people"][0]["groups"] == ["Finance"]  # one group, one app: each fits
    accounts = {a["email"]: a for a in snapshot["accounts"]}
    assert accounts["ada.okafor@example.test"]["mfa_enrolled"] is True and "mfa_enrolled" not in accounts["ben.ito@example.test"]
    assert "MFA factors were read for 1 of 2 users" in " ".join(snapshot["reader_notes"])
    # With no budget at all, a list that must be complete is left out whole, never half-read.
    none = run(okta(), {"limits": {"max_detail_calls": 0}})
    assert "access_grants" not in none and all("groups" not in p for p in none["people"])
    assert "max_detail_calls is 0" in " ".join(none["reader_notes"])


def test_a_rejected_token_is_refused_with_a_fix_and_no_credential_in_the_message():
    with pytest.raises(SnapshotReadError) as exc:
        run(okta(lambda r: reply({"errorSummary": f"Invalid token provided {TOKEN}"}, 401)))
    assert "refused the credential" in str(exc.value) and "expired" in str(exc.value)
    assert_no_secret(str(exc.value), TOKEN)
    with pytest.raises(SnapshotReadError, match="CORIQO_OKTA_API_TOKEN"):
        read_okta({}, environ={"CORIQO_OKTA_DOMAIN": "example.okta.com"}, today=TODAY)
    with pytest.raises(SnapshotReadError, match="not a host name"):
        read_okta({"domain": "https://evil.test/x?"}, environ=ENV, today=TODAY)
    with pytest.raises(SnapshotReadError, match="looks like a secret"):
        read_okta({"api_token": "x"}, environ=ENV, today=TODAY)


def test_a_next_link_to_another_host_is_never_followed():
    hostile = {"Link": '<https://attacker.example/api/v1/users?after=x>; rel="next"'}
    upstream = okta(lambda r: reply(FX["users_page1"], headers=hostile) if r.url.path == "/api/v1/users" and "after" not in str(r.url) else None)
    with pytest.raises(SnapshotReadError, match="refused a request to attacker.example"):
        run(upstream)
    assert "attacker.example" not in upstream.hosts()


def test_the_circuit_breaker_stops_a_failure_loop():
    upstream = okta(lambda r: reply({}, 503) if r.url.path.endswith("/factors") or r.url.path.startswith("/api/v1/apps") else None)
    snapshot = run(upstream)
    failing = [r for r in upstream.requests if r.url.path.endswith("/factors") or r.url.path.startswith("/api/v1/apps")]
    assert len(failing) <= 5  # four attempts, then the fifth failure opens the breaker and nothing more is sent
    assert "stopped calling example.okta.com" in " ".join(snapshot["reader_notes"])
    assert "access_grants" not in snapshot


def test_two_accounts_sharing_an_email_fail_the_read_and_name_vendor_ids_not_the_email():
    # Dropping either account could hide a leaver whose access is still active behind a current one.
    from coriqo_agents.runner.people._remote import unique_by_email
    rows = [("u1", {"email": "ada@example.test"}), ("u2", {"email": "bob@example.test"}),
            ("u3", {"email": "ada@example.test"})]
    with pytest.raises(SnapshotReadError) as err:
        unique_by_email(None, "users", rows)  # the run is not touched on the failure path
    text = " ".join(err.value.problems)
    assert "u1 and u3" in text and "ada@example.test" not in text
    assert unique_by_email(None, "users", rows[:2]) == rows[:2]
