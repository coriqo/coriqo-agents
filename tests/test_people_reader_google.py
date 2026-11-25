"""The Google Workspace reader, against hand-written Admin SDK Directory responses
(tests/fixtures/people/google.json). Not a live domain. Covers the mapping, pageToken paging, 429 with
Retry-After, a missing scope, a bad key or token (and that no credential leaks), the signed assertion and the
circuit breaker."""
from __future__ import annotations

import base64
import json
from typing import Callable
from urllib.parse import parse_qs

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from _people_remote_helpers import TODAY, FakeTime, FakeUpstream, assert_no_secret, fixture, reply
from coriqo_agents.runner.people import READERS, SnapshotReadError, missing_for_check, read_snapshot, validate_snapshot
from coriqo_agents.runner.people.reader_google import read_google

FX = fixture("google")
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PRIVATE_PEM = KEY.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                serialization.NoEncryption()).decode()
KEY_FILE = json.dumps({"type": "service_account", "client_email": "runner@coriqo-test.iam.gserviceaccount.com",
                       "private_key_id": "key-id-0001", "private_key": PRIVATE_PEM})
ENV = {"CORIQO_GOOGLE_SERVICE_ACCOUNT_JSON": KEY_FILE, "CORIQO_GOOGLE_ADMIN_EMAIL": "admin@example.test"}
ACCESS = FX["token"]["access_token"]
ADMIN = "/admin/directory/v1/"


def _unb64(part: str) -> bytes:
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


def google(hook: Callable | None = None) -> FakeUpstream:
    def handle(request):
        early = hook(request) if hook else None
        if early is not None:
            return early
        if request.url.host == "oauth2.googleapis.com":
            return reply(FX["token"])
        path, query = request.url.path.removeprefix(ADMIN), dict(request.url.params)
        if path == "users":
            return reply(FX["users_page2"] if query.get("pageToken") == "TOKEN2" else FX["users_page1"])
        if path == "groups":
            return reply(FX["groups"])
        if path == "customer/my_customer/roles":
            return reply(FX["roles"])
        if path == "customer/my_customer/roleassignments":
            return reply(FX["role_assignments"])
        return reply(FX["members"][path.split("/")[1]])
    return FakeUpstream(handle)


def run(upstream: FakeUpstream, source=None, environ=ENV, **extra):
    return read_google(source or {}, environ=environ, transport=upstream.transport, today=TODAY,
                       **(FakeTime().options() | extra))


def test_it_maps_users_groups_roles_and_2sv_and_is_a_valid_snapshot():
    upstream = google()
    snapshot = run(upstream)
    assert validate_snapshot(snapshot) == [] and snapshot["source"] == "google" and snapshot["as_of"] == TODAY
    people = {p["email"]: p for p in snapshot["people"]}
    ada = people["ada.okafor@example.test"]
    assert ada == {"email": "ada.okafor@example.test", "employee_id": "E-100", "manager_email": "cy.moreau@example.test",
                   "department": "Finance", "groups": ["Finance Approvers"], "roles": ["_SEED_ADMIN_ROLE"]}
    assert people["ben.ito@example.test"]["roles"] == ["Help Desk Admin"] and people["ben.ito@example.test"]["groups"] == []
    accounts = {a["email"]: a for a in snapshot["accounts"]}
    assert accounts["ada.okafor@example.test"] == {"email": "ada.okafor@example.test", "source": "google", "active": True,
                                                  "mfa_enrolled": True, "last_sign_in": "2026-11-10"}
    ben = accounts["ben.ito@example.test"]
    assert ben["active"] is False and ben["mfa_enrolled"] is False and "last_sign_in" not in ben  # 1970 means never
    assert "deactivated_at" not in ben  # Google gives no suspension date
    assert upstream.hosts() == {"admin.googleapis.com", "oauth2.googleapis.com"}
    assert_no_secret(snapshot, PRIVATE_PEM, "key-id-0001", ACCESS)


def test_it_is_registered_and_selected_by_name():
    assert READERS["google"] is read_google
    assert read_snapshot({"reader": "google"}, environ=ENV, transport=google().transport, today=TODAY,
                         **FakeTime().options())["source"] == "google"


def test_it_signs_a_delegation_assertion_for_only_the_scopes_it_needs():
    upstream = google()
    run(upstream)
    form = parse_qs(next(r for r in upstream.requests if r.url.host == "oauth2.googleapis.com").content.decode())
    assert form["grant_type"] == ["urn:ietf:params:oauth:grant-type:jwt-bearer"]
    head, claims, signature = form["assertion"][0].split(".")
    KEY.public_key().verify(_unb64(signature), f"{head}.{claims}".encode(), padding.PKCS1v15(), hashes.SHA256())
    body = json.loads(_unb64(claims))
    assert body["sub"] == "admin@example.test" and body["aud"] == "https://oauth2.googleapis.com/token"
    assert sorted(s.rsplit("/", 1)[1] for s in body["scope"].split()) == [
        "admin.directory.group.member.readonly", "admin.directory.group.readonly",
        "admin.directory.rolemanagement.readonly", "admin.directory.user.readonly"]
    narrow = google()
    run(narrow, {"include_groups": False, "include_roles": False})
    claims = parse_qs(next(r for r in narrow.requests if r.url.host == "oauth2.googleapis.com").content.decode())["assertion"][0].split(".")[1]
    assert json.loads(_unb64(claims))["scope"].endswith("admin.directory.user.readonly") and " " not in json.loads(_unb64(claims))["scope"]
    assert narrow.count("/groups") == 0 and narrow.count("roleassignments") == 0  # no scope asked, no call made


def test_it_follows_the_page_token_and_never_keeps_a_partial_user_list():
    upstream = google()
    run(upstream)
    assert upstream.count("pageToken=TOKEN2") == 1
    with pytest.raises(SnapshotReadError, match="incomplete"):
        run(google(), {"limits": {"max_pages": 1}})


def test_a_429_waits_for_retry_after_then_succeeds():
    seen = {"n": 0}

    def hook(request):
        if request.url.path.endswith("/groups") and seen["n"] == 0:
            seen["n"] += 1
            return reply({"error": {"code": 429}}, 429, {"Retry-After": "5"})
    clock = FakeTime()
    snapshot = read_google({}, environ=ENV, transport=google(hook).transport, today=TODAY, **clock.options())
    assert 5.0 in clock.sleeps and snapshot["people"][0]["groups"] == ["Finance Approvers"]
    with pytest.raises(SnapshotReadError, match="asked to wait 3600 seconds"):
        run(google(lambda r: reply({}, 429, {"Retry-After": "3600"}) if r.url.path.endswith("/users") else None))


def test_a_missing_scope_leaves_the_field_out_and_names_the_scope():
    snapshot = run(google(lambda r: reply({"error": {"code": 403}}, 403) if "roleassignments" in r.url.path or "/roles" in r.url.path else None))
    assert validate_snapshot(snapshot) == [] and all("roles" not in p for p in snapshot["people"])
    assert all("groups" in p for p in snapshot["people"])
    assert "admin.directory.rolemanagement.readonly" in " ".join(snapshot["reader_notes"])
    assert missing_for_check(snapshot, [("people", "roles")])
    no_2sv = fixture("google")
    for user in no_2sv["users_page1"]["users"] + no_2sv["users_page2"]["users"]:
        user.pop("isEnrolledIn2Sv")
    snapshot = run(google(lambda r: reply(no_2sv["users_page2" if "pageToken" in str(r.url) else "users_page1"])
                          if r.url.path.endswith("/users") else None))
    assert all("mfa_enrolled" not in a for a in snapshot["accounts"]) and "isEnrolledIn2Sv" in " ".join(snapshot["reader_notes"])


def test_a_bad_key_or_a_refused_token_is_refused_with_a_fix_and_no_credential_in_the_message():
    echo = {"error": "invalid_grant", "error_description": f"bad assertion; key {PRIVATE_PEM}"}
    with pytest.raises(SnapshotReadError) as exc:
        run(google(lambda r: reply(echo, 400) if r.url.host == "oauth2.googleapis.com" else None))
    assert "did not issue a token" in str(exc.value) and "domain-wide delegation" in str(exc.value)
    assert_no_secret(str(exc.value), PRIVATE_PEM, "key-id-0001", KEY_FILE)
    with pytest.raises(SnapshotReadError, match="not the JSON key file") as exc:
        run(google(), environ={**ENV, "CORIQO_GOOGLE_SERVICE_ACCOUNT_JSON": "private_key=hunter2"})
    assert_no_secret(str(exc.value), "hunter2")
    with pytest.raises(SnapshotReadError, match="not a valid RSA key") as exc:
        run(google(), environ={**ENV, "CORIQO_GOOGLE_SERVICE_ACCOUNT_JSON": json.dumps(
            {"client_email": "r@x.iam.gserviceaccount.com", "private_key": "-----BEGIN PRIVATE KEY-----\nnope\n-----END PRIVATE KEY-----"})})
    expired = "ya29.expired-google-token-0002"
    with pytest.raises(SnapshotReadError) as exc:
        run(google(lambda r: reply({"error": {"message": f"token {expired} expired"}}, 401)),
            environ={"CORIQO_GOOGLE_ACCESS_TOKEN": expired})
    assert "refused the credential" in str(exc.value)
    assert_no_secret(str(exc.value), expired)
    with pytest.raises(SnapshotReadError, match="CORIQO_GOOGLE_SERVICE_ACCOUNT_JSON"):
        run(google(), environ={"CORIQO_GOOGLE_ADMIN_EMAIL": "admin@example.test"})
    with pytest.raises(SnapshotReadError, match="admin_email is not set"):
        run(google(), environ={"CORIQO_GOOGLE_SERVICE_ACCOUNT_JSON": KEY_FILE})


def test_the_circuit_breaker_stops_a_failure_loop():
    upstream = google(lambda r: reply({}, 500) if "/groups" in r.url.path or "/roles" in r.url.path or "roleassignments" in r.url.path else None)
    snapshot = run(upstream)
    failing = [r for r in upstream.requests if r.url.host == "admin.googleapis.com" and "/users" not in r.url.path]
    assert len(failing) <= 5  # four attempts, then the fifth failure opens the breaker and nothing more is sent
    assert "stopped calling admin.googleapis.com" in " ".join(snapshot["reader_notes"])
    assert all("groups" not in p and "roles" not in p for p in snapshot["people"])
