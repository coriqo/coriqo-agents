"""AE-9c runner side: HashiCorp Vault policy read against a fake Vault (httpx MockTransport) and a fake Coriqo. No network."""
from __future__ import annotations

import json
import logging

import httpx
import pytest

from coriqo_agents.connector_runner import vault_read as V
from coriqo_agents.connector_runner.link import CoriqoLink
from coriqo_agents.connector_runner.serve import poll_once
from coriqo_agents.connector_runner.settings import K8sSetup, RunnerSettings, SettingsError, VaultSetup
from coriqo_agents.connector_runner.state import StateStore
from coriqo_agents.connector_runner.worker import Worker, compute_job_hash
from coriqo_agents.runner.signing import DeviceSigner
from test_connector_runner_program import FakeCoriqo, verify_signed

pytest.importorskip("cryptography")

TOKEN = "hvs.SECRET-VAULT-TOKEN-VALUE-1234567890"
ADDRESS = "https://vault.internal:8200"
REF = "approle/agent-triage"
READER = 'path "secret/data/app/db" {\n  capabilities = ["read"]\n}\n'
WIDE = 'path "secret/data/*" { capabilities = ["read", "list"] }\npath "sys/policies/acl/*" { capabilities = ["read"] }\n'


class FakeVault:
    """Answers sys/auth, the role and the policies. Records every request and refuses to answer anything but a GET."""

    def __init__(self, role=None, policies=None, mounts=None, status=None):
        self.requests, self.status = [], status or {}
        self.mounts = mounts if mounts is not None else {"approle/": {"type": "approle", "accessor": "auth_approle_1"},
                                                         "token/": {"type": "token"}, "userpass/": {"type": "userpass"}}
        self.role = role if role is not None else {"token_policies": ["reader", "wide"], "policies": None}
        self.policies = policies if policies is not None else {"reader": READER, "wide": WIDE, "default": "", "root": ""}

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        assert req.method == "GET", "the runner must only read"
        assert req.headers["x-vault-token"] == TOKEN
        path = req.url.path.removeprefix("/v1/")
        assert V.is_allowed(path), f"a request for {path} left the allow-list"
        if path in self.status:
            return httpx.Response(self.status[path], json={"errors": []})
        if path == "sys/auth":
            return httpx.Response(200, json={"data": self.mounts})
        if path.startswith("sys/policies/acl/"):
            name = path.rsplit("/", 1)[-1]
            if name not in self.policies:
                return httpx.Response(404, json={"errors": []})
            return httpx.Response(200, json={"data": {"name": name, "policy": self.policies[name]}})
        if path == "auth/approle/role/agent-triage" or path == "auth/token/roles/agent-triage":
            return httpx.Response(200, json={"data": self.role})
        return httpx.Response(404, json={"errors": []})


def token_file(tmp_path):
    p = tmp_path / "vault.token"
    p.write_text(TOKEN + "\n")
    return str(p)


def client(tmp_path, vault, **kw):
    target = V.load_target(ADDRESS, token_file=token_file(tmp_path), token_env=None)
    return V.VaultClient(target, transport=httpx.MockTransport(vault), sleep=lambda s: None, **kw)


def read(tmp_path, vault=None, refs=(REF,), limits=None):
    vault = vault or FakeVault()
    return V.read_vault(client(tmp_path, vault), {r: ["a1"] for r in refs}, limits or V.Limits()), vault


def test_reads_the_role_its_policies_and_the_default_policy_and_nothing_else(tmp_path):
    out, vault = read(tmp_path)
    by = {r["policy_name"]: r for r in out["bindings"]}
    assert set(by) == {"reader", "wide", "default"} and by["default"]["via"] == "default" and by["reader"]["via"] == "role"
    assert by["reader"]["rules"] == [{"path": "secret/data/app/db", "capabilities": ["read"]}]
    assert {r["path"] for r in by["wide"]["rules"]} == {"secret/data/*", "sys/policies/acl/*"}
    assert out["complete"] is True and out["incomplete"] == [] and out["payload_sha256"] == V.payload_sha256(out["bindings"])
    assert [r.url.path for r in vault.requests] == ["/v1/sys/auth", "/v1/auth/approle/role/agent-triage", "/v1/sys/policies/acl/default",
                                                     "/v1/sys/policies/acl/reader", "/v1/sys/policies/acl/wide"]
    assert out["calls"] == len(vault.requests) == 5


@pytest.mark.parametrize("path", ["secret/data/x", "secret/metadata/x", "sys/raw/x", "sys/policies/acl", "sys/policies/acl/a/b",
                                  "sys/policies/acl/../../secret/data/x", "sys/policies/acl/%2e%2e", "sys/policies/acl/x?list=true",
                                  "sys/mounts", "sys/auth/", "auth/approle/role/x/secret-id", "auth/approle/role/x/role-id",
                                  "auth/approle/role/", "auth/approle/login", "auth/token/create", "auth/token/lookup-self",
                                  "identity/entity/id/x", "transit/decrypt/k", "/sys/auth", "v1/sys/auth", "", "auth//role/x",
                                  "auth/../sys/role/x", "database/creds/readonly", "sys/policies/acl/x\n", "sys/policies/acl/x y"])
def test_a_secret_or_any_other_path_is_refused_before_a_request_is_made(tmp_path, path):
    vault = FakeVault()
    with pytest.raises(V.VaultError, match="auth roles, ACL policies"):
        client(tmp_path, vault).get(path)
    assert vault.requests == []


def test_a_policy_name_that_is_a_path_is_never_requested(tmp_path):
    vault = FakeVault(role={"token_policies": ["../../secret/data/x", "a/b", "reader"]})
    out, _ = read(tmp_path, vault)
    assert all("secret" not in r.url.path for r in vault.requests)
    assert out["complete"] is False
    bad = [r for r in out["bindings"] if not r["resolved"]]
    assert bad and all(r["policy_name"] == "" and r["rules"] == [] for r in bad)
    assert any(r["policy_name"] == "reader" and r["resolved"] for r in out["bindings"])


def test_a_token_role_is_read_at_its_own_path_and_a_pattern_role_is_unresolved(tmp_path):
    vault = FakeVault(role={"allowed_policies": ["reader"], "allowed_policies_glob": []})
    out, _ = read(tmp_path, vault, refs=("token/agent-triage",))
    assert any(r.url.path == "/v1/auth/token/roles/agent-triage" for r in vault.requests)
    assert {r["policy_name"] for r in out["bindings"]} == {"reader", "default"} and out["complete"] is True
    glob = FakeVault(role={"allowed_policies": ["reader"], "allowed_policies_glob": ["team-*"]})
    out, _ = read(tmp_path, glob, refs=("token/agent-triage",))
    assert out["complete"] is False and any(not r["resolved"] and "allowed_policies_glob" in r["note"] for r in out["bindings"])
    empty = FakeVault(role={"allowed_policies": []})
    out, _ = read(tmp_path, empty, refs=("token/agent-triage",))
    assert out["complete"] is False


def test_a_missing_mount_an_unsupported_method_and_an_unreadable_role_are_unresolved_never_empty(tmp_path):
    out, _ = read(tmp_path, refs=("nomount/agent-triage", "userpass/agent-triage", "approle/other"))
    assert out["complete"] is False and len(out["bindings"]) == 3
    assert all(not r["resolved"] and r["policy_name"] == "" and r["rules"] == [] for r in out["bindings"])
    notes = " ".join(r["note"] for r in out["bindings"])
    assert "No auth method is mounted" in notes and "userpass is not read" in notes and "not found (404)" in notes


def test_when_the_auth_methods_cannot_be_listed_every_role_is_unresolved(tmp_path):
    out, vault = read(tmp_path, FakeVault(status={"sys/auth": 403}))
    assert out["complete"] is False and not out["bindings"][0]["resolved"] and len(vault.requests) == 1
    assert any("sys/auth: not allowed (403)" in x for x in out["incomplete"])


def test_the_default_policy_is_left_out_when_the_role_says_no_default_policy(tmp_path):
    out, vault = read(tmp_path, FakeVault(role={"token_policies": ["reader"], "token_no_default_policy": True}))
    assert {r["policy_name"] for r in out["bindings"]} == {"reader"}
    assert not any(r.url.path.endswith("/default") for r in vault.requests)


def test_a_role_with_no_policies_and_no_default_is_a_complete_empty_read(tmp_path):
    out, _ = read(tmp_path, FakeVault(role={"token_policies": [], "token_no_default_policy": True}))
    assert out["bindings"] == [] and out["complete"] is True


@pytest.mark.parametrize("role", [{"token_policies": "reader"}, {"token_policies": [1]}, {"token_policies": ["reader"], "policies": {"a": 1}}])
def test_a_role_field_that_is_not_a_list_of_names_is_unresolved_not_fewer_policies(tmp_path, role):
    out, _ = read(tmp_path, FakeVault(role=role))
    assert out["complete"] is False and any(not r["resolved"] and "not a list of names" in r["note"] for r in out["bindings"])


def test_a_policy_that_cannot_be_read_or_parsed_is_unresolved_and_broad_never_empty(tmp_path):
    for policies in ({"reader": 'path "x" { capabilities = ["read"] ', "wide": WIDE, "default": ""},
                      {"reader": 'path "x" { capabilities = <<EOF\nread\nEOF\n}', "wide": WIDE, "default": ""},
                      {"reader": 'path "x" { frobnicate = 1 }', "wide": WIDE, "default": ""},
                      {"reader": 'secret "x" { }', "wide": WIDE, "default": ""},
                      {"reader": 'path "x" { capabilities = "read" }', "wide": WIDE, "default": ""},
                      {"reader": 5, "wide": WIDE, "default": ""}):
        out, _ = read(tmp_path, FakeVault(policies=policies))
        bad = next(r for r in out["bindings"] if r["policy_name"] == "reader")
        assert bad["resolved"] is False and bad["rules"] == [] and out["complete"] is False
    out, _ = read(tmp_path, FakeVault(status={"sys/policies/acl/reader": 403}))
    assert next(r for r in out["bindings"] if r["policy_name"] == "reader")["resolved"] is False
    assert any("could not be read or understood" in x for x in out["incomplete"])


def test_the_parser_reads_hcl_json_comments_the_policy_shorthand_and_extra_keys():
    rules, cut = V.parse_policy('''
        # a comment
        name = "ignored"
        path "secret/data/app/*" {   // trailing comment
          capabilities = ["create", "read",
                          "update",]
          allowed_parameters = { "foo" = ["bar"], "baz" = [] }
          min_wrapping_ttl = "1s"
          control_group = { factor "ops" { identity { group_names = ["ops"] approvals = 1 } } }
        }
        /* block comment */
        path "sys/health" { policy = "read" }
        path "kv/old" { policy = "write" }
        path "kv/root" { policy = "sudo" }
        path "x/denied" { capabilities = ["deny"] }
    ''')
    by = {r["path"]: r["capabilities"] for r in rules}
    assert by["secret/data/app/*"] == ["create", "read", "update"] and by["sys/health"] == ["list", "read"]
    assert by["kv/old"] == ["create", "delete", "list", "read", "update"] and by["kv/root"][0] == "sudo" and by["x/denied"] == ["deny"]
    assert cut is False
    j, _ = V.parse_policy(json.dumps({"path": {"secret/*": {"capabilities": ["read"]}, "a/b": [{"capabilities": ["list"]}, {"policy": "deny"}]}}))
    assert {(r["path"], tuple(r["capabilities"])) for r in j} == {("secret/*", ("read",)), ("a/b", ("list",)), ("a/b", ("deny",))}
    assert V.parse_policy("") == ([], False) and V.parse_policy("# only a comment\n") == ([], False)


@pytest.mark.parametrize("text", ['path "a" { capabilities = ["read"] } path', 'path "a" {', 'path { }', 'path "a" "b" { }', 'path "a" = 5',
                                  'path "a" { capabilities = ["read" "list"] }', 'path "a" { capabilities = [{}] }', 'path "a\\q" { }',
                                  'path "a', '/* open', 'path "a" { policy = "frobnicate" }', 'import "x"', 'path "a" { capabilities = ["read"] } }',
                                  '{"path": {"a": {"capabilities": ["read"], "bogus": 1}}}', '{"path": []}', '{"other": {}}', '{"path": {"a": 1}}',
                                  '{"path": {"a": {"capabilities": "read"}}}', '{"path": {"a": {}}, "path": {}}', '{bad json',
                                  'path "a" { capabilities = ["read"] }\x00', "path 'a' { }", 'path "a" { capabilities = [ ' + '[' * 20 + ']' * 20 + ' ] }'])
def test_a_policy_the_parser_does_not_fully_understand_fails_closed(text):
    with pytest.raises(V.PolicyError):
        V.parse_policy(text)


def test_a_string_with_hcl_interpolation_is_unresolved_not_misread():
    for text in ('path "secret/${x"}" { capabilities = ["read"] }', 'path "secret/${var.a}/x" { capabilities = ["read"] }'):
        with pytest.raises(V.PolicyError, match="interpolation"):
            V.parse_policy(text)
    V.parse_policy('path "secret/data/{{identity.entity.name}}/*" { capabilities = ["read"] }')    # identity templates still read


def test_the_parser_is_bounded_on_length_tokens_and_depth():
    with pytest.raises(V.PolicyError, match="longer than"):
        V.parse_policy("# x\n" * (V.POLICY_TEXT_MAX // 4 + 1))
    with pytest.raises(V.PolicyError, match="too long"):
        V.parse_policy("[" + "a," * (V.TOKENS_MAX // 2 + 10) + "]")
    with pytest.raises(V.PolicyError, match="deeply"):
        V.parse_policy("path \"a\" { allowed_parameters = " + "{ \"k\" = " * 12 + "[]" + " }" * 12 + " }")
    with pytest.raises(V.PolicyError):
        V.parse_policy(None)
    with pytest.raises(V.PolicyError):
        V.parse_policy("[" * 50000)


def test_more_rules_than_the_limit_are_cut_and_sudo_wildcard_and_sys_rules_are_kept(tmp_path):
    many = "".join(f'path "secret/data/app/n{i:04d}" {{ capabilities = ["read"] }}\n' for i in range(V.RULES_MAX + 20))
    text = many + 'path "sys/mounts" { capabilities = ["read"] }\npath "x/y" { capabilities = ["sudo"] }\npath "z/*" { capabilities = ["list"] }\n'
    rules, cut = V.parse_policy(text)
    assert cut is True and len(rules) == V.RULES_MAX
    kept = {r["path"] for r in rules}
    assert {"sys/mounts", "x/y", "z/*"} <= kept
    out, _ = read(tmp_path, FakeVault(policies={"reader": text, "wide": WIDE, "default": ""}))
    assert next(r for r in out["bindings"] if r["policy_name"] == "reader")["truncated"] is True and out["complete"] is False


def test_an_overlong_path_or_capability_list_marks_the_policy_cut():
    rules, cut = V.parse_policy('path "' + "a" * 600 + '" { capabilities = ["read"] }')
    assert cut is True and len(rules[0]["path"]) == V.PATH_MAX
    caps = ", ".join(f'"c{i}"' for i in range(V.CAPS_PER_RULE_MAX + 5))
    rules, cut = V.parse_policy(f'path "a" {{ capabilities = ["sudo", {caps}] }}')
    assert cut is True and len(rules[0]["capabilities"]) == V.CAPS_PER_RULE_MAX and rules[0]["capabilities"][0] == "sudo"


def test_the_call_cap_makes_the_read_incomplete_and_names_the_policies_not_read(tmp_path):
    out, vault = read(tmp_path, limits=V.Limits(max_calls=3))
    assert len(vault.requests) == 3 and out["complete"] is False
    assert any("limit" in x for x in out["incomplete"])
    assert all(not r["resolved"] for r in out["bindings"] if r["policy_name"] in ("reader", "wide"))


def test_the_policy_cap_is_enforced_while_collecting_and_names_what_was_left(tmp_path):
    vault = FakeVault(role={"token_policies": [f"p{i}" for i in range(30)] + ["root"]}, policies={"root": "", "default": ""})
    out, _ = read(tmp_path, vault, limits=V.Limits(max_policies=4))
    assert len(vault.requests) <= 2 + 4 and out["complete"] is False
    assert any("not read because of a limit" in x for x in out["incomplete"])
    root = next(r for r in out["bindings"] if r["policy_name"] == "root")
    assert root["resolved"] is True                           # root is read first, so a cap never drops it


def test_a_throttled_answer_is_retried_a_few_times_with_retry_after_then_reported(tmp_path):
    sleeps = []
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(429, headers={"Retry-After": "7"}, json={})
    target = V.load_target(ADDRESS, token_file=token_file(tmp_path), token_env=None)
    c = V.VaultClient(target, transport=httpx.MockTransport(handler), sleep=sleeps.append, rng=lambda: 0.0)
    resp = c.get("sys/auth")
    assert resp.status_code == 429 and len(seen) == 3 and sleeps == [7.0, 7.0]


def test_the_byte_limit_sends_what_does_not_fit_without_its_rules_and_names_it(tmp_path):
    out, _ = read(tmp_path, limits=V.Limits(max_bytes=330))
    assert out["complete"] is False
    assert any("without its rules" in x or "were not sent" in x for x in out["incomplete"])
    assert all(r["truncated"] for r in out["bindings"] if not r["rules"] and r["resolved"] and r["policy_name"] != "default")


def test_load_target_refuses_plain_http_a_missing_or_empty_token_and_reads_a_token_env(tmp_path):
    with pytest.raises(V.VaultConfigError, match="https://"):
        V.load_target("http://vault:8200", token_file=token_file(tmp_path), token_env=None)
    with pytest.raises(V.VaultConfigError, match="token_file or token_env"):
        V.load_target(ADDRESS, token_file=None, token_env=None)
    with pytest.raises(V.VaultConfigError, match="could not be read") as e:
        V.load_target(ADDRESS, token_file=str(tmp_path / "nope"), token_env=None)
    assert str(tmp_path) not in str(e.value)
    empty = tmp_path / "e"
    empty.write_text("\n")
    with pytest.raises(V.VaultConfigError, match="empty"):
        V.load_target(ADDRESS, token_file=str(empty), token_env=None)
    assert V.load_target(ADDRESS + "/", token_file=None, token_env="T", environ={"T": " " + TOKEN + "\n"}).token == TOKEN
    with pytest.raises(V.VaultConfigError, match="empty"):
        V.load_target(ADDRESS, token_file=None, token_env="T", environ={})


def test_tls_is_verified_and_the_ca_file_is_used(tmp_path, monkeypatch):
    seen = {}
    real = httpx.Client

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)
    monkeypatch.setattr(V.httpx, "Client", spy)
    target = V.load_target(ADDRESS, token_file=token_file(tmp_path), token_env=None)
    V.VaultClient(target).close()
    assert seen["verify"] is True and seen["follow_redirects"] is False and seen["trust_env"] is False
    import ssl
    monkeypatch.setattr(V.ssl, "create_default_context", lambda cafile=None: ("ctx", cafile))
    ca = tmp_path / "ca.pem"
    ca.write_text("-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n")
    V.VaultClient(V.load_target(ADDRESS, token_file=token_file(tmp_path), token_env=None, ca_file=str(ca)))
    assert seen["verify"] == ("ctx", str(ca)) and ssl


def test_the_fingerprint_includes_the_ca_hash_and_an_unreadable_ca_file_is_refused(tmp_path):
    ca1, ca2 = tmp_path / "ca1.pem", tmp_path / "ca2.pem"
    ca1.write_text("one")
    ca2.write_text("two")
    t0 = V.load_target(ADDRESS, token_file=token_file(tmp_path), token_env=None)
    t1 = V.load_target(ADDRESS, token_file=token_file(tmp_path), token_env=None, ca_file=str(ca1))
    t2 = V.load_target(ADDRESS, token_file=token_file(tmp_path), token_env=None, ca_file=str(ca2))
    fps = {V.fingerprint(t.address, t.ca_sha256) for t in (t0, t1, t2)}
    assert len(fps) == 3 and all(len(f) == 64 for f in fps) and t1.ca_sha256 and not t0.ca_sha256
    assert V.fingerprint(ADDRESS) == V.fingerprint(ADDRESS, "")
    with pytest.raises(V.VaultError, match="CA file"):
        V.load_target(ADDRESS, token_file=token_file(tmp_path), token_env=None, ca_file=str(tmp_path / "missing.pem"))


def test_principals_must_be_mount_slash_role():
    assert V.principals_of([{"agent_id": "a", "principal_ref": "approle/agent-triage"},
                            {"agent_id": "b", "principal_ref": "team/approle/agent.v2"}]) == {"approle/agent-triage": ["a"], "team/approle/agent.v2": ["b"]}
    for bad in ("agent-triage", "approle/", "/agent", "approle/../x", "a/b/c/d/e/f", "approle/agent triage", "approle/ag%2fx", "approle/-x", "approle/agent\n", ""):
        with pytest.raises(V.VaultError, match="mount/role"):
            V.principals_of([{"agent_id": "a", "principal_ref": bad}])
    with pytest.raises(V.VaultError, match="no Vault roles"):
        V.principals_of([])
    with pytest.raises(V.VaultError, match="more than"):
        V.principals_of([{"agent_id": str(i), "principal_ref": f"a/b{i}"} for i in range(V.MAX_PRINCIPALS + 1)])


def test_names_from_vault_lose_control_characters_and_length():
    assert V.clean("a\x00b\u2028c\x7fd") == "abcd" and len(V.clean("x" * 999)) == V.NAME_MAX and V.clean(None) == ""


# ---- through the worker -------------------------------------------------------------------------------------------

def rig(tmp_path, vault=None, configured=True, **setup):
    vs = VaultSetup(ADDRESS, "vault-prod", token_file=token_file(tmp_path), **setup) if configured else None
    settings = RunnerSettings("https://coriqo.test", "acme", tmp_path / "k.pem", tmp_path / "state", {}, host_label="vm-1", vault=vs)
    coriqo = FakeCoriqo()
    signer = DeviceSigner.generate()
    link = CoriqoLink("https://coriqo.test", signer, "acme", transport=httpx.MockTransport(coriqo), sleep=lambda s: None)
    worker = Worker(settings, link, signer, StateStore(settings.state_dir), {}, vault_transport=httpx.MockTransport(vault or FakeVault()),
                    kube_sleep=lambda s: None)
    return worker, coriqo, signer


def job(**over):
    j = {"job_id": "j1", "kind": "entitlement_read", "attempt": 1, "lease_seconds": 300, "source": "onprem_vault", "scope": "vault:r1",
         "agents": [{"agent_id": "a1", "principal_ref": REF}], "limits": {"max_policies": 20, "max_bytes": 100000, "max_calls": 50},
         "issued_at": "2026-12-23T00:00:00Z"}
    j.update(over)
    j["job_hash"] = compute_job_hash(j)
    return j


def test_worker_signs_the_result_with_hash_label_read_time_and_a_fingerprint_not_the_address(tmp_path):
    worker, coriqo, signer = rig(tmp_path)
    j = job()
    assert worker.handle(j) == "succeeded"
    (result,) = coriqo.sent("result")
    verify_signed(result, signer)
    assert result["job_hash"] == j["job_hash"] and result["attempt"] == 1 and result["kind"] == "entitlement_read"
    assert result["cluster_label"] == "vault-prod" and result["capability"] == "vault" and result["protocol"] == V.PROTOCOL
    assert result["complete"] is True and result["scope"] == "vault:r1" and result["cluster_fingerprint"] == V.fingerprint(ADDRESS)
    assert "vault.internal" not in json.dumps(result) and result["read_at"]
    assert result["payload_sha256"] == V.payload_sha256(result["bindings"])


def test_worker_refuses_a_bad_hash_a_missing_setup_and_a_bad_principal(tmp_path):
    worker, coriqo, _ = rig(tmp_path)
    tampered = job()
    tampered["agents"] = [{"agent_id": "a1", "principal_ref": "approle/other"}]
    assert worker.handle(tampered) == "refused"
    assert coriqo.sent("result")[0]["failure"]["code"] == "job_hash_mismatch"
    assert worker.handle(job(agents=[{"agent_id": "a", "principal_ref": "secret/data/x/../y"}])) == "refused"
    worker2, coriqo2, _ = rig(tmp_path, configured=False)
    assert worker2.handle(job()) == "refused"
    assert coriqo2.sent("result")[0]["failure"]["code"] == "vault_not_configured"


def test_no_token_address_or_token_path_in_result_events_or_logs(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    worker, coriqo, _ = rig(tmp_path)
    worker.handle(job())
    path = worker.settings.vault.token_file
    for req in coriqo.requests:
        text = req.content.decode() if req.content else ""
        assert TOKEN not in text and path not in text and "vault.internal" not in text
    assert TOKEN not in caplog.text and path not in caplog.text


def test_a_failure_message_is_scrubbed_of_the_token_and_the_address(tmp_path):
    def boom(req):
        raise httpx.ConnectError(f"cannot reach {ADDRESS} with {TOKEN}")
    worker, coriqo, _ = rig(tmp_path, boom)
    assert worker.handle(job()) == "failed"
    (result,) = coriqo.sent("result")
    text = json.dumps(result)
    assert result["status"] == "failed" and TOKEN not in text and "vault.internal" not in text


def test_a_token_that_cannot_be_read_is_a_failed_result_that_does_not_quote_the_path(tmp_path):
    worker, coriqo, _ = rig(tmp_path)
    (tmp_path / "vault.token").unlink()
    assert worker.handle(job()) == "failed"
    (result,) = coriqo.sent("result")
    assert result["failure"]["code"] == "vault_read_failed" and str(tmp_path) not in json.dumps(result)


def test_poll_declares_the_vault_capability_only_when_configured_and_beside_k8s(tmp_path):
    for configured, expect in ((True, {"vault": {"protocol": V.PROTOCOL}}), (False, None)):
        worker, coriqo, _ = rig(tmp_path, configured=configured)
        poll_once(worker)
        sent = json.loads([r for r in coriqo.requests if r.url.path.endswith("/jobs/next")][0].content)
        assert sent.get("capabilities") == expect
    worker, coriqo, _ = rig(tmp_path)
    object.__setattr__(worker.settings, "kubernetes", K8sSetup("/x", "prod"))
    poll_once(worker)
    sent = json.loads([r for r in coriqo.requests if r.url.path.endswith("/jobs/next")][0].content)
    assert set(sent["capabilities"]) == {"vault", "k8s"}


def test_a_kubernetes_job_is_still_refused_without_kubernetes_settings_on_a_vault_runner(tmp_path):
    worker, coriqo, _ = rig(tmp_path)
    j = job(source="onprem_k8s", scope="k8s:r1", agents=[{"agent_id": "a1", "principal_ref": "agents/triage"}])
    assert worker.handle(j) == "refused"
    assert coriqo.sent("result")[0]["failure"]["code"] == "k8s_not_configured"


def test_settings_file_needs_an_https_address_a_label_and_exactly_one_token_source(tmp_path):
    base = {"base_url": "https://c.test", "tenant": "t", "device_key": "k", "state_dir": "s"}
    f = tmp_path / "s.json"
    for bad in ({"address": "http://v:8200", "cluster_label": "p", "token_file": "/t"}, {"address": ADDRESS, "token_file": "/t"},
                {"address": ADDRESS, "cluster_label": "p"}, {"address": ADDRESS, "cluster_label": "p", "token_file": "/t", "token_env": "T"}):
        f.write_text(json.dumps({**base, "vault": bad}))
        with pytest.raises(SettingsError, match="vault needs"):
            RunnerSettings.load(f, {})
    f.write_text(json.dumps({**base, "vault": {"address": ADDRESS, "cluster_label": " prod ", "token_env": "T", "ca_file": "/ca.pem"}}))
    assert RunnerSettings.load(f, {}).vault == VaultSetup(ADDRESS, "prod", None, "T", "/ca.pem")
    f.write_text(json.dumps(base))
    assert RunnerSettings.load(f, {}).vault is None
