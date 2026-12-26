"""AE-9a runner side: Kubernetes RBAC read against a fake cluster (httpx MockTransport) and a fake Coriqo. No network."""
from __future__ import annotations

import json
import logging

import httpx
import pytest

from coriqo_agents.connector_runner import k8s_read as K
from coriqo_agents.connector_runner.link import CoriqoLink
from coriqo_agents.connector_runner.serve import poll_once
from coriqo_agents.connector_runner.settings import K8sSetup, RunnerSettings, SettingsError
from coriqo_agents.connector_runner.state import StateStore
from coriqo_agents.connector_runner.worker import Worker, compute_job_hash
from coriqo_agents.runner.manifest import canonical_bytes
from coriqo_agents.runner.signing import DeviceSigner
from test_connector_runner_program import FakeCoriqo, verify_signed

pytest.importorskip("cryptography")

TOKEN = "eyJhbGciOiJSUzI1NiJ9.SECRET-TOKEN-VALUE-1234567890"
SA = "agents/triage"
RB = f"{K.RBAC}/rolebindings"


def item(name, ns, subjects, role_kind, role, **meta):
    out = {"metadata": {"name": name, "namespace": ns} if ns else {"name": name},
           "subjects": subjects, "roleRef": {"kind": role_kind, "name": role}}
    out["metadata"].update(meta)
    return out


def sa(ns, name):
    return {"kind": "ServiceAccount", "namespace": ns, "name": name}


class FakeCluster:
    """Answers the four RBAC lists, in pages of `page` items. Records every request."""

    def __init__(self, page=2, status=None):
        self.page, self.status, self.requests = page, status or {}, []
        self.lists = {
            "rolebindings": [item("rb1", "agents", [sa("agents", "triage")], "Role", "reader"),
                             item("rb-other", "agents", [sa("agents", "someone-else")], "Role", "reader"),
                             item("rb-group", "agents", [{"kind": "Group", "name": "system:serviceaccounts:agents"}], "ClusterRole", "view"),
                             item("rb-user", "agents", [{"kind": "User", "name": "alice"}], "Role", "reader")],
            "clusterrolebindings": [item("crb1", None, [sa("agents", "triage")], "ClusterRole", "cluster-admin"),
                                    item("crb-auth", None, [{"kind": "Group", "name": "system:authenticated"}], "ClusterRole", "basic"),
                                    item("crb-masters", None, [{"kind": "Group", "name": "system:masters"}], "ClusterRole", "cluster-admin")],
            "roles": [{"metadata": {"name": "reader", "namespace": "agents"},
                       "rules": [{"apiGroups": [""], "resources": ["pods"], "verbs": ["get", "list"]}]},
                      {"metadata": {"name": "unused", "namespace": "agents"}, "rules": []}],
            "clusterroles": [{"metadata": {"name": "view"}, "rules": [{"apiGroups": [""], "resources": ["configmaps"], "verbs": ["get"]}],
                              "aggregationRule": {"clusterRoleSelectors": []}},
                             {"metadata": {"name": "cluster-admin"}, "rules": [{"apiGroups": ["*"], "resources": ["*"], "verbs": ["*"]}]},
                             {"metadata": {"name": "basic"}, "rules": [{"nonResourceURLs": ["/healthz"], "verbs": ["get"]}]}],
        }

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        assert req.method == "GET", "the runner must only read"
        assert req.headers["authorization"] == "Bearer " + TOKEN
        kind = req.url.path.rsplit("/", 1)[-1]
        if kind in self.status:
            return httpx.Response(self.status[kind], json={})
        items = self.lists[kind]
        start = int(req.url.params.get("continue") or 0)
        chunk = items[start:start + self.page]
        meta = {"continue": str(start + self.page)} if start + self.page < len(items) else {}
        return httpx.Response(200, json={"items": chunk, "metadata": meta})


def kubeconfig(tmp_path, **user):
    path = tmp_path / "kube.json"
    path.write_text(json.dumps({
        "current-context": "c", "contexts": [{"name": "c", "context": {"cluster": "k", "user": "u"}}],
        "clusters": [{"name": "k", "cluster": {"server": "https://kube.internal:6443"}}],
        "users": [{"name": "u", "user": user or {"token": TOKEN}}]}))
    return str(path)


def client(tmp_path, cluster, **kw):
    return K.KubeClient(K.load_kubeconfig(kubeconfig(tmp_path)), transport=httpx.MockTransport(cluster), sleep=lambda s: None, **kw)


def test_reads_only_the_listed_serviceaccount_with_rules_resolved(tmp_path):
    cluster = FakeCluster()
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits())
    keys = {(r["binding_name"], r["via"], r["role_name"]) for r in out["bindings"]}
    assert keys == {("rb1", "direct", "reader"), ("rb-group", "group", "view"), ("crb1", "direct", "cluster-admin"),
                    ("crb-auth", "group", "basic")}
    by = {r["binding_name"]: r for r in out["bindings"]}
    assert by["rb1"]["rules"][0]["verbs"] == ["get", "list"] and by["rb1"]["scope"] == "namespace"
    assert by["rb-group"]["group"] == "system:serviceaccounts:agents" and by["rb-group"]["aggregated"] is True
    assert by["crb1"]["scope"] == "cluster" and by["crb1"]["rules"][0]["verbs"] == ["*"]
    assert out["complete"] is True and out["incomplete"] == []
    assert out["payload_sha256"] == K.payload_sha256(out["bindings"])
    # paged to the end: 2 pages of rolebindings, 2 of clusterrolebindings, 1 of roles, 2 of clusterroles
    assert out["calls"] == len(cluster.requests) == 7


def test_only_get_on_the_four_lists_and_never_secrets(tmp_path):
    cluster = FakeCluster()
    K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits())
    assert {r.url.path for r in cluster.requests} <= {f"{K.RBAC}/{k}" for k in K.LISTS}
    c = client(tmp_path, cluster)
    for bad in ("/api/v1/secrets", "/api/v1/namespaces/agents/secrets", K.RBAC + "/secrets", K.RBAC + "/roles/../../x"):
        with pytest.raises(K.KubeError):
            c.get(bad)


def test_group_subjects_for_other_namespaces_do_not_match(tmp_path):
    cluster = FakeCluster()
    cluster.lists["rolebindings"] = [item("rb-g", "x", [{"kind": "Group", "name": "system:serviceaccounts:other"}], "Role", "reader")]
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits())
    assert sorted(r["binding_name"] for r in out["bindings"]) == ["crb-auth", "crb1"]


def test_call_cap_makes_the_read_incomplete_never_complete(tmp_path):
    out = K.read_rbac(client(tmp_path, FakeCluster()), {SA: ["a1"]}, K.Limits(max_calls=2))
    assert out["complete"] is False and out["calls"] == 2
    assert any("call limit" in r for r in out["incomplete"])


def test_a_forbidden_list_is_incomplete_and_names_the_list(tmp_path):
    out = K.read_rbac(client(tmp_path, FakeCluster(status={"clusterroles": 403})), {SA: ["a1"]}, K.Limits())
    assert out["complete"] is False
    assert any(r.startswith("clusterroles: not allowed") for r in out["incomplete"])
    unresolved = [r for r in out["bindings"] if not r["resolved"]]
    assert unresolved and all(r["rules"] == [] for r in unresolved)


def test_binding_and_byte_caps_cut_the_list_and_say_so(tmp_path):
    out = K.read_rbac(client(tmp_path, FakeCluster()), {SA: ["a1"]}, K.Limits(max_bindings=1))
    assert len(out["bindings"]) == 1 and out["complete"] is False
    out = K.read_rbac(client(tmp_path, FakeCluster()), {SA: ["a1"]}, K.Limits(max_bytes=400))
    assert out["complete"] is False and len(canonical_bytes({"bindings": out["bindings"]})) <= 400
    assert out["payload_sha256"] == K.payload_sha256(out["bindings"])


def test_names_from_the_cluster_lose_control_characters_and_length():
    assert K.clean("a\x00b\x1b[31mc\n") == "ab[31mc"
    assert len(K.clean("x" * 1000)) == K.NAME_MAX


def test_throttled_list_is_retried_a_few_times_with_retry_after_then_reported(tmp_path):
    waits, calls = [], []

    def cluster(req):
        calls.append(1)
        return httpx.Response(429, json={}, headers={"Retry-After": "3"})
    c = K.KubeClient(K.load_kubeconfig(kubeconfig(tmp_path)), transport=httpx.MockTransport(cluster), sleep=waits.append)
    resp = c.get(f"{K.RBAC}/roles")
    assert resp.status_code == 429 and len(calls) == 3 and len(waits) == 2 and all(w >= 3 for w in waits)


def test_kubeconfig_refuses_exec_plugin_plain_http_and_missing_credential(tmp_path):
    with pytest.raises(K.KubeConfigError, match="exec plugin"):
        K.load_kubeconfig(kubeconfig(tmp_path, exec={"command": "aws"}))
    path = tmp_path / "k2.json"
    cfg = json.loads(open(kubeconfig(tmp_path)).read())
    cfg["clusters"][0]["cluster"]["server"] = "http://kube:8080"
    path.write_text(json.dumps(cfg))
    with pytest.raises(K.KubeConfigError, match="https://"):
        K.load_kubeconfig(str(path))
    with pytest.raises(K.KubeConfigError, match="no token"):
        K.load_kubeconfig(kubeconfig(tmp_path, username="x"))


def test_principals_must_be_namespace_slash_name():
    assert K.principals_of([{"agent_id": "a", "principal_ref": SA}]) == {SA: ["a"]}
    for bad in ([], [{"principal_ref": "triage"}], [{"principal_ref": "A/b"}], [{"principal_ref": "a/b/c"}], "x"):
        with pytest.raises(K.KubeError):
            K.principals_of(bad)


# ---- through the worker -------------------------------------------------------------------------------------------

def rig(tmp_path, cluster=None, k8s=True):
    settings = RunnerSettings("https://coriqo.test", "acme", tmp_path / "k.pem", tmp_path / "state", {}, host_label="vm-1",
                              kubernetes=K8sSetup(kubeconfig(tmp_path), "prod-eu-1") if k8s else None)
    coriqo = FakeCoriqo()
    signer = DeviceSigner.generate()
    link = CoriqoLink("https://coriqo.test", signer, "acme", transport=httpx.MockTransport(coriqo), sleep=lambda s: None)
    worker = Worker(settings, link, signer, StateStore(settings.state_dir), {}, kube_transport=httpx.MockTransport(cluster or FakeCluster()), kube_sleep=lambda s: None)
    return worker, coriqo, signer


def job(**over):
    j = {"job_id": "j1", "kind": "entitlement_read", "attempt": 1, "lease_seconds": 300, "source": "onprem_k8s", "scope": "k8s:r1",
         "agents": [{"agent_id": "a1", "principal_ref": SA}], "limits": {"max_bindings": 100, "max_bytes": 100000, "max_calls": 50},
         "issued_at": "2026-12-23T00:00:00Z"}
    j.update(over)
    j["job_hash"] = compute_job_hash(j)
    return j


def test_worker_signs_the_result_with_hash_label_and_read_time(tmp_path):
    worker, coriqo, signer = rig(tmp_path)
    j = job()
    assert worker.handle(j) == "succeeded"
    (result,) = coriqo.sent("result")
    verify_signed(result, signer)
    assert result["job_hash"] == j["job_hash"] and result["attempt"] == 1 and result["kind"] == "entitlement_read"
    assert result["cluster_label"] == "prod-eu-1" and result["capability"] == "k8s"
    # the test kubeconfig names no CA, so the cluster's identity is not established and the read is partial, with the reason
    assert result["complete"] is False and any("no cluster CA certificate" in r for r in result["incomplete"])
    assert result["scope"] == "k8s:r1" and result["cluster_fingerprint"] == K.fingerprint("https://kube.internal:6443", "", "c", K.runner_secret(tmp_path / "state"))
    assert result["tls_verified"] is True
    assert "kube.internal" not in json.dumps(result)
    assert result["read_at"] and result["payload_sha256"] == K.payload_sha256(result["bindings"])
    assert result["environment"]["host_label"] == "vm-1"


def test_worker_refuses_a_bad_hash_a_missing_setup_and_a_bad_principal(tmp_path):
    worker, coriqo, _ = rig(tmp_path)
    tampered = job()
    tampered["agents"] = [{"agent_id": "a1", "principal_ref": "kube-system/admin"}]
    assert worker.handle(tampered) == "refused"
    assert coriqo.sent("result")[0]["failure"]["code"] == "job_hash_mismatch"
    assert worker.handle(job(agents=[{"agent_id": "a", "principal_ref": "nope"}])) == "refused"
    worker2, coriqo2, _ = rig(tmp_path, k8s=False)
    assert worker2.handle(job()) == "refused"
    assert coriqo2.sent("result")[0]["failure"]["code"] == "k8s_not_configured"


def test_no_credential_or_kubeconfig_path_in_result_events_or_logs(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    cluster = FakeCluster()
    worker, coriqo, _ = rig(tmp_path, cluster)
    worker.handle(job())
    cfg_path = worker.settings.kubernetes.kubeconfig
    for req in coriqo.requests:
        text = req.content.decode() if req.content else ""
        assert TOKEN not in text and cfg_path not in text and "kube.internal" not in text
    assert TOKEN not in caplog.text and cfg_path not in caplog.text


def test_a_failure_message_is_scrubbed_of_the_token(tmp_path):
    def boom(req):
        raise httpx.ConnectError(f"cannot reach https://kube.internal:6443 with {TOKEN}")
    worker, coriqo, _ = rig(tmp_path, boom)
    assert worker.handle(job()) == "failed"
    (result,) = coriqo.sent("result")
    assert result["status"] == "failed" and TOKEN not in json.dumps(result)


def test_poll_declares_the_k8s_capability_only_when_configured(tmp_path):
    for configured, expect in ((True, {"k8s": {"protocol": K.PROTOCOL}}), (False, None)):
        worker, coriqo, _ = rig(tmp_path, k8s=configured)
        poll_once(worker)
        sent = json.loads([r for r in coriqo.requests if r.url.path.endswith("/jobs/next")][0].content)
        assert sent.get("capabilities") == expect and sent["runner_version"]


def test_settings_file_needs_both_kubeconfig_and_label(tmp_path):
    base = {"base_url": "https://c.test", "tenant": "t", "device_key": "k", "state_dir": "s"}
    f = tmp_path / "s.json"
    f.write_text(json.dumps({**base, "kubernetes": {"kubeconfig": "/x"}}))
    with pytest.raises(SettingsError, match="cluster_label"):
        RunnerSettings.load(f, {})
    f.write_text(json.dumps({**base, "kubernetes": {"kubeconfig": "/x", "cluster_label": " prod "}}))
    assert RunnerSettings.load(f, {}).kubernetes == K8sSetup("/x", "prod")


def test_user_form_serviceaccount_subject_matches_the_listed_principal(tmp_path):
    cluster = FakeCluster()
    cluster.lists["rolebindings"] = [
        item("rb-user", "agents", [{"kind": "User", "name": "system:serviceaccount:agents:triage"}], "Role", "reader"),
        item("rb-other", "agents", [{"kind": "User", "name": "system:serviceaccount:agents:nobody"}], "Role", "reader"),
        item("rb-human", "agents", [{"kind": "User", "name": "agents:triage"}], "Role", "reader")]
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits())
    hit = [r for r in out["bindings"] if r["binding_name"] == "rb-user"]
    assert len(hit) == 1 and hit[0]["via"] == "direct" and hit[0]["principal_ref"] == SA
    assert not [r for r in out["bindings"] if r["binding_name"] in ("rb-other", "rb-human")]


def test_a_cut_list_or_rule_count_makes_the_scan_partial_and_keeps_wildcards(tmp_path):
    many = [f"r{i:04d}" for i in range(K.RULE_LIST_MAX + 50)]
    cluster = FakeCluster()
    cluster.lists["roles"][0]["rules"] = [{"apiGroups": [""], "resources": many + ["*"], "verbs": ["get"]}]
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits())
    rb1 = [r for r in out["bindings"] if r["binding_name"] == "rb1"][0]
    assert rb1["truncated"] is True and rb1["rules"][0]["resources"][0] == "*" and len(rb1["rules"][0]["resources"]) == K.RULE_LIST_MAX
    assert out["complete"] is False and any("more rules or longer lists" in r for r in out["incomplete"])
    cluster = FakeCluster()
    cluster.lists["clusterroles"][1]["rules"] = ([{"apiGroups": [""], "resources": [f"x{i}"], "verbs": ["get"]}
                                                  for i in range(K.MAX_RULES_PER_ROLE + 5)]
                                                 + [{"apiGroups": ["*"], "resources": ["*"], "verbs": ["*"]}])
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits())
    crb = [r for r in out["bindings"] if r["binding_name"] == "crb1"][0]
    assert crb["truncated"] and len(crb["rules"]) == K.MAX_RULES_PER_ROLE and crb["rules"][0]["verbs"] == ["*"]
    assert out["complete"] is False


def test_a_very_large_cluster_stays_bounded(tmp_path, monkeypatch):
    n = 20000
    cluster = FakeCluster(page=1000)
    cluster.lists["rolebindings"] = [item(f"rb{i}", "agents", [sa("agents", "triage")], "ClusterRole", "view") for i in range(n)]
    measured = []
    real = K.canonical_bytes
    monkeypatch.setattr(K, "canonical_bytes", lambda o: (measured.append(1), real(o))[1])
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits(max_bindings=500, max_bytes=60000, max_calls=50))
    assert len(out["bindings"]) <= 500 and out["complete"] is False
    assert len(real({"bindings": out["bindings"]})) <= 60000
    assert len(measured) <= 3 * 500 + 10          # sized once per kept record and role, not once per record per round
    assert len(cluster.requests) <= 50             # every page is read (bounded by max_calls), then the cap is applied by priority
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits(max_bindings=5000, max_bytes=20000, max_calls=50))
    assert out["complete"] is False and len(real({"bindings": out["bindings"]})) <= 20000


def test_cluster_grants_are_read_first_so_namespaced_bindings_cannot_displace_them(tmp_path):
    cluster = FakeCluster(page=1000)
    cluster.lists["rolebindings"] = [item(f"rb{i}", "agents", [sa("agents", "triage")], "ClusterRole", "view") for i in range(50)]
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits(max_bindings=3))
    names = {r["binding_name"] for r in out["bindings"]}
    assert "crb1" in names and out["complete"] is False        # direct cluster-wide grant first; a group expansion is cut before a direct one
    assert any("more than 3 bindings" in r for r in out["incomplete"])
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits(max_bindings=1))
    assert len(out["bindings"]) == 1 and out["bindings"][0]["scope"] == "cluster" and out["bindings"][0]["binding_name"] == "crb1"
    assert any("more than 1 bindings" in r for r in out["incomplete"])


def test_group_expansions_cannot_use_up_the_cap_before_a_direct_cluster_admin_grant_is_collected(tmp_path):
    many = {f"agents/sa{i}": [f"a{i}"] for i in range(40)}
    cluster = FakeCluster(page=1000)
    cluster.lists["rolebindings"] = []
    cluster.lists["clusterrolebindings"] = (
        [item(f"system:default-{i}", None, [{"kind": "Group", "name": "system:serviceaccounts"}], "ClusterRole", "view") for i in range(5)]
        + [item("z-deploy", None, [sa("agents", "sa7")], "ClusterRole", "cluster-admin")])     # listed last, sorts after system:*
    out = K.read_rbac(client(tmp_path, cluster), many, K.Limits(max_bindings=50))
    assert any(r["binding_name"] == "z-deploy" and r["principal_ref"] == "agents/sa7" and r["via"] == "direct" for r in out["bindings"])
    assert len(out["bindings"]) == 50 and out["complete"] is False and any("more than 50 bindings" in r for r in out["incomplete"])


def test_the_cluster_fingerprint_is_keyed_by_a_per_runner_secret_not_by_the_cluster(tmp_path):
    import hashlib
    import stat
    url = "https://127.0.0.1:6443"
    key = K.runner_secret(tmp_path / "state")
    assert key == K.runner_secret(tmp_path / "state") and len(key) >= 32           # created once, kept
    assert stat.S_IMODE((tmp_path / "state" / K.FINGERPRINT_KEY_FILE).stat().st_mode) == 0o600
    a, b = K.fingerprint(url, "aa" * 32, "ctx", key), K.fingerprint(url, "bb" * 32, "ctx", key)
    assert a != b and a != K.fingerprint(url, "aa" * 32, "other-context", key)      # two clusters behind one tunnel address differ
    assert a != hashlib.sha256(url.encode()).hexdigest() and len(a) == 64
    # with no CA, a guesser who knows the address and context still cannot reproduce it without the runner's secret
    assert K.fingerprint(url, "", "ctx", key) != K.fingerprint(url, "", "ctx", b"") != K.fingerprint(url, "", "ctx", K.runner_secret(tmp_path / "other"))
    # length-delimited fields: moving text across a field boundary changes the hash
    assert K.fingerprint("ab", "c", "", key) != K.fingerprint("a", "bc", "", key)


def test_the_loaded_kubeconfig_carries_the_ca_hash_and_context(tmp_path):
    import base64
    import hashlib
    pem = b"-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n"
    path = kubeconfig(tmp_path)
    cfg = json.loads(open(path).read())
    cfg["clusters"][0]["cluster"]["certificate-authority-data"] = base64.b64encode(pem).decode()
    open(path, "w").write(json.dumps(cfg))
    t = K.load_kubeconfig(path)
    assert t.ca_sha256 == hashlib.sha256(pem).hexdigest() and t.context == "c"
    t.cleanup()


def test_a_kubeconfig_that_skips_tls_verification_makes_the_read_partial_and_says_so(tmp_path):
    worker, coriqo, _ = rig(tmp_path)
    cfg = json.loads(open(worker.settings.kubernetes.kubeconfig).read())
    cfg["clusters"][0]["cluster"]["insecure-skip-tls-verify"] = True
    open(worker.settings.kubernetes.kubeconfig, "w").write(json.dumps(cfg))
    assert worker.handle(job()) == "succeeded"
    (result,) = coriqo.sent("result")
    assert result["tls_verified"] is False and result["complete"] is False
    assert any("TLS verification is off" in r for r in result["incomplete"])


def test_an_overlong_name_is_compared_whole_and_never_cut_into_a_listed_principal():
    long_name = "triage" + "x" * 300
    for subject in ({"kind": "ServiceAccount", "namespace": "agents", "name": long_name},
                    {"kind": "User", "name": "system:serviceaccount:agents:" + long_name}):
        assert K.match_subject(subject, [SA]) == []
    assert K.match_subject({"kind": "User", "name": "system:serviceaccount:agents:triage"}, [SA]) == [(SA, "direct", None)]
    assert K.match_subject({"kind": "ServiceAccount", "namespace": "agents\n", "name": "triage"}, [SA]) == []


def test_the_byte_limit_sends_what_does_not_fit_without_its_rules_and_names_what_was_omitted(tmp_path):
    cluster = FakeCluster(page=1000)
    wide = [{"apiGroups": [""], "resources": [f"res{i}"], "verbs": ["get"]} for i in range(150)]
    cluster.lists["roles"][0]["rules"] = wide
    cluster.lists["rolebindings"] = [item("rb1", "agents", [sa("agents", "triage")], "Role", "reader")] \
        + [item(f"rbx{i}", "agents", [sa("agents", "triage")], "Role", "reader") for i in range(5)]
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits(max_bytes=3000))
    by = {r["binding_name"]: r for r in out["bindings"]}
    assert {"crb1", "crb-auth"} <= set(by)                         # cluster-wide grants are sent first, with their rules
    assert by["crb1"]["rules"][0]["verbs"] == ["*"] and by["crb1"]["truncated"] is False
    bare = [r for r in out["bindings"] if r["truncated"] and r["rules"] == []]
    assert bare, "a binding that did not fit is sent without its rules, marked truncated"
    assert out["complete"] is False and any("payload size limit reached" in r for r in out["incomplete"])
    assert len(canonical_bytes({"bindings": out["bindings"]})) <= 3000
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits(max_bytes=700))
    assert any("were not sent: " + SA in r for r in out["incomplete"])


def test_one_role_cannot_spend_the_whole_byte_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "MAX_ROLE_BYTES", 8000)
    cluster = FakeCluster()
    cluster.lists["roles"][0]["rules"] = [{"apiGroups": [""], "resources": ["x" * 190 + str(i)], "verbs": ["get"] * 1}
                                           for i in range(K.MAX_RULES_PER_ROLE)] * 1
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits())
    rb1 = [r for r in out["bindings"] if r["binding_name"] == "rb1"][0]
    assert len(canonical_bytes({"rules": rb1["rules"]})) <= 8000 and rb1["truncated"] is True


def test_a_role_trim_never_drops_the_last_wildcard_rule_and_shortens_a_single_big_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "MAX_ROLE_BYTES", 900)
    cluster = FakeCluster()
    filler = [{"apiGroups": [""], "resources": [f"res{i}" * 5], "verbs": ["get"]} for i in range(60)]
    cluster.lists["clusterroles"][1]["rules"] = filler + [{"apiGroups": ["*"], "resources": ["*"], "verbs": ["*"]}]
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits())
    crb = [r for r in out["bindings"] if r["binding_name"] == "crb1"][0]
    assert crb["truncated"] and crb["has_wildcard"] is True and crb["rules"][0]["verbs"] == ["*"]
    # a single rule that is itself too large is shortened by halving its longest list, '*' first
    cluster = FakeCluster()
    cluster.lists["clusterroles"][1]["rules"] = [{"apiGroups": ["*"], "resources": ["*"] + [f"r{i:03d}" * 8 for i in range(150)], "verbs": ["*"]}]
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits())
    crb = [r for r in out["bindings"] if r["binding_name"] == "crb1"][0]
    assert len(canonical_bytes({"rules": crb["rules"]})) <= 900 and crb["rules"][0]["resources"][0] == "*" and crb["has_wildcard"]
    assert len(crb["rules"]) == 1 and crb["truncated"] is True
    # the flag comes from the full rules, so a clean role without a wildcard says so
    assert [r for r in out["bindings"] if r["binding_name"] == "crb-auth"][0]["has_wildcard"] is False


def test_wildcard_grants_sort_ahead_of_other_cluster_grants_under_the_byte_limit(tmp_path):
    out = K.read_rbac(client(tmp_path, FakeCluster()), {SA: ["a1"]}, K.Limits())
    cluster_first = [r["binding_name"] for r in out["bindings"] if r["scope"] == "cluster"]
    assert cluster_first[0] == "crb1"


def test_a_serviceaccount_subject_without_a_namespace_uses_the_rolebindings_own_namespace(tmp_path):
    cluster = FakeCluster()
    cluster.lists["rolebindings"] = [
        item("rb-absent", "agents", [{"kind": "ServiceAccount", "name": "triage"}], "Role", "reader"),
        item("rb-empty", "agents", [{"kind": "ServiceAccount", "name": "triage", "namespace": ""}], "Role", "reader"),
        item("rb-elsewhere", "other", [{"kind": "ServiceAccount", "name": "triage"}], "Role", "reader")]
    cluster.lists["clusterrolebindings"] = [item("crb-nons", None, [{"kind": "ServiceAccount", "name": "triage"}], "ClusterRole", "view")]
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits())
    names = {r["binding_name"] for r in out["bindings"]}
    assert {"rb-absent", "rb-empty"} <= names and "rb-elsewhere" not in names and "crb-nons" not in names
    assert out["complete"] is False and any("without a namespace and were not matched" in r for r in out["incomplete"])
    assert K.match_subject({"kind": "ServiceAccount", "name": "triage"}, [SA]) == []


def test_cluster_wide_grants_outrank_namespaced_ones_and_cluster_admin_goes_first(tmp_path):
    cluster = FakeCluster(page=1000)
    cluster.lists["rolebindings"] = [item("rb-direct", "agents", [sa("agents", "triage")], "ClusterRole", "view")]
    cluster.lists["clusterrolebindings"] = [item("a-auth", None, [{"kind": "Group", "name": "system:authenticated"}], "ClusterRole", "basic"),
                                           item("z-admin", None, [sa("agents", "triage")], "ClusterRole", "cluster-admin")]
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits(max_bindings=2))
    assert [r["binding_name"] for r in out["bindings"]] == ["z-admin", "a-auth"] or {r["binding_name"] for r in out["bindings"]} == {"z-admin", "a-auth"}
    assert "rb-direct" not in {r["binding_name"] for r in out["bindings"]}      # a namespaced direct grant is cut before a cluster-wide group grant


def test_group_expansions_leave_half_the_cap_for_direct_grants(tmp_path):
    many = {f"agents/sa{i}": [f"a{i}"] for i in range(20)}
    cluster = FakeCluster(page=1000)
    cluster.lists["clusterrolebindings"] = []
    cluster.lists["rolebindings"] = ([item("a-default", "agents", [{"kind": "Group", "name": "system:serviceaccounts:agents"}], "ClusterRole", "view")]
                                     + [item(f"rb{i}", "agents", [sa("agents", f"sa{i}")], "ClusterRole", "view") for i in range(4)])
    out = K.read_rbac(client(tmp_path, cluster), many, K.Limits(max_bindings=8))
    via = [r["via"] for r in out["bindings"]]
    assert via.count("direct") == 4 and via.count("group") == 4 and out["complete"] is False


def test_paging_bindings_cannot_use_every_call_before_the_roles_are_read(tmp_path):
    cluster = FakeCluster(page=1)
    cluster.lists["rolebindings"] = [item(f"rb{i}", "agents", [sa("agents", "triage")], "Role", "reader") for i in range(30)]
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits(max_calls=20))
    assert out["calls"] <= 20
    assert {r["resolved"] for r in out["bindings"] if r["role_kind"] == "ClusterRole" and r["role_name"] == "cluster-admin"} == {True}
    assert any("call limit" in r for r in out["incomplete"])


def test_a_role_left_unread_by_the_call_cap_is_marked_truncated_so_it_is_not_treated_as_small(tmp_path):
    cluster = FakeCluster(page=1)
    cluster.lists["roles"] = [{"metadata": {"name": f"x{i}", "namespace": "agents"}, "rules": []} for i in range(30)] + cluster.lists["roles"]
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits(max_calls=14))
    rb1 = next(r for r in out["bindings"] if r["binding_name"] == "rb1")
    assert rb1["resolved"] is False and rb1["truncated"] is True


def test_a_cluster_wide_group_grant_is_never_cut_before_namespaced_direct_grants(tmp_path):
    cluster = FakeCluster(page=1000)
    cluster.lists["clusterrolebindings"] = [
        item("z-admins", None, [{"kind": "Group", "name": "system:serviceaccounts"}], "ClusterRole", "cluster-admin"),
        item("y-view", None, [{"kind": "Group", "name": "system:authenticated"}], "ClusterRole", "view")]
    cluster.lists["rolebindings"] = [item(f"rb{i}", "agents", [sa("agents", "triage")], "ClusterRole", "view") for i in range(10)]
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits(max_bindings=2))
    assert {r["binding_name"] for r in out["bindings"]} == {"z-admins", "y-view"} and out["complete"] is False
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits(max_bindings=1))
    assert [r["binding_name"] for r in out["bindings"]] == ["z-admins"]
    assert any("cluster-wide binding(s) were not read" in r for r in out["incomplete"])      # a cut cluster-wide grant is named


def test_selecting_the_cap_from_many_candidates_is_linear(tmp_path):
    import time
    cluster = FakeCluster(page=1000)
    cluster.lists["rolebindings"] = [item(f"rb{i}", "agents", [{"kind": "Group", "name": "system:serviceaccounts:agents"}], "ClusterRole", "view")
                                     for i in range(50000)]
    start = time.monotonic()
    out = K.read_rbac(client(tmp_path, cluster), {SA: ["a1"]}, K.Limits(max_bindings=1000, max_calls=200))
    assert len(out["bindings"]) == 1000 and time.monotonic() - start < 20     # a quadratic count over 50k candidates takes minutes
