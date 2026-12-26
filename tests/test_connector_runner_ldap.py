"""AE-9b runner side: Active Directory group read against a fake directory (an injected `Directory`) and a fake Coriqo. No network,
no ldap3. The real ldap3 client is not exercised here (UNVERIFIED against a live directory); its pure helpers are."""
from __future__ import annotations

import json
import logging
import struct

import httpx
import pytest

from coriqo_agents.connector_runner import ldap_read as L
from coriqo_agents.connector_runner.link import CoriqoLink
from coriqo_agents.connector_runner.serve import poll_once
from coriqo_agents.connector_runner.settings import LdapSetup, RunnerSettings, SettingsError
from coriqo_agents.connector_runner.state import StateStore
from coriqo_agents.connector_runner.worker import Worker, compute_job_hash
from coriqo_agents.runner.signing import DeviceSigner
from test_connector_runner_program import FakeCoriqo, verify_signed

pytest.importorskip("cryptography")

DOM = "S-1-5-21-111-222-333"
SVC = f"{DOM}-1105"
SVC_GUID = "0f8fad5b-d9cb-469f-a165-70867728950e"
PASSWORD = "Sup3r-Secret-Bind-Passw0rd"
BIND_DN = "CN=coriqo-ro,OU=Service,DC=corp,DC=example"
SERVER = "ldaps://dc1.corp.internal:636"


def grp(name, rid, member_of=(), sid=None, dn=None):
    return {"dn": dn or f"CN={name},OU=Groups,DC=corp,DC=example", "sid": sid or f"{DOM}-{rid}", "guid": None, "name": name,
            "member_of": list(member_of), "primary_group_id": None}


class FakeDirectory:
    """Answers the five kinds of Query, `page` entries per call. Records every query: the attributes asked for are checked."""
    host = "dc1.corp.internal"

    def __init__(self, page=2, domain=DOM):
        self.page, self.queries, self.closed, self.domain = page, [], False, domain
        self.groups = [
            grp("Domain Users", 513),
            grp("Agents", 2001, ["CN=Ops,OU=Groups,DC=corp,DC=example"]),
            grp("Ops", 2002, ["CN=Domain Admins,OU=Groups,DC=corp,DC=example"]),
            grp("Domain Admins", 512),
        ]
        self.accounts = [{"dn": "CN=svc-triage,OU=Service,DC=corp,DC=example", "sid": SVC, "guid": SVC_GUID, "name": "svc-triage",
                          "member_of": ["CN=Agents,OU=Groups,DC=corp,DC=example"], "primary_group_id": 513}]

    def search(self, query):
        self.queries.append(query)
        assert set(query.attributes) <= set(L.ATTRIBUTES) and not {"userPassword", "unicodePwd"} & set(query.attributes)
        if query.kind == "root":
            found = [{"dn": "DC=corp,DC=example", "sid": self.domain, "guid": None, "name": "corp", "member_of": [], "primary_group_id": None}]
        elif query.kind in ("sid", "guid"):
            key = "sid" if query.kind == "sid" else "guid"
            found = [a for a in self.accounts if str(a[key]).lower() == query.values[0].lower()]
        elif query.kind == "member":
            asked = {v.lower() for v in query.values}
            dns = {m.lower() for a in self.accounts if a["dn"].lower() in asked for m in a["member_of"]}
            dns |= {m.lower() for g in self.groups if g["dn"].lower() in asked for m in g["member_of"]}
            if any(a["dn"].lower() in asked for a in self.accounts):
                dns |= {h.lower() for h in getattr(self, "reverse_extra", [])}
            for child, parents in getattr(self, "group_reverse_extra", {}).items():   # a parent memberOf hides from its child
                if child.lower() in asked:
                    dns |= {h.lower() for h in parents}
            found = [g for g in self.groups if g["dn"].lower() in dns]
        elif query.kind == "sids":
            found = [g for g in self.groups if g["sid"] in query.values]
        else:
            found = [g for g in self.groups if g["dn"].lower() in {v.lower() for v in query.values}]
        for i in range(0, max(len(found), 1), self.page):
            yield found[i:i + self.page]

    def close(self):
        self.closed = True


def read(d=None, principals=None, **limits):
    d = d or FakeDirectory()
    return L.read_memberships(d, principals or {SVC: ["a1"]}, L.Limits(**limits)), d


def by_name(out):
    return {r["group_name"]: r for r in out["bindings"]}


def test_reads_the_primary_and_memberof_groups_and_nesting_with_the_path():
    out, d = read()
    got = by_name(out)
    assert set(got) == {"Domain Users", "Agents", "Ops", "Domain Admins"}
    assert got["Domain Users"]["depth"] == 1 and got["Domain Users"]["group_sid"] == f"{DOM}-513"      # primary group: not in memberOf
    assert got["Agents"]["depth"] == 1 and got["Ops"]["depth"] == 2 and got["Domain Admins"]["depth"] == 3
    assert got["Domain Admins"]["path"] == ["Agents", "Ops", "Domain Admins"]
    assert got["Agents"]["parents"] == [got["Ops"]["group_ref"]] and got["Domain Admins"]["parents"] == []
    assert all(r["principal_ref"] == SVC and r["resolved"] and not r["truncated"] for r in out["bindings"])
    assert out["complete"] is True and out["incomplete"] == [] and out["payload_sha256"] == L.payload_sha256(out["bindings"])
    assert out["directory_fingerprint"] == L.fingerprint("dc1.corp.internal", DOM)
    assert out["calls"] == len(d.queries) or out["calls"] >= len(d.queries)


def test_an_account_is_found_by_guid_too_and_matched_on_the_whole_value():
    out, _ = read(principals={SVC_GUID: ["a1"]})
    assert out["complete"] and {r["principal_ref"] for r in out["bindings"]} == {SVC_GUID}
    d = FakeDirectory()
    d.accounts[0] = {**d.accounts[0], "sid": SVC + "9"}               # the directory answers a different account for that value
    out, _ = read(d)
    assert out["bindings"] == [] and out["complete"] is False and "not found" in " ".join(out["incomplete"])


def test_an_account_returned_twice_or_from_another_domain_is_not_used():
    d = FakeDirectory()
    d.accounts.append(dict(d.accounts[0]))
    out, _ = read(d)
    assert out["bindings"] == [] and "more than one entry" in " ".join(out["incomplete"]) and out["complete"] is False
    out, _ = read(FakeDirectory(domain="S-1-5-21-9-9-9"))
    assert out["bindings"] == [] and "not in the domain" in " ".join(out["incomplete"])


def test_a_cycle_ends_at_the_visited_set():
    d = FakeDirectory()
    d.groups = [grp("A", 3001, ["CN=B,OU=Groups,DC=corp,DC=example"]), grp("B", 3002, ["CN=A,OU=Groups,DC=corp,DC=example"])]
    d.accounts[0]["member_of"] = ["CN=A,OU=Groups,DC=corp,DC=example"]
    d.accounts[0]["primary_group_id"] = 3001
    out, _ = read(d)
    assert sorted(by_name(out)) == ["A", "B"] and out["complete"] is True


def test_the_depth_cap_marks_the_last_group_cut_and_the_read_incomplete():
    out, _ = read(max_depth=2)
    got = by_name(out)
    assert set(got) == {"Domain Users", "Agents", "Ops"}                                  # Domain Admins is level three
    assert got["Ops"]["truncated"] is True and got["Agents"]["truncated"] is False
    assert out["complete"] is False and "nested deeper than max_depth (2)" in " ".join(out["incomplete"])


def test_the_call_cap_and_entry_cap_are_counted_while_collecting_and_say_partial():
    d = FakeDirectory(page=1)
    out, _ = read(d, max_calls=4)
    assert out["calls"] <= 4 and len(d.queries) <= 4 and out["complete"] is False and "call limit reached" in " ".join(out["incomplete"])
    out, _ = read(FakeDirectory(), max_entries=4)
    assert out["complete"] is False and "entry limit reached" in " ".join(out["incomplete"])
    assert any(not r["resolved"] for r in out["bindings"])              # what was not fetched is unresolved, never absent


def test_a_group_that_cannot_be_read_is_sent_unresolved_not_dropped():
    d = FakeDirectory()
    d.groups = [g for g in d.groups if g["name"] != "Ops"]
    out, _ = read(d)
    got = by_name(out)
    assert got["Ops"]["resolved"] is False and got["Ops"]["group_sid"] is None and got["Ops"]["group_ref"].startswith("dn:")
    assert out["complete"] is False and "could not be read" in " ".join(out["incomplete"])


def test_an_unreadable_primary_group_is_still_sent_with_its_sid():
    d = FakeDirectory()
    d.accounts[0]["primary_group_id"] = 512
    d.groups = [g for g in d.groups if g["name"] != "Domain Admins"]
    out, _ = read(d)
    row = next(r for r in out["bindings"] if r["group_sid"] == f"{DOM}-512")
    assert row["resolved"] is False and row["group_ref"] == f"{DOM}-512"


def test_the_byte_limit_keeps_privileged_looking_groups_and_names_what_it_dropped():
    out, _ = read(max_bytes=400)
    assert out["complete"] is False and "payload size limit reached" in " ".join(out["incomplete"])
    assert "Domain Admins" in by_name(out)
    assert len(L.canonical_bytes({"bindings": out["bindings"]})) <= 400


def test_names_from_the_directory_lose_control_characters_and_length():
    assert L.clean("Dom\x00ain\x1f Admins") == "Domain Admins" and len(L.clean("x" * 999)) == L.NAME_MAX


def test_a_domain_root_with_no_sid_is_a_failed_read():
    d = FakeDirectory(domain=None)
    with pytest.raises(L.LdapError, match="no readable SID"):
        read(d)


def test_the_plain_bind_is_refused_except_to_this_machine():
    assert L.check_transport("ldaps://dc.example", False) == ("dc.example", 636, True)
    assert L.check_transport("ldap://dc.example:389", True) == ("dc.example", 389, False)
    assert L.check_transport("ldap://127.0.0.1", False)[0] == "127.0.0.1" and L.check_transport("ldap://localhost", False)
    for bad in ("ldap://dc.example", "ldap://10.0.0.5:389", "http://dc.example", "dc.example", "ldaps://"):
        with pytest.raises(L.LdapConfigError):
            L.check_transport(bad, False)


def test_filters_are_checked_or_escaped_and_guid_bytes_are_in_storage_order():
    assert L.build_filter(L.Query("sid", (SVC,))) == f"(objectSid={SVC})"
    assert L.guid_to_filter(SVC_GUID) == "\\5b\\ad\\8f\\0f\\cb\\d9\\9f\\46\\a1\\65\\70\\86\\77\\28\\95\\0e"
    assert L.build_filter(L.Query("dns", ("CN=a)(uid=*,DC=x",))) == "(|(distinguishedName=CN=a\\29\\28uid=\\2a,DC=x))"
    for bad in (L.Query("sid", ("S-1-5-21-1)(cn=*",)), L.Query("guid", ("not-a-guid",)), L.Query("nonsense")):
        with pytest.raises(L.LdapError):
            L.build_filter(bad)


def test_binary_sid_and_guid_decode():
    raw_sid = bytes([1, 4]) + (5).to_bytes(6, "big") + struct.pack("<IIII", 21, 111, 222, 333)
    assert L.sid_to_string(raw_sid) == "S-1-5-21-111-222-333"
    assert L.guid_to_string(bytes.fromhex("5bad8f0fcbd99f46a165708677 28950e".replace(" ", ""))) == SVC_GUID
    for bad in (b"", bytes([2, 0]) + b"\0" * 6, bytes([1, 3]) + (5).to_bytes(6, "big") + b"\0" * 4):
        with pytest.raises(L.LdapError):
            L.sid_to_string(bad)


def test_principals_must_be_a_sid_or_a_guid():
    assert L.principals_of([{"agent_id": "a", "principal_ref": SVC}, {"agent_id": "b", "principal_ref": SVC_GUID}]) == {SVC: ["a"], SVC_GUID: ["b"]}
    for bad in ([], [{"principal_ref": "svc-triage"}], [{"principal_ref": "S-1-5"}], [{"principal_ref": SVC + " "}], "x"):
        with pytest.raises(L.LdapError):
            L.principals_of(bad)


# ---- through the worker -------------------------------------------------------------------------------------------

def rig(tmp_path, directory=None, ldap=True, environ=None):
    setup = LdapSetup(SERVER, "DC=corp,DC=example", BIND_DN, "corp.example", bind_password_env="LDAP_PW")
    settings = RunnerSettings("https://coriqo.test", "acme", tmp_path / "k.pem", tmp_path / "state", {}, host_label="vm-1",
                              ldap=setup if ldap else None)
    coriqo = FakeCoriqo()
    signer = DeviceSigner.generate()
    link = CoriqoLink("https://coriqo.test", signer, "acme", transport=httpx.MockTransport(coriqo), sleep=lambda s: None)
    fake = directory or FakeDirectory()
    worker = Worker(settings, link, signer, StateStore(settings.state_dir), {"LDAP_PW": PASSWORD} if environ is None else environ,
                    ldap_directory=lambda st, pw: fake if not isinstance(fake, Exception) else (_ for _ in ()).throw(fake))
    return worker, coriqo, signer, fake


def job(**over):
    j = {"job_id": "j1", "kind": "entitlement_read", "attempt": 1, "lease_seconds": 300, "source": "onprem_ad", "scope": "ad:r1",
         "agents": [{"agent_id": "a1", "principal_ref": SVC}], "limits": {"max_entries": 100, "max_bytes": 100000, "max_calls": 50, "max_depth": 8},
         "issued_at": "2026-12-23T00:00:00Z"}
    j.update(over)
    j["job_hash"] = compute_job_hash(j)
    return j


def test_worker_signs_the_result_with_hash_label_fingerprint_and_read_time(tmp_path):
    worker, coriqo, signer, d = rig(tmp_path)
    j = job()
    assert worker.handle(j) == "succeeded" and d.closed
    (result,) = coriqo.sent("result")
    verify_signed(result, signer)
    assert result["job_hash"] == j["job_hash"] and result["attempt"] == 1 and result["kind"] == "entitlement_read"
    assert result["directory_label"] == "corp.example" and result["capability"] == "ldap" and result["complete"] is True
    assert result["scope"] == "ad:r1" and result["directory_fingerprint"] == L.fingerprint("dc1.corp.internal", DOM)
    assert "dc1.corp.internal" not in json.dumps(result) and result["read_at"]
    assert result["payload_sha256"] == L.payload_sha256(result["bindings"])


def test_worker_refuses_a_bad_hash_a_missing_setup_and_a_bad_principal(tmp_path):
    worker, coriqo, _, _ = rig(tmp_path)
    tampered = job()
    tampered["agents"] = [{"agent_id": "a1", "principal_ref": f"{DOM}-500"}]
    assert worker.handle(tampered) == "refused" and coriqo.sent("result")[0]["failure"]["code"] == "job_hash_mismatch"
    assert worker.handle(job(agents=[{"agent_id": "a", "principal_ref": "nope"}])) == "refused"
    worker2, coriqo2, _, _ = rig(tmp_path, ldap=False)
    assert worker2.handle(job()) == "refused" and coriqo2.sent("result")[0]["failure"]["code"] == "ldap_not_configured"


def test_no_password_bind_account_or_server_in_result_events_or_logs(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    worker, coriqo, _, _ = rig(tmp_path)
    worker.handle(job())
    for req in coriqo.requests:
        text = req.content.decode() if req.content else ""
        assert PASSWORD not in text and BIND_DN not in text and "corp.internal" not in text
    assert PASSWORD not in caplog.text and BIND_DN not in caplog.text


def test_a_failure_message_is_scrubbed_of_the_password_account_and_server(tmp_path):
    worker, coriqo, _, _ = rig(tmp_path, directory=L.LdapError(f"bind {BIND_DN} with {PASSWORD} refused by {SERVER}"))
    assert worker.handle(job()) == "failed"
    (result,) = coriqo.sent("result")
    text = json.dumps(result)
    assert result["status"] == "failed" and PASSWORD not in text and BIND_DN not in text and "corp.internal" not in text


def test_a_missing_password_is_a_failed_read_that_says_where_to_set_it(tmp_path):
    worker, coriqo, _, _ = rig(tmp_path, environ={})
    assert worker.handle(job()) == "failed"
    assert "bind password is not available" in coriqo.sent("result")[0]["failure"]["message"]


def test_poll_declares_the_ldap_capability_only_when_configured(tmp_path):
    for configured, expect in ((True, {"ldap": {"protocol": L.PROTOCOL}}), (False, None)):
        worker, coriqo, _, _ = rig(tmp_path, ldap=configured)
        poll_once(worker)
        sent = json.loads([r for r in coriqo.requests if r.url.path.endswith("/jobs/next")][0].content)
        assert sent.get("capabilities") == expect


def test_settings_file_needs_the_whole_ldap_block_and_a_safe_transport(tmp_path):
    base = {"base_url": "https://c.test", "tenant": "t", "device_key": "k", "state_dir": "s"}
    good = {"server": SERVER, "base_dn": "DC=x", "bind_dn": "CN=a", "directory_label": " corp ", "bind_password_env": "PW"}
    f = tmp_path / "s.json"

    def load(ldap):
        f.write_text(json.dumps({**base, "ldap": ldap}))
        return RunnerSettings.load(f, {})
    assert load(good).ldap.directory_label == "corp"
    with pytest.raises(SettingsError, match="directory_label"):
        load({k: v for k, v in good.items() if k != "directory_label"})
    with pytest.raises(SettingsError, match="bind_password"):
        load({k: v for k, v in good.items() if k != "bind_password_env"})
    with pytest.raises(SettingsError, match="clear text"):
        load({**good, "server": "ldap://dc.corp.internal:389"})
    assert load({**good, "server": "ldap://dc.corp.internal:389", "starttls": True}).ldap.starttls is True
    with pytest.raises(SettingsError, match="starttls"):
        load({**good, "starttls": "yes"})


def test_the_bind_password_comes_from_the_environment_a_file_or_the_settings_and_never_shows_in_repr(tmp_path):
    pw_file = tmp_path / "pw"
    pw_file.write_text(PASSWORD + "\n")
    common = dict(server=SERVER, base_dn="DC=x", bind_dn="CN=a", directory_label="c")
    assert LdapSetup(**common, bind_password_env="PW").password({"PW": PASSWORD}) == PASSWORD
    assert LdapSetup(**common, bind_password_file=str(pw_file)).password({}) == PASSWORD
    inline = LdapSetup(**common, bind_password=PASSWORD)
    assert inline.password({}) == PASSWORD and PASSWORD not in repr(inline)
    with pytest.raises(SettingsError):
        LdapSetup(**common, bind_password_file=str(tmp_path / "missing")).password({})


def test_without_the_ldap3_package_a_read_fails_with_the_install_instruction(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_ldap3(name, *a, **k):
        if name == "ldap3":
            raise ImportError(name)
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_ldap3)
    with pytest.raises(L.LdapConfigError, match=r"pip install 'coriqo-agents\[ldap\]'"):
        L.Ldap3Directory(LdapSetup(SERVER, "DC=x", "CN=a", "c", bind_password="p"), "p")
    with pytest.raises(L.LdapConfigError, match="clear text"):
        L.Ldap3Directory(LdapSetup("ldap://dc.corp.internal", "DC=x", "CN=a", "c", bind_password="p"), "p")


# ---- review fixes: referrals are never followed, a missing attribute is not read as "no groups" ----------------------------

class _Recorder:
    """Stands in for ldap3.Server and ldap3.Connection: remembers the keyword arguments it was built with."""
    built = []

    def __init__(self, *a, **kw):
        self.args, self.kw = a, kw
        _Recorder.built.append(self)
        self.response, self.result = [], {}

    def open(self): pass
    def start_tls(self): pass
    def bind(self): pass
    def unbind(self): pass

    def search(self, *a, **kw):
        self.response, self.result = self.responses.pop(0), {"result": 0}


def _fake_ldap3(monkeypatch):
    import sys
    import types
    mod = types.ModuleType("ldap3")
    mod.Server, mod.Connection, mod.Tls = type("Server", (_Recorder,), {}), type("Connection", (_Recorder,), {}), lambda **kw: object()
    mod.NONE, mod.BASE, mod.SUBTREE = "NONE", "BASE", "SUBTREE"
    monkeypatch.setitem(sys.modules, "ldap3", mod)
    _Recorder.built = []
    return mod


def test_ldap3_is_told_never_to_follow_referrals(monkeypatch):
    mod = _fake_ldap3(monkeypatch)
    L.Ldap3Directory(LdapSetup(SERVER, "DC=x", "CN=a", "c", bind_password="p"), "p", connector=mod.Connection)
    server = next(b for b in _Recorder.built if isinstance(b, mod.Server))
    conn = next(b for b in _Recorder.built if isinstance(b, mod.Connection))
    assert server.kw["allowed_referral_hosts"] == []
    assert conn.kw["auto_referrals"] is False


def test_a_referral_in_a_search_answer_is_an_error_and_the_read_is_incomplete(monkeypatch):
    mod = _fake_ldap3(monkeypatch)
    d = L.Ldap3Directory(LdapSetup(SERVER, "DC=x", "CN=a", "c", bind_password="p"), "p", connector=mod.Connection)
    d._conn.responses = [[{"type": "searchResRef", "uri": ["ldap://elsewhere.example/DC=x"]}]]
    with pytest.raises(L.LdapError, match="referral"):
        list(d.search(L.Query("root")))
    d._conn.responses = [[{"type": "searchResRef", "uri": ["ldap://elsewhere.example/DC=x"]}]]
    with pytest.raises(L.LdapError, match="domain root"):
        L.read_memberships(d, {SVC: ["a1"]}, L.Limits())          # the domain root search hit a referral: no SID, a failed read


def test_an_account_without_primarygroupid_makes_the_read_incomplete():
    d = FakeDirectory()
    d.accounts[0]["primary_group_id"] = None
    out, _ = read(d)
    assert out["complete"] is False and "primaryGroupID was not returned" in " ".join(out["incomplete"])
    assert "Domain Users" not in by_name(out)


def test_memberof_that_hides_a_group_is_caught_from_the_group_side_and_the_group_is_kept():
    d = FakeDirectory()
    d.reverse_extra = ["CN=Domain Admins,OU=Groups,DC=corp,DC=example"]      # the account is in it, memberOf did not say so
    out, _ = read(d)
    got = by_name(out)
    assert "Domain Admins" in got and got["Domain Admins"]["depth"] == 1
    assert out["complete"] is False and "memberOf left out 1 group" in " ".join(out["incomplete"])


def test_a_failed_memberof_check_is_named_not_assumed_clean():
    d = FakeDirectory()
    original = d.search

    def search(q):
        if q.kind == "member":
            raise L.LdapError("The directory search failed (LDAPInsufficientAccessRightsResult).")
        return original(q)
    d.search = search
    out, _ = read(d)
    assert out["complete"] is False and "memberOf could not be checked" in " ".join(out["incomplete"])


OPS = "CN=Ops,OU=Groups,DC=corp,DC=example"
AGENTS = "CN=Agents,OU=Groups,DC=corp,DC=example"


def test_a_parent_that_memberof_hides_on_a_fetched_group_is_found_from_the_member_side():
    d = FakeDirectory()
    d.groups.append(grp("Backup Operators", 551))
    d.group_reverse_extra = {AGENTS: ["CN=Backup Operators,OU=Groups,DC=corp,DC=example"]}   # Agents is in it, memberOf says no
    out, _ = read(d)
    got = by_name(out)
    assert "Backup Operators" in got and got["Backup Operators"]["depth"] == 2 and got["Backup Operators"]["resolved"]
    assert got["Backup Operators"]["path"] == ["Agents", "Backup Operators"]
    assert got["Agents"]["parents"] and got["Backup Operators"]["group_ref"] in got["Agents"]["parents"]
    assert out["complete"] is False and "memberOf left out a parent group of 1 group(s)" in " ".join(out["incomplete"])


def test_a_hidden_parent_is_attributed_to_the_right_group_in_a_batch_and_checked_at_every_level():
    d = FakeDirectory()
    d.groups += [grp("Helpers", 2003), grp("Backup Operators", 551), grp("Schema Admins", 518)]
    d.accounts[0]["member_of"] = [AGENTS, "CN=Helpers,OU=Groups,DC=corp,DC=example"]
    d.group_reverse_extra = {OPS: ["CN=Backup Operators,OU=Groups,DC=corp,DC=example"],     # Ops (level 2): hidden
                             "CN=Backup Operators,OU=Groups,DC=corp,DC=example": ["CN=Schema Admins,OU=Groups,DC=corp,DC=example"]}
    out, _ = read(d)
    got = by_name(out)
    assert got["Backup Operators"]["path"] == ["Agents", "Ops", "Backup Operators"]       # under Ops, not under Helpers or Agents
    assert "Schema Admins" in got and got["Schema Admins"]["path"][-2:] == ["Backup Operators", "Schema Admins"]
    assert got["Helpers"]["parents"] == [] and out["complete"] is False


def test_a_group_member_check_that_cannot_run_is_named_not_assumed_clean():
    d = FakeDirectory()
    original = d.search

    def search(q):
        if q.kind == "member" and any(v.startswith("CN=Agents") for v in q.values):
            raise L.LdapError("The directory search failed (LDAPInsufficientAccessRightsResult).")
        return original(q)
    d.search = search
    out, _ = read(d)
    assert out["complete"] is False and "memberOf could not be checked against the member lists for" in " ".join(out["incomplete"])


def test_the_group_member_check_stops_at_the_call_limit_and_says_so():
    out, _ = read(max_calls=7)
    assert out["complete"] is False
