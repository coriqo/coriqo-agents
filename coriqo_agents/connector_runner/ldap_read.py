"""AE-9b: read Active Directory (or LDAP) group memberships on this machine, for the accounts Coriqo names, and nothing else.

Coriqo sends a list of `objectSid` or `objectGUID` values (never a credential). This module looks each account up with the
read-only bind account that lives on THIS machine, then resolves the groups it belongs to:

    1. the domain root object (its SID tells which domain this directory is);
    2. each account, by objectSid or objectGUID, asking only for the attributes in `ATTRIBUTES` (no password or key attribute
       is ever requested);
    3. its primary group (`primaryGroupID` is not part of `memberOf`) and its `memberOf` groups;
    4. the groups those are nested into, level by level, to `max_depth` (a visited set stops a cycle).

Rules held here, each with a test:
- Read only: every call is a search; the plain bind is refused to any host but loopback (`check_transport`): LDAPS or StartTLS.
- The bind account, its password and the server address never leave this machine and never reach a log, an event or a result;
  failure text goes through `Redactor` built from those values. The password comes from the settings file, a file or the
  environment of this machine.
- Calls and entries are capped and counted while they are collected. A read that stops at a cap is `complete: false` with the
  reason, never an empty answer. A group that could not be read, or whose parents lie beyond the depth cap, is sent as
  unresolved or truncated; Coriqo classifies both high.
- An account is matched by the whole objectSid or objectGUID text, nothing shortened; an entry the directory returns for another
  value, another domain or twice is not used.
- The result carries `payload_sha256`, the hash of the canonical bytes of the records, so Coriqo can recompute it.

The `ldap3` package is optional (`pip install 'coriqo-agents[ldap]'`): without it a read fails with that instruction, and the
tests hand a fake `Directory` instead.
"""
from __future__ import annotations

import hashlib
import ipaddress
import re
import struct
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Optional, Protocol
from urllib.parse import urlsplit

from ..runner.manifest import canonical_bytes

KIND = "entitlement_read"
SOURCE = "onprem_ad"
CAPABILITY = "ldap"
#: The wire format of this read. Coriqo refuses a runner that does not declare at least this.
PROTOCOL = 1
PAGE_SIZE = 200
BATCH = 20
MAX_PRINCIPALS = 2000
NAME_MAX = 256
REF_MAX = 200
DEFAULT_MAX_CALLS = 200
DEFAULT_MAX_ENTRIES = 2000
DEFAULT_MAX_DEPTH = 8
MAX_DEPTH_LIMIT = 16
DEFAULT_MAX_BYTES = 1024 * 1024
#: The only attributes ever requested. No password, key, ticket or secret attribute is among them.
ATTRIBUTES = ("objectSid", "objectGUID", "sAMAccountName", "cn", "memberOf", "primaryGroupID", "distinguishedName")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]")   # includes lone surrogates, which cannot be encoded
SID = re.compile(r"^S-1-\d{1,12}(-\d{1,12}){1,15}$")
GUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
#: Relative ids and names whose groups the runner sends first when a cap forces it to drop some (Coriqo classifies; this only
#: decides what survives a byte limit).
_PRIORITY_RIDS = {512, 516, 517, 518, 519, 520, 526, 527, 544, 548, 549, 550, 551}


class LdapError(Exception):
    """The directory could not be read; the message is for the signed result, scrubbed by the caller."""


class LdapConfigError(LdapError):
    """The settings on this machine cannot be used; the message says what to change."""


def clean(value: Any, limit: int = NAME_MAX) -> str:
    """Untrusted text from the directory: control characters removed, length capped."""
    return _CONTROL.sub("", value if isinstance(value, str) else "")[:limit]


# ---- transport rules and the client interface ----------------------------------------------------------------------

def _loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def check_transport(server: str, starttls: bool) -> tuple[str, int, bool]:
    """(host, port, use_ssl). LDAPS, or LDAP upgraded with StartTLS. A plain bind is refused to every host but loopback."""
    parts = urlsplit(server)
    host = parts.hostname or ""
    if parts.scheme not in ("ldap", "ldaps") or not host:
        raise LdapConfigError("ldap.server must be written ldaps://host:636 (or ldap://host:389 with starttls on).")
    if parts.scheme == "ldaps":
        return host, parts.port or 636, True
    if not starttls and not _loopback(host):
        raise LdapConfigError("The runner does not send a bind password in clear text. Use ldaps://, or ldap:// with starttls "
                              "set to true.")
    return host, parts.port or 389, False


@dataclass(frozen=True)
class Query:
    """One search, described without LDAP syntax so a fake directory can answer it. `kind` is root, sid, guid, sids, dns or member."""
    kind: str
    values: tuple[str, ...] = ()
    attributes: tuple[str, ...] = ATTRIBUTES


class Directory(Protocol):
    """What the read needs from a directory. `search` yields one list of entries per call to the server (a page). An entry is
    {"dn", "sid", "guid", "name", "member_of": [dn], "primary_group_id": int | None}, text already decoded."""
    host: str

    def search(self, query: Query) -> Iterable[list[dict]]: ...

    def close(self) -> None: ...


def sid_to_string(raw: bytes) -> str:
    """A binary objectSid as `S-1-...` text."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) < 8 or raw[0] != 1:
        raise LdapError("objectSid is not a version 1 SID.")
    count = raw[1]
    if len(raw) != 8 + 4 * count:
        raise LdapError("objectSid has the wrong length.")
    authority = int.from_bytes(raw[2:8], "big")
    subs = struct.unpack("<" + "I" * count, raw[8:]) if count else ()
    return "S-1-" + str(authority) + "".join(f"-{s}" for s in subs)


def guid_to_string(raw: bytes) -> str:
    """A binary objectGUID as lower-case text (the first three fields are stored little-endian)."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) != 16:
        raise LdapError("objectGUID is not 16 bytes.")
    a, b, c = struct.unpack("<IHH", raw[:8])
    return f"{a:08x}-{b:04x}-{c:04x}-{raw[8:10].hex()}-{raw[10:].hex()}"


def guid_to_filter(guid: str) -> str:
    """An LDAP filter value for an objectGUID given as text: the bytes in storage order, each as \\xx."""
    if not GUID.match(guid):
        raise LdapError("Not a GUID.")
    h = guid.replace("-", "")
    raw = bytes.fromhex(h)
    stored = struct.pack("<IHH", int.from_bytes(raw[:4], "big"), int.from_bytes(raw[4:6], "big"), int.from_bytes(raw[6:8], "big")) + raw[8:]
    return "".join(f"\\{b:02x}" for b in stored)


def escape_filter(value: str) -> str:
    """RFC 4515 escaping of a value placed in a filter."""
    out: list[str] = []
    for ch in value:
        if ch in "\\*()\x00" or ord(ch) < 0x20 or ord(ch) > 0x7e:
            out.extend(f"\\{b:02x}" for b in ch.encode("utf-8", "replace"))
        else:
            out.append(ch)
    return "".join(out)


def build_filter(query: Query) -> str:
    """The LDAP filter for a Query. Every value is checked or escaped, so a name from the directory cannot change the filter."""
    if query.kind == "root":
        return "(objectClass=*)"
    if query.kind == "sid":
        (sid,) = query.values
        if not SID.match(sid):
            raise LdapError("Not a SID.")
        return f"(objectSid={sid})"
    if query.kind == "guid":
        (guid,) = query.values
        return f"(objectGUID={guid_to_filter(guid)})"
    if query.kind == "sids":
        if not all(SID.match(v) for v in query.values):
            raise LdapError("Not a SID.")
        return "(|" + "".join(f"(objectSid={v})" for v in query.values) + ")"
    if query.kind == "member":     # groups that list these DNs in `member`: the direct memberships, read from the group side
        if not query.values:
            raise LdapError("No DN to check.")
        terms = [f"(member={escape_filter(dn)})" for dn in query.values]
        return f"(&(objectClass=group){terms[0] if len(terms) == 1 else '(|' + ''.join(terms) + ')'})"
    if query.kind == "dns":
        return "(|" + "".join(f"(distinguishedName={escape_filter(v)})" for v in query.values) + ")"
    raise LdapError("Unknown search.")


class Ldap3Directory:
    """The real directory, through the optional ldap3 package. UNVERIFIED against a live Active Directory: the tests use a fake."""

    def __init__(self, setup: Any, password: str, *, timeout: float = 30.0, connector: Any = None):
        self.host, port, ssl_on = check_transport(setup.server, setup.starttls)
        self.base_dn, self.page_size = setup.base_dn, PAGE_SIZE
        try:
            import ldap3
        except ImportError:
            raise LdapConfigError("The ldap3 package is not installed on this machine. Install it with "
                                  "pip install 'coriqo-agents[ldap]', then restart the runner.") from None
        self._ldap3 = ldap3
        import ssl
        tls = ldap3.Tls(validate=ssl.CERT_REQUIRED, ca_certs_file=setup.ca_file) if (ssl_on or setup.starttls) else None
        # Referrals are never followed: ldap3 would otherwise present the bind account and password to whichever host the
        # directory names. No referral host is allowed, and a referral that comes back ends the read (see `search`).
        server = ldap3.Server(self.host, port=port, use_ssl=ssl_on, tls=tls, get_info=ldap3.NONE, connect_timeout=timeout,
                              allowed_referral_hosts=[])
        try:
            conn = (connector or ldap3.Connection)(server, user=setup.bind_dn, password=password, auto_bind=False, read_only=True,
                                                    receive_timeout=timeout, raise_exceptions=True, auto_referrals=False)
            conn.open()
            if setup.starttls and not ssl_on:
                conn.start_tls()
            conn.bind()
        except Exception as exc:  # noqa: BLE001 - ldap3's text can quote the account; only the class name is kept
            raise LdapError(f"The directory refused the connection or the bind ({type(exc).__name__}). Check server, "
                            "bind_dn, the password and the certificate in the runner settings.") from None
        self._conn = conn

    def search(self, query: Query) -> Iterator[list[dict]]:
        ldap3 = self._ldap3
        scope = ldap3.BASE if query.kind == "root" else ldap3.SUBTREE
        attrs = [a for a in query.attributes if a in ATTRIBUTES]
        cookie = None
        while True:
            try:
                self._conn.search(self.base_dn, build_filter(query), search_scope=scope, attributes=attrs,
                                  paged_size=self.page_size, paged_cookie=cookie)
            except Exception as exc:  # noqa: BLE001
                raise LdapError(f"The directory search failed ({type(exc).__name__}).") from None
            response = self._conn.response or []
            if any(e.get("type") == "searchResRef" for e in response) or (self._conn.result or {}).get("result") == 10:
                raise LdapError("The directory answered with a referral to another server. The runner does not follow "
                                "referrals (it would present the bind account to that server), so this search is incomplete.")
            yield [_entry(e) for e in response if e.get("type") == "searchResEntry"]
            controls = (self._conn.result or {}).get("controls") or {}
            cookie = (controls.get("1.2.840.113556.1.4.319") or {}).get("value", {}).get("cookie")
            if not cookie:
                return

    def close(self) -> None:
        try:
            self._conn.unbind()
        except Exception:  # noqa: BLE001
            pass


def _first(raw: dict, key: str) -> Any:
    vals = raw.get(key) or []
    return vals[0] if vals else None


def _text(value: Any) -> str:
    return value.decode("utf-8", "replace") if isinstance(value, (bytes, bytearray)) else str(value or "")


def _entry(e: dict) -> dict:
    """An ldap3 search result as the entry shape the read uses (binary SID and GUID decoded)."""
    raw = e.get("raw_attributes") or {}
    sid, guid, pg = _first(raw, "objectSid"), _first(raw, "objectGUID"), _first(raw, "primaryGroupID")
    pgid = int(_text(pg)) if pg is not None and _text(pg).isdigit() else None
    return {"dn": _text(e.get("dn")), "sid": sid_to_string(sid) if sid else None, "guid": guid_to_string(guid) if guid else None,
            "name": _text(_first(raw, "sAMAccountName") or _first(raw, "cn")), "primary_group_id": pgid,
            "member_of": [_text(v) for v in raw.get("memberOf") or []]}


# ---- the read ------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Limits:
    max_calls: int = DEFAULT_MAX_CALLS
    max_entries: int = DEFAULT_MAX_ENTRIES
    max_depth: int = DEFAULT_MAX_DEPTH
    max_bytes: int = DEFAULT_MAX_BYTES

    @classmethod
    def from_job(cls, raw: Any) -> "Limits":
        raw = raw if isinstance(raw, dict) else {}

        def num(key: str, default: int, hi: int) -> int:
            v = raw.get(key)
            return min(v, hi) if isinstance(v, int) and not isinstance(v, bool) and v > 0 else default
        return cls(num("max_calls", DEFAULT_MAX_CALLS, 5000), num("max_entries", DEFAULT_MAX_ENTRIES, 100000),
                   num("max_depth", DEFAULT_MAX_DEPTH, MAX_DEPTH_LIMIT), num("max_bytes", DEFAULT_MAX_BYTES, 8 * 1024 * 1024))


def principals_of(agents: Any) -> dict[str, list[str]]:
    """{objectSid or objectGUID text: [agent ids]} from the job. A value that is neither is refused."""
    if not isinstance(agents, list) or not agents:
        raise LdapError("The job lists no accounts to read.")
    if len(agents) > MAX_PRINCIPALS:
        raise LdapError(f"The job lists more than {MAX_PRINCIPALS} accounts.")
    out: dict[str, list[str]] = {}
    for a in agents:
        ref = a.get("principal_ref") if isinstance(a, dict) else None
        if not isinstance(ref, str) or not (SID.match(ref) or GUID.match(ref)):
            raise LdapError("Every principal_ref in the job must be an objectSid (S-1-5-21-...) or an objectGUID.")
        out.setdefault(ref, []).append(str(a.get("agent_id"))[:64])
    return out


def fingerprint(host: str, domain_sid: str) -> str:
    """sha256 of the directory server address and the domain SID: lets Coriqo notice a runner pointed at another directory under
    the same label, without learning the address. It is what the customer configured, not a verified directory identity."""
    return hashlib.sha256(f"{host.lower()}|{domain_sid}".encode("utf-8")).hexdigest()


def payload_sha256(records: list[dict]) -> str:
    return hashlib.sha256(canonical_bytes({"bindings": records})).hexdigest()


def _cn(dn: str) -> str:
    m = re.match(r"^CN=((?:\\.|[^,])*)", dn, re.I)
    return clean(re.sub(r"\\(.)", r"\1", m.group(1)) if m else "")


def _ref(entry: Optional[dict], dn: str) -> str:
    """The group's SID when it has one (also for a primary group that could not be read, known only by SID), else a hash of its DN."""
    sid = entry.get("sid") if entry else (dn[4:].upper() if dn.startswith("sid:") else None)
    return sid if isinstance(sid, str) and SID.match(sid) else "dn:" + hashlib.sha256(dn.lower().encode("utf-8")).hexdigest()[:24]


class _Budget:
    """Calls and entries, counted while they are collected."""

    def __init__(self, directory: Directory, limits: Limits):
        self.directory, self.limits = directory, limits
        self.calls = self.entries = 0
        self.incomplete: list[str] = []
        self.stopped = False

    def run(self, query: Query, what: str) -> Iterator[dict]:
        try:
            pages = iter(self.directory.search(query))
            while True:
                if self.calls >= self.limits.max_calls:
                    self.stopped = True
                    self.incomplete.append(f"{what}: call limit reached")
                    return
                self.calls += 1
                page = next(pages, None)
                if page is None:
                    return
                for entry in page:
                    if self.entries >= self.limits.max_entries:
                        self.stopped = True
                        self.incomplete.append(f"{what}: entry limit reached")
                        return
                    self.entries += 1
                    yield entry
        except LdapError as exc:
            self.incomplete.append(f"{what}: {clean(str(exc), 200)}")


def read_memberships(directory: Directory, principals: dict[str, list[str]], limits: Limits) -> dict[str, Any]:
    """{"bindings": [...], "complete": bool, "incomplete": [...], "calls": n, "payload_sha256": hex, "directory_fingerprint": hex}."""
    bud = _Budget(directory, limits)
    roots = list(bud.run(Query("root"), "domain root"))
    domain_sid = roots[0].get("sid") if len(roots) == 1 else None
    if not isinstance(domain_sid, str) or not SID.match(domain_sid):
        raise LdapError("The domain root object has no readable SID. Check base_dn and that the bind account may read it."
                        + (" " + "; ".join(bud.incomplete) if bud.incomplete else ""))
    accounts: dict[str, dict] = {}
    for ref in sorted(principals):
        if bud.stopped:
            bud.incomplete.append(f"account {ref}: not read (limit reached)")
            continue
        got = list(bud.run(Query("sid" if SID.match(ref) else "guid", (ref,)), f"account {ref}"))
        same = [e for e in got if (e.get("sid") == ref if SID.match(ref) else str(e.get("guid") or "").lower() == ref.lower())]
        if len(same) != 1 or len(got) != 1:
            bud.incomplete.append(f"account {ref}: " + ("not found" if not same else "more than one entry matched"))
            continue
        sid = same[0].get("sid")
        if not isinstance(sid, str) or not sid.startswith(domain_sid + "-") or sid.count("-") != domain_sid.count("-") + 1:
            bud.incomplete.append(f"account {ref}: not in the domain this directory serves; cross-domain memberships are not read")
            continue
        accounts[ref] = same[0]
    seeded = _check_readable(bud, accounts)
    groups = _fetch_groups(bud, accounts, domain_sid, seeded)
    records: list[dict] = []
    for ref in sorted(accounts):
        records += _account_records(ref, accounts[ref], groups, domain_sid, limits.max_depth)
    unresolved = sum(1 for r in records if not r["resolved"])
    cut = sum(1 for r in records if r["truncated"])
    if unresolved:
        bud.incomplete.append(f"{unresolved} group(s) could not be read")
    if cut:
        bud.incomplete.append(f"{cut} group(s) are nested deeper than max_depth ({limits.max_depth}); the groups above them were not read")
    records = _fit_bytes(records, limits.max_bytes, bud)
    return {"bindings": records, "complete": not bud.incomplete, "incomplete": [clean(x, 300) for x in bud.incomplete[:20]],
            "calls": bud.calls, "payload_sha256": payload_sha256(records), "directory_fingerprint": fingerprint(directory.host, domain_sid)}


def _check_readable(bud: _Budget, accounts: dict[str, dict]) -> dict[str, dict]:
    """An attribute the bind account may not read comes back as absent, which reads as "no groups". So no account is trusted
    on a missing primaryGroupID, and `memberOf` is checked from the group side (`member=<account dn>`). A group found only that
    way is kept (and its absence from memberOf is named), a check that could not run is named. Returns the groups found."""
    found: dict[str, dict] = {}
    for ref in sorted(accounts):
        acct = accounts[ref]
        if not isinstance(acct.get("primary_group_id"), int):
            bud.incomplete.append(f"account {ref}: primaryGroupID was not returned, so its primary group was not read (the bind "
                                  "account may not be allowed to read it)")
        dn = acct.get("dn")
        if bud.stopped or not isinstance(dn, str) or not dn:
            bud.incomplete.append(f"account {ref}: memberOf could not be checked against the groups' member lists")
            continue
        before = len(bud.incomplete)
        direct = list(bud.run(Query("member", (dn,)), f"memberOf check for account {ref}"))
        if len(bud.incomplete) > before:
            bud.incomplete.append(f"account {ref}: memberOf could not be checked against the groups' member lists")
            continue
        listed = {x.lower() for x in acct.get("member_of") or []}
        extra = [g for g in direct if isinstance(g.get("dn"), str) and g["dn"].lower() not in listed]
        if extra:
            for g in extra:
                found[g["dn"].lower()] = g
            acct["member_of"] = list(acct.get("member_of") or []) + [g["dn"] for g in extra]
            bud.incomplete.append(f"account {ref}: memberOf left out {len(extra)} group(s) the directory lists the account in; "
                                  "the bind account may not be allowed to read memberOf")
    return found


def _fetch_groups(bud: _Budget, accounts: dict[str, dict], domain_sid: str, seeded: Optional[dict[str, dict]] = None) -> dict[str, dict]:
    """{lower-case dn: entry} of every group within max_depth levels of the accounts, plus {"sid:<sid>": entry} for primary groups."""
    got: dict[str, dict] = dict(seeded or {})
    checked: set[str] = set()
    primary = sorted({f"{domain_sid}-{a['primary_group_id']}" for a in accounts.values() if isinstance(a.get("primary_group_id"), int)})
    asked: set[str] = set()
    for i in range(0, len(primary), BATCH):
        for g in bud.run(Query("sids", tuple(primary[i:i + BATCH])), "primary groups"):
            got[g["dn"].lower()] = g
            got["sid:" + str(g.get("sid"))] = g
    _check_parents(bud, list(got.values()), checked)
    frontier = sorted({dn for a in accounts.values() for dn in a.get("member_of") or []}
                      | {dn for g in list(got.values()) for dn in g.get("member_of") or []}, key=_dn_priority)
    for _level in range(bud.limits.max_depth):
        todo = [dn for dn in frontier if dn.lower() not in got and dn.lower() not in asked]
        if not todo or bud.stopped:
            break
        fresh: list[dict] = []
        for i in range(0, len(todo), BATCH):
            batch = todo[i:i + BATCH]
            asked.update(dn.lower() for dn in batch)
            for g in bud.run(Query("dns", tuple(batch)), "groups"):
                got[g["dn"].lower()] = g
                fresh.append(g)
        _check_parents(bud, fresh, checked)
        frontier = sorted({dn for g in fresh for dn in g.get("member_of") or []}, key=_dn_priority)
    return got


def _check_parents(bud: _Budget, groups: list[dict], checked: set[str]) -> None:
    """The reverse check for groups (accounts have their own in `_check_readable`): a bind account that may not read `memberOf`
    gets no attribute back, which reads as "this group is in no other group", and a privileged parent would be missed. One OR
    search on `member` per batch of group DNs returns every parent of any of them. A group of the batch that lacks one of
    them in its own `memberOf` is asked about alone (the OR search does not say which child), and any parent found is added to
    its `memberOf`, so the next level reads it. Every omission, and every check that could not run, is named."""
    pending = []
    for g in groups:
        key = str(g.get("dn") or "").lower()
        if key and key in checked:
            continue
        checked.add(key)
        pending.append(g)
    omitted: list[str] = []
    unchecked: list[str] = []
    for i in range(0, len(pending), BATCH):
        batch = pending[i:i + BATCH]
        usable = [g for g in batch if isinstance(g.get("dn"), str) and g["dn"]]
        unchecked += [clean(g.get("name")) or "unnamed group" for g in batch if g not in usable]
        if not usable:
            continue
        before = len(bud.incomplete)
        found = [] if bud.stopped else list(bud.run(Query("member", tuple(g["dn"] for g in usable)), "memberOf check for groups"))
        if bud.stopped or len(bud.incomplete) > before:
            unchecked += [clean(g.get("name")) or g["dn"] for g in usable]
            continue
        for g in usable:
            listed = {x.lower() for x in g.get("member_of") or []}
            if not any(f["dn"].lower() not in listed for f in found if isinstance(f.get("dn"), str)):
                continue
            mine = found
            if len(usable) > 1:
                before = len(bud.incomplete)
                mine = [] if bud.stopped else list(bud.run(Query("member", (g["dn"],)), "memberOf check for a group"))
                if bud.stopped or len(bud.incomplete) > before:
                    unchecked.append(clean(g.get("name")) or g["dn"])
                    continue
            extra = [f for f in mine if isinstance(f.get("dn"), str) and f["dn"].lower() not in listed]
            if extra:
                g["member_of"] = list(g.get("member_of") or []) + [f["dn"] for f in extra]
                omitted.append(clean(g.get("name")) or g["dn"])
    if omitted:
        bud.incomplete.append(f"memberOf left out a parent group of {len(omitted)} group(s) ({', '.join(sorted(set(omitted))[:5])}); "
                              "the parents were added, and the bind account may not be allowed to read memberOf")
    if unchecked:
        bud.incomplete.append(f"memberOf could not be checked against the member lists for {len(unchecked)} group(s) "
                              f"({', '.join(sorted(set(unchecked))[:5])}), so a parent group may be missing")


def _dn_priority(dn: str) -> tuple[bool, str]:
    """Groups that look administrative are looked up first, so a cap drops the least dangerous ones."""
    cn = _cn(dn).lower()
    return ("admin" not in cn and "operators" not in cn and "owners" not in cn, dn.lower())


def _account_records(ref: str, account: dict, groups: dict[str, dict], domain_sid: str, max_depth: int) -> list[dict]:
    """Breadth-first over the groups already read, from the account's primary group and memberOf groups."""
    seeds: list[str] = []
    pg = account.get("primary_group_id")
    if isinstance(pg, int):
        entry = groups.get(f"sid:{domain_sid}-{pg}")
        seeds.append(entry["dn"] if entry else f"sid:{domain_sid}-{pg}")
    seeds += [dn for dn in account.get("member_of") or [] if dn not in seeds]
    seen: dict[str, dict] = {}
    queue: list[tuple[str, int, list[str]]] = []
    for dn in seeds:
        if dn.lower() not in seen:
            seen[dn.lower()] = {"depth": 1, "path": [], "dn": dn, "truncated": False}
            queue.append((dn, 1, []))
    order: list[str] = []
    while queue:
        dn, depth, path = queue.pop(0)
        entry = groups.get(dn.lower())
        name = clean((entry or {}).get("name")) or _cn(dn)
        here = path + [name]
        info = seen[dn.lower()]
        info.update(path=here, entry=entry)
        order.append(dn.lower())
        for parent in (entry or {}).get("member_of") or []:
            if parent.lower() in seen:
                continue
            if depth >= max_depth:
                info["truncated"] = True
                continue
            seen[parent.lower()] = {"depth": depth + 1, "path": [], "dn": parent, "truncated": False}
            queue.append((parent, depth + 1, here))
    refs = {k: _ref(seen[k].get("entry"), seen[k]["dn"]) for k in order}
    out = []
    for k in order:
        info, entry = seen[k], seen[k].get("entry")
        sid = (entry or {}).get("sid") if entry else (k[4:].upper() if k.startswith("sid:") else None)
        parents = [refs[p.lower()] for p in (entry or {}).get("member_of") or [] if p.lower() in refs]
        name = info["path"][-1]
        out.append({"principal_ref": ref, "group_ref": refs[k],
                    "group_sid": sid if isinstance(sid, str) and SID.match(sid) else None, "group_name": name,
                    "depth": info["depth"], "path": info["path"], "parents": parents,
                    "resolved": bool(entry and sid and name), "truncated": info["truncated"]})
    return out


def _priority(r: dict) -> tuple[bool, bool, str]:
    sid = r.get("group_sid") or ""
    rid = int(sid.rsplit("-", 1)[1]) if SID.match(sid) else -1
    return (rid not in _PRIORITY_RIDS and "admin" not in r["group_name"].lower(), r["depth"] > 1, r["group_ref"])


def _fit_bytes(records: list[dict], max_bytes: int, bud: _Budget) -> list[dict]:
    """The byte budget is spent record by record, privileged-looking groups first; what does not fit is named, never dropped silently."""
    kept, spent, omitted = [], len('{"bindings":[]}'), []
    for r in sorted(records, key=_priority):
        cost = len(canonical_bytes(r)) + 1
        if spent + cost > max_bytes:
            omitted.append(r)
            continue
        spent += cost
        kept.append(r)
    if omitted:
        bud.incomplete.append("payload size limit reached; " + str(len(omitted)) + " group membership(s) were not sent: "
                              + ", ".join(sorted({f"{o['principal_ref']} ({o['group_name'] or 'unresolved'})" for o in omitted})[:5]))
    kept.sort(key=lambda r: (r["principal_ref"], r["depth"], r["group_ref"]))
    return kept
