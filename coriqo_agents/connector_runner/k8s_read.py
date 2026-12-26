"""AE-9a: read Kubernetes RBAC on this machine, for the ServiceAccounts Coriqo names, and nothing else.

Coriqo sends a list of `namespace/serviceaccount` names (never a credential). This module lists, with the kubeconfig that
lives on THIS machine, the four RBAC kinds that say what those ServiceAccounts may do:

    GET /apis/rbac.authorization.k8s.io/v1/rolebindings          (all namespaces, paged)
    GET /apis/rbac.authorization.k8s.io/v1/clusterrolebindings   (paged)
    GET /apis/rbac.authorization.k8s.io/v1/roles                 (all namespaces, paged; only the roles a binding names are kept)
    GET /apis/rbac.authorization.k8s.io/v1/clusterroles          (paged; only the ones a binding names are kept)

Rules held here, each with a test:
- Read only. Every call is a GET, and `KubeClient.get` refuses any path outside those four lists. A Secret is never listed.
- The kubeconfig path, its contents and any token never leave this machine and never reach a log, an event or a result:
  failure text goes through `Redactor` built from the kubeconfig's own values.
- A binding is kept only when a subject names a listed ServiceAccount, directly or through the groups every ServiceAccount
  is in (`system:serviceaccounts`, `system:serviceaccounts:<ns>`, `system:authenticated`, recorded as "via group").
- Calls are capped, pages are bounded, a 429 or 5xx is retried a few times with backoff, jitter and `Retry-After`, then the
  list is reported incomplete. A list that was not read to its end is `complete: false` with the reason, never an empty answer.
- The result carries `payload_sha256`, the hash of the canonical bytes of the records, so Coriqo can recompute it.
- Aggregated ClusterRoles are sent with the rules the API server already merged into them and marked `aggregated`.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import random
import re
import shutil
import ssl
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import httpx

from ..runner.manifest import canonical_bytes

KIND = "entitlement_read"
SOURCE = "onprem_k8s"
CAPABILITY = "k8s"
#: The wire format of this read. Coriqo refuses a runner that does not declare at least this.
PROTOCOL = 1
RBAC = "/apis/rbac.authorization.k8s.io/v1"
LISTS = ("rolebindings", "clusterrolebindings", "roles", "clusterroles")
PAGE_SIZE = 200
MAX_PRINCIPALS = 2000
NAME_MAX = 253
RULE_LIST_MAX = 200
DEFAULT_MAX_CALLS = 200
DEFAULT_MAX_BINDINGS = 2000
DEFAULT_MAX_BYTES = 1024 * 1024
RETRY_STATUS = {429, 500, 502, 503, 504}
_PRINCIPAL = re.compile(r"^[a-z0-9]([-a-z0-9.]{0,251}[a-z0-9])?/[a-z0-9]([-a-z0-9.]{0,251}[a-z0-9])?$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f  ]")
ALL_SERVICEACCOUNTS = "system:serviceaccounts"
AUTHENTICATED = "system:authenticated"
SA_USER_PREFIX = "system:serviceaccount:"


class KubeError(Exception):
    """The cluster could not be read; the message is for the signed result, scrubbed by the caller."""


class KubeConfigError(KubeError):
    """The kubeconfig on this machine cannot be used; the message says what to change."""


def clean(value: Any, limit: int = NAME_MAX) -> str:
    """Untrusted text from the cluster: control characters removed, length capped."""
    return _CONTROL.sub("", value if isinstance(value, str) else "")[:limit]


# ---- the kubeconfig and the client --------------------------------------------------------------------------------

@dataclass
class KubeTarget:
    server: str
    ca_file: Optional[str] = None
    insecure: bool = False
    token: Optional[str] = None
    cert_file: Optional[str] = None
    key_file: Optional[str] = None
    ca_sha256: str = ""                                # sha256 of the cluster CA certificate bytes (identity, not a secret)
    context: str = ""                                  # the kubeconfig context name the read was made through
    secrets: set[str] = field(default_factory=set)   # every credential value, so failure text can be scrubbed
    workdir: Optional[str] = None                      # private folder holding decoded certificate material

    def cleanup(self) -> None:
        if self.workdir:
            shutil.rmtree(self.workdir, ignore_errors=True)
            self.workdir = None


def _named(items: Any, name: str, what: str) -> dict:
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and item.get("name") == name and isinstance(item.get(what), dict):
            return item[what]
    raise KubeConfigError(f"The kubeconfig has no {what} named {name!r}.")


def _parse(text: str) -> dict:
    try:
        return json.loads(text)
    except ValueError:
        pass
    try:
        import yaml  # optional: a YAML kubeconfig needs PyYAML on this machine
    except ImportError:
        raise KubeConfigError("The kubeconfig is YAML. Install PyYAML on this machine (pip install pyyaml), or give the "
                              "runner a JSON kubeconfig (kubectl config view --raw -o json).") from None
    try:
        data = yaml.safe_load(text)
    except Exception:  # noqa: BLE001 - the parser's message can quote the file
        raise KubeConfigError("The kubeconfig is not valid YAML.") from None
    if not isinstance(data, dict):
        raise KubeConfigError("The kubeconfig must hold a mapping at its top level.")
    return data


def load_kubeconfig(path: str, context: Optional[str] = None) -> KubeTarget:
    """The server, CA, and ONE credential (token or client certificate) of the chosen context, read from this machine."""
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError:
        raise KubeConfigError("The kubeconfig file named in the runner settings could not be read.") from None
    cfg = _parse(raw)
    ctx_name = context or cfg.get("current-context")
    if not ctx_name:
        raise KubeConfigError("The kubeconfig names no current-context. Set kubernetes.context in the runner settings.")
    ctx = _named(cfg.get("contexts"), ctx_name, "context")
    cluster = _named(cfg.get("clusters"), str(ctx.get("cluster")), "cluster")
    user = _named(cfg.get("users"), str(ctx.get("user")), "user")
    server = str(cluster.get("server") or "")
    if not server.startswith("https://"):
        raise KubeConfigError("The cluster server in the kubeconfig must start with https://. The runner does not use plain HTTP.")
    if user.get("exec") or user.get("auth-provider"):
        raise KubeConfigError("The kubeconfig user signs in with an exec plugin or auth provider, which this runner does not run. "
                              "Use a token or a client certificate for a read-only ServiceAccount.")
    target = KubeTarget(server=server.rstrip("/"), insecure=bool(cluster.get("insecure-skip-tls-verify")), context=str(ctx_name))
    target.workdir = tempfile.mkdtemp(prefix="coriqo-k8s-")
    os.chmod(target.workdir, 0o700)

    def material(inline: str, file_key: str, section: dict, name: str) -> Optional[str]:
        data, file = section.get(inline), section.get(file_key)
        if data:
            out = os.path.join(target.workdir or "", name)
            try:
                blob = base64.b64decode(str(data), validate=True)
            except ValueError:
                raise KubeConfigError(f"The kubeconfig field {inline} is not valid base64.") from None
            fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(blob)
            target.secrets.add(str(data))
            return out
        return str(file) if file else None

    try:
        target.ca_file = material("certificate-authority-data", "certificate-authority", cluster, "ca.pem")
        if target.ca_file:
            try:
                target.ca_sha256 = hashlib.sha256(Path(target.ca_file).read_bytes()).hexdigest()
            except OSError:
                raise KubeConfigError("The certificate authority file named in the kubeconfig could not be read.") from None
        token = user.get("token")
        if not token and user.get("tokenFile"):
            try:
                token = Path(str(user["tokenFile"])).read_text(encoding="utf-8").strip()
            except OSError:
                raise KubeConfigError("The token file named in the kubeconfig could not be read.") from None
        if token:
            target.token = str(token)
            target.secrets.add(target.token)
        target.cert_file = material("client-certificate-data", "client-certificate", user, "client.pem")
        target.key_file = material("client-key-data", "client-key", user, "client.key")
    except KubeError:
        target.cleanup()
        raise
    for key in ("password", "client-key-data", "username"):
        if user.get(key):
            target.secrets.add(str(user[key]))
    if not target.token and not (target.cert_file and target.key_file):
        target.cleanup()
        raise KubeConfigError("The kubeconfig user has no token and no client certificate and key. Use a read-only ServiceAccount token.")
    return target


class KubeClient:
    """GET-only client for the four RBAC lists. `get` refuses every other path; nothing here can write."""

    def __init__(self, target: KubeTarget, *, timeout: float = 30.0, max_attempts: int = 3,
                 sleep: Callable[[float], None] = time.sleep, rng: Callable[[], float] = random.random,
                 transport: Optional[httpx.BaseTransport] = None):
        verify: Any = False if target.insecure else (ssl.create_default_context(cafile=target.ca_file) if target.ca_file else True)
        cert = (target.cert_file, target.key_file) if target.cert_file and target.key_file else None
        headers = {"Accept": "application/json", "User-Agent": "coriqo-connector-runner/k8s-read"}
        if target.token:
            headers["Authorization"] = "Bearer " + target.token
        self._http = httpx.Client(base_url=target.server, headers=headers, verify=verify, cert=cert, transport=transport,
                                  timeout=httpx.Timeout(timeout, connect=min(timeout, 10.0)), trust_env=False)
        self._target, self.max_attempts, self._sleep, self._rng = target, max_attempts, sleep, rng

    def close(self) -> None:
        self._http.close()
        self._target.cleanup()

    def get(self, path: str, params: Optional[dict[str, Any]] = None) -> httpx.Response:
        if not path.startswith(RBAC + "/") or path[len(RBAC) + 1:] not in LISTS:
            raise KubeError("This runner reads rolebindings, clusterrolebindings, roles and clusterroles only.")
        last: Optional[httpx.Response] = None
        for attempt in range(self.max_attempts):
            try:
                last = self._http.get(path, params=params)
            except httpx.HTTPError as exc:
                last = None
                error = type(exc).__name__
            else:
                error = ""
            if last is not None and last.status_code not in RETRY_STATUS:
                return last
            if attempt + 1 < self.max_attempts:
                hinted = None
                try:
                    hinted = float(last.headers.get("Retry-After")) if last is not None else None
                except (TypeError, ValueError):
                    hinted = None
                delay = min(30.0, 1.0 * (2 ** attempt)) * (0.5 + self._rng() / 2)
                self._sleep(min(30.0, max(delay, hinted)) if hinted is not None else delay)
        if last is None:
            raise KubeError(f"The cluster did not answer ({error}).")
        return last


# ---- the read -----------------------------------------------------------------------------------------------------

@dataclass
class Limits:
    max_calls: int = DEFAULT_MAX_CALLS
    max_bindings: int = DEFAULT_MAX_BINDINGS
    max_bytes: int = DEFAULT_MAX_BYTES

    @classmethod
    def from_job(cls, raw: Any) -> "Limits":
        raw = raw if isinstance(raw, dict) else {}

        def num(key: str, default: int, hi: int) -> int:
            v = raw.get(key)
            return min(v, hi) if isinstance(v, int) and not isinstance(v, bool) and v > 0 else default
        return cls(num("max_calls", DEFAULT_MAX_CALLS, 5000), num("max_bindings", DEFAULT_MAX_BINDINGS, 100000),
                   num("max_bytes", DEFAULT_MAX_BYTES, 8 * 1024 * 1024))


def principals_of(agents: Any) -> dict[str, list[str]]:
    """{`namespace/serviceaccount`: [agent ids]} from the job. A name that is not a valid ServiceAccount name is refused."""
    if not isinstance(agents, list) or not agents:
        raise KubeError("The job lists no ServiceAccounts to read.")
    if len(agents) > MAX_PRINCIPALS:
        raise KubeError(f"The job lists more than {MAX_PRINCIPALS} ServiceAccounts.")
    out: dict[str, list[str]] = {}
    for a in agents:
        ref = a.get("principal_ref") if isinstance(a, dict) else None
        if not isinstance(ref, str) or not _PRINCIPAL.match(ref):
            raise KubeError("Every principal_ref in the job must be written namespace/serviceaccount.")
        out.setdefault(ref, []).append(str(a.get("agent_id"))[:64])
    return out


MAX_RULES_PER_ROLE = 200
MAX_ROLE_BYTES = 64 * 1024


def _strs(value: Any, cuts: list[str]) -> list[str]:
    """Sorted unique strings, wildcards first. A list longer than RULE_LIST_MAX is cut and the cut is reported in `cuts`,
    so a `*` or a sensitive verb is never the thing that falls off."""
    items = sorted({clean(v, 200) for v in (value if isinstance(value, list) else []) if isinstance(v, str)},
                   key=lambda v: (v != "*", v))
    if len(items) > RULE_LIST_MAX:
        cuts.append("list")
        items = items[:RULE_LIST_MAX]
    return items


def normalise_rules(rules: Any, cuts: Optional[list[str]] = None) -> list[dict[str, list[str]]]:
    """The role's rules, shaped and ordered. Any cut (a list or the rule count over MAX_RULES_PER_ROLE) is appended to `cuts`.
    Rules with a wildcard sort first, so a cut keeps them."""
    cuts = cuts if cuts is not None else []
    out = []
    for r in rules if isinstance(rules, list) else []:
        if isinstance(r, dict):
            out.append({"apiGroups": _strs(r.get("apiGroups"), cuts), "resources": _strs(r.get("resources"), cuts),
                        "verbs": _strs(r.get("verbs"), cuts), "resourceNames": _strs(r.get("resourceNames"), cuts),
                        "nonResourceURLs": _strs(r.get("nonResourceURLs"), cuts)})
    out.sort(key=lambda x: (not any("*" in x[k] for k in ("verbs", "resources", "apiGroups")), json.dumps(x, sort_keys=True)))
    if len(out) > MAX_RULES_PER_ROLE:
        cuts.append("rules")
        out = out[:MAX_RULES_PER_ROLE]
    return out


def match_subject(subject: Any, principals: Iterable[str], binding_ns: Optional[str] = None) -> list[tuple[str, str, Optional[str]]]:
    """[(principal, via, group)] this subject gives to the listed principals. `via` is `direct` or `group`.

    Names are compared as the cluster sent them, exactly, against the listed principals: nothing is cut before the
    comparison, so an overlong name can neither become a different listed principal nor be missed. Only a value that is
    written out (the group name, taken from the matched pattern) is ever shortened or cleaned."""
    if not isinstance(subject, dict):
        return []
    kind, name = subject.get("kind"), subject.get("name")
    if not isinstance(name, str):
        return []
    pr = set(principals)
    if kind == "ServiceAccount":
        ns = subject.get("namespace") or binding_ns     # the API requires one; a RoleBinding's own namespace is the fallback
        ref = f"{ns}/{name}" if isinstance(ns, str) else ""
        return [(ref, "direct", None)] if ns and ref in pr else []
    if kind == "User" and name.startswith(SA_USER_PREFIX):
        # `system:serviceaccount:<ns>:<name>` is how the API server names a ServiceAccount as a user: the grant applies to it.
        ns, _, sa_name = name[len(SA_USER_PREFIX):].partition(":")
        ref = f"{ns}/{sa_name}"
        return [(ref, "direct", None)] if ns and sa_name and ref in pr else []
    if kind == "Group":
        if name in (ALL_SERVICEACCOUNTS, AUTHENTICATED):
            return [(p, "group", name) for p in sorted(pr)]
        if name.startswith(ALL_SERVICEACCOUNTS + ":"):
            ns = name[len(ALL_SERVICEACCOUNTS) + 1:]
            return [(p, "group", name) for p in sorted(pr) if p.split("/", 1)[0] == ns]
    return []


class _Read:
    def __init__(self, client: KubeClient, limits: Limits):
        self.client, self.limits, self.calls = client, limits, 0
        self.incomplete: list[str] = []
        self.call_limited: set[str] = set()      # lists the call cap stopped before their end

    def pages(self, kind: str, ceiling: Optional[int] = None) -> Iterable[dict]:
        """Every item of one list, page by page. Stops, and records why, on the call cap (`ceiling` is this list's share of
        it) or an unreadable answer."""
        token: Optional[str] = None
        ceiling = self.limits.max_calls if ceiling is None else min(ceiling, self.limits.max_calls)
        while True:
            if self.calls >= ceiling:
                self.incomplete.append(f"{kind}: call limit reached")
                self.call_limited.add(kind)
                return
            params: dict[str, Any] = {"limit": PAGE_SIZE}
            if token:
                params["continue"] = token
            self.calls += 1
            resp = self.client.get(f"{RBAC}/{kind}", params)
            if resp.status_code in (401, 403):
                self.incomplete.append(f"{kind}: not allowed ({resp.status_code})")
                return
            if resp.status_code == 410:
                self.incomplete.append(f"{kind}: the list changed while it was read")
                return
            try:
                body = resp.json() if resp.status_code == 200 else None
            except ValueError:
                body = None
            if not isinstance(body, dict) or not isinstance(body.get("items"), list):
                self.incomplete.append(f"{kind}: unreadable answer ({resp.status_code})")
                return
            for item in body["items"]:
                if isinstance(item, dict):
                    yield item
            token = (body.get("metadata") or {}).get("continue") if isinstance(body.get("metadata"), dict) else None
            if not token:
                return


def read_rbac(client: KubeClient, principals: dict[str, list[str]], limits: Limits) -> dict[str, Any]:
    """{"bindings": [...], "complete": bool, "incomplete": [...], "calls": n, "payload_sha256": hex}.

    Bounded on a large cluster: bindings are counted while they are collected (collection stops at `max_bindings`), each role
    is shaped once and its size cached, and the byte budget is spent record by record, never by re-measuring the whole list."""
    rd = _Read(client, limits)
    wanted = list(principals)
    candidates: list[tuple[tuple, int, dict[str, Any]]] = []
    hard = max(limits.max_bindings * 8, 1000)       # memory bound on what is held before the cap is applied
    overflow = False
    unmatched = 0
    seq = 0
    names = {p.split("/", 1)[1] for p in wanted}
    # Part of the call cap is kept for the roles lists: paging bindings must not leave every role unresolved.
    reserve = min(limits.max_calls // 2, max(2, limits.max_calls // 4))
    cluster_held = 0
    for kind, scope in (("clusterrolebindings", "cluster"), ("rolebindings", "namespace")):
        for item in rd.pages(kind, limits.max_calls - reserve):
            if scope == "namespace" and cluster_held >= limits.max_bindings:
                # Namespaced bindings rank below every cluster-wide one: the cap is already full of higher-priority records.
                rd.incomplete.append("rolebindings: not read to the end, the cap is already filled by cluster-wide direct bindings")
                break
            meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            ref = item.get("roleRef") if isinstance(item.get("roleRef"), dict) else {}
            bns = meta.get("namespace") if scope == "namespace" and isinstance(meta.get("namespace"), str) else None
            for sub in item.get("subjects") or []:
                if scope == "cluster" and isinstance(sub, dict) and sub.get("kind") == "ServiceAccount" \
                        and not sub.get("namespace") and sub.get("name") in names:
                    unmatched += 1
            for who, via, group in sorted({m for s in (item.get("subjects") or []) for m in match_subject(s, wanted, bns)},
                                          key=lambda m: (m[0], m[1], m[2] or "")):
                rec = {
                    "principal_ref": who, "via": via, "group": group, "scope": scope,
                    "binding_kind": "RoleBinding" if scope == "namespace" else "ClusterRoleBinding",
                    "binding_name": clean(meta.get("name")), "binding_namespace": clean(meta.get("namespace")) or None,
                    "role_kind": clean(ref.get("kind"), 40), "role_name": clean(ref.get("name")),
                    "resolved": False, "aggregated": False, "truncated": False, "has_wildcard": False, "rules": []}
                # The cap is spent by priority, never by the order the API server lists items: a direct grant before a group
                # expansion (a default `system:serviceaccounts` binding fans out to every ServiceAccount), a cluster-wide
                # binding before a namespaced one, cluster-admin first.
                # Danger first: cluster-admin at cluster scope, other cluster-wide grants, then namespaced ones; within a tier a
                # direct grant before a group expansion.
                is_admin = scope == "cluster" and ref.get("name") == "cluster-admin"
                tier = 0 if is_admin else 1 if scope == "cluster" else 2
                candidates.append(((tier, via != "direct", rec["binding_name"], who), seq, rec))
                cluster_held += scope == "cluster" and via == "direct"
                seq += 1
                if len(candidates) > 2 * hard:
                    candidates.sort(key=lambda c: (c[0], c[1]))
                    del candidates[hard:]
                    overflow = True
    candidates.sort(key=lambda c: (c[0], c[1]))
    if overflow or len(candidates) > limits.max_bindings:
        rd.incomplete.append(f"more than {limits.max_bindings} bindings; the lowest-priority ones (group expansions and "
                             "namespaced bindings) were not read")
    # Group expansions (one binding fans out to every listed ServiceAccount) of a NAMESPACED binding may take half the cap; the
    # other half stays for namespaced direct grants. A cluster-wide grant, group or direct, is never held back for a lower tier:
    # candidates are already in priority order, so the cut only ever drops the lowest-priority tail. One pass, a running count.
    group_room, chosen, deferred, group_n = limits.max_bindings // 2, [], [], 0
    cut_at = len(candidates)
    for n, c in enumerate(candidates):
        if len(chosen) >= limits.max_bindings:
            cut_at = n
            break
        if c[2]["via"] == "group" and c[2]["scope"] == "namespace":
            if group_n >= group_room:
                deferred.append(c)
                continue
            group_n += 1
        chosen.append(c)
    for c in deferred:                 # deferred records come back in their own priority order while room is left
        if len(chosen) >= limits.max_bindings:
            break
        chosen.append(c)
    records = [c[2] for c in chosen]
    cut_wide = sum(1 for c in candidates[cut_at:] if c[2]["scope"] == "cluster")
    if cut_wide:
        rd.incomplete.append(f"{cut_wide} cluster-wide binding(s) were not read because of the binding limit")
    if unmatched:
        rd.incomplete.append(f"{unmatched} ClusterRoleBinding subject(s) name a ServiceAccount without a namespace and were not matched")
    need_roles = {(r["binding_namespace"], r["role_name"]) for r in records if r["role_kind"] == "Role"}
    need_cluster = {r["role_name"] for r in records if r["role_kind"] == "ClusterRole"}
    found: dict[tuple[str, Optional[str], str], dict] = {}

    def shaped(item: dict, aggregated: bool) -> dict:
        cuts: list[str] = []
        rules = normalise_rules(item.get("rules"), cuts)
        wildcard = any("*" in x[k] for x in rules for k in ("verbs", "resources", "apiGroups"))   # from the full rules, before any cut
        size = len(canonical_bytes({"rules": rules}))
        while rules and size > MAX_ROLE_BYTES:      # one role cannot spend the whole budget; wildcard rules sort first and stay
            if len(rules) > 1:
                rules = rules[:max(1, len(rules) * 3 // 4)]
            else:                                    # one rule left: shorten its longest list ('*' sorts first and stays)
                rule = dict(rules[0])
                longest = max(("apiGroups", "resources", "verbs", "resourceNames", "nonResourceURLs"), key=lambda k: len(rule[k]))
                if len(rule[longest]) <= 1:
                    break
                rule[longest] = rule[longest][:max(1, len(rule[longest]) // 2)]
                rules = [rule]
            size = len(canonical_bytes({"rules": rules}))
            cuts.append("bytes")
        return {"rules": rules, "aggregated": aggregated, "truncated": bool(cuts), "size": size, "wildcard": wildcard}

    if need_roles:
        for item in rd.pages("roles", limits.max_calls - (1 if need_cluster else 0)):
            meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            key = (clean(meta.get("namespace")) or None, clean(meta.get("name")))
            if key in need_roles:
                found[("Role",) + key] = shaped(item, False)
    if need_cluster:
        for item in rd.pages("clusterroles"):
            meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            name = clean(meta.get("name"))
            if name in need_cluster:
                found[("ClusterRole", None, name)] = shaped(item, bool(item.get("aggregationRule")))
    cut_roles: set[str] = set()
    limited = {"Role": "roles" in rd.call_limited, "ClusterRole": "clusterroles" in rd.call_limited}
    for r in records:
        hit = found.get(("Role", r["binding_namespace"], r["role_name"])) if r["role_kind"] == "Role" \
            else found.get(("ClusterRole", None, r["role_name"])) if r["role_kind"] == "ClusterRole" else None
        if hit is not None:
            r.update(rules=hit["rules"], aggregated=hit["aggregated"], resolved=True, truncated=hit["truncated"], has_wildcard=hit["wildcard"])
            r["_size"] = hit["size"]
            if hit["truncated"]:
                cut_roles.add(f"{r['role_kind']}/{r['role_name']}")
        elif limited.get(r["role_kind"]):
            r["truncated"] = True       # the call cap stopped the role list: what the role allows is unknown, so it is not treated as small
    unresolved = sum(1 for r in records if not r["resolved"])
    if unresolved:
        rd.incomplete.append(f"{unresolved} binding(s) name a role that could not be read")
    if cut_roles:
        rd.incomplete.append(f"{len(cut_roles)} role(s) have more rules or longer lists than are sent (wildcard rules are kept first)")
    # Cluster-wide grants and wildcard grants go first, so what a byte limit drops is the least dangerous.
    records.sort(key=lambda r: (r["scope"] != "cluster", not r["has_wildcard"],
                                r["principal_ref"], r["binding_kind"], r["binding_namespace"] or "", r["binding_name"], r["via"], r["group"] or ""))
    kept, spent, omitted = [], len('{"bindings":[]}'), []
    for r in records:
        size = r.pop("_size", 0)
        cost = len(canonical_bytes(r)) + 1 if size == 0 else len(canonical_bytes({**r, "rules": []})) + size + 1
        if spent + cost > limits.max_bytes:
            r = {**r, "rules": [], "truncated": True}       # still say the principal holds this binding, without its rules
            cost = len(canonical_bytes(r)) + 1
            if spent + cost > limits.max_bytes:
                omitted.append(r)
                continue
            omitted.append({**r, "_sent_bare": True})
        spent += cost
        kept.append(r)
    if omitted:
        bare = sum(1 for o in omitted if o.get("_sent_bare"))
        dropped = [o for o in omitted if not o.get("_sent_bare")]
        if bare:
            rd.incomplete.append(f"payload size limit reached; {bare} binding(s) were sent without their rules")
        if dropped:
            rd.incomplete.append(f"payload size limit reached; {len(dropped)} binding(s) were not sent: "
                                 + ", ".join(sorted({f"{o['principal_ref']} ({o['role_kind']}/{o['role_name']})" for o in dropped})[:5]))
    for r in kept:
        r.pop("_sent_bare", None)
    return {"bindings": kept, "complete": not rd.incomplete, "incomplete": [clean(x, 300) for x in rd.incomplete[:20]], "calls": rd.calls,
            "payload_sha256": payload_sha256(kept)}


FINGERPRINT_KEY_FILE = ".k8s-fingerprint-key"


def runner_secret(directory: str | os.PathLike[str]) -> bytes:
    """A random per-runner secret kept in the runner's local state directory (0600 in a 0700 folder), created on first use.
    It keys the cluster fingerprint, so an address cannot be recovered from the hash by trying addresses."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    os.chmod(folder, 0o700)
    path = folder / FINGERPRINT_KEY_FILE
    try:
        data = path.read_bytes()
        if len(data) >= 32:
            return data
    except OSError:
        pass
    data = os.urandom(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    return data


def fingerprint(server: str, ca_sha256: str = "", context: str = "", secret: bytes = b"") -> str:
    """A keyed hash of the API server address, the kubeconfig context and the cluster CA certificate: lets Coriqo notice a runner
    pointed at another cluster under the same label. The key is the runner's own random secret (`runner_secret`), never
    something derivable from the cluster, and the fields are length-delimited so no two inputs share one message. It is what the
    customer configured, not a verified cluster identity (a cluster that shares a CA with another one still looks the same)."""
    message = b"".join(len(f).to_bytes(4, "big") + f for f in (s.encode("utf-8") for s in (server, context, ca_sha256)))
    return hmac.new(secret, message, hashlib.sha256).hexdigest()


def payload_sha256(records: list[dict]) -> str:
    return hashlib.sha256(canonical_bytes({"bindings": records})).hexdigest()
