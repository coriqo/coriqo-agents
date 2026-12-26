"""AE-9c: read HashiCorp Vault policies on this machine, for the auth roles Coriqo names, and nothing else.

Coriqo sends a list of `mount/role` names (never a credential). This module reads, with the read-only Vault token that lives on
THIS machine:

    GET /v1/sys/auth                       once: which auth methods are mounted, and their type
    GET /v1/auth/<mount>/role/<name>       the role's policies (a token role is auth/token/roles/<name>)
    GET /v1/sys/policies/acl/<name>        each policy named, parsed into path rules and capabilities

Rules held here, each with a test:
- Read only, and only those three path shapes. `VaultClient.get` checks the path against `is_allowed` BEFORE any request is
  made, so a secret path (`secret/data/x`), `sys/raw`, a list call or any other path raises and nothing is sent.
- The Vault token never leaves this machine: it comes from a local file or an environment variable, goes only into the
  `X-Vault-Token` header, and is scrubbed from any failure text by `Redactor`. The address is sent only as a hash.
- TLS is always verified (https only), with an optional CA file from the runner settings. Calls have a timeout, are capped, and
  a 429 or 5xx is retried a few times with backoff, jitter and `Retry-After`, then the list is reported incomplete.
- A policy that cannot be read or parsed is `resolved: false`, which Coriqo reads as unresolved and broad, never empty. The
  parser is bounded (text length, tokens, depth, rules) and fails closed on anything it does not know.
- Entity and group policies are NOT read: an entity alias names the login (an AppRole role id, a ServiceAccount uid), not
  `mount/role`, so it cannot be bound by exact equality.
- The result carries `payload_sha256`, the hash of the canonical bytes of the records, so Coriqo can recompute it.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import random
import re
import ssl
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import quote

import httpx

from ..runner.manifest import canonical_bytes

KIND = "entitlement_read"
SOURCE = "onprem_vault"
CAPABILITY = "vault"
#: The wire format of this read. Coriqo refuses a runner that does not declare at least this.
PROTOCOL = 1
MAX_PRINCIPALS = 2000
NAME_MAX = 128
PATH_MAX = 512
CAPS_PER_RULE_MAX = 20
RULES_MAX = 200
POLICY_TEXT_MAX = 128 * 1024
TOKENS_MAX = 20000
DEPTH_MAX = 8
STRING_MAX = 4096
DEFAULT_MAX_CALLS = 200
DEFAULT_MAX_POLICIES = 100
DEFAULT_MAX_BYTES = 1024 * 1024
RETRY_STATUS = {429, 500, 502, 503, 504}
_SEG = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}"
_NAME = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}"
_PRINCIPAL = re.compile(rf"^{_SEG}(/{_SEG}){{0,3}}/{_NAME}$")
_POLICY_NAME = re.compile(rf"^{_NAME}$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]")
#: The only paths this runner will ever request (relative to /v1/). Anything else is refused before a request is made.
ALLOWED_PATHS = (
    re.compile(r"^sys/auth$"),
    re.compile(rf"^sys/policies/acl/{_NAME}$"),
    re.compile(rf"^auth/{_SEG}(/{_SEG}){{0,3}}/role/{_NAME}$"),
    re.compile(rf"^auth/token/roles/{_NAME}$"),
)
#: Auth method types that keep roles at auth/<mount>/role/<name>. A type not listed here is reported, not guessed at.
ROLE_TYPES = frozenset({"approle", "kubernetes", "jwt", "oidc", "aws", "gcp", "azure", "alicloud"})
PRIORITY_PREFIXES = ("sys/", "auth/", "identity/")
CAPABILITY_SYNONYMS = {"read": ["read", "list"], "write": ["create", "read", "update", "delete", "list"],
                       "sudo": ["create", "read", "update", "delete", "list", "sudo"], "deny": ["deny"]}
PATH_KEYS = frozenset({"capabilities", "policy", "allowed_parameters", "denied_parameters", "required_parameters",
                       "min_wrapping_ttl", "max_wrapping_ttl", "control_group", "subscribe_event_types", "mfa_methods"})


class VaultError(Exception):
    """Vault could not be read; the message is for the signed result, scrubbed by the caller."""


class VaultConfigError(VaultError):
    """The Vault settings on this machine cannot be used; the message says what to change."""


class PolicyError(Exception):
    """A policy text this runner does not understand. Fail closed: the policy is reported unresolved."""


def clean(value: Any, limit: int = NAME_MAX) -> str:
    """Untrusted text from Vault: control characters removed, length capped."""
    return _CONTROL.sub("", value if isinstance(value, str) else "")[:limit]


def is_allowed(path: str) -> bool:
    """Whether a relative API path is one of the three read shapes. A `..`, an empty segment, a query or an encoded character
    never matches (the segment pattern starts with a letter or digit and holds no slash, percent or question mark)."""
    return isinstance(path, str) and len(path) <= 600 and any(p.fullmatch(path) for p in ALLOWED_PATHS)


# ---- the Vault settings and the client ------------------------------------------------------------------------------

@dataclass
class VaultTarget:
    address: str
    token: str
    ca_file: Optional[str] = None
    ca_sha256: str = ""                                # sha256 of the CA bundle bytes (identity, not a secret); empty without a CA file
    secrets: set[str] = field(default_factory=set)    # every credential value, so failure text can be scrubbed


def load_target(address: str, *, token_file: Optional[str], token_env: Optional[str], ca_file: Optional[str] = None,
                environ: Optional[dict[str, str]] = None) -> VaultTarget:
    """The address and the token of this machine. The token is read from a file or an environment variable, never from Coriqo."""
    if not str(address).startswith("https://"):
        raise VaultConfigError("The Vault address in the runner settings must start with https://. The runner does not use plain HTTP.")
    environ = os.environ if environ is None else environ
    try:
        if token_file:
            token = Path(token_file).read_text(encoding="utf-8").strip()
        elif token_env:
            token = (environ.get(token_env) or "").strip()
        else:
            raise VaultConfigError("Set token_file or token_env under vault in the runner settings.")
    except OSError:
        raise VaultConfigError("The token file named in the runner settings could not be read.") from None
    if not token or any(c in token for c in "\r\n\x00"):
        raise VaultConfigError("The Vault token in the runner settings is empty or not a single line.")
    ca_sha256 = ""
    if ca_file:
        try:
            ca_sha256 = hashlib.sha256(Path(ca_file).read_bytes()).hexdigest()
        except OSError:
            raise VaultConfigError("The CA file named in the runner settings could not be read.") from None
    return VaultTarget(address=str(address).rstrip("/"), token=token, ca_file=ca_file or None, ca_sha256=ca_sha256, secrets={token})


def fingerprint(address: str, ca_sha256: str = "") -> str:
    """A keyed hash of the Vault address and the CA bundle: lets Coriqo notice a runner pointed at another server under the same
    label, without learning the address. The CA is the HMAC key (as for the Kubernetes read), so a guessable address such as
    https://10.0.0.5:8200 cannot be recovered from the hash by trying addresses when a CA file is set. It is what the customer
    configured, not a verified server identity."""
    return hmac.new(ca_sha256.encode("utf-8"), address.encode("utf-8"), hashlib.sha256).hexdigest()


class VaultClient:
    """GET-only client. `get` refuses any path outside `ALLOWED_PATHS` before it builds a request; nothing here can write."""

    def __init__(self, target: VaultTarget, *, timeout: float = 30.0, max_attempts: int = 3,
                 sleep: Callable[[float], None] = time.sleep, rng: Callable[[], float] = random.random,
                 transport: Optional[httpx.BaseTransport] = None):
        verify: Any = ssl.create_default_context(cafile=target.ca_file) if target.ca_file else True
        headers = {"Accept": "application/json", "User-Agent": "coriqo-connector-runner/vault-read",
                   "X-Vault-Token": target.token, "X-Vault-Request": "true"}
        self._http = httpx.Client(base_url=target.address, headers=headers, verify=verify, transport=transport,
                                  timeout=httpx.Timeout(timeout, connect=min(timeout, 10.0)), trust_env=False,
                                  follow_redirects=False)
        self.max_attempts, self._sleep, self._rng = max_attempts, sleep, rng

    def close(self) -> None:
        self._http.close()

    def get(self, path: str) -> httpx.Response:
        if not is_allowed(path):
            raise VaultError("This runner reads auth roles, ACL policies and the auth method list only.")
        last: Optional[httpx.Response] = None
        error = ""
        for attempt in range(self.max_attempts):
            try:
                last = self._http.get("/v1/" + quote(path, safe="/"))
                error = ""
            except httpx.HTTPError as exc:
                last, error = None, type(exc).__name__
            if last is not None and last.status_code not in RETRY_STATUS:
                return last
            if attempt + 1 < self.max_attempts:
                try:
                    hinted = float(last.headers.get("Retry-After")) if last is not None else None
                except (TypeError, ValueError):
                    hinted = None
                delay = min(30.0, 1.0 * (2 ** attempt)) * (0.5 + self._rng() / 2)
                self._sleep(min(30.0, max(delay, hinted)) if hinted is not None else delay)
        if last is None:
            raise VaultError(f"Vault did not answer ({error}).")
        return last


# ---- the policy parser ----------------------------------------------------------------------------------------------

_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t", "r": "\r"}


def _tokenize(text: str) -> list[tuple[str, str]]:
    toks: list[tuple[str, str]] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in " \t\r\n":
            i += 1
        elif c == "#" or text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j + 1
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            if j < 0:
                raise PolicyError("a comment is not closed")
            i = j + 2
        elif c == '"':
            out, i = [], i + 1
            while True:
                if i >= n or text[i] == "\n":
                    raise PolicyError("a string is not closed")
                ch = text[i]
                if ch == '"':
                    i += 1
                    break
                if ch == "$" and text.startswith("${", i):
                    # HCL v1 reads ${...} inside a string as an expression, where a quote does not end the string, so this
                    # tokenizer would end the string in the wrong place. Vault identity templates use {{...}} and are unaffected.
                    raise PolicyError("a string holds ${ interpolation, which this runner does not read")
                if ch == "\\":
                    if i + 1 >= n or text[i + 1] not in _ESCAPES:
                        raise PolicyError("a string holds an escape this runner does not read")
                    out.append(_ESCAPES[text[i + 1]])
                    i += 2
                else:
                    out.append(ch)
                    i += 1
                if len(out) > STRING_MAX:
                    raise PolicyError("a string is too long")
            toks.append(("str", "".join(out)))
        elif c in "{}[]=,":
            toks.append((c, c))
            i += 1
        elif c.isascii() and (c.isalnum() or c in "_-."):
            j = i
            while j < n and text[j].isascii() and (text[j].isalnum() or text[j] in "_-."):
                j += 1
            toks.append(("id", text[i:j]))
            i = j
        else:
            raise PolicyError("the text holds a character or form (such as a heredoc) this runner does not read")
        if len(toks) > TOKENS_MAX:
            raise PolicyError("the policy is too long to read")
    return toks


class _Parser:
    def __init__(self, toks: list[tuple[str, str]]):
        self.t, self.i = toks, 0

    def peek(self) -> tuple[str, str]:
        return self.t[self.i] if self.i < len(self.t) else ("eof", "")

    def take(self, kind: str) -> str:
        k, v = self.peek()
        if k != kind:
            raise PolicyError(f"expected {kind}")
        self.i += 1
        return v

    def items(self, depth: int, end: str) -> list[tuple[str, list[str], Any]]:
        """[(key, labels, value)] up to the closing brace (or the end of the text at the top level)."""
        if depth > DEPTH_MAX:
            raise PolicyError("the policy is nested too deeply")
        out = []
        while self.peek()[0] != end:
            kind, key = self.peek()
            if kind not in ("id", "str"):
                raise PolicyError("expected a key")
            self.i += 1
            labels = []
            while self.peek()[0] in ("str", "id"):
                labels.append(self.peek()[1])
                self.i += 1
            if self.peek()[0] == "=":
                self.i += 1
                value = self.value(depth)
            elif self.peek()[0] == "{":
                self.i += 1
                value = ("block", self.items(depth + 1, "}"))
                self.take("}")
            else:
                raise PolicyError("expected = or a block")
            out.append((key, labels, value))
            if self.peek()[0] == ",":      # an object may separate its items with commas
                self.i += 1
        return out

    def value(self, depth: int) -> Any:
        if depth > DEPTH_MAX:
            raise PolicyError("the policy is nested too deeply")
        kind, v = self.peek()
        if kind in ("str", "id"):
            self.i += 1
            return ("str" if kind == "str" else "id", v)
        if kind == "[":
            self.i += 1
            vals = []
            while self.peek()[0] != "]":
                vals.append(self.value(depth + 1))
                if self.peek()[0] == ",":
                    self.i += 1
                elif self.peek()[0] != "]":
                    raise PolicyError("expected , or ]")
            self.i += 1
            return ("list", vals)
        if kind == "{":
            self.i += 1
            block = ("block", self.items(depth + 1, "}"))
            self.take("}")
            return block
        raise PolicyError("expected a value")


def _caps_of(value: Any) -> list[str]:
    if not (isinstance(value, tuple) and value[0] == "list") or not all(isinstance(v, tuple) and v[0] == "str" for v in value[1]):
        raise PolicyError("capabilities must be a list of text")
    return [v[1] for v in value[1]]


def _hcl_rules(text: str) -> list[dict]:
    p = _Parser(_tokenize(text))
    rules = []
    for key, labels, value in p.items(0, "eof"):
        if key == "name":
            continue
        if key != "path" or len(labels) != 1 or value[0] != "block":
            raise PolicyError("a policy holds path blocks only")
        caps: list[str] = []
        for k, lab, val in value[1]:
            if k not in PATH_KEYS or lab:
                raise PolicyError(f"a path block holds a key this runner does not read ({clean(k, 40)})")
            if k == "capabilities":
                caps += _caps_of(val)
            elif k == "policy":
                if val[0] != "str" or val[1] not in CAPABILITY_SYNONYMS:
                    raise PolicyError("policy must be read, write, sudo or deny")
                caps += CAPABILITY_SYNONYMS[val[1]]
        rules.append({"path": labels[0], "capabilities": caps})
    return rules


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise PolicyError("a key appears twice")
        out[k] = v
    return out


def _json_rules(text: str) -> list[dict]:
    try:
        doc = json.loads(text, object_pairs_hook=_no_duplicates)
    except (ValueError, RecursionError):
        raise PolicyError("the policy is not valid JSON") from None
    if not isinstance(doc, dict) or set(doc) - {"name", "path"}:
        raise PolicyError("a policy holds path blocks only")
    paths = doc.get("path", {})
    if not isinstance(paths, dict):
        raise PolicyError("path must be an object")
    rules = []
    for path, blocks in paths.items():
        for block in blocks if isinstance(blocks, list) else [blocks]:
            if not isinstance(block, dict) or set(block) - PATH_KEYS:
                raise PolicyError("a path block holds a key this runner does not read")
            caps = block.get("capabilities", [])
            if not isinstance(caps, list) or not all(isinstance(c, str) for c in caps):
                raise PolicyError("capabilities must be a list of text")
            if "policy" in block:
                if block["policy"] not in CAPABILITY_SYNONYMS:
                    raise PolicyError("policy must be read, write, sudo or deny")
                caps = caps + CAPABILITY_SYNONYMS[block["policy"]]
            rules.append({"path": path, "capabilities": caps})
    return rules


def _priority(rule: dict) -> bool:
    path = rule["path"].lstrip("/")
    return "sudo" in rule["capabilities"] or bool(re.search(r"[*+]", path)) or path.startswith(PRIORITY_PREFIXES)


def parse_policy(text: Any) -> tuple[list[dict], bool]:
    """(rules, cut) of an ACL policy text. Raises PolicyError on anything this parser does not understand or that is longer
    than its bounds, so the policy is reported unresolved and never as an empty or narrower one. `cut` is true when a path or
    a capability list was shortened or there were more than RULES_MAX rules (wildcard, sudo and sys/auth/identity rules stay)."""
    if not isinstance(text, str):
        raise PolicyError("the policy text is not text")
    if len(text) > POLICY_TEXT_MAX:
        raise PolicyError(f"the policy is longer than {POLICY_TEXT_MAX} characters")
    body = text.lstrip()
    raw = _json_rules(text) if body.startswith("{") else _hcl_rules(text)
    cut = False
    rules = []
    for r in raw:
        path = clean(r["path"], PATH_MAX)
        caps = sorted({clean(c, 40) for c in r["capabilities"]}, key=lambda v: (v != "sudo", v))
        cut = cut or path != r["path"] or len(caps) > CAPS_PER_RULE_MAX or any(clean(c, 40) != c for c in r["capabilities"])
        rules.append({"path": path, "capabilities": caps[:CAPS_PER_RULE_MAX]})
    rules.sort(key=lambda r: (not _priority(r), r["path"], r["capabilities"]))
    if len(rules) > RULES_MAX:
        rules, cut = rules[:RULES_MAX], True
    return rules, cut


# ---- the read -------------------------------------------------------------------------------------------------------

@dataclass
class Limits:
    max_calls: int = DEFAULT_MAX_CALLS
    max_policies: int = DEFAULT_MAX_POLICIES
    max_bytes: int = DEFAULT_MAX_BYTES

    @classmethod
    def from_job(cls, raw: Any) -> "Limits":
        raw = raw if isinstance(raw, dict) else {}

        def num(key: str, default: int, hi: int) -> int:
            v = raw.get(key)
            return min(v, hi) if isinstance(v, int) and not isinstance(v, bool) and v > 0 else default
        return cls(num("max_calls", DEFAULT_MAX_CALLS, 5000), num("max_policies", DEFAULT_MAX_POLICIES, 2000),
                   num("max_bytes", DEFAULT_MAX_BYTES, 8 * 1024 * 1024))


def principals_of(agents: Any) -> dict[str, list[str]]:
    """{`mount/role`: [agent ids]} from the job. A name that is not a valid mount and role is refused."""
    if not isinstance(agents, list) or not agents:
        raise VaultError("The job lists no Vault roles to read.")
    if len(agents) > MAX_PRINCIPALS:
        raise VaultError(f"The job lists more than {MAX_PRINCIPALS} Vault roles.")
    out: dict[str, list[str]] = {}
    for a in agents:
        ref = a.get("principal_ref") if isinstance(a, dict) else None
        if not isinstance(ref, str) or len(ref) > 256 or not _PRINCIPAL.fullmatch(ref):
            raise VaultError("Every principal_ref in the job must be written mount/role.")
        out.setdefault(ref, []).append(str(a.get("agent_id"))[:64])
    return out


def _record(ref: str, name: str, via: str, *, resolved: bool, rules: Optional[list[dict]] = None, truncated: bool = False,
            note: str = "") -> dict[str, Any]:
    return {"principal_ref": ref, "policy_name": name, "via": via, "resolved": resolved, "truncated": truncated,
            "rules": rules if rules is not None else [], "note": clean(note, 200)}


class _Read:
    def __init__(self, client: VaultClient, limits: Limits):
        self.client, self.limits, self.calls = client, limits, 0
        self.incomplete: list[str] = []

    def call(self, path: str) -> tuple[Optional[dict], str]:
        """(data object, "") or (None, why not). One counted call; the call cap is enforced before the request."""
        if self.calls >= self.limits.max_calls:
            return None, "call limit reached"
        self.calls += 1
        resp = self.client.get(path)
        if resp.status_code != 200:
            return None, {403: "not allowed (403)", 404: "not found (404)"}.get(resp.status_code, f"answered {resp.status_code}")
        try:
            body = resp.json()
        except ValueError:
            return None, "unreadable answer"
        data = body.get("data") if isinstance(body, dict) else None
        return (data, "") if isinstance(data, dict) else (None, "unreadable answer")


def _names(value: Any) -> Optional[list[str]]:
    """The policy names of one role field; None when the field is not a list of text (a shape this runner does not trust)."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        return None
    return value


def _role_policies(data: dict, token_role: bool) -> tuple[list[str], list[str]]:
    """(policy names, problems) from one role's data. A field that is not what it should be is a problem, so the role is
    reported unresolved and never as one with fewer policies."""
    problems: list[str] = []
    names: list[str] = []
    fields = ("allowed_policies",) if token_role else ("token_policies", "policies")
    for f in fields:
        got = _names(data.get(f))
        if got is None:
            problems.append(f"{f} is not a list of names")
        else:
            names += got
    if token_role:
        glob = _names(data.get("allowed_policies_glob"))
        if glob is None or glob:
            problems.append("the token role allows policies by pattern (allowed_policies_glob)")
        if not names:
            problems.append("the token role names no allowed_policies, so tokens take the policies of the token that creates them")
    return names, problems


def read_vault(client: VaultClient, principals: dict[str, list[str]], limits: Limits) -> dict[str, Any]:
    """{"bindings": [...], "complete": bool, "incomplete": [...], "calls": n, "payload_sha256": hex}.

    Calls are counted as they are made and stop at `max_calls`; distinct policies stop at `max_policies` (the rest are named as
    not read); bytes are spent record by record in the order privileged-looking records come first, so a limit drops the least
    dangerous. Whatever could not be read is an unresolved record, which Coriqo reads as broad and the scan as partial."""
    rd = _Read(client, limits)
    mounts, why = rd.call("sys/auth")
    if mounts is None:
        rd.incomplete.append(f"sys/auth: {why}")
    records: list[dict[str, Any]] = []
    wanted: dict[str, list[str]] = {}          # policy name -> principals that name it (via role)
    defaulted: list[str] = []
    for ref in sorted(principals):
        mount, _, role = ref.rpartition("/")
        info = mounts.get(mount + "/") if mounts is not None else None
        if mounts is None:
            records.append(_record(ref, "", "role", resolved=False, note="The auth methods could not be listed."))
            continue
        kind = info.get("type") if isinstance(info, dict) else None
        if not isinstance(kind, str):
            records.append(_record(ref, "", "role", resolved=False, note="No auth method is mounted at this path."))
            continue
        if kind != "token" and kind not in ROLE_TYPES:
            records.append(_record(ref, "", "role", resolved=False, note=f"Auth method type {clean(kind, 30)} is not read."))
            continue
        token_role = kind == "token"
        data, why = rd.call(f"auth/token/roles/{role}" if token_role else f"auth/{mount}/role/{role}")
        if data is None:
            records.append(_record(ref, "", "role", resolved=False, note=f"The role could not be read: {why}."))
            continue
        names, problems = _role_policies(data, token_role)
        for pr in problems:
            records.append(_record(ref, "", "role", resolved=False, note=pr))
        for name in sorted(set(names)):
            wanted.setdefault(name, []).append(ref)
        if data.get("token_no_default_policy") is not True:
            defaulted.append(ref)
    if defaulted:
        wanted.setdefault("default", [])
    ordered = sorted(wanted, key=lambda n: (n != "root", n != "default", n))
    cache: dict[str, tuple[bool, list[dict], bool, str]] = {}    # name -> (resolved, rules, truncated, note)
    omitted: list[str] = []
    for name in ordered:
        if not _POLICY_NAME.fullmatch(name):
            cache[name] = (False, [], False, "The policy name is not one this runner reads.")
        elif len(cache) >= limits.max_policies:
            cache[name] = (False, [], False, "The policy limit was reached before this policy was read.")
            omitted.append(name)
        elif rd.calls >= limits.max_calls:
            cache[name] = (False, [], False, "The call limit was reached before this policy was read.")
            omitted.append(name)
        else:
            data, why = rd.call(f"sys/policies/acl/{name}")
            if data is None:
                cache[name] = (False, [], False, f"The policy could not be read: {why}.")
                continue
            try:
                rules, cut = parse_policy(data.get("policy"))
                cache[name] = (True, rules, cut, "")
            except PolicyError as exc:
                cache[name] = (False, [], False, f"The policy text was not understood: {clean(str(exc), 120)}.")
    if omitted:
        rd.incomplete.append(f"{len(omitted)} policy(ies) were not read because of a limit: " + ", ".join(clean(n, 40) for n in omitted[:5]))
    for name, refs in wanted.items():
        resolved, rules, cut, note = cache[name]
        shown = name if _POLICY_NAME.fullmatch(name) else ""
        for ref in sorted(set(refs) | (set(defaulted) if name == "default" else set())):
            records.append(_record(ref, shown, "default" if name == "default" and ref not in refs else "role",
                                   resolved=resolved, rules=rules, truncated=cut, note=note))
    bad = sum(1 for r in records if not r["resolved"])
    if bad:
        rd.incomplete.append(f"{bad} role(s) or policy(ies) could not be read or understood")
    if any(r["truncated"] for r in records):
        rd.incomplete.append("some policies have more rules or longer lists than are sent (wildcard, sudo and sys, auth and identity rules are kept first)")
    records.sort(key=lambda r: (not any(_priority(x) for x in r["rules"]), r["principal_ref"], r["policy_name"], r["via"]))
    kept, spent, dropped = [], len('{"bindings":[]}'), []
    for r in records:
        cost = len(canonical_bytes(r)) + 1
        if spent + cost > limits.max_bytes:
            bare = {**r, "rules": [], "truncated": True}
            cost = len(canonical_bytes(bare)) + 1
            if spent + cost > limits.max_bytes:
                dropped.append(r)
                continue
            rd.incomplete.append(f"payload size limit reached; {clean(r['principal_ref'], 60)} ({clean(r['policy_name'], 40)}) was sent without its rules")
            r = bare
        spent += cost
        kept.append(r)
    if dropped:
        rd.incomplete.append(f"payload size limit reached; {len(dropped)} record(s) were not sent: "
                             + ", ".join(sorted({clean(d["principal_ref"], 60) for d in dropped})[:5]))
    return {"bindings": kept, "complete": not rd.incomplete, "incomplete": [clean(x, 300) for x in rd.incomplete[:20]],
            "calls": rd.calls, "payload_sha256": payload_sha256(kept)}


def payload_sha256(records: list[dict]) -> str:
    return hashlib.sha256(canonical_bytes({"bindings": records})).hexdigest()
