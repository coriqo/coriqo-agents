"""`coriqo-agents registry check`: fail the build on an AI tool the register does not approve (TR-6).

Reads the signed offline register file (`GET /api/v1/tool-register/export-offline`), proves offline that it is
untouched and signed, then looks at the MCP servers and skills in the repository (mcp.json, SKILL.md, the mandate
lock file) and exits non-zero for any that is not approved, has an approval that ended, or is revoked.

Trust. The file embeds the public key it was signed with, which proves nothing alone (a forger embeds their own).
Give the key you fetched from Coriqo with `--public-key PEM`. Without it the check stops (exit 2) unless you pass
`--trust-embedded-key`, which says so on every run and checks only that the file is internally consistent.

Exit codes: 0 every tool found is approved, 1 at least one is not (or changed since approval), 2 could not check
(register file missing, unreadable, edited, unsigned, signed by another key, or older than --max-age-days).
No network access and no account are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone

from ._seal_verifier import verify_signature

SCHEME = "coriqo-tool-register-export/1"
SUBJECT = "tool_register_offline_export"
SIGNED_FIELDS = ("scheme", "workspace", "export_sha256", "ended_sha256")
DEFAULT_REGISTER = "coriqo.tool-register.json"
DEFAULT_MAX_AGE_DAYS = 30
MCP_FILES = ("mcp.json", ".mcp.json")
LOCK_FILE = "coriqo.mandate.lock.json"
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".tox"}
MAX_FILES = 2000
MAX_BYTES = 2_000_000


class RegisterError(Exception):
    """The register file cannot be trusted or read: exit 2."""


def _sha256_json(obj) -> str:
    # Same rule as the server (settings_store.sha256_json): sorted keys, no spaces, ASCII escapes.
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _parse_time(value) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def verify_register(doc: dict, public_key_pem: str | None, *, trust_embedded: bool = False,
                    workspace: str | None = None) -> list[str]:
    """Everything wrong with the file, as sentences; an empty list means hash and signature both check out."""
    bad: list[str] = []
    if not isinstance(doc, dict) or doc.get("scheme") != SCHEME:
        return [f"this is not a Coriqo tool register file (expected scheme {SCHEME})"]
    tools, ended = doc.get("tools"), doc.get("ended")
    if not isinstance(tools, list) or not isinstance(ended, list):
        return ["the file has no tools and ended lists; export it again from Coriqo"]
    if _sha256_json(tools) != doc.get("export_sha256"):
        bad.append("the tools list does not match its SHA-256: the file was edited after Coriqo exported it")
    if _sha256_json(ended) != doc.get("ended_sha256"):
        bad.append("the ended list does not match its SHA-256: the file was edited after Coriqo exported it")
    if not workspace:
        raise RegisterError("no workspace named. Pass --workspace with your Coriqo workspace id (shown under Tool "
                            "register, Offline file): a file signed for another workspace with the same deployment "
                            "key would otherwise pass")
    if doc.get("workspace") != workspace:
        bad.append(f"the file was signed for workspace {doc.get('workspace')!r}, not {workspace!r}")
    seal = doc.get("seal")
    if not doc.get("sealed") or not isinstance(seal, dict):
        return bad + ["the file is not signed" + (f": {doc['unavailable_reason']}" if doc.get("unavailable_reason") else "")
                      + ". Export it again once signing works on the Coriqo server"]
    body = seal.get("signed_body") or {}
    embedded = (seal.get("public_key_pem") or "").strip()
    if public_key_pem is not None:
        if public_key_pem.strip() != embedded:
            bad.append("the file was signed by a different key than the one you pinned with --public-key")
    elif not trust_embedded:
        raise RegisterError("no key to check the signature against. Pass --public-key with the PEM you fetched from "
                            "Coriqo (GET /api/v1/public-keys), or --trust-embedded-key to accept the key inside "
                            "the file, which proves the file is consistent but not who signed it")
    pem = public_key_pem if public_key_pem is not None else embedded
    for key, want in (("subject", SUBJECT), ("subject_version", 2)):
        if body.get(key) != want or (key == "subject" and doc.get("subject") != want):
            bad.append(f"the signed body does not name {key} {want!r}")
    if doc.get("subject_version") != 2:
        bad.append("the file's subject_version is not 2")
    if body.get("generated_at") != doc.get("generated_at"):
        bad.append("generated_at differs from the signed value")
    if body.get("content_hash") != seal.get("content_hash") or body.get("content_hash") != doc.get("export_sha256"):
        bad.append("the signed content hash is not the file's export_sha256")
    if body.get("key_id") != seal.get("key_id"):
        bad.append("the signed key id differs from the seal's")
    for field in SIGNED_FIELDS:
        if body.get(field) != doc.get(field):
            bad.append(f"{field} differs from the signed value")
    if not verify_signature(body, seal.get("signature") or "", pem, body.get("algorithm") or ""):
        bad.append("the signature does not verify")
    return bad


def load_register(path: str, public_key_pem: str | None, *, trust_embedded: bool, max_age_days: int,
                  workspace: str | None = None, now: datetime | None = None) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except OSError as exc:
        raise RegisterError(f"cannot read the register file {path}: {exc.strerror or exc}. Export it from Coriqo "
                            "(Tool register, or GET /api/v1/tool-register/export-offline) and commit or fetch it "
                            "in the pipeline") from exc
    except ValueError as exc:
        raise RegisterError(f"{path} is not valid JSON ({exc})") from exc
    bad = verify_register(doc, public_key_pem, trust_embedded=trust_embedded, workspace=workspace)
    if bad:
        raise RegisterError(f"{path} cannot be trusted: " + "; ".join(bad))
    now = now or datetime.now(timezone.utc)
    made = _parse_time(doc.get("generated_at"))
    if max_age_days and made and now - made > timedelta(days=max_age_days):
        raise RegisterError(f"{path} was exported {(now - made).days} days ago, over the {max_age_days}-day limit. "
                            "A newer file may show a revocation this one does not. Export it again, or raise "
                            "--max-age-days")
    return doc


# ---- what the repository uses ---------------------------------------------------------------------------

def _norm(name: str) -> str:
    return re.sub(r"[\s_]+", "-", str(name).strip().casefold())


def _frontmatter_name(text: str, fallback: str) -> str:
    m = re.match(r"\A---\s*\n(.*?)\n---", text, re.S)
    if m:
        n = re.search(r"^name:\s*['\"]?([^'\"\n]+?)['\"]?\s*$", m.group(1), re.M)
        if n:
            return n.group(1).strip()
    return fallback


def _skill_hash(text: str) -> str:
    # skill-bundle-v1 for a lone SKILL.md: the digest of one file hash (the server's _skill_digest).
    return hashlib.sha256(hashlib.sha256(text.encode("utf-8")).hexdigest().encode("utf-8")).hexdigest()


def find_tools(root: str, paths: list[str] | None = None) -> tuple[list[dict], list[str]]:
    """(tools in use, notes). Each: {kind, name, where, entry, skill_sha256?}; `entry` is the server's own
    mcp.json entry (None for a skill or a lock-file name), from which the launched source is worked out."""
    files: list[str] = []
    for p in (paths or [root]):
        if os.path.isfile(p):
            files.append(p)
            continue
        for dirpath, dirs, names in os.walk(p):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for n in sorted(names):
                if n in MCP_FILES or n == LOCK_FILE or n == "SKILL.md":
                    files.append(os.path.join(dirpath, n))
            if len(files) > MAX_FILES:
                break
    tools: list[dict] = []
    notes: list[str] = []
    for f in files[:MAX_FILES]:
        base = os.path.basename(f)
        try:
            if os.path.getsize(f) > MAX_BYTES:
                notes.append(f"skipped {f}: over {MAX_BYTES // 1_000_000} MB")
                continue
            text = open(f, encoding="utf-8").read()
            if base == "SKILL.md":
                name = _frontmatter_name(text, os.path.basename(os.path.dirname(os.path.abspath(f))))
                tools.append({"kind": "skill", "name": name, "where": f, "entry": None, "skill_sha256": _skill_hash(text)})
                continue
            data = json.loads(text)
        except (OSError, ValueError) as exc:
            notes.append(f"could not read {f}: {exc}")
            continue
        if base == LOCK_FILE:
            servers = data.get("servers") if isinstance(data, dict) else None
            for name in (servers or {}):
                tools.append({"kind": "mcp_server", "name": name, "where": f, "entry": None})
            continue
        block = (data.get("mcpServers") or data.get("servers")) if isinstance(data, dict) else None
        for name, entry in (block or {}).items():
            e = entry if isinstance(entry, dict) else {}
            tools.append({"kind": "mcp_server", "name": name, "where": f, "entry": e})
    return tools, notes


def _url_key(text: str) -> tuple | None:
    """(scheme, host, port, path) of an absolute url with no userinfo, else None. Scheme and host are lower-cased;
    the path is exact apart from one trailing slash; the query and fragment are ignored."""
    from urllib.parse import urlsplit
    if "://" not in text:
        return None
    try:
        u = urlsplit(text)
        if not u.scheme or not u.hostname or u.username is not None or u.password is not None or "@" in u.netloc:
            return None
        return (u.scheme.lower(), u.hostname.lower(), u.port, u.path.rstrip("/"))
    except ValueError:
        return None


_NAME = re.compile(r"^(?:@[a-z0-9][a-z0-9._~-]*/)?[a-z0-9][a-z0-9._~-]*$")
_RANGE = re.compile(r"^(?:[\^~]|[<>]=?|=)?v?\d[0-9A-Za-z.*+-]*$")  # 1.2.3, ^1.2, ~1.2.3, >=1, 1.x
_TAG = re.compile(r"^[A-Za-z][A-Za-z0-9._-]*$")  # latest, next
_ARCHIVE = (".tgz", ".tar", ".tar.gz", ".zip", ".whl")


def _package_key(text: str) -> str | None:
    """The package name of a plain registry spec: `name`, `name@version`, `name@range` or `name@tag`. None for
    anything else (a protocol or alias such as `npm:`, `file:`, `git+`, `http`, a path or archive, a non-ASCII or
    invalid name), so it never matches."""
    t = text.strip()
    if not t or not t.isascii():  # before any case folding: "ﬁles" must not become "files"
        return None
    at = t.find("@", 1)
    name, ver = (t, "") if at == -1 else (t[:at], t[at + 1:])
    name = name.casefold()
    if not _NAME.match(name):
        return None
    if at != -1 and (ver.lower().endswith(_ARCHIVE) or not (_RANGE.match(ver) or _TAG.match(ver))):
        return None
    return name


def _uv_key(text: str) -> str | None:
    """A uvx package: `name`, `name@version` or `name==version`."""
    return _package_key(text.split("==", 1)[0])


# The only launch shapes that can match an approved source. The launcher is a bare name (no path, no extension, so
# `./npx` and `C:\\x\\npx.cmd` never match). Only `-y`/`--yes` may come before the package, and only for npx.
# Everything after the package goes to the server and counts for nothing.
_LAUNCHERS = {"npx": (_package_key, {"-y", "--yes"}), "bunx": (_package_key, set()),
              "pnpm": (_package_key, set()), "uvx": (_uv_key, set())}
_COMMAND_FIELDS = {"command", "args", "type", "name"}
_URL_FIELDS = {"url", "type", "name", "headers"}


def _launched_package(command: str, args: list) -> str | None:
    """The package key of `<launcher> [-y] <pkg> ...`, or None for any other shape."""
    spec = _LAUNCHERS.get(command) if isinstance(command, str) else None
    if spec is None or not all(isinstance(a, str) for a in args):
        return None
    key, allowed = spec
    args = list(args)
    if command == "pnpm":
        if args[:1] != ["dlx"]:
            return None
        args = args[1:]
    if args[:1] and args[0] in allowed:
        args = args[1:]
    if not args or args[0].startswith("-"):
        return None
    return key(args[0])


def _same_source(source: str, entry: dict | None) -> bool:
    """True only when what the entry LAUNCHES is the approved source, and the entry carries nothing that could change
    what runs. A `url` entry is its `url` field alone (scheme, host, port, path, no userinfo). A `command` entry
    must be exactly `npx [-y] pkg`, `bunx pkg`, `pnpm dlx pkg` or `uvx pkg`. An entry with any other field (`env`,
    `cwd`, `envFile`, `shell` ...) is not approved by a source: have a person review it, or approve it without one."""
    if not isinstance(entry, dict):
        return False
    url, command = entry.get("url"), entry.get("command")
    source = source.strip()
    if url is not None:
        if command is not None or "args" in entry or set(entry) - _URL_FIELDS:
            return False
        want = _url_key(source)
        return want is not None and isinstance(url, str) and _url_key(url.strip()) == want
    if set(entry) - _COMMAND_FIELDS or not isinstance(entry.get("args", []), list):
        return False
    want = _uv_key(source) if command == "uvx" else _package_key(source)
    got = _launched_package(command, entry.get("args") or [])
    return want is not None and got is not None and got == want


def _match(tool: dict, rows: list[dict]) -> tuple[dict | None, bool]:
    """(row, source_mismatch). A row with a source is matched only when the server's package, url or command word
    equals it exactly, whatever the name. A name match whose source differs is NOT a match (a look-alike)."""
    mismatch = False
    for r in rows:
        if r.get("kind") != tool["kind"]:
            continue
        src = (r.get("source") or "").strip()
        if src:
            if _same_source(src, tool.get("entry")):
                return r, False
            if _norm(r.get("name", "")) == _norm(tool["name"]):
                mismatch = True
        elif _norm(r.get("name", "")) == _norm(tool["name"]):
            return r, False
    return None, mismatch


def evaluate(doc: dict, tools: list[dict], now: datetime | None = None) -> list[dict]:
    """One result per tool in use: {tool, status, detail}; status ok, not_approved, expired, revoked, changed."""
    now = now or datetime.now(timezone.utc)
    out = []
    for t in tools:
        res = {"tool": t, "status": "ok", "detail": "approved"}
        live, bad_src = _match(t, doc["tools"])
        if live is None:
            gone, bad_src_gone = _match(t, doc["ended"])
            if gone is not None and gone.get("state") == "revoked":
                res.update(status="revoked", detail="revoked in the register: stop using it")
            elif gone is not None:
                res.update(status="expired", detail="its approval ended: ask for a new decision")
            elif bad_src or bad_src_gone:
                res.update(status="not_approved", detail="a tool with this name is in the register but from a "
                                                         "different source: this one is not approved")
            else:
                res.update(status="not_approved", detail="not in the register as approved: request it in Coriqo")
        else:
            until = _parse_time(live.get("expires_at"))
            if live.get("expires_at") and (until is None or until <= now):
                res.update(status="expired", detail=f"approval ended on {str(live['expires_at'])[:10]}: "
                                                    "ask for a new decision")
            elif (t.get("skill_sha256") and live.get("hash_scheme") == "skill-bundle-v1"
                  and live.get("content_sha256") and live["content_sha256"] != t["skill_sha256"]):
                res.update(status="changed", detail="the SKILL.md differs from the version approved: "
                                                    "request the new version in Coriqo")
            elif live.get("state") == "restricted":
                lim = ", ".join(live.get("allowed_tools") or [])
                res["detail"] = "approved with limits" + (f" (allowed tools: {lim})" if lim else "")
        out.append(res)
    return out


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="coriqo-agents registry check", description=(
        "Fail when an MCP server or skill in this repository is not approved in the Coriqo tool register. Reads the "
        "signed register file offline."))
    p.add_argument("paths", nargs="*", help="files or folders to scan (default: the current folder: mcp.json, "
                   ".mcp.json, SKILL.md and coriqo.mandate.lock.json)")
    p.add_argument("--register", default=DEFAULT_REGISTER, help=f"the register file (default {DEFAULT_REGISTER})")
    p.add_argument("--public-key", help="PEM file with the public key you fetched from Coriqo; the signature must "
                   "come from it")
    p.add_argument("--workspace", required=True, help="your Coriqo workspace id; the file must be signed for it")
    p.add_argument("--trust-embedded-key", action="store_true",
                   help="accept the key inside the file (proves consistency, not who signed it)")
    p.add_argument("--max-age-days", type=int, default=DEFAULT_MAX_AGE_DAYS,
                   help=f"refuse a file exported longer ago than this (default {DEFAULT_MAX_AGE_DAYS}, 0 turns it off)")
    p.add_argument("--format", choices=("text", "github"), default="text")
    ns = p.parse_args(argv)
    key = None
    try:
        if ns.public_key:
            try:
                key = open(ns.public_key, encoding="utf-8").read()
            except OSError as exc:
                raise RegisterError(f"cannot read --public-key {ns.public_key}: {exc.strerror or exc}") from exc
        doc = load_register(ns.register, key, trust_embedded=ns.trust_embedded_key, max_age_days=ns.max_age_days,
                             workspace=ns.workspace)
    except RegisterError as exc:
        print(f"could not check: {exc}", file=sys.stderr)
        return 2
    if ns.trust_embedded_key and key is None:
        print("warning: the signature was checked against the key inside the file; pin --public-key in CI.")
    tools, notes = find_tools(".", ns.paths or None)
    for n in notes:
        print(f"note: {n}", file=sys.stderr)
    results = evaluate(doc, tools)
    if not tools:
        print("no MCP servers or skills found; nothing to check.")
    bad = [r for r in results if r["status"] != "ok"]
    for r in results:
        t = r["tool"]
        ok = r["status"] == "ok"
        if ns.format == "github" and not ok:
            print(f"::error file={t['where']}::{t['kind'].replace('_', ' ')} {t['name']}: {r['detail']}")
        else:
            print(f"{'ok  ' if ok else 'FAIL'} {t['kind'].replace('_', ' ')} {t['name']} ({t['where']}): {r['detail']}")
    made = str(doc.get("generated_at") or "")[:10]
    print(f"register exported {made}; {len(results) - len(bad)} of {len(results)} tools approved.")
    return 1 if bad else 0
