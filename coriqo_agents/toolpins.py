"""Offline tool pinning: `coriqo-agents mandate lock | diff | check --offline`.

A tool pin is a hash of one MCP tool's definition, stored in the mandate file
(`tool_pins`, mandate v1.4). `lock` writes the pins from a live server;
`diff` and `check --offline` start the server again and say what changed.
No Coriqo account, URL or key is involved. Spec: docs/internal/mcp-tool-pinning-spec.md.

Starting a server runs that server's code. The launcher file
(`coriqo.mcp-servers.yaml`) says how, and is separate from the mandate file on
purpose: the mandate file cannot cause code to run, the launcher file can.

Exit codes for every command here: 0 no drift, 1 drift (or an unpinned tool
when the policy fails it), or a mistake the user can fix (a file that is not
valid or not a mandate, an unknown --server or --accept name), 2 could not ask
(server will not start, times out, crashes, a token variable is missing, a file
is missing or unreadable). Exit 3 is not used.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shlex
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from . import mandate_format as mf
from . import mcp_probe
from .mcp_probe import ProbeError

DEFAULT_MANDATE = "coriqo.mandate.yaml"
DEFAULT_LAUNCHER = "coriqo.mcp-servers.yaml"
DEFAULT_LOCK = "coriqo.mandate.lock.json"

CLASSES = ("new_tool", "parameters_widened", "description_changed", "hint_riskier",
           "schema_changed_unknown", "launcher_changed",
           "hint_safer", "tool_removed", "title_only", "metadata_changed")
DEFAULT_ACTIONS = {
    "new_tool": "fail", "parameters_widened": "fail", "description_changed": "fail",
    "hint_riskier": "fail", "schema_changed_unknown": "fail", "launcher_changed": "fail",
    "hint_safer": "flag", "tool_removed": "flag", "title_only": "flag", "metadata_changed": "flag",
}
ACTIONS = ("fail", "flag", "ignore")
# Keys of the connected workspace's policy that mean nothing offline. A policy file exported from Coriqo can be
# passed to --policy: these are ignored, with a note, instead of refused.
SERVER_ONLY_POLICY_KEYS = ("on_drift", "repin_roles", "require_pins_for_enforce")
# What a reader sees in a pull request comment. The keys above stay the names a policy file uses.
CLASS_LABELS = {
    "new_tool": "New tool", "parameters_widened": "Parameters widened",
    "description_changed": "Description changed", "hint_riskier": "Hint changed to riskier",
    "schema_changed_unknown": "Schema changed, kind not recognised", "launcher_changed": "Launcher changed",
    "hint_safer": "Hint changed to safer", "tool_removed": "Tool removed", "title_only": "Title changed",
    "metadata_changed": "Metadata changed (not enforced)", "unpinned": "Tool has no pin",
}
_LAUNCHER_KEYS = ("transport", "command", "url", "env", "timeout_s", "max_attempts")
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class ToolpinsError(Exception):
    """A problem to show the user. `code` is the exit code (2 could not ask, 1 not valid)."""
    def __init__(self, message: str, code: int = 2):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------- safe text

_safe = mcp_probe.safe_text  # tool and server names come from a server we do not trust


def _fence_for(text: str, minimum: int = 3) -> str:
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    return "`" * max(minimum, longest + 1)


def _n(name: Any) -> str:
    """A name as an inline code span that cannot be broken out of."""
    t = _safe(name)
    d = _fence_for(t, 1)
    return f"{d} {t} {d}" if "`" in t else f"{d}{t}{d}"


def _fenced(text: str, lang: str = "") -> str:
    f = _fence_for(text)
    return f"{f}{lang}\n{text}\n{f}"


def _pretty(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False)


# ---------------------------------------------------------------- files

def _read_text(path: str, what: str) -> str:
    try:
        with open(path, encoding="utf-8", newline="") as fh:  # keep CRLF as it is
            return fh.read()
    except FileNotFoundError:
        raise ToolpinsError(f"cannot read {path}: the {what} does not exist") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise ToolpinsError(f"cannot read {path}: {exc}") from exc


def _write_text(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _is_json_text(text: str) -> bool:
    s = text.strip()
    if not s.startswith("{"):
        return False
    try:
        json.loads(s)
        return True
    except ValueError:
        return False


def resolve_paths(mandate_file: str | None, launcher_file: str | None) -> tuple[str, str, str]:
    if mandate_file:
        mandate = mandate_file
    elif os.path.exists(DEFAULT_MANDATE) or not os.path.exists("coriqo.mandate.json"):
        mandate = DEFAULT_MANDATE
    else:
        mandate = "coriqo.mandate.json"
    folder = os.path.dirname(mandate)
    launcher = launcher_file or os.path.join(folder, DEFAULT_LAUNCHER)
    return mandate, launcher, os.path.join(folder, DEFAULT_LOCK)


# ---------------------------------------------------------------- launcher file

def _unpinned_package(command: list[str]) -> str | None:
    """The package a runner such as npx would fetch at its newest version, or None."""
    if not command:
        return None
    prog = re.sub(r"\.(cmd|exe)$", "", os.path.basename(command[0]).lower())
    args = command[1:]
    kind = None
    if prog in ("npx", "bunx", "pnpx"):
        kind = "npm"
    elif prog == "uvx":
        kind = "py"
    elif prog == "pipx" and args[:1] == ["run"]:
        kind, args = "py", args[1:]
    elif prog in ("pnpm", "yarn") and args[:1] == ["dlx"]:
        kind, args = "npm", args[1:]
    elif prog == "npm" and args[:1] == ["exec"]:
        kind, args = "npm", args[1:]
    if kind is None:
        return None
    pkg = next((a for a in args if not a.startswith("-")), None)
    if pkg is None:
        return None
    at = pkg.rfind("@")
    version = pkg[at + 1:] if at > 0 else ""
    if kind == "py" and "==" in pkg:
        return None
    return None if version and version != "latest" else pkg


def validate_launcher(doc: Any, path: str, require_pinned: bool = False) -> tuple[dict, list[str]]:
    """(servers, warnings). Raises ToolpinsError listing every problem."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(doc, dict) or not isinstance(doc.get("servers"), dict) or not doc["servers"]:
        raise ToolpinsError(f"{path}: expected a `servers:` mapping with at least one server", 1)
    for k in doc:
        if k != "servers":
            errors.append(f"{k}: not a field of the launcher file (only servers)")
    servers: dict[str, dict] = {}
    for name, raw in doc["servers"].items():
        where = f"servers.{name}"
        if not isinstance(name, str) or not mf._ENV_RE.match(name):
            errors.append("servers: a server name is letters, digits, dot, dash or underscore, up to 64 characters")
            continue
        if not isinstance(raw, dict):
            errors.append(f"{where}: must be a mapping")
            continue
        for k in raw:
            if k not in _LAUNCHER_KEYS:
                errors.append(f"{where}.{k}: not a field of a launcher entry ({', '.join(_LAUNCHER_KEYS)})")
        transport = raw.get("transport")
        if transport not in ("stdio", "http"):
            errors.append(f"{where}.transport: write stdio or http")
            continue
        entry: dict[str, Any] = {"transport": transport}
        env = raw.get("env", [])
        if not isinstance(env, list) or not all(isinstance(e, str) for e in env):
            errors.append(f"{where}.env: a list of variable names")
            env = []
        for i, e in enumerate(env, 1):
            if "=" in e:
                errors.append(f"{where}.env entry {i} looks like NAME=value. List the variable's name only; "
                              "values come from the environment and are never written to a file.")
            elif not _ENV_NAME_RE.match(e):
                errors.append(f"{where}.env entry {i} is not a variable name")
        entry["env"] = env
        if transport == "stdio":
            cmd = raw.get("command")
            if not isinstance(cmd, list) or not cmd or not all(isinstance(c, str) and c for c in cmd):
                errors.append(f"{where}.command: a list such as [\"npx\", \"-y\", \"pkg@1.2.3\"]")
            else:
                entry["command"] = cmd
                pkg = _unpinned_package(cmd)
                if pkg is not None:
                    msg = (f"server {_n(name)} starts {_n(pkg)} with no pinned version, so it runs whatever is "
                           "newest on the day and the lock proves little. Pin a version, for example "
                           f"{_n(pkg + '@1.2.3')}.")
                    (errors if require_pinned else warnings).append(msg)
            if raw.get("url") is not None:
                errors.append(f"{where}.url: a stdio server has a command, not a url")
        else:
            url = raw.get("url")
            if not isinstance(url, str) or not url:
                errors.append(f"{where}.url: the server's https address")
            else:
                entry["url"] = url
            if raw.get("command") is not None:
                errors.append(f"{where}.command: an http server has a url, not a command")
        t = raw.get("timeout_s", 30)
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 < t <= 300:
            errors.append(f"{where}.timeout_s: a number of seconds above 0 and up to 300")
        else:
            entry["timeout_s"] = t
        a = raw.get("max_attempts", 3)
        if isinstance(a, bool) or not isinstance(a, int) or not 1 <= a <= 10:
            errors.append(f"{where}.max_attempts: a whole number from 1 to 10")
        else:
            entry["max_attempts"] = a
        servers[name] = entry
    if errors:
        raise ToolpinsError(f"{path} is not a valid launcher file:\n  " + "\n  ".join(errors), 1)
    return servers, warnings


def load_launcher(path: str, require_pinned: bool = False) -> tuple[dict, list[str]]:
    text = _read_text(path, "launcher file")
    try:
        doc = mf.parse_text(text)
    except mf.MandateFileError as exc:
        raise ToolpinsError(f"cannot read {path}: {exc}") from exc
    return validate_launcher(doc, path, require_pinned)


def launcher_sha256(entry: dict) -> str:
    """Hash of a launcher entry without env values: command, transport, url, env names."""
    form = {"command": entry.get("command"), "transport": entry.get("transport"),
            "url": entry.get("url"), "env": sorted(entry.get("env") or [])}
    return hashlib.sha256(mf.jcs(form).encode("utf-8")).hexdigest()


def _launcher_form(entry: dict) -> dict:
    return {"command": entry.get("command"), "transport": entry.get("transport"),
            "url": entry.get("url"), "env": sorted(entry.get("env") or [])}


_LAUNCHER_HEAD = (
    "# How to start each MCP server that `coriqo-agents mandate lock` and `check --offline` ask.\n"
    "# Starting a server runs its code: review changes to this file like code (put it under CODEOWNERS).\n"
    "# env lists variable NAMES only; values come from the environment and are never written here.\n"
)


def _entry_text(name: str, entry: dict) -> str:
    lines = [f"  {name}:", f"    transport: {entry['transport']}"]
    if entry["transport"] == "stdio":
        lines.append(f"    command: {json.dumps(entry['command'], ensure_ascii=False)}")
    else:
        lines.append(f"    url: {json.dumps(entry['url'])}")
    lines.append(f"    env: {json.dumps(entry.get('env', []))}")
    lines.append(f"    timeout_s: {entry.get('timeout_s', 30)}")
    return "\n".join(lines) + "\n"


def add_launcher_entry(path: str, name: str, command: list[str]) -> str:
    """First run: create the launcher file, or add one entry to it. Returns the text written."""
    entry = {"transport": "stdio", "command": command, "env": [], "timeout_s": 30}
    if not os.path.exists(path):
        text = _LAUNCHER_HEAD + "servers:\n" + _entry_text(name, entry)
    else:
        old = _read_text(path, "launcher file")
        if _is_json_text(old):
            doc = json.loads(old)
            doc.setdefault("servers", {})[name] = {k: v for k, v in entry.items()}
            text = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
        else:
            text = old.rstrip("\n") + "\n" + _entry_text(name, entry)
    try:
        servers, _ = validate_launcher(mf.parse_text(text), path)
    except (ToolpinsError, mf.MandateFileError) as exc:
        raise ToolpinsError(f"could not add server {_safe(name)} to {path} automatically ({exc}). "
                            f"Add this entry by hand under servers:\n{_entry_text(name, entry)}", 2) from exc
    if servers.get(name, {}).get("command") != command:
        raise ToolpinsError(f"could not add server {_safe(name)} to {path} automatically. "
                            f"Add this entry by hand under servers:\n{_entry_text(name, entry)}", 2)
    return text


# ---------------------------------------------------------------- mandate file

@dataclass
class MandateFile:
    path: str
    text: str
    doc: dict
    is_json: bool


def load_mandate(path: str, *, refresh_pins: bool = False) -> MandateFile:
    """Read and check a mandate file. `refresh_pins` is for `lock`, which rewrites the pins: a file whose
    only fault is its pins (usually a tool was taken out of tools.allowed) is accepted, because the
    pins are about to be replaced."""
    text = _read_text(path, "mandate file")
    try:
        doc = mf.parse_text(text)
    except mf.MandateFileError as exc:
        if _marker_problem(text):
            raise ToolpinsError(f"{path}: {_marker_problem(text)}", 1) from exc
        raise ToolpinsError(f"cannot read {path}: {exc}") from exc
    if not isinstance(doc, dict) or "spec" not in doc:
        raise ToolpinsError(f"{path} is not a coriqo.mandate file (no spec: line). "
                            "Tool pins live in a coriqo.mandate.yaml file.", 1)
    errors, _ = mf.check(doc)
    if errors and "tool_pins" in doc and not mf.check({k: v for k, v in doc.items() if k != "tool_pins"})[0]:
        # Everything but the pins is fine, so the pins are stale.
        if refresh_pins:
            return MandateFile(path, text, doc, _is_json_text(text))
        raise ToolpinsError(f"{path}: its pins no longer match what it allows:\n  " + "\n  ".join(errors)
                            + "\nRun `coriqo-agents mandate lock` to refresh the pins (it drops a pin for a tool "
                            "that is no longer allowed), or delete those pin entries by hand.", 1)
    if errors:
        raise ToolpinsError(f"{path} is not a valid {mf.SPEC_ID} file:\n  " + "\n  ".join(errors)
                            + "\nFix these first; the format is MANDATE_SPEC.md in the coriqo-seal-verifier repository.", 1)
    return MandateFile(path, text, doc, _is_json_text(text))


def _allowed(doc: dict) -> list[str]:
    tools = doc.get("tools")
    allowed = tools.get("allowed") if isinstance(tools, dict) else None
    return [t for t in allowed if isinstance(t, str)] if isinstance(allowed, list) else []


def _pins_of(doc: dict) -> dict[str, dict[str, dict]]:
    tp = doc.get("tool_pins")
    servers = tp.get("servers") if isinstance(tp, dict) else None
    out: dict[str, dict[str, dict]] = {}
    for sname, sv in (servers or {}).items():
        tools = sv.get("tools") if isinstance(sv, dict) else None
        if isinstance(tools, dict):
            out[sname] = {t: e for t, e in tools.items() if isinstance(e, dict)}
    return out


def _key(name: str) -> str:
    bare = re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.\-]*", name) and name.lower() not in (
        "y", "n", "yes", "no", "true", "false", "null", "on", "off")
    return name if bare else json.dumps(name, ensure_ascii=False)


def _pins_block(pins: dict[str, dict[str, dict]]) -> str:
    """The tool_pins block in the house format, servers and tools sorted."""
    lines = ["tool_pins:", "  servers:"]
    for sname in sorted(pins):
        if not pins[sname]:
            continue
        lines += [f"    {_key(sname)}:", "      tools:"]
        for tname in sorted(pins[sname]):
            e = pins[sname][tname]
            parts = [f'definition_sha256: "{e["definition_sha256"]}"']
            if e.get("annotations_sha256"):
                parts.append(f'annotations_sha256: "{e["annotations_sha256"]}"')
            lines.append(f"        {_key(tname)}: {{{', '.join(parts)}}}")
    return "\n".join(lines) + "\n" if len(lines) > 2 else ""


def _marker_problem(text: str) -> str | None:
    """A YAML document marker other than a leading `---` means the pins block cannot be
    added safely (text after `...`, or a second document, is not part of the mandate)."""
    seen_content = False
    for ln in text.splitlines():
        s = ln.rstrip()
        if re.match(r"^\.\.\.(\s|$)", s) or (re.match(r"^---(\s|$)", s) and seen_content):
            return ("the file has a YAML document marker (a line of `...`, or a second `---`), so the pins cannot "
                    "be added safely. Remove the marker so the file is one document, then run lock again.")
        if s.strip() and not s.lstrip().startswith("#") and not re.match(r"^---(\s|$)", s):
            seen_content = True
    return None


def _find_pins_block(lines: list[str]) -> tuple[int, int] | None:
    """(start, end) of a top-level `tool_pins:` block: its line up to its last indented
    line. A line in column 0 (a key, a comment) ends it; blank lines after it stay."""
    for i, ln in enumerate(lines):
        if re.match(r"^tool_pins\s*:", ln):
            end = i + 1
            j = i + 1
            while j < len(lines) and lines[j][:1] in (" ", "\t", "\n", "\r"):
                if lines[j].strip():
                    end = j + 1
                j += 1
            return i, end
    return None


def render_mandate(m: MandateFile, new_doc: dict) -> str:
    """The mandate text with new_doc's tool_pins in it. YAML keeps every comment, the
    line endings and the trailing-newline state; an existing tool_pins block is replaced
    in place, and a new one is appended at the end."""
    pins = _pins_of(new_doc)
    if m.is_json:
        doc = copy.deepcopy(m.doc)
        if any(pins.values()):
            doc["tool_pins"] = new_doc["tool_pins"]
        else:
            doc.pop("tool_pins", None)
        return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    problem = _marker_problem(m.text)
    if problem:
        raise ToolpinsError(f"{m.path}: {problem}", 1)
    eol = "\r\n" if "\r\n" in m.text else "\n"
    block = _pins_block(pins).replace("\n", eol)
    lines = m.text.splitlines(keepends=True)
    found = _find_pins_block(lines)
    if found:
        start, end = found
        out = "".join(lines[:start]) + block + "".join(lines[end:])
    else:
        base = m.text
        if base and not base.endswith("\n"):
            base += eol
        if block:
            blank_before = base.endswith(eol + eol) or base.endswith("\n\n") or not base.strip()
            base += ("" if blank_before else eol) + block
        out = base
    if not m.text.endswith("\n") and out.endswith(eol):
        out = out[: -len(eol)]
    return out


def check_rendered(path: str, text: str, pins: dict[str, dict[str, dict]]) -> None:
    """Parse the text that is about to be written. Refuse (exit 1) unless it is a valid
    mandate whose tool_pins are exactly the intended ones."""
    try:
        doc = mf.parse_text(text)
    except mf.MandateFileError as exc:
        raise ToolpinsError(f"{path}: the pins cannot be added: {exc}. The file was not changed.", 1) from exc
    errors, _ = mf.check(doc)
    if errors:
        raise ToolpinsError(f"{path}: the pins cannot be written:\n  " + "\n  ".join(errors)
                            + "\nThe file was not changed.", 1)
    want = {s: t for s, t in pins.items() if t}
    if _pins_of(doc) != want:
        raise ToolpinsError(f"{path}: the pins would not be read back from the file as written (check for a YAML "
                            "document marker or an odd layout near the end). The file was not changed.", 1)


def _with_pins(doc: dict, server_pins: dict[str, dict[str, dict]]) -> dict:
    new = copy.deepcopy(doc)
    servers = {s: {"tools": t} for s, t in server_pins.items() if t}
    if servers:
        new["tool_pins"] = {"servers": servers}
    else:
        new.pop("tool_pins", None)
    return new


# ---------------------------------------------------------------- hashing and lock.json

def _tool_hashes(tool: dict) -> dict:
    return {"definition_sha256": mf.tool_definition_sha256(tool),
            "annotations_sha256": mf.tool_annotations_sha256(tool)}


def _pin(tool: dict) -> dict:
    h = _tool_hashes(tool)
    return {k: v for k, v in h.items() if v is not None}


def _lock_tool(tool: dict) -> dict:
    return {**_tool_hashes(tool), "definition": mf.tool_definition_form(tool),
            "annotations": mf.tool_annotations_form(tool), "meta": tool.get("_meta"),
            "icons": tool.get("icons")}


def _lock_server(result: mcp_probe.ProbeResult, entry: dict) -> dict:
    return {"protocol_version": result.protocol_version, "launcher_sha256": launcher_sha256(entry),
            "tools": {t["name"]: _lock_tool(t) for t in sorted(result.tools, key=lambda t: t["name"])}}


def lock_body_sha256(lock: dict) -> str:
    body = {k: v for k, v in lock.items() if k != "sha256"}
    return hashlib.sha256(mf.jcs(body).encode("utf-8")).hexdigest()


def build_lock(servers: dict) -> dict:
    lock = {"version": 1, "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "servers": {k: servers[k] for k in sorted(servers)}}
    lock["sha256"] = lock_body_sha256(lock)
    return lock


def lock_shape_problems(lock: dict) -> list[str]:
    """Entries of the lock file that are not the shape lock writes (a mapping per server,
    a mapping per tool). Reported under --verify, refused everywhere else."""
    out: list[str] = []
    for sname, sv in lock["servers"].items():
        if not isinstance(sv, dict):
            out.append(f"the lock file's entry for server {_n(sname)} is not a mapping")
            continue
        tools = sv.get("tools", {})
        if not isinstance(tools, dict):
            out.append(f"server {_n(sname)}: the lock file's tools entry is not a mapping")
            continue
        for tname, lt in tools.items():
            if not isinstance(lt, dict):
                out.append(f"server {_n(sname)}, tool {_n(tname)}: the lock file's entry is not a mapping")
    return out


def read_lock(path: str, required: bool = False, strict: bool = True) -> dict | None:
    if not os.path.exists(path):
        if required:
            raise ToolpinsError(f"cannot read {path}: the lock file does not exist. "
                                "Run `coriqo-agents mandate lock` to create it.")
        return None
    text = _read_text(path, "lock file")
    try:
        lock = json.loads(text)
    except ValueError as exc:
        raise ToolpinsError(f"cannot read {path}: not valid JSON ({exc})") from exc
    if not isinstance(lock, dict) or not isinstance(lock.get("servers"), dict):
        raise ToolpinsError(f"cannot read {path}: not a coriqo.mandate.lock.json file")
    if strict:
        bad = lock_shape_problems(lock)
        if bad:
            raise ToolpinsError(f"cannot use {path}: {bad[0]}. Run `coriqo-agents mandate lock --verify`, or write "
                                "the file again with `coriqo-agents mandate lock`.")
    return lock


def _lock_text(lock: dict) -> str:
    return json.dumps(lock, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _same_body(a: dict | None, b: dict) -> bool:
    if a is None:
        return False
    strip = lambda d: {k: v for k, v in d.items() if k not in ("generated_at", "sha256")}  # noqa: E731
    return strip(a) == strip(b)


# ---------------------------------------------------------------- probing

def _probe_all(launcher: dict, names: list[str], out: Callable[[str], None]) -> dict[str, mcp_probe.ProbeResult]:
    live: dict[str, mcp_probe.ProbeResult] = {}
    for name in names:  # one server at a time
        live[name] = mcp_probe.probe(name, launcher[name])
    return live


def _pick_servers(launcher: dict, wanted: list[str] | None, path: str) -> list[str]:
    if not wanted:
        return list(launcher)
    missing = [w for w in wanted if w not in launcher]
    if missing:
        raise ToolpinsError(f"{path} has no server named {', '.join(_n(m) for m in missing)}. "
                            f"It has: {', '.join(_n(s) for s in launcher)}. Fix the --server name.", 1)
    return list(dict.fromkeys(wanted))


# ---------------------------------------------------------------- lock

def _init_document(path: str, live: dict[str, mcp_probe.ProbeResult]) -> tuple[dict, str, bool]:
    names: list[str] = []
    owner: dict[str, str] = {}
    for sname, res in live.items():
        for t in res.tools:
            if t["name"] in owner and owner[t["name"]] != sname:
                raise ToolpinsError(f"the tool {_n(t['name'])} is offered by both {_n(owner[t['name']])} and "
                                    f"{_n(sname)}. A mandate lists tool names only, so it cannot tell them apart. "
                                    "Rename one in its server's own configuration, or lock one server at a time.", 1)
            owner[t["name"]] = sname
            names.append(t["name"])
    if len(names) > mf.MAX_TOOLS:
        raise ToolpinsError(f"the servers offer {len(names)} tools and a mandate lists at most {mf.MAX_TOOLS}. "
                            f"Create {path} by hand with only the tools this agent needs, then run lock again.", 1)
    is_json = path.lower().endswith(".json")
    doc = {"spec": "coriqo.mandate/v1.4", "agent": {"name": "my-agent"}, "mode": "shadow",
           "tools": {"allowed": names}}
    if is_json:
        text = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    else:
        lines = ["spec: coriqo.mandate/v1.4", "agent:", "  name: my-agent   # rename to your agent's name",
                 "mode: shadow", "tools:",
                 "  # Trim this list to the tools this agent may call. Every tool the server offers is listed so far;",
                 "  # only tools listed here get a pin.", "  allowed:"]
        lines += [f"    - {json.dumps(n, ensure_ascii=False)}" for n in names]
        text = "\n".join(lines) + "\n"
    return doc, text, is_json


def lock(mandate_path: str, launcher_path: str, lock_path: str, *, servers: list[str] | None = None,
         init: bool = False, accept: str | None = None, require_pinned: bool = False,
         new_server: tuple[str, list[str]] | None = None, out: Callable[[str], None] = print) -> int:
    new_launcher_text = None
    if new_server:
        name, cmd = new_server
        existing = load_launcher(launcher_path)[0].get(name) if os.path.exists(launcher_path) else None
        if existing is None:
            new_launcher_text = add_launcher_entry(launcher_path, name, cmd)
        elif existing.get("command") != cmd:
            raise ToolpinsError(f"{launcher_path} already has a server named {_n(name)} with a different "
                                "command. Edit that entry by hand: the launcher file is reviewed like code.")
        servers = [name]
    if new_launcher_text is not None:
        launcher, warnings = validate_launcher(mf.parse_text(new_launcher_text), launcher_path, require_pinned)
    else:
        launcher, warnings = load_launcher(launcher_path, require_pinned)
    for w in warnings:
        out(f"note: {launcher_path}: {w}")
    names = _pick_servers(launcher, servers, launcher_path)

    exists = os.path.exists(mandate_path)
    if not exists and not init:
        raise ToolpinsError(f"cannot read {mandate_path}: the mandate file does not exist. Create it, or run "
                            "`coriqo-agents mandate lock --init` to start one from the tools the server offers.")
    mandate = load_mandate(mandate_path, refresh_pins=True) if exists else None
    live = _probe_all(launcher, names, out)

    init_text = None
    if mandate is None:
        doc, init_text, is_json = _init_document(mandate_path, live)
        mandate = MandateFile(mandate_path, init_text, doc, is_json)
    elif init:
        out(f"note: {mandate_path} already exists, so --init left tools.allowed as you wrote it.")
    allowed = _allowed(mandate.doc)
    old_pins = _pins_of(mandate.doc)
    old_lock = read_lock(lock_path)
    lock_servers: dict[str, dict] = copy.deepcopy(old_lock["servers"]) if old_lock else {}
    pins = copy.deepcopy(old_pins)

    if accept is not None:
        hits = [s for s in names if any(t["name"] == accept for t in live[s].tools)]
        gone = [s for s in names if accept in pins.get(s, {}) and s not in hits]
        if len(hits) > 1:
            raise ToolpinsError(f"the tool {_n(accept)} is offered by more than one server ({', '.join(map(_n, hits))}). "
                                "Pass --server to say which.", 1)
        if not hits and not gone:
            raise ToolpinsError(f"no launcher server offers a tool named {_n(accept)}, and none has it pinned. "
                                "Check the name against the diff output.", 1)
        if hits:
            s = hits[0]
            tool = next(t for t in live[s].tools if t["name"] == accept)
            ls = lock_servers.setdefault(s, {"protocol_version": live[s].protocol_version,
                                             "launcher_sha256": launcher_sha256(launcher[s]), "tools": {}})
            ls["tools"][accept] = _lock_tool(tool)
            if accept in allowed:
                pins.setdefault(s, {})[accept] = _pin(tool)
            else:
                out(f"note: {_n(accept)} is not in tools.allowed, so only {os.path.basename(lock_path)} records it; "
                    "no pin was written. Add it to tools.allowed and lock again if the agent should call it.")
        else:
            s = gone[0]
            pins[s].pop(accept, None)
            lock_servers.get(s, {}).get("tools", {}).pop(accept, None)
    else:
        for s in names:
            lock_servers[s] = _lock_server(live[s], launcher[s])
            pins[s] = {t["name"]: _pin(t) for t in live[s].tools if t["name"] in allowed}
            if not pins[s]:
                pins.pop(s)
                out(f"note: none of the tools server {_n(s)} offers is in tools.allowed, so nothing is pinned for it.")
        if servers is None or set(names) == set(launcher):
            offered = {t["name"] for s in names for t in live[s].tools}
            for a in allowed:
                if a not in offered:
                    out(f"note: tools.allowed lists {_n(a)} but no launcher server offers it, so it has no pin.")

    new_doc = _with_pins(mandate.doc, pins)
    errors, _ = mf.check(new_doc)
    if errors:
        raise ToolpinsError(f"the pins cannot be written into {mandate_path}:\n  " + "\n  ".join(errors), 1)
    new_text = render_mandate(mandate, new_doc)
    check_rendered(mandate_path, new_text, pins)
    wrote = []
    if new_text != (mandate.text if init_text is None else None):
        _write_text(mandate_path, new_text)
        wrote.append(mandate_path)

    new_lock = build_lock(lock_servers)
    if not _same_body(old_lock, new_lock):
        _write_text(lock_path, _lock_text(new_lock))
        wrote.append(lock_path)
    if new_launcher_text is not None and new_launcher_text != (
            _read_text(launcher_path, "launcher file") if os.path.exists(launcher_path) else None):
        _write_text(launcher_path, new_launcher_text)
        wrote.append(launcher_path)

    n = sum(len(v) for v in pins.values())
    out(f"Pinned {n} tool{'s' if n != 1 else ''} from {len(pins)} server{'s' if len(pins) != 1 else ''}.")
    out("Wrote: " + ", ".join(wrote) if wrote else "Nothing changed: the files already match the live tools.")
    if wrote:
        out("Commit these files. A pin approved this way has no named approver in Coriqo until the "
            "mandate file is imported there.")
    return 0


# ---------------------------------------------------------------- change classes

_STRUCT = ("properties", "required", "type", "enum", "additionalProperties")
_MISSING = object()
_HINT_DEFAULTS = {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True}
_HINT_SAFE = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}


def _as_set(v: Any) -> set[str] | None:
    if isinstance(v, str):
        return {v}
    if isinstance(v, list) and all(isinstance(i, str) for i in v):
        return set(v)
    return None


def _walk_schema(old: Any, new: Any, wide: list, unknown: list) -> None:
    """Compare two schemas on properties, required, type, enum and additionalProperties
    only. Anything else that differs is unknown. A narrowing is unknown too: the
    classifier says "widened" or "unknown", never "safe"."""
    if not isinstance(old, dict) or not isinstance(new, dict):
        if old != new:
            unknown.append("a schema changed shape")
        return
    for k in set(old) | set(new):
        if k not in _STRUCT and old.get(k, _MISSING) != new.get(k, _MISSING):
            unknown.append(f"{k} changed")
    op, np_ = old.get("properties", {}), new.get("properties", {})
    if isinstance(op, dict) and isinstance(np_, dict):
        for p in np_:
            if p not in op:
                unknown.append("a property was added")
            else:
                _walk_schema(op[p], np_[p], wide, unknown)
        if any(p not in np_ for p in op):
            wide.append("a property was removed")
    elif op != np_:
        unknown.append("properties changed shape")
    ro, rn = _as_set(old.get("required", [])), _as_set(new.get("required", []))
    if ro is None or rn is None:
        if old.get("required") != new.get("required"):
            unknown.append("required changed shape")
    else:
        if rn - ro:
            unknown.append("a required property was added")
        if ro - rn:
            wide.append("a required property was removed")
    to, tn = old.get("type"), new.get("type")
    if to != tn:
        so, sn = _as_set(to), _as_set(tn)
        if so is not None and sn is not None and so == sn:
            pass
        elif tn is None and to is not None:
            wide.append("the type limit was removed")
        elif so is not None and sn is not None and sn > so:
            wide.append("more types are accepted")
        else:
            unknown.append("type changed")
    eo, en = old.get("enum"), new.get("enum")
    if eo != en:
        if isinstance(eo, list) and isinstance(en, list):
            keys_o = {json.dumps(v, sort_keys=True) for v in eo}
            keys_n = {json.dumps(v, sort_keys=True) for v in en}
            if keys_n - keys_o:
                wide.append("a new enum value is accepted")
            elif keys_o != keys_n:
                unknown.append("enum values were removed")
        elif en is None:
            wide.append("the enum limit was removed")
        else:
            unknown.append("enum changed")
    ao, an = old.get("additionalProperties"), new.get("additionalProperties")
    if ao != an:
        if an is True and ao in (False, None) or isinstance(an, dict) and ao is False:
            wide.append("additional properties are now accepted")
        elif isinstance(ao, dict) and isinstance(an, dict):
            _walk_schema(ao, an, wide, unknown)
        else:
            unknown.append("additionalProperties changed")


def classify_schema(old: Any, new: Any) -> tuple[bool, bool]:
    """(widened, unknown) for two inputSchema values."""
    wide: list = []
    unknown: list = []
    _walk_schema(old, new, wide, unknown)
    return bool(wide), bool(unknown)


def classify_annotations(old: dict | None, new: dict) -> set[str]:
    if old is None:
        return {"hint_riskier"}
    out: set[str] = set()
    for k in (set(old) | set(new)) - {"title"}:
        eo, en = old.get(k, _HINT_DEFAULTS.get(k)), new.get(k, _HINT_DEFAULTS.get(k))
        if eo == en:
            continue
        out.add("hint_safer" if k in _HINT_SAFE and en == _HINT_SAFE[k] else "hint_riskier")
    if old.get("title") != new.get("title"):
        out.add("title_only")
    return out or {"hint_riskier"}


@dataclass
class Finding:
    server: str
    tool: str | None
    cls: str
    message: str
    old: str | None = None
    new: str | None = None
    old_label: str = "Before"
    new_label: str = "After"
    action: str = "fail"
    accept: str | None = None


_MESSAGES = {
    "new_tool": "The server offers a tool that was not there when the lock was written.",
    "parameters_widened": "The tool's parameters are looser than when it was pinned (a limit or a required parameter "
                          "was removed, or a wider value is accepted).",
    "description_changed": "The description changed. Description text is read by the agent, so it can carry instructions.",
    "hint_riskier": "A hint the tool declares changed toward riskier (or its direction could not be read).",
    "schema_changed_unknown": "The tool's schema changed in a way this check cannot classify (for example a parameter was "
                              "added), so it fails rather than guess.",
    "launcher_changed": "The way this server is started changed since the lock was written.",
    "hint_safer": "A hint the tool declares changed toward safer. Listed, not enforced.",
    "tool_removed": "A pinned tool is no longer offered. Listed, not enforced.",
    "title_only": "Only the tool's title changed. Listed, not enforced.",
    "metadata_changed": "The tool's _meta or icons changed. They are not part of the pin. Listed, not enforced.",
    "unpinned": "The agent may call this tool but it has no pin, so a change to it cannot be seen.",
}


def _json_or_none(v: Any) -> str | None:
    return None if v is None else _pretty(v)


def _pin_findings(server: str, tool: dict, pin: dict, lock_tool: dict | None) -> list[Finding]:
    name = tool["name"]
    live_def, live_ann = mf.tool_definition_form(tool), mf.tool_annotations_form(tool)
    out: list[Finding] = []
    old_def = old_ann = None
    if lock_tool and isinstance(lock_tool.get("definition"), dict) and \
            hashlib.sha256(mf.jcs(lock_tool["definition"]).encode()).hexdigest() == pin.get("definition_sha256"):
        old_def = lock_tool["definition"]
    if lock_tool and isinstance(lock_tool.get("annotations"), dict):
        h = lock_tool["annotations"]
        if (hashlib.sha256(mf.jcs(h).encode()).hexdigest() if h else None) == pin.get("annotations_sha256"):
            old_ann = h
    if mf.tool_definition_sha256(tool) != pin.get("definition_sha256"):
        if old_def is None:
            out.append(Finding(server, name, "schema_changed_unknown",
                               "The definition changed, and the earlier text is not in the lock file, so the change "
                               "cannot be classified. Run `coriqo-agents mandate lock --verify`.",
                               None, _pretty(live_def), "Earlier", "Now", accept=name))
        else:
            found = False
            if old_def.get("description") != live_def.get("description"):
                found = True
                out.append(Finding(server, name, "description_changed", _MESSAGES["description_changed"],
                                   old_def.get("description") or "", live_def.get("description") or "", accept=name))
            oi, ni = old_def.get("inputSchema"), live_def.get("inputSchema")
            if oi != ni:
                wide, unk = classify_schema(oi, ni)
                if not (wide or unk):
                    unk = True
                found = True
                if wide:
                    out.append(Finding(server, name, "parameters_widened", _MESSAGES["parameters_widened"],
                                       _json_or_none(oi), _json_or_none(ni), accept=name))
                if unk:
                    out.append(Finding(server, name, "schema_changed_unknown", _MESSAGES["schema_changed_unknown"],
                                       _json_or_none(oi), _json_or_none(ni), accept=name))
            if old_def.get("outputSchema") != live_def.get("outputSchema"):
                found = True
                out.append(Finding(server, name, "schema_changed_unknown",
                                   "The output schema changed. This check does not classify output schemas, so it fails.",
                                   _json_or_none(old_def.get("outputSchema")), _json_or_none(live_def.get("outputSchema")),
                                   accept=name))
            if not found:
                out.append(Finding(server, name, "schema_changed_unknown", _MESSAGES["schema_changed_unknown"],
                                   _pretty(old_def), _pretty(live_def), accept=name))
    if mf.tool_annotations_sha256(tool) != pin.get("annotations_sha256"):
        for cls in sorted(classify_annotations(old_ann, live_ann)):
            out.append(Finding(server, name, cls, _MESSAGES[cls], _json_or_none(old_ann), _json_or_none(live_ann),
                               accept=name if cls == "hint_riskier" else None))
    return out


@dataclass
class Policy:
    class_actions: dict[str, str] = field(default_factory=dict)
    on_unpinned: str = "flag"
    source: str = "Coriqo's built-in defaults"
    ignored: list[str] = field(default_factory=list)  # server-only keys a policy file exported from Coriqo carries

    def action(self, cls: str) -> str:
        if cls == "unpinned":
            return self.on_unpinned
        return self.class_actions.get(cls, DEFAULT_ACTIONS[cls])


def load_policy(path: str | None) -> Policy:
    if not path:
        return Policy()
    text = _read_text(path, "policy file")
    try:
        doc = mf.parse_text(text)
    except mf.MandateFileError as exc:
        raise ToolpinsError(f"cannot read {path}: {exc}") from exc
    errors: list[str] = []
    if not isinstance(doc, dict):
        raise ToolpinsError(f"{path}: the policy must be a mapping with class_actions and on_unpinned", 1)
    ignored = sorted(k for k in doc if k in SERVER_ONLY_POLICY_KEYS)
    for k in doc:
        if k not in ("class_actions", "on_unpinned") and k not in SERVER_ONLY_POLICY_KEYS:
            errors.append(f"{k}: not a policy key (class_actions, on_unpinned)")
    ca = doc.get("class_actions", {})
    if not isinstance(ca, dict):
        errors.append("class_actions: a mapping of change class to fail, flag or ignore")
        ca = {}
    for c, a in ca.items():
        if c not in DEFAULT_ACTIONS:
            errors.append(f"class_actions.{_safe(c)}: not a change class. Classes: {', '.join(CLASSES)}")
        elif a not in ACTIONS:
            errors.append(f"class_actions.{c}: write fail, flag or ignore")
    ou = doc.get("on_unpinned", "flag")
    if ou not in ("fail", "flag"):
        errors.append("on_unpinned: write fail or flag")
    if errors:
        raise ToolpinsError(f"{path} is not a valid policy:\n  " + "\n  ".join(errors), 1)
    return Policy(dict(ca), ou, f"{path}", ignored)


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    servers: dict[str, int] = field(default_factory=dict)  # server -> tools offered
    policy: Policy = field(default_factory=Policy)

    @property
    def failing(self) -> list[Finding]:
        return [f for f in self.findings if f.action == "fail"]

    @property
    def exit_code(self) -> int:
        return 1 if self.failing else 0


def compute_report(doc: dict, launcher: dict, lock: dict | None, live: dict[str, mcp_probe.ProbeResult],
                   policy: Policy) -> Report:
    rep = Report(policy=policy)
    allowed = set(_allowed(doc))
    pins = _pins_of(doc)
    pinned_anywhere = {t for tools in pins.values() for t in tools}
    seen_live: set[str] = set()
    for sname, res in live.items():
        rep.servers[sname] = len(res.tools)
        ls = (lock or {}).get("servers", {}).get(sname)
        lock_tools = ls.get("tools", {}) if isinstance(ls, dict) else {}
        if ls is None:
            rep.notes.append(f"{os.path.basename(DEFAULT_LOCK)} has no entry for server {_n(sname)}, so new tools and a "
                             "changed launcher cannot be seen for it. Run `coriqo-agents mandate lock`.")
        elif ls.get("launcher_sha256") != launcher_sha256(launcher[sname]):
            rep.findings.append(Finding(sname, None, "launcher_changed", _MESSAGES["launcher_changed"],
                                        f"launcher_sha256 {ls.get('launcher_sha256')}", _pretty(_launcher_form(launcher[sname])),
                                        "Recorded in the lock file", "Now in the launcher file"))
        live_by = {t["name"]: t for t in res.tools}
        seen_live.update(live_by)
        sp = pins.get(sname, {})
        for tname, t in live_by.items():
            lt = lock_tools.get(tname) if isinstance(lock_tools.get(tname), dict) else None
            if tname in sp:
                rep.findings += _pin_findings(sname, t, sp[tname], lt)
            elif ls is not None and tname not in lock_tools:
                rep.findings.append(Finding(sname, tname, "new_tool", _MESSAGES["new_tool"], None,
                                            _pretty(mf.tool_definition_form(t)), "", "Definition", accept=tname))
            elif tname in allowed and tname not in pinned_anywhere:
                rep.findings.append(Finding(sname, tname, "unpinned", _MESSAGES["unpinned"], accept=tname))
            if tname in allowed and lt is not None:
                old_m, new_m = {"_meta": lt.get("meta")}, {"_meta": t.get("_meta")}
                if "icons" in lt:  # a lock file from before icons were recorded has none to compare
                    old_m["icons"], new_m["icons"] = lt.get("icons"), t.get("icons")
                if old_m != new_m:
                    rep.findings.append(Finding(sname, tname, "metadata_changed", _MESSAGES["metadata_changed"],
                                                _pretty(old_m), _pretty(new_m)))
        for tname in sp:
            if tname not in live_by:
                rep.findings.append(Finding(sname, tname, "tool_removed", _MESSAGES["tool_removed"], accept=tname))
    if set(live) == set(launcher):
        for a in sorted(allowed - seen_live):
            if a not in pinned_anywhere:
                rep.notes.append(f"tools.allowed lists {_n(a)} but no launcher server offers it.")
    if not pins and not lock:
        rep.notes.append("The mandate has no tool_pins yet: nothing is pinned. Run `coriqo-agents mandate lock`.")
    kept = []
    for f in rep.findings:
        f.action = policy.action(f.cls)
        if f.action != "ignore":
            kept.append(f)
    rep.findings = kept
    return rep


# ---------------------------------------------------------------- output

_REPIN_ALL = "This re-pins every allowed tool on the server, so check the other findings first."


def _quote(name: str) -> str:
    """A name for a shell command line. Plain names get ordinary quoting. A name
    with a character that is not printable (a terminal escape code, a newline)
    gets bash/zsh $'...' quoting with each such character written as a visible
    \\x or \\u escape, so printing the command never sends the raw bytes to a
    terminal and pasting it still names the same tool."""
    if all(c.isprintable() for c in name):
        return shlex.quote(name)
    out = []
    for c in name:
        if c in "\\'":
            out.append("\\" + c)
        elif c.isprintable():
            out.append(c)
        elif ord(c) < 0x100:
            out.append(f"\\x{ord(c):02x}")
        elif ord(c) < 0x10000:
            out.append(f"\\u{ord(c):04x}")
        else:
            out.append(f"\\U{ord(c):08x}")
    return "$'" + "".join(out) + "'"


def _accept_cmd(f: Finding) -> str | None:
    if f.cls == "launcher_changed":
        return f"coriqo-agents mandate lock --server {_quote(f.server)}"
    if f.accept is None:
        return None
    return f"coriqo-agents mandate lock --accept {_quote(f.accept)} --server {_quote(f.server)}"


def render_text(rep: Report) -> str:
    lines = []
    for n in rep.notes:
        lines.append(f"note: {n}")
    for s, count in rep.servers.items():
        lines.append(f"server {_n(s)}: {count} tool{'s' if count != 1 else ''} offered")
    for f in rep.findings:
        label = "FAIL" if f.action == "fail" else "flag"
        what = f"tool {_n(f.tool)}" if f.tool else f"server {_n(f.server)}"
        lines.append(f"{label:5} {f.cls:22} {what} (server {_n(f.server)}): {f.message}")
        cmd = _accept_cmd(f)
        if cmd and f.action == "fail":
            lines.append(f"      to accept after review: {cmd}")
            if f.cls == "launcher_changed":
                lines.append(f"      {_REPIN_ALL}")
    n = len(rep.failing)
    if n:
        lines.append(f"DRIFT: {n} change{'s' if n != 1 else ''} to review. Read each one; if it is intended, run the accept "
                     "command above and commit the changed files. Policy: " + rep.policy.source + ".")
    else:
        flagged = len(rep.findings)
        lines.append("NO DRIFT: every pinned tool matches its pin"
                     + (f" ({flagged} listed above, not enforced)." if flagged else "."))
    return "\n".join(lines)


def render_github(rep: Report) -> str:
    n = len(rep.failing)
    out = ["## Tool pin check: " + (f"{n} change{'s' if n != 1 else ''} to review" if n else "no drift"), ""]
    if n:
        out.append("An MCP tool this agent relies on no longer matches what was approved. Read each change below. "
                   "If it is intended, run the command shown and commit the changed files.")
        out.append("")
    for note in rep.notes:
        out += [f"Note: {note}", ""]
    for f in rep.findings:
        head = f"{'Fail' if f.action == 'fail' else 'Listed'}: {CLASS_LABELS.get(f.cls, f.cls)}"
        where = f"tool {_n(f.tool)} on server {_n(f.server)}" if f.tool else f"server {_n(f.server)}"
        out += [f"### {head}, {where}", "", f.message, ""]
        if f.old is not None:
            out += [f"{f.old_label or 'Before'}:", "", _fenced(f.old), ""]
        if f.new is not None:
            out += [f"{f.new_label or 'After'}:", "", _fenced(f.new), ""]
        cmd = _accept_cmd(f)
        if cmd and f.action == "fail":
            out += ["To accept this change:", "", _fenced(cmd, "sh"), ""]
            if f.cls == "launcher_changed":
                out += [_REPIN_ALL, ""]
    out.append(f"Policy: {_safe(rep.policy.source)}.")
    return "\n".join(out)


def render(rep: Report, fmt: str) -> str:
    return render_github(rep) if fmt == "github" else render_text(rep)


# ---------------------------------------------------------------- check / diff / verify

def run_check(*, mandate_file: str | None, launcher_file: str | None, policy_file: str | None = None,
              fmt: str = "text", servers: list[str] | None = None, require_pinned: bool = False,
              out: Callable[[str], None] = print, on_report: Callable[[Report], None] | None = None) -> int:
    """`mandate check --offline` and `mandate diff`. Exit 0, 1 or 2. `on_report` gets the finished report
    (the --upload path); the exit code is the check's own whatever it does."""
    kpath = DEFAULT_LOCK
    try:
        mpath, lpath, kpath = resolve_paths(mandate_file, launcher_file)
        policy = load_policy(policy_file)
        if policy.ignored:
            out(f"note: {_safe(policy_file)}: ignored {', '.join(policy.ignored)} "
                "(settings that only a connected Coriqo workspace uses).")
        mandate = load_mandate(mpath)
        launcher, warnings = load_launcher(lpath, require_pinned)
        lock = read_lock(kpath)
        names = _pick_servers(launcher, servers, lpath)
        live = _probe_all(launcher, names, out)
        rep = compute_report(mandate.doc, launcher, lock, live, policy)
        rep.notes = [f"{lpath}: {w}" for w in warnings] + rep.notes
        out(render(rep, fmt))
        if on_report is not None:
            on_report(rep)
        return rep.exit_code
    except ProbeError as exc:
        print(f"could not ask: {exc}", file=sys.stderr)
        return 2
    except ToolpinsError as exc:
        print(str(exc), file=sys.stderr)
        return exc.code
    except Exception as exc:  # a damaged file must not end in a traceback
        print(f"could not check: unexpected problem ({_safe(type(exc).__name__)}). The lock file {kpath} may be "
              "damaged: run `coriqo-agents mandate lock --verify`.", file=sys.stderr)
        return 2


def report_payload(rep: Report) -> dict:
    """What --upload sends: exit code, servers and each finding's class, label and tool. No tool text."""
    return {"exit_code": rep.exit_code, "servers": dict(rep.servers),
            "findings": [{"class": f.cls, "label": CLASS_LABELS.get(f.cls, f.cls), "server": f.server,
                          "tool": f.tool, "action": f.action} for f in rep.findings]}


def verify_lock(mandate_path: str, launcher_path: str, lock_path: str) -> list[str]:
    """Every way coriqo.mandate.lock.json disagrees with itself, the mandate's tool_pins
    and the launcher file. An empty list means they agree."""
    lock = read_lock(lock_path, required=True, strict=False)
    assert lock is not None
    problems: list[str] = []
    if lock.get("version") != 1:
        problems.append("the lock file's version is not 1")
    if lock.get("sha256") != lock_body_sha256(lock):
        problems.append("the lock file's own hash does not match its contents: the file was edited by hand, "
                        "or it is damaged. Run `coriqo-agents mandate lock` to write it again.")
    shape = lock_shape_problems(lock)
    if shape:
        return problems + shape
    mandate = load_mandate(mandate_path)
    pins = _pins_of(mandate.doc)
    lservers = lock["servers"]
    for sname, sv in lservers.items():
        tools = sv.get("tools", {}) if isinstance(sv, dict) else {}
        for tname, lt in tools.items():
            ds = hashlib.sha256(mf.jcs(lt.get("definition")).encode()).hexdigest() if isinstance(lt.get("definition"), dict) else None
            if ds != lt.get("definition_sha256"):
                problems.append(f"server {_n(sname)}, tool {_n(tname)}: the recorded definition does not match its recorded hash")
            ann = lt.get("annotations")
            as_ = hashlib.sha256(mf.jcs(ann).encode()).hexdigest() if isinstance(ann, dict) and ann else None
            if as_ != lt.get("annotations_sha256"):
                problems.append(f"server {_n(sname)}, tool {_n(tname)}: the recorded annotations do not match their recorded hash")
    for sname, tools in pins.items():
        lt_all = (lservers.get(sname) or {}).get("tools", {})
        if sname not in lservers:
            problems.append(f"the mandate pins server {_n(sname)} but the lock file has no entry for it")
            continue
        for tname, pin in tools.items():
            lt = lt_all.get(tname)
            if not isinstance(lt, dict):
                problems.append(f"server {_n(sname)}: tool {_n(tname)} is pinned in the mandate but not in the lock file")
                continue
            if lt.get("definition_sha256") != pin.get("definition_sha256"):
                problems.append(f"server {_n(sname)}, tool {_n(tname)}: the pin's definition hash differs from the lock file's")
            if lt.get("annotations_sha256") != pin.get("annotations_sha256"):
                problems.append(f"server {_n(sname)}, tool {_n(tname)}: the pin's annotations hash differs from the lock file's")
    try:
        launcher, _ = load_launcher(launcher_path)
    except ToolpinsError as exc:
        problems.append(f"the launcher file could not be checked: {str(exc).splitlines()[0]}")
        launcher = None
    if launcher is not None:
        for sname, sv in lservers.items():
            if sname not in launcher:
                problems.append(f"the lock file records server {_n(sname)} but the launcher file no longer has it")
            elif sv.get("launcher_sha256") != launcher_sha256(launcher[sname]):
                problems.append(f"server {_n(sname)}: the launcher entry (command, url, transport or env names) "
                                "differs from the one recorded when the lock was written")
    return problems


def run_verify(*, mandate_file: str | None, launcher_file: str | None, out: Callable[[str], None] = print) -> int:
    kpath = DEFAULT_LOCK
    try:
        mpath, lpath, kpath = resolve_paths(mandate_file, launcher_file)
        problems = verify_lock(mpath, lpath, kpath)
    except ToolpinsError as exc:
        print(str(exc), file=sys.stderr)
        return exc.code
    except Exception as exc:
        print(f"could not verify: unexpected problem ({_safe(type(exc).__name__)}). The lock file {kpath} may be "
              "damaged: run `coriqo-agents mandate lock` to write it again.", file=sys.stderr)
        return 2
    if problems:
        for p in problems:
            out(f"MISMATCH {p}")
        out(f"LOCK NOT VERIFIED: {len(problems)} mismatch{'es' if len(problems) != 1 else ''}. "
            "Review the change; if it is intended, run `coriqo-agents mandate lock` and commit the files.")
        return 1
    out(f"LOCK VERIFIED: {os.path.basename(kpath)} matches itself, the pins in {os.path.basename(mpath)} and the "
        "launcher file. This is a hash check, not a sealed record.")
    return 0


# ---------------------------------------------------------------- command line

_RUNS_CODE = ("Starting a server runs that server's code. Put the launcher file under CODEOWNERS and run this on pull "
              "requests, not on a trigger that holds secrets for code from a fork.")


def _split_dashes(args: list[str]) -> tuple[list[str], list[str]]:
    return (args[: args.index("--")], args[args.index("--") + 1:]) if "--" in args else (args, [])


def _common(p) -> None:
    p.add_argument("--launcher", help=f"how to start the servers (default {DEFAULT_LAUNCHER} next to the mandate file)")
    p.add_argument("--mandate-file", help=f"the mandate file (default {DEFAULT_MANDATE})")
    p.add_argument("--require-pinned-command", action="store_true",
                   help="treat a launcher command with no pinned version as an error, not a warning")


def lock_main(args: list[str]) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="coriqo-agents mandate lock", epilog=_RUNS_CODE)
    p.add_argument("--server", action="append", help="lock only this server (repeat for several)")
    _common(p)
    p.add_argument("--init", action="store_true", help="create a minimal mandate file from the live tool list if none exists")
    p.add_argument("--accept", metavar="TOOL", help="re-pin only this tool from a fresh probe")
    p.add_argument("--verify", action="store_true", help="hash-check the lock file; starts no server")
    head, command = _split_dashes(args)
    ns = p.parse_args(head)
    if ns.verify:
        mp, lp, _ = resolve_paths(ns.mandate_file, ns.launcher)
        return run_verify(mandate_file=mp, launcher_file=lp)
    new_server = None
    if command:
        if not ns.server or len(ns.server) != 1:
            print("give exactly one --server NAME before `--` and the command that starts it", file=sys.stderr)
            return 1
        new_server = (ns.server[0], command)
    try:
        mp, lp, kp = resolve_paths(ns.mandate_file, ns.launcher)
        return lock(mp, lp, kp, servers=ns.server, init=ns.init, accept=ns.accept,
                    require_pinned=ns.require_pinned_command, new_server=new_server)
    except ProbeError as exc:
        print(f"could not ask: {exc}", file=sys.stderr)
        return 2
    except ToolpinsError as exc:
        print(str(exc), file=sys.stderr)
        return exc.code


def diff_main(args: list[str]) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="coriqo-agents mandate diff", epilog=_RUNS_CODE)
    p.add_argument("--server", action="append", help="check only this server (repeat for several)")
    _common(p)
    p.add_argument("--policy", help="JSON or YAML: {class_actions: {class: fail|flag|ignore}, on_unpinned: fail|flag}")
    p.add_argument("--format", choices=("text", "github"), default="text")
    ns = p.parse_args(args)
    return run_check(mandate_file=ns.mandate_file, launcher_file=ns.launcher, policy_file=ns.policy,
                     fmt=ns.format, servers=ns.server, require_pinned=ns.require_pinned_command)
