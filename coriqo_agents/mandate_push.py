"""`coriqo-agents mandate push`: send a mandate file and its tool pins to Coriqo as a PENDING change.

A dry run unless `--apply` is given. With `--apply` the change waits for a named person with the approver role
in Coriqo; the API key proposes and never approves, and the person who created the key cannot approve it.
Design: docs/internal/mcp-tool-pinning-spec.md section 17 in the Coriqo repository.

Exit codes: 0 dry run valid, nothing to push, staged, or already pending; 1 Coriqo would refuse or refused it;
2 could not reach Coriqo or bad input (missing settings, unreadable file, unknown or ambiguous agent).
"""
from __future__ import annotations

import argparse
import email.utils
import os
import random
import re
import sys
import time
from typing import Any, Callable

import httpx

from . import mandate_format as mf
from .client import CoriqoAgentClient, CoriqoAPIError
from .toolpins import CLASS_LABELS, DEFAULT_ACTIONS, DEFAULT_LOCK, classify_annotations, classify_schema

TIMEOUT_S = 30.0
MAX_ATTEMPTS = 3
MAX_WAIT_S = 60.0
RETRY_STATUSES = (429, 502, 503, 504)
_UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


class BadInput(Exception):
    """Exit 2: something on this side is wrong (a file, a setting, the agent named)."""


_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


def clean(value: Any) -> str:
    """Text from the server (an agent name, a refusal) with control characters removed, so an ANSI escape in a
    name cannot rewrite the terminal or the CI log."""
    return _CONTROL.sub("", str(value))


def check_base_url(url: str) -> None:
    """The key goes in a header, so only over https; plain http only to this machine (local development)."""
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, TypeError, ValueError) as exc:
        raise BadInput("CORIQO_BASE_URL is not a URL.") from exc
    if parsed.scheme == "https" and parsed.host:
        return
    if parsed.scheme == "http" and parsed.host in _LOCAL_HOSTS:
        return
    raise BadInput(f"CORIQO_BASE_URL must start with https:// (plain http is allowed only for localhost); "
                   f"refusing to send the API key to {clean(parsed.scheme)}://{clean(parsed.host)}.")


def _wait_for(exc: CoriqoAPIError | None, attempt: int) -> float:
    """Seconds to wait before the next attempt: Retry-After when the server sent one (capped), else exponential
    backoff with full jitter."""
    raw = getattr(exc, "retry_after", None) if exc is not None else None
    if raw:
        try:
            return min(MAX_WAIT_S, max(0.0, float(raw)))
        except ValueError:
            try:
                when = email.utils.parsedate_to_datetime(raw)
                return min(MAX_WAIT_S, max(0.0, when.timestamp() - time.time()))
            except (TypeError, ValueError):
                pass  # unreadable: fall back to backoff
    return random.uniform(0, min(MAX_WAIT_S, 2.0 ** attempt))


def with_retries(call: Callable[[], Any], sleep: Callable[[float], None] = time.sleep) -> Any:
    """Run `call`, retrying a connection error, 429, 502, 503 or 504 at most MAX_ATTEMPTS times in all."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return call()
        except CoriqoAPIError as exc:
            if exc.status_code not in RETRY_STATUSES or attempt == MAX_ATTEMPTS:
                raise
            sleep(_wait_for(exc, attempt))
        except httpx.TransportError:
            if attempt == MAX_ATTEMPTS:
                raise
            sleep(_wait_for(None, attempt))
    raise AssertionError("unreachable")


def resolve_agent(client: CoriqoAgentClient, value: str, sleep: Callable[[float], None] = time.sleep) -> str:
    """An agent id as given, or the id of the one agent with exactly this name."""
    if _UUID.match(value):
        return value
    try:
        found = with_retries(lambda: client.find_agents(value), sleep)
    except CoriqoAPIError as exc:
        if exc.status_code == 403:
            raise BadInput("Looking an agent up by name needs the Read-only role on the key as well. "
                           "Pass the agent's id instead (it is on the agent's page in Coriqo).") from exc
        raise
    exact = [a for a in found if a.get("name") == value]
    if not exact:
        raise BadInput(f"Coriqo has no agent named {value!r}. Pass the agent's id, or register the agent first.")
    if len(exact) > 1:
        raise BadInput(f"{len(exact)} agents are named {value!r}. Pass the id of the one you mean.")
    return exact[0]["agent_id"]


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise BadInput(f"cannot read {path}: {exc}") from exc


def pin_classes(entry: dict) -> list[str]:
    """The change classes of one tool_pin_changes entry from the import route, named as `mandate check --offline`
    names them (section 5.3 of the tool-pinning spec)."""
    change, part = entry.get("change"), entry.get("part")
    if change == "added":
        return ["new_tool"]
    if change == "removed":
        return ["tool_removed"]
    if "old_text" not in entry and "new_text" not in entry:
        # A propose-only key is not sent the texts, so the kind of change cannot be told apart here.
        return ["annotations_changed" if part == "annotations" else "definition_changed"]
    old = (entry.get("old_text") or {}).get(part)
    new = (entry.get("new_text") or {}).get(part)
    if part == "annotations":
        return sorted(classify_annotations(old if isinstance(old, dict) else None,
                                           new if isinstance(new, dict) else {}))
    if not (isinstance(old, dict) and isinstance(new, dict)):
        return ["schema_changed_unknown"]  # a text is missing on one side: cannot classify, so it is not called safe
    out = []
    if old.get("description") != new.get("description"):
        out.append("description_changed")
    if old.get("inputSchema") != new.get("inputSchema"):
        wide, unknown = classify_schema(old.get("inputSchema"), new.get("inputSchema"))
        out += ["parameters_widened"] if wide else []
        out += ["schema_changed_unknown"] if unknown or not wide else []
    if old.get("outputSchema") != new.get("outputSchema") or not out:
        out.append("schema_changed_unknown")
    return sorted(set(out))


_REDACTED_LABELS = {"definition_changed": "Definition changed", "annotations_changed": "Hints changed"}


def _print_result(res: dict, *, apply: bool) -> int:
    agent = clean((res.get("agent") or {}).get("name") or "the agent")
    for w in res.get("warnings") or []:
        print(f"note: {clean(w)}")
    if not res.get("valid", True):
        for e in res.get("errors") or []:
            print(f"refused   {clean(e)}")
        print(f"REFUSED: Coriqo would not accept this file for {agent}.")
        return 1
    if res.get("already_pending"):
        print(f"ALREADY PENDING: this file is the change already waiting for approval on {agent}. Nothing was sent "
              f"again. Approve or reject it at {clean(res.get('review_url'))}")
        return 0
    pin_fields = {e.get("field") for e in res.get("tool_pin_changes") or []}
    for c in res.get("changes") or []:
        if c.get("field") not in pin_fields:
            print(f"change    {clean(c.get('field'))}")
    for e in res.get("tool_pin_changes") or []:
        for cls in pin_classes(e):
            mark = "approver must review" if DEFAULT_ACTIONS.get(cls, "fail") == "fail" else "listed"
            label = _REDACTED_LABELS.get(cls) or CLASS_LABELS.get(cls, cls)
            print(f"pin       {clean(e.get('server'))}/{clean(e.get('tool'))}: {label} ({mark})")
    missing = res.get("tool_texts_missing") or []
    if missing:
        print(f"note: no tool text in the lock file for {clean(', '.join(map(str, missing)))}; the approver sees hashes only for "
              "these. Run `coriqo-agents mandate lock` and push again.")
    if res.get("values_redacted"):
        print("note: this key may propose but not read the agent's limits, so values and tool texts are not shown. "
              "The approver sees them on the agent's page; `mandate diff` shows the texts locally.")
    if res.get("file_sha256"):
        print(f"file      sha256 {clean(res['file_sha256'])}")
    if res.get("blocked"):
        print(f"BLOCKED: {clean(res['blocked'])} {clean(res.get('review_url', ''))}".rstrip())
        return 1
    if not res.get("changes"):
        if res.get("tool_texts_to_store"):
            print(f"NOTHING TO PUSH: the limits match what Coriqo holds. Only tool texts are new; a person with the "
                  f"Limits approver role imports the file on {clean(res.get('review_url'))} to store them.")
        else:
            print(f"NOTHING TO PUSH: the file matches the approved limits {agent} has in Coriqo.")
        return 0
    if apply:
        print(f"STAGED: the change waits for a named person with the Limits approver role on {agent}. The person who "
              f"created this key cannot approve it. Review it at {clean(res.get('review_url'))}")
    else:
        print(f"DRY RUN: nothing was sent for approval. Run again with --apply --reason \"...\" to stage this change "
              f"for {agent}.")
    return 0


def main(argv: list[str], *, transport: httpx.BaseTransport | None = None,
         sleep: Callable[[float], None] = time.sleep) -> int:
    p = argparse.ArgumentParser(prog="coriqo-agents mandate push", description=(
        "Send a mandate file and its tool pins to Coriqo as a pending change. A dry run unless --apply is given; "
        "a named person approves the change in Coriqo."))
    p.add_argument("--agent", required=True, help="the agent's id, or its exact name (a name needs model:read too)")
    p.add_argument("--mandate-file", default="coriqo.mandate.yaml")
    p.add_argument("--lock", help=f"the lock file with the tool texts (default {DEFAULT_LOCK} next to the mandate "
                                  "file, when it exists)")
    p.add_argument("--apply", action="store_true", help="stage the change for approval (default: dry run)")
    p.add_argument("--reason", help="why the limits change; required with --apply, sealed with the change")
    p.add_argument("--base-url", default=os.environ.get("CORIQO_BASE_URL"))
    p.add_argument("--api-key", default=os.environ.get("CORIQO_API_KEY"),
                   help="discouraged: visible in `ps`; set CORIQO_API_KEY instead")
    p.add_argument("--tenant", default=os.environ.get("CORIQO_TENANT_SLUG"))
    ns = p.parse_args(argv)
    if any(a == "--api-key" or a.startswith("--api-key=") for a in argv):
        print("warning: --api-key is visible to other users in the process list and may be kept in shell history; "
              "set CORIQO_API_KEY instead.", file=sys.stderr)
    try:
        if not (ns.base_url and ns.api_key and ns.tenant):
            raise BadInput("need --base-url, --api-key, --tenant (or CORIQO_BASE_URL, CORIQO_API_KEY, "
                           "CORIQO_TENANT_SLUG)")
        check_base_url(ns.base_url)
        if ns.apply and not (ns.reason or "").strip():
            raise BadInput("--apply needs --reason: say why the limits change. The reason is sealed with them.")
        content = _read(ns.mandate_file)
        try:
            mf.parse_text(content)
        except mf.MandateFileError as exc:
            raise BadInput(f"cannot read {ns.mandate_file}: {exc}") from exc
        lock_path = ns.lock or os.path.join(os.path.dirname(os.path.abspath(ns.mandate_file)), DEFAULT_LOCK)
        lock = _read(lock_path) if (ns.lock or os.path.exists(lock_path)) else None
        with CoriqoAgentClient(ns.base_url, ns.api_key, ns.tenant, timeout=TIMEOUT_S, transport=transport) as c:
            agent_id = resolve_agent(c, ns.agent, sleep)
            res = with_retries(lambda: c.import_mandate(
                agent_id, content, reason=(ns.reason or "").strip() or None, dry_run=not ns.apply, lock=lock), sleep)
    except BadInput as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except CoriqoAPIError as exc:
        if exc.status_code == 404:
            print(f"Coriqo has no agent {clean(ns.agent)} that this key can see.", file=sys.stderr)
            return 2
        if exc.status_code == 401 or exc.status_code in RETRY_STATUSES:
            print(f"could not push: {clean(exc)}", file=sys.stderr)
            return 2
        print(f"REFUSED: {clean(exc.detail)}")
        if exc.status_code == 403:
            print("The key needs the Limits proposer (automation) role. An organization admin adds it in Settings, "
                  "Users and roles, Service accounts.")
        return 1
    except Exception as exc:  # network down, DNS, TLS: "could not reach", never "refused"
        print(f"could not reach Coriqo: {clean(exc)}", file=sys.stderr)
        return 2
    return _print_result(res, apply=ns.apply)
