"""Session context for agent runs: one stable session id that travels with the work.

A session is the unit Coriqo rebuilds what an agent did from. This module keeps the *current* session in a
`contextvars.ContextVar`, so it follows `await`, threads started with `contextvars.copy_context()` and
`asyncio.to_thread`, and carries it across process boundaries as headers or MCP `_meta`:

    from coriqo_agents import CoriqoAgentClient
    from coriqo_agents.session_context import start_session, use_session, child_session, inject, extract

    ctx = start_session(client, agent_id="agent-1", name="Loan review")
    with use_session(ctx):
        headers = inject({})                      # traceparent + X-Coriqo-* for an outgoing HTTP call
        meta = inject_meta({})                    # the same, for an MCP request's `_meta`
        sub = child_session(client, agent_id="agent-2")   # a delegated agent's own session, parent attached

    # In the receiving service:
    remote = extract(request.headers)             # or extract_meta(params["_meta"])
    with use_session(remote):
        ...

Two contexts travel together: W3C Trace Context (`traceparent: 00-<trace-id>-<span-id>-01`) for the distributed trace,
and `X-Coriqo-Session-ID`, `X-Coriqo-Parent-Session-ID`, `X-Coriqo-Workflow-ID` for the session. Custom headers do not
survive a stdio MCP server, so the MCP form puts the same values in `_meta` (`_meta.traceparent`,
`_meta.coriqo.session_id` ...). What arrives is a hint: Coriqo checks the workspace, your access and the session's
agent before it records anything, and the confidence of a record is set by the server, never by these values.

Outage behaviour follows the decision buffer (`coriqo_agents.buffer`): `start_session` and `child_session` never raise
for an unreachable Coriqo. They return a context with `registered=False` (no session id yet, but a trace id, so the
trace still propagates) and write one line to the local file `coriqo_sessions_buffer.jsonl`
(`CORIQO_SESSION_BUFFER_PATH` overrides it, mode 0600) for an operator or a replay script. A refusal from Coriqo
(a 4xx such as "Session not found") is raised: it is a fact about the request, not an outage.
"""
from __future__ import annotations

import contextvars
import json
import logging
import os
import re
import threading
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Iterator, Mapping

HEADER_TRACEPARENT = "traceparent"
HEADER_SESSION = "X-Coriqo-Session-ID"
HEADER_PARENT_SESSION = "X-Coriqo-Parent-Session-ID"
HEADER_WORKFLOW = "X-Coriqo-Workflow-ID"
META_KEY = "coriqo"

logger = logging.getLogger("coriqo_agents.session_context")

_SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_WORKFLOW_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/@-]*$")
_HEX = re.compile(r"^[0-9a-f]+$")
_ENV_BUFFER_PATH = "CORIQO_SESSION_BUFFER_PATH"
_lock = threading.Lock()


class ContextError(ValueError):
    """A strict parse or format refused a value."""


def _hex_id(value: Any, length: int) -> bool:
    return isinstance(value, str) and len(value) == length and bool(_HEX.match(value)) and int(value, 16) != 0


def new_trace_id() -> str:
    while True:
        value = os.urandom(16).hex()
        if int(value, 16):
            return value


def new_span_id() -> str:
    while True:
        value = os.urandom(8).hex()
        if int(value, 16):
            return value


@dataclass(frozen=True)
class SessionContext:
    """What travels. `session_id` is None until Coriqo has registered the session (`registered` is False)."""
    session_id: str | None = None
    parent_session_id: str | None = None
    workflow_id: str | None = None
    trace_id: str | None = None
    span_id: str | None = None
    sampled: bool = True
    registered: bool = False
    agent_id: str | None = None

    @property
    def traceparent(self) -> str | None:
        if self.trace_id and self.span_id:
            return f"00-{self.trace_id}-{self.span_id}-{'01' if self.sampled else '00'}"
        return None


_current: contextvars.ContextVar[SessionContext | None] = contextvars.ContextVar("coriqo_session", default=None)


def current_session() -> SessionContext | None:
    return _current.get()


@contextmanager
def use_session(ctx: SessionContext | None) -> Iterator[SessionContext | None]:
    """Make `ctx` the current session for the block (and for work it starts), then restore the previous one."""
    token = _current.set(ctx)
    try:
        yield ctx
    finally:
        _current.reset(token)


# --------------------------------------------------------------------------- wire format

def parse_traceparent(value: Any, *, strict: bool = False) -> tuple[str, str, bool] | None:
    """(trace_id, span_id, sampled) from a `traceparent` value, or None when malformed (ContextError when `strict`).
    Rules match the server: version ff invalid, version 00 exactly 55 characters, lowercase hex, no all-zero ids."""
    def refuse(reason: str):
        if strict:
            raise ContextError(f"traceparent {reason}")
        return None

    if not isinstance(value, str):
        return refuse("must be text")
    text = value.strip()
    if len(text) < 55 or len(text) > 512:
        return refuse("has the wrong length")
    version, trace_id, span_id, rest = text[:2], text[3:35], text[36:52], text[53:]
    if text[2] != "-" or text[35] != "-" or text[52] != "-":
        return refuse("is not dash separated")
    if not _HEX.match(version) or version == "ff":
        return refuse("has an invalid version")
    if not _hex_id(trace_id, 32):
        return refuse("has an invalid trace id")
    if not _hex_id(span_id, 16):
        return refuse("has an invalid span id")
    flags = rest[:2]
    if len(flags) != 2 or not _HEX.match(flags):
        return refuse("has invalid flags")
    if version == "00":
        if len(text) != 55:
            return refuse("is longer than version 00 allows")
    elif len(rest) > 2 and rest[2] != "-":
        return refuse("has invalid trailing data")
    return trace_id, span_id, bool(int(flags, 16) & 1)


def format_traceparent(trace_id: str, span_id: str, *, sampled: bool = True) -> str:
    if not _hex_id(trace_id, 32):
        raise ContextError("trace id must be 32 lowercase hex characters and not all zero")
    if not _hex_id(span_id, 16):
        raise ContextError("span id must be 16 lowercase hex characters and not all zero")
    return f"00-{trace_id}-{span_id}-{'01' if sampled else '00'}"


def _ok(value: Any, pattern: re.Pattern, limit: int) -> str | None:
    if isinstance(value, str):
        value = value.strip()
        if 0 < len(value) <= limit and pattern.match(value):
            return value
    return None


def _build(session: Any, parent: Any, workflow: Any, traceparent: Any) -> SessionContext | None:
    sid, pid, wid = _ok(session, _SESSION_RE, 64), _ok(parent, _SESSION_RE, 64), _ok(workflow, _WORKFLOW_RE, 128)
    if sid and sid == pid:
        sid = pid = None
    tp = parse_traceparent(traceparent) if traceparent else None
    if not (sid or pid or wid or tp):
        return None
    return SessionContext(session_id=sid, parent_session_id=pid, workflow_id=wid,
                          trace_id=tp[0] if tp else None, span_id=tp[1] if tp else None,
                          sampled=tp[2] if tp else True, registered=bool(sid))


def extract(headers: Mapping[str, Any]) -> SessionContext | None:
    """The context carried by HTTP headers (names are case-insensitive), or None when there is none. An invalid
    value is dropped, never guessed."""
    lowered = {str(k).lower(): v for k, v in headers.items()}
    return _build(lowered.get(HEADER_SESSION.lower()), lowered.get(HEADER_PARENT_SESSION.lower()),
                  lowered.get(HEADER_WORKFLOW.lower()), lowered.get(HEADER_TRACEPARENT))


def extract_meta(meta: Any) -> SessionContext | None:
    """The context carried by an MCP request's `_meta` object."""
    if not isinstance(meta, Mapping):
        return None
    inner = meta.get(META_KEY)
    inner = inner if isinstance(inner, Mapping) else {}
    return _build(inner.get("session_id"), inner.get("parent_session_id"), inner.get("workflow_id"),
                  meta.get(HEADER_TRACEPARENT))


def inject(headers: dict[str, str] | None = None, ctx: SessionContext | None = None) -> dict[str, str]:
    """`headers` plus the context's `traceparent` and `X-Coriqo-*` values (the current session when `ctx` is None).
    Adds nothing when there is no session. Existing keys with the same name are replaced."""
    out = dict(headers or {})
    ctx = ctx if ctx is not None else current_session()
    if ctx is None:
        return out
    if ctx.traceparent:
        out[HEADER_TRACEPARENT] = ctx.traceparent
    for name, value in ((HEADER_SESSION, ctx.session_id), (HEADER_PARENT_SESSION, ctx.parent_session_id),
                        (HEADER_WORKFLOW, ctx.workflow_id)):
        if value:
            out[name] = value
    return out


def inject_meta(meta: dict[str, Any] | None = None, ctx: SessionContext | None = None) -> dict[str, Any]:
    """`meta` (an MCP request's `_meta`) plus `traceparent` and `coriqo.{session_id,...}`."""
    out = dict(meta or {})
    ctx = ctx if ctx is not None else current_session()
    if ctx is None:
        return out
    if ctx.traceparent:
        out[HEADER_TRACEPARENT] = ctx.traceparent
    inner = {k: v for k, v in (("session_id", ctx.session_id), ("parent_session_id", ctx.parent_session_id),
                               ("workflow_id", ctx.workflow_id)) if v}
    if inner:
        out[META_KEY] = {**(out.get(META_KEY) if isinstance(out.get(META_KEY), dict) else {}), **inner}
    return out


# --------------------------------------------------------------------------- starting sessions

def _buffer_path() -> str:
    return os.environ.get(_ENV_BUFFER_PATH, "coriqo_sessions_buffer.jsonl")


def _buffer_session(row: dict[str, Any], error: Exception) -> None:
    """One line to the local file; never raises (same stance as `buffer.buffer_trace`)."""
    row = {"buffered_at": datetime.now(timezone.utc).isoformat(), "error": str(error), **row}
    logger.warning("coriqo_agents: could not register a session (%s); buffering locally to %s", error, _buffer_path())
    try:
        with _lock:
            fd = os.open(_buffer_path(), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, default=str) + "\n")
    except OSError:
        logger.exception("coriqo_agents: could not write the session buffer at %s", _buffer_path())


def read_buffered_sessions(path: str | None = None) -> list[dict[str, Any]]:
    """Every row written by an outage during `start_session` or `child_session`; corrupt lines are skipped."""
    target = path or _buffer_path()
    rows: list[dict[str, Any]] = []
    if not os.path.exists(target):
        return rows
    with open(target, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    logger.warning("coriqo_agents: skipping corrupt line in session buffer %s", target)
    return rows


def _register(client: Any, ctx: SessionContext, *, name: str | None, attributes: dict | None) -> SessionContext:
    """Create the session on the server. Returns `ctx` with the session id, or unregistered after an outage."""
    if client is None:
        return ctx
    from .client import CoriqoAPIError  # late: client imports this module for header injection
    body = {"agent_id": ctx.agent_id, "name": name, "parent_session_id": ctx.parent_session_id,
            "workflow_id": ctx.workflow_id, "trace_id": ctx.trace_id, "capture_source": "sdk",
            "attributes": attributes}
    try:
        made = client.create_session(**{k: v for k, v in body.items() if v is not None})
    except CoriqoAPIError:
        raise
    except Exception as exc:  # outage: the trace still propagates, the session id comes later
        _buffer_session({"event": "session_start", **{k: v for k, v in body.items() if v is not None}}, exc)
        return ctx
    return replace(ctx, session_id=made["session_id"], registered=True,
                   workflow_id=made.get("workflow_id") or ctx.workflow_id)


def start_session(client: Any = None, *, agent_id: str | None = None, name: str | None = None,
                  workflow_id: str | None = None, trace_id: str | None = None, attributes: dict | None = None,
                  parent: SessionContext | None = None) -> SessionContext:
    """Open a session. With `client` it is created in Coriqo; without one it is a local context that still propagates
    a trace. Joins the trace of `parent` (or of the current session) when it has one. Does not make it current: wrap
    the work in `use_session(ctx)`."""
    parent = parent if parent is not None else current_session()
    ctx = SessionContext(
        parent_session_id=parent.session_id if parent else None,
        workflow_id=workflow_id or (parent.workflow_id if parent else None),
        trace_id=trace_id or (parent.trace_id if parent and parent.trace_id else None) or new_trace_id(),
        span_id=new_span_id(), sampled=parent.sampled if parent else True, agent_id=agent_id)
    return _register(client, ctx, name=name, attributes=attributes)


def child_session(client: Any = None, *, agent_id: str | None = None, name: str | None = None,
                  parent: SessionContext | None = None, attributes: dict | None = None) -> SessionContext:
    """A delegated agent's own session: a new session id, the parent's id attached, the same trace and workflow.
    The parent is `parent` or the current session. When the parent was never registered (an outage at its start) the
    child still joins its trace, with no parent id, and says so in `attributes.parent_unregistered`."""
    parent = parent if parent is not None else current_session()
    if parent is None:
        return start_session(client, agent_id=agent_id, name=name, attributes=attributes)
    attrs = dict(attributes or {})
    if not parent.session_id:
        attrs["parent_unregistered"] = True
    ctx = SessionContext(
        parent_session_id=parent.session_id, workflow_id=parent.workflow_id,
        trace_id=parent.trace_id or new_trace_id(), span_id=new_span_id(), sampled=parent.sampled, agent_id=agent_id)
    return _register(client, ctx, name=name, attributes=attrs or None)
