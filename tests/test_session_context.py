"""Session context: contextvars, header and MCP `_meta` carriage, child sessions, outage behaviour, delegation.

The vectors in fixtures/session_context_vectors.json are also run by the JS SDK and by the server's own parser
(api/tests/test_session_context.py), so the three cannot drift apart.
"""
from __future__ import annotations

import asyncio
import json
import pathlib

import httpx
import pytest

from coriqo_agents import CoriqoAgentClient, session_context as sc
from coriqo_agents.client import CoriqoAPIError

VEC = json.loads((pathlib.Path(__file__).parent / "fixtures" / "session_context_vectors.json").read_text())
T, S = VEC["trace_id"], VEC["span_id"]


@pytest.mark.parametrize("case", VEC["traceparent_valid"])
def test_valid_traceparent_vectors(case):
    assert sc.parse_traceparent(case["value"]) == (case["trace_id"], case["span_id"], case["sampled"])


@pytest.mark.parametrize("bad", VEC["traceparent_invalid"])
def test_invalid_traceparent_vectors(bad):
    assert sc.parse_traceparent(bad) is None
    with pytest.raises(sc.ContextError):
        sc.parse_traceparent(bad, strict=True)


def test_id_vectors_through_extract():
    for ok in VEC["ids"]["valid_session"]:
        assert sc.extract({sc.HEADER_SESSION: ok}).session_id == ok
    for bad in VEC["ids"]["invalid_session"]:
        assert sc.extract({sc.HEADER_SESSION: bad}) is None
    for ok in VEC["ids"]["valid_workflow"]:
        assert sc.extract({sc.HEADER_WORKFLOW: ok}).workflow_id == ok
    for bad in VEC["ids"]["invalid_workflow"]:
        assert sc.extract({sc.HEADER_WORKFLOW: bad}) is None


def test_format_traceparent_refuses_bad_ids():
    assert sc.format_traceparent(T, S) == f"00-{T}-{S}-01"
    for t, s in (("0" * 32, S), (T, "0" * 16), ("abc", S), (T.upper(), S)):
        with pytest.raises(sc.ContextError):
            sc.format_traceparent(t, s)
    assert sc.parse_traceparent(sc.format_traceparent(sc.new_trace_id(), sc.new_span_id())) is not None


def test_inject_extract_round_trip_headers_and_meta(monkeypatch):
    ctx = sc.SessionContext("cor_session_a", "cor_session_p", "wf-1", T, S, True, True)
    headers = sc.inject({"X-Other": "1"}, ctx)
    assert headers == {"X-Other": "1", "traceparent": f"00-{T}-{S}-01", "X-Coriqo-Session-ID": "cor_session_a",
                       "X-Coriqo-Parent-Session-ID": "cor_session_p", "X-Coriqo-Workflow-ID": "wf-1"}
    assert sc.extract(headers) == ctx
    meta = sc.inject_meta({"progressToken": 7}, ctx)
    assert meta == {"progressToken": 7, "traceparent": f"00-{T}-{S}-01",
                    "coriqo": {"session_id": "cor_session_a", "parent_session_id": "cor_session_p", "workflow_id": "wf-1"}}
    assert sc.extract_meta(meta) == ctx
    assert sc.inject({}) == {} and sc.inject_meta({}) == {}  # no current session: nothing added
    assert sc.extract({}) is None and sc.extract_meta(None) is None and sc.extract_meta({"coriqo": 1}) is None


def test_current_session_follows_use_session_and_async_tasks():
    ctx = sc.SessionContext("cor_session_a", trace_id=T, span_id=S, registered=True)
    assert sc.current_session() is None
    with sc.use_session(ctx):
        assert sc.current_session() is ctx

        async def inner():
            await asyncio.sleep(0)
            return sc.current_session()
        assert asyncio.run(inner()) is ctx  # a new loop's task copies the context
        assert asyncio.run(asyncio.to_thread(sc.current_session)) is ctx
    assert sc.current_session() is None


class _Recorder(httpx.BaseTransport):
    def __init__(self, fail: Exception | None = None, status: int = 201):
        self.requests: list[httpx.Request] = []
        self.fail, self.status = fail, status
        self.n = 0

    def handle_request(self, request):
        self.requests.append(request)
        if self.fail:
            raise self.fail
        self.n += 1
        body = json.loads(request.content or b"{}")
        if request.url.path == "/api/v1/sessions":
            return httpx.Response(self.status, json={"session_id": f"cor_session_{self.n}", "workflow_id": body.get("workflow_id"),
                                                     "detail": "no"} if self.status < 400 else {"detail": "Session not found"})
        return httpx.Response(200, json={"ok": True})


def _client(transport) -> CoriqoAgentClient:
    return CoriqoAgentClient(base_url="http://coriqo.test", api_key="k", tenant_slug="t", transport=transport)


def test_start_and_child_session_register_and_attach_parent():
    rec = _Recorder()
    client = _client(rec)
    root = sc.start_session(client, agent_id="a1", name="Loan", workflow_id="wf-1")
    assert root.session_id == "cor_session_1" and root.registered and root.trace_id and root.span_id
    with sc.use_session(root):
        kid = sc.child_session(client, agent_id="a2", name="Sanctions")
    assert kid.session_id == "cor_session_2" and kid.parent_session_id == root.session_id
    assert kid.trace_id == root.trace_id and kid.span_id != root.span_id and kid.workflow_id == "wf-1"
    body = json.loads(rec.requests[1].content)
    assert body["parent_session_id"] == root.session_id and body["trace_id"] == root.trace_id and body["agent_id"] == "a2"
    # The call made inside use_session carried the current session as hints.
    assert rec.requests[1].headers["X-Coriqo-Session-ID"] == root.session_id
    assert rec.requests[1].headers["traceparent"].startswith(f"00-{root.trace_id}-")
    assert "X-Coriqo-Session-ID" not in rec.requests[0].headers  # nothing current at the first call


def test_event_call_names_its_own_session_not_the_current_one():
    rec = _Recorder()
    client = _client(rec)
    other = sc.SessionContext("cor_session_other", trace_id=T, span_id=S, registered=True)
    with sc.use_session(other):
        client.append_session_event("cor_session_target", event_type="agent.initialized", idempotency_key="k1")
    assert rec.requests[0].headers["X-Coriqo-Session-ID"] == "cor_session_target"
    assert rec.requests[0].url.path == "/api/v1/sessions/cor_session_target/events"
    assert "summary" not in json.loads(rec.requests[0].content)  # another session's trace is not borrowed


def test_event_in_its_own_current_session_carries_trace_and_span_at_the_top_of_the_summary():
    rec = _Recorder()
    client = _client(rec)
    mine = sc.SessionContext("cor_session_mine", trace_id=T, span_id=S, registered=True)
    with sc.use_session(mine):
        client.append_session_event("cor_session_mine", event_type="agent.initialized", idempotency_key="k1",
                                    summary={"note": "x", "span_id": "keep"})
    assert json.loads(rec.requests[0].content)["summary"] == {"trace_id": T, "span_id": "keep", "note": "x"}


def test_outage_returns_an_unregistered_context_and_buffers_once(tmp_path, monkeypatch):
    monkeypatch.setenv("CORIQO_SESSION_BUFFER_PATH", str(tmp_path / "s.jsonl"))
    client = _client(_Recorder(fail=httpx.ConnectError("down")))
    root = sc.start_session(client, agent_id="a1", name="Loan")
    assert not root.registered and root.session_id is None and root.trace_id  # the trace still propagates
    rows = sc.read_buffered_sessions()
    assert len(rows) == 1 and rows[0]["event"] == "session_start" and rows[0]["trace_id"] == root.trace_id
    assert oct((tmp_path / "s.jsonl").stat().st_mode & 0o777) == "0o600"
    with sc.use_session(root):
        kid = sc.child_session(client, agent_id="a2")
    assert kid.parent_session_id is None and kid.trace_id == root.trace_id


def test_a_refusal_is_raised_not_buffered(tmp_path, monkeypatch):
    monkeypatch.setenv("CORIQO_SESSION_BUFFER_PATH", str(tmp_path / "s.jsonl"))
    client = _client(_Recorder(status=404))
    with pytest.raises(CoriqoAPIError):
        sc.start_session(client, agent_id="a1")
    assert sc.read_buffered_sessions() == []


def test_local_session_without_a_client_still_has_a_trace():
    ctx = sc.start_session(None, name="local")
    assert ctx.session_id is None and sc.parse_traceparent(ctx.traceparent)[0] == ctx.trace_id


# ------------------------------------------------------------- delegation

from _framework_test_helpers import FakeClient  # noqa: E402
from coriqo_agents import _delegation  # noqa: E402


class SessionFake(FakeClient):
    def __init__(self, fail_sessions: Exception | None = None, **kw):
        super().__init__(**kw)
        self.sessions: list[dict] = []
        self.fail_sessions = fail_sessions

    def create_session(self, **body):
        if self.fail_sessions:
            raise self.fail_sessions
        made = {"session_id": f"cor_session_{len(self.sessions) + 1}", **body}
        self.sessions.append(made)
        return made


def _tree():
    tree = _delegation.RunTree("desk", framework="test", label="Run",
                               agent_ids={"triage": "triage-agent", "uw": "uw-agent", "notes": "desk"})
    triage = tree.step_for("triage", parent=tree.root)
    tree.step_for("uw", parent=triage)
    tree.step_for("notes", parent=tree.root)  # same Coriqo agent as the root: shares its session
    return tree


def _edges(client):
    """Every hand-off tool call sent, by name (the root and the same-agent `notes` step are both agent desk)."""
    return {c["tool"]: c for _a, kw in client.calls for c in kw["tool_calls"] or []
            if str(c["tool"]).startswith("handoff:")}


def test_delegated_agents_get_their_own_session_with_the_parent_attached():
    client = SessionFake()
    root = sc.SessionContext("cor_session_root", workflow_id="wf-1", trace_id=T, span_id=S, registered=True)
    with sc.use_session(root):
        _delegation.send(client, _tree())
    by_agent = {s["agent_id"]: s for s in client.sessions}
    assert set(by_agent) == {"triage-agent", "uw-agent"}  # notes shares the root's session: no third
    assert by_agent["triage-agent"]["parent_session_id"] == "cor_session_root"
    assert by_agent["uw-agent"]["parent_session_id"] == by_agent["triage-agent"]["session_id"]
    assert all(s["trace_id"] == T and s["workflow_id"] == "wf-1" for s in client.sessions)
    edges = _edges(client)
    assert edges["handoff:triage"]["child_session"] == by_agent["triage-agent"]["session_id"]
    assert edges["handoff:uw"]["child_session"] == by_agent["uw-agent"]["session_id"]
    assert "child_session" not in edges["handoff:notes"]


def test_without_a_current_session_nothing_changes():
    client = SessionFake()
    _delegation.send(client, _tree())
    assert client.sessions == []
    assert all("child_session" not in c for _a, kw in client.calls for c in kw["tool_calls"] or [])


def test_session_outage_registers_once_and_the_work_is_still_sent(tmp_path, monkeypatch):
    monkeypatch.setenv("CORIQO_SESSION_BUFFER_PATH", str(tmp_path / "s.jsonl"))
    calls = []

    class Down(SessionFake):
        def create_session(self, **body):
            calls.append(body)
            raise httpx.ConnectError("down")

    client = Down()
    with sc.use_session(sc.SessionContext("cor_session_root", trace_id=T, span_id=S, registered=True)):
        _delegation.send(client, _tree())
    assert len(calls) == 1  # one attempt, not one per step
    assert {a for a, _ in client.calls} == {"desk", "triage-agent", "uw-agent"}


def test_a_refused_session_keeps_the_work_in_the_delegating_session():
    client = SessionFake(fail_sessions=CoriqoAPIError(404, "Session not found"))
    with sc.use_session(sc.SessionContext("cor_session_root", trace_id=T, span_id=S, registered=True)):
        _delegation.send(client, _tree())
    assert {a for a, _ in client.calls} == {"desk", "triage-agent", "uw-agent"}
    assert all("child_session" not in c for _a, kw in client.calls for c in kw["tool_calls"] or [])
