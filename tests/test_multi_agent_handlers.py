"""TI-22: LangGraph, CrewAI and AutoGen runs as linked Coriqo runs.

The shared core (`coriqo_agents._delegation`) is tested without any framework.
Each framework test drives the real framework (a compiled LangGraph graph, a
CrewAI kickoff with a scripted LLM, an AutoGen Swarm with a replay model
client), never a hand-built event list, and is skipped when the framework is
not installed. `make test-sdk-frameworks` installs them and fails instead of
skipping."""
from __future__ import annotations

import asyncio
import os

import pytest

from _framework_test_helpers import FakeClient, need
from coriqo_agents import _delegation
from coriqo_agents.client import AgentSuspendedError, CoriqoAPIError

# CrewAI phones home unless told not to; tests must not touch the network.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")


def _handler(framework: str, module: str | None = None):
    """The handler module, after the framework it needs: the module itself
    imports without the framework and only refuses when constructed."""
    need(framework)
    return need(f"coriqo_agents.{module or framework}")


def _edges(trace: dict) -> list[dict]:
    return [c for c in trace["tool_calls"] or [] if str(c["tool"]).startswith("handoff:")]


# ------------------------------------------------------------- shared core


def _tree() -> _delegation.RunTree:
    """root (desk) -> triage (triage-agent) -> underwriter (uw-agent);
    root -> notes (desk, the same Coriqo agent as the root)."""
    tree = _delegation.RunTree("desk", framework="test", label="Test run",
                               agent_ids={"triage": "triage-agent", "underwriter": "uw-agent", "notes": "desk"},
                               scopes={"underwriter": ["set_limit", "get_score"]})
    triage = tree.step_for("triage", parent=tree.root)
    uw = tree.step_for("underwriter", parent=triage)
    uw.add_call("get_score", args={"id": "a-1"}, result=700)
    tree.step_for("notes", parent=tree.root)
    assert tree.step_for("router", parent=triage) is triage  # unmapped: folded, no edge
    assert tree.step_for("triage", parent=uw) is triage  # back to whoever handed it out: no edge
    return tree


def test_core_links_each_handoff_and_closes_children_first():
    client = FakeClient()
    _delegation.send(client, _tree())
    root, notes = (next(r for r in client.runs if r["agent_id"] == "desk" and bool(r.get("parent_trajectory_id")) is nested)
                   for nested in (False, True))
    triage, uw = client.run_of("triage-agent"), client.run_of("uw-agent")
    assert "delegated_from_trajectory_id" not in root and "parent_trajectory_id" not in root
    assert triage["delegated_from_trajectory_id"] == root["trajectory_id"]
    assert uw["delegated_from_trajectory_id"] == triage["trajectory_id"]
    assert uw["goal"] == "underwriter, handed over by triage"
    assert notes["parent_trajectory_id"] == root["trajectory_id"]  # same Coriqo agent: nested
    # The scope rides on the hand-off; the server keeps these strings as recorded.
    [edge] = _edges(client.trace_of("triage-agent"))
    assert edge["tool"] == "handoff:underwriter" and edge["to_agent"] == "uw-agent"
    assert edge["scope"] == "get_score,set_limit" and edge["child_run"] == uw["trajectory_id"]
    assert edge["delegation"] == "linked"
    root_edges = {e["tool"]: e for e in _edges(next(kw for a, kw in client.calls if a == "desk"
                                                    and kw["trajectory_id"] == root["trajectory_id"]))}
    assert root_edges["handoff:triage"]["scope"] == "not stated"
    assert root_edges["handoff:notes"]["delegation"] == "nested"
    assert client.trace_of("uw-agent")["trajectory_id"] == uw["trajectory_id"]
    assert client.trace_of("uw-agent")["tool_calls"][0]["tool"] == "get_score"
    closed = [run for _, run, _ in client.closed]
    assert closed.index(uw["trajectory_id"]) < closed.index(triage["trajectory_id"]) < closed.index(root["trajectory_id"])


def test_core_refused_handoff_is_recorded_and_the_child_still_is():
    client = FakeClient(refuse={"uw-agent": CoriqoAPIError(403, "The delegating agent's mandate does not permit delegation.")})
    _delegation.send(client, _tree())
    uw = client.run_of("uw-agent")
    assert "delegated_from_trajectory_id" not in uw  # opened as a run of its own
    [edge] = _edges(client.trace_of("triage-agent"))
    assert edge["delegation"].startswith("refused: The delegating agent's mandate")
    assert edge["child_run"] == uw["trajectory_id"]
    assert client.trace_of("uw-agent")["tool_calls"][0]["tool"] == "get_score"


def test_core_outage_buffers_every_decision_and_never_raises(monkeypatch):
    buffered = []
    monkeypatch.setattr(_delegation, "buffer_trace", lambda a, p, e: buffered.append((a, p)))
    _delegation.send(FakeClient(fail_open=ConnectionError("down")), _tree())
    assert sorted(a for a, _ in buffered) == ["desk", "desk", "triage-agent", "uw-agent"]
    triage_payload = next(p for a, p in buffered if a == "triage-agent")
    assert _edges(triage_payload)[0]["delegation"] == "not sent: Coriqo was unreachable"


def test_core_suspension_is_raised_after_the_rest_is_sent():
    class Suspends(FakeClient):
        def record_trace(self, agent_id, **kwargs):
            if agent_id == "triage-agent":
                raise AgentSuspendedError(423, "suspended")
            return super().record_trace(agent_id, **kwargs)

    client = Suspends()
    with pytest.raises(AgentSuspendedError):
        _delegation.send(client, _tree())
    assert {a for a, _ in client.calls} == {"desk", "uw-agent"}
    assert len(client.closed) == 4  # every run is still closed


def test_core_without_agent_ids_a_run_is_one_decision():
    tree = _delegation.RunTree("desk", framework="test", label="Test run")
    step = tree.step_for("triage", parent=tree.root)
    step.add_call("lookup", args="x", result="y")
    client = FakeClient()
    _delegation.send(client, tree)
    [(agent, kw)] = client.calls
    assert agent == "desk" and [c["tool"] for c in kw["tool_calls"]] == ["lookup"]


# ---------------------------------------------------------------- LangGraph


def _loan_graph(lookup_result: str = "700"):
    need("langgraph")
    from typing import TypedDict

    from langchain_core.tools import tool
    from langgraph.graph import END, START, StateGraph

    class S(TypedDict):
        x: int

    @tool
    def get_credit_score(applicant: str) -> str:
        """Credit score for an applicant."""
        return lookup_result

    def think(state, config):
        get_credit_score.invoke({"applicant": "a-1"}, config=config)
        return {"x": state["x"] + 1}

    inner = StateGraph(S)
    inner.add_node("think", think)
    inner.add_edge(START, "think")
    inner.add_edge("think", END)
    g = StateGraph(S)
    g.add_node("triage", inner.compile())
    g.add_node("route", lambda s: s)
    g.add_node("underwriter", lambda s: {"x": s["x"] * 2})
    g.add_edge(START, "triage")
    g.add_edge("triage", "route")
    g.add_edge("route", "underwriter")
    g.add_edge("underwriter", END)
    return g.compile(name="loan-graph")


def test_langgraph_handoffs_become_delegated_runs():
    mod = _handler("langgraph")
    client = FakeClient()
    h = mod.CoriqoGraphCallbackHandler(client, "desk", agent_ids={"triage": "triage-agent", "underwriter": "uw-agent"},
                                       scopes={"underwriter": ["set_limit"]})
    assert _loan_graph().invoke({"x": 1}, config={"callbacks": [h]}) == {"x": 4}
    root, triage, uw = client.run_of("desk"), client.run_of("triage-agent"), client.run_of("uw-agent")
    assert root["goal"] == "LangGraph run: loan-graph"
    assert triage["delegated_from_trajectory_id"] == root["trajectory_id"]
    # The unmapped "route" node between them does not change who handed over.
    assert uw["delegated_from_trajectory_id"] == triage["trajectory_id"]
    [edge] = _edges(client.trace_of("triage-agent"))
    assert edge["tool"] == "handoff:underwriter" and edge["scope"] == "set_limit"
    # The tool ran inside the triage node's subgraph, so it lands on triage's decision.
    assert [c["tool"] for c in client.trace_of("triage-agent")["tool_calls"]] == ["get_credit_score", "handoff:underwriter"]
    assert client.trace_of("triage-agent")["tool_calls"][0]["result"] == "700"
    assert client.trace_of("uw-agent")["output"] == "{'x': 4}"
    assert h._graphs == {} and h._owner == {} and h._node_runs == {}


def test_langgraph_supervisor_hands_to_each_worker_and_returns_are_not_handoffs():
    need("langgraph")
    mod = _handler("langgraph")
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph

    class S(TypedDict):
        n: int

    g = StateGraph(S)
    g.add_node("supervisor", lambda s: {"n": s["n"] + 1})
    g.add_node("worker_a", lambda s: s)
    g.add_node("worker_b", lambda s: s)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", lambda s: {1: "worker_a", 2: "worker_b"}.get(s["n"], END))
    g.add_edge("worker_a", "supervisor")
    g.add_edge("worker_b", "supervisor")
    client = FakeClient()
    h = mod.CoriqoGraphCallbackHandler(client, "desk", agent_ids={
        "supervisor": "sup-agent", "worker_a": "a-agent", "worker_b": "b-agent"})
    g.compile().invoke({"n": 0}, config={"callbacks": [h]})
    sup = client.run_of("sup-agent")
    assert client.run_of("a-agent")["delegated_from_trajectory_id"] == sup["trajectory_id"]
    assert client.run_of("b-agent")["delegated_from_trajectory_id"] == sup["trajectory_id"]
    assert [e["tool"] for e in _edges(client.trace_of("sup-agent"))] == ["handoff:worker_a", "handoff:worker_b"]
    assert _edges(client.trace_of("a-agent")) == []


def test_langgraph_suspension_reaches_invoke_and_outage_does_not(monkeypatch):
    mod = _handler("langgraph")
    graph = _loan_graph()
    h = mod.CoriqoGraphCallbackHandler(FakeClient(fail=AgentSuspendedError(423, "suspended")), "desk",
                                       agent_ids={"triage": "triage-agent"})
    with pytest.raises(AgentSuspendedError):
        graph.invoke({"x": 1}, config={"callbacks": [h]})

    buffered = []
    monkeypatch.setattr(_delegation, "buffer_trace", lambda a, p, e: buffered.append(a))
    h = mod.CoriqoGraphCallbackHandler(FakeClient(fail=RuntimeError("down")), "desk",
                                       agent_ids={"triage": "triage-agent"})
    assert graph.invoke({"x": 1}, config={"callbacks": [h]}) == {"x": 4}
    assert sorted(buffered) == ["desk", "triage-agent"]


# ------------------------------------------------------------------- CrewAI


def _crew(lead_replies: list[str], uw_replies: list[str]):
    need("crewai")
    from crewai import Agent, Crew, Process, Task
    from crewai.llms.base_llm import BaseLLM
    from crewai.tools import tool

    class Scripted(BaseLLM):
        replies: list = []

        def call(self, messages, tools=None, callbacks=None, available_functions=None,
                 from_task=None, from_agent=None, response_model=None, **kwargs):
            return self.replies.pop(0) if self.replies else "Thought: done\nFinal Answer: (no reply left)"

        def supports_function_calling(self):
            return False

    @tool("get_credit_score")
    def get_credit_score(applicant: str) -> str:
        """Credit score for an applicant."""
        return "700"

    lead = Agent(role="Loan Lead", goal="Set a limit", backstory="Lead", allow_delegation=True,
                 llm=Scripted(model="scripted-lead", replies=list(lead_replies)))
    uw = Agent(role="Underwriter", goal="Score applicants", backstory="Underwriter", tools=[get_credit_score],
               llm=Scripted(model="scripted-uw", replies=list(uw_replies)))
    task = Task(description="Decide the limit for a-1", expected_output="a limit", agent=lead)
    return Crew(name="loan crew", agents=[lead, uw], tasks=[task], process=Process.sequential)


_DELEGATE = ('Thought: ask the underwriter\nAction: Delegate work to coworker\n'
             'Action Input: {"task": "score a-1", "context": "applicant a-1", "coworker": "Underwriter"}')
_LEAD = [_DELEGATE, "Thought: done\nFinal Answer: approve 5000"]
_UW = ['Thought: look it up\nAction: get_credit_score\nAction Input: {"applicant": "a-1"}',
       "Thought: done\nFinal Answer: score 700"]


def test_crewai_delegation_becomes_a_delegated_run_with_the_granted_tools():
    mod = _handler("crewai")
    client = FakeClient()
    rec = mod.CoriqoCrewRecorder(client, "loan-crew", agent_ids={"Loan Lead": "lead-agent", "Underwriter": "uw-agent"})
    result = rec.kickoff(_crew(_LEAD, _UW))
    assert str(result) == "approve 5000"
    root, lead, uw = client.run_of("loan-crew"), client.run_of("lead-agent"), client.run_of("uw-agent")
    assert root["goal"] == "CrewAI run: loan crew"
    assert lead["delegated_from_trajectory_id"] == root["trajectory_id"]  # the crew gave it the task
    assert uw["delegated_from_trajectory_id"] == lead["trajectory_id"]  # the lead delegated to it
    [edge] = _edges(client.trace_of("lead-agent"))
    assert edge["tool"] == "handoff:Underwriter" and edge["scope"] == "get_credit_score"
    assert edge["result"] == "score 700" and edge["child_run"] == uw["trajectory_id"]
    uw_trace = client.trace_of("uw-agent")
    assert [c["tool"] for c in uw_trace["tool_calls"]] == ["get_credit_score"]
    assert uw_trace["tool_calls"][0]["args"] == {"applicant": "a-1"} and uw_trace["tool_calls"][0]["result"] == "700"
    assert uw_trace["output"] == "score 700"
    assert (uw_trace["runtime"]["model"], uw_trace["runtime"]["framework"]) == ("scripted-uw", "crewai")
    assert client.trace_of("lead-agent")["output"] == "approve 5000"
    assert client.trace_of("loan-crew")["output"] == "approve 5000"


def test_crewai_unmapped_coworker_is_folded_and_named_on_its_calls():
    mod = _handler("crewai")
    client = FakeClient()
    mod.CoriqoCrewRecorder(client, "loan-crew", agent_ids={"Loan Lead": "lead-agent"}).kickoff(_crew(_LEAD, _UW))
    assert {r["agent_id"] for r in client.runs} == {"loan-crew", "lead-agent"}
    calls = {c["tool"]: c for c in client.trace_of("lead-agent")["tool_calls"]}
    assert calls["get_credit_score"]["agent"] == "Underwriter"
    assert "Delegate work to coworker" in calls  # no mapped child: the delegation stays an ordinary call


def test_crewai_suspension_raises_from_kickoff_and_outage_does_not(monkeypatch):
    mod = _handler("crewai")
    rec = mod.CoriqoCrewRecorder(FakeClient(fail=AgentSuspendedError(423, "suspended")), "loan-crew")
    with pytest.raises(AgentSuspendedError):
        rec.kickoff(_crew(["Thought: done\nFinal Answer: ok"], []))

    buffered = []
    monkeypatch.setattr(_delegation, "buffer_trace", lambda a, p, e: buffered.append(a))
    rec = mod.CoriqoCrewRecorder(FakeClient(fail=RuntimeError("down")), "loan-crew")
    assert str(rec.kickoff(_crew(["Thought: done\nFinal Answer: ok"], []))) == "ok"
    assert buffered == ["loan-crew"]


# ------------------------------------------------------------------ AutoGen


def _swarm():
    need("autogen_agentchat")
    need("autogen_ext")
    from autogen_agentchat.agents import AssistantAgent
    from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
    from autogen_agentchat.teams import Swarm
    from autogen_core import FunctionCall
    from autogen_core.models import CreateResult, RequestUsage
    from autogen_ext.models.replay import ReplayChatCompletionClient

    info = {"vision": False, "function_calling": True, "json_output": False, "family": "unknown",
            "structured_output": False}
    usage = RequestUsage(prompt_tokens=10, completion_tokens=5)

    def call(cid, name, args="{}"):
        return CreateResult(finish_reason="function_calls", content=[FunctionCall(id=cid, name=name, arguments=args)],
                            usage=usage, cached=False)

    def get_credit_score(applicant: str) -> str:
        """Credit score for an applicant."""
        return "700"

    triage = AssistantAgent("triage", handoffs=["underwriter"], model_client=ReplayChatCompletionClient(
        [call("h1", "transfer_to_underwriter")], model_info=info))
    uw = AssistantAgent("underwriter", tools=[get_credit_score], reflect_on_tool_use=True,
                        model_client=ReplayChatCompletionClient([
                            call("c1", "get_credit_score", '{"applicant": "a-1"}'),
                            CreateResult(finish_reason="stop", content="Approve 5000 TERMINATE", usage=usage, cached=False),
                        ], model_info=info))
    return Swarm([triage, uw], termination_condition=TextMentionTermination("TERMINATE") | MaxMessageTermination(10))


def test_autogen_swarm_handoff_becomes_a_delegated_run():
    mod = _handler("autogen_agentchat", "autogen")
    client = FakeClient()
    rec = mod.CoriqoTeamRecorder(client, "desk", agent_ids={"triage": "triage-agent", "underwriter": "uw-agent"},
                                 scopes={"underwriter": ["get_credit_score"]})
    result = asyncio.run(rec.run(_swarm(), task="Set a limit for a-1"))
    assert result.messages[-1].content == "Approve 5000 TERMINATE"
    root, triage, uw = client.run_of("desk"), client.run_of("triage-agent"), client.run_of("uw-agent")
    assert triage["delegated_from_trajectory_id"] == root["trajectory_id"]
    assert uw["delegated_from_trajectory_id"] == triage["trajectory_id"]
    # AutoGen's own transfer call is replaced by the hand-off edge.
    assert [c["tool"] for c in client.trace_of("triage-agent")["tool_calls"]] == ["handoff:underwriter"]
    assert _edges(client.trace_of("triage-agent"))[0]["scope"] == "get_credit_score"
    uw_trace = client.trace_of("uw-agent")
    assert [(c["tool"], c["result"]) for c in uw_trace["tool_calls"]] == [("get_credit_score", "700")]
    assert uw_trace["output"] == "Approve 5000 TERMINATE"
    assert uw_trace["token_count"] == 30 and client.trace_of("triage-agent")["token_count"] == 15
    assert client.trace_of("desk")["output"] == "Approve 5000 TERMINATE"


def test_autogen_suspension_raises_from_run_and_outage_does_not(monkeypatch):
    mod = _handler("autogen_agentchat", "autogen")
    rec = mod.CoriqoTeamRecorder(FakeClient(fail=AgentSuspendedError(423, "suspended")), "desk")
    with pytest.raises(AgentSuspendedError):
        asyncio.run(rec.run(_swarm(), task="Set a limit"))

    buffered = []
    monkeypatch.setattr(_delegation, "buffer_trace", lambda a, p, e: buffered.append(a))
    rec = mod.CoriqoTeamRecorder(FakeClient(fail=RuntimeError("down")), "desk")
    assert asyncio.run(rec.run(_swarm(), task="Set a limit")) is not None
    assert buffered == ["desk"]


def test_autogen_failed_run_is_recorded_and_reraised():
    mod = _handler("autogen_agentchat", "autogen")

    async def broken():
        raise ValueError("model unavailable")
        yield  # pragma: no cover

    client = FakeClient()
    rec = mod.CoriqoTeamRecorder(client, "desk")

    async def consume():
        async for _ in rec.run_stream(broken()):
            pass

    with pytest.raises(ValueError):
        asyncio.run(consume())
    assert client.trace_of("desk")["output"] == "Run failed: model unavailable"
    assert client.closed == [("desk", "run-1", "model unavailable")]
