"""Shared core of the multi-agent handlers (LangGraph, CrewAI, AutoGen).

One framework run becomes a tree of steps. The root step is the run itself
(the graph, the crew, the team) under the handler's `agent_id`. Each framework
agent named in `agent_ids` gets its own step the first time it gets work,
under the step that handed the work over. A framework agent not in `agent_ids`
is folded into the step that handed it the work, so with no `agent_ids` at all
a run is one decision, as with the single-agent handlers.

When the run ends, `send()` turns the tree into linked Coriqo runs:

- every step opens a run (trajectory). A step whose Coriqo agent differs from
  its parent's is opened with `delegated_from_trajectory_id`, the server's
  delegation edge, which checks the delegating agent's delegation policy and
  depth. A step on the same Coriqo agent as its parent nests under it with
  `parent_trajectory_id`;
- the hand-off itself is a tool call on the parent's decision, named
  `handoff:<framework agent>`, with `to_agent` (the Coriqo agent),
  `child_run` (the child run's id), `scope` (the tools the child was granted,
  comma-separated, or "not stated") and `delegation` (how Coriqo linked it).
  The server keeps these as recorded: they are plain strings, never payloads.
  The server has no column for the granted scope, so it lives on that tool
  call rather than on the run. Inside `session_context.use_session(...)` the
  hand-off also carries `child_session`, the delegated agent's own session id;
- each step records one decision on its run, then the runs are closed,
  children first. A step that failed closes its run as failed.

Failures:

- Coriqo refuses a delegation edge (the delegating agent's mandate does not
  permit delegation, or the hand-off is too deep): the hand-off is recorded
  with `delegation="refused: ..."`, a warning is logged, and the child is
  opened as a run of its own so its work is still on the record;
- Coriqo is unreachable: every decision not yet sent goes to the local outage
  buffer (`coriqo_agents.buffer`) and nothing else is attempted. A run already
  opened is left open, and reads as still running until someone closes it;
- a suspended agent (HTTP 423): the rest of the tree is still sent, then
  `AgentSuspendedError` is raised from `send()`. Each handler decides whether
  that can reach the caller.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any

from .buffer import buffer_trace
from . import session_context as sc
from .client import AgentSuspendedError, CoriqoAgentClient, CoriqoAPIError

log = logging.getLogger("coriqo_agents.delegation")

NOT_STATED = "not stated"


class Step:
    """One agent's share of a multi-agent run. The attribute names match the
    LangChain handler's `_Run`, so its callbacks can write to a Step as is."""

    __slots__ = ("name", "agent_id", "parent", "scope", "started", "occurred_at", "ended",
                 "tool_calls", "pending", "provider", "model", "tokens", "output", "error",
                 "children", "edges", "trajectory_id", "session")

    def __init__(self, name: str, agent_id: str, parent: Step | None = None,
                 scope: list[str] | None = None) -> None:
        self.name = name
        self.agent_id = agent_id
        self.parent = parent
        self.scope = scope
        self.started = time.monotonic()
        self.occurred_at = datetime.now(timezone.utc)
        self.ended: float | None = None
        self.tool_calls: list[dict] = []
        self.pending: dict[Any, dict] = {}
        self.provider: str | None = None
        self.model: str | None = None
        self.tokens = 0
        self.output: str | None = None
        self.error: str | None = None
        self.children: list[Step] = []
        self.edges: list[dict] = []  # every handoff tool call that handed this step work
        self.trajectory_id: str | None = None
        self.session: sc.SessionContext | None = None  # set by assign_sessions when a session is current

    def add_call(self, tool: str, args: Any = None, result: Any = None, **extra: Any) -> dict:
        call = {"step": len(self.tool_calls) + 1, "tool": tool, "args": args, "result": result, **extra}
        self.tool_calls.append(call)
        return call


def scope_text(scope: list[str] | None) -> str:
    if scope is None:
        return NOT_STATED
    return ",".join(sorted(set(scope))) or "none"


def _is_ancestor(step: Step, of: Step | None) -> bool:
    """True when `step` is `of` or one of its ancestors."""
    while of is not None:
        if of is step:
            return True
        of = of.parent
    return False


class RunTree:
    def __init__(self, agent_id: str, *, framework: str, label: str,
                 agent_ids: dict[str, str] | None = None,
                 scopes: dict[str, list[str]] | None = None) -> None:
        self.framework = framework
        self.agent_ids = dict(agent_ids or {})
        self.scopes = {k: list(v) for k, v in (scopes or {}).items()}
        self.root = Step(label, agent_id)
        self.by_name: dict[str, Step] = {}

    def step_for(self, name: str, *, parent: Step, scope: list[str] | None = None) -> Step:
        """The step a framework agent's work lands on. A mapped agent gets its
        own step the first time, under `parent`, and the hand-off is recorded on
        `parent`; an unmapped agent's work stays on `parent`."""
        step = self.by_name.get(name)
        if step is None:
            if name not in self.agent_ids:
                return parent
            if scope is None:
                scope = self.scopes.get(name)
            step = Step(name, self.agent_ids[name], parent, scope)
            parent.children.append(step)
            self.by_name[name] = step
        elif _is_ancestor(step, parent):
            # Work coming back to the agent that handed it out is a return, not a hand-off.
            return step
        # A later hand-off to an agent that already has a run is recorded on the
        # step that made it, pointing at that same run.
        step.edges.append(parent.add_call(
            f"handoff:{name}", args={"from": parent.name, "to": name, "scope": step.scope},
            to_agent=step.agent_id, scope=scope_text(step.scope), child_run=None, delegation="not sent",
        ))
        return step

    def handoff_result(self, step: Step, result: Any) -> None:
        """What the hand-off returned to the step that made it (hashed on send)."""
        if step.edges:
            step.edges[-1]["result"] = result

    def steps(self) -> list[Step]:
        """Every step, parents before children."""
        out: list[Step] = []
        todo = [self.root]
        while todo:
            step = todo.pop()
            out.append(step)
            todo.extend(reversed(step.children))
        return out


def assign_sessions(client: CoriqoAgentClient, steps: list[Step]) -> None:
    """Inside `session_context.use_session(...)`: the root step runs in the current session, a step of a different
    Coriqo agent gets its own child session (parent id attached, same trace), and a step of the same agent shares its
    parent's. The hand-off tool call records `child_session`. Never raises for an outage; after the first one no
    further session is registered (one failed call, not one per step). A refusal from Coriqo is logged and the step
    stays in its parent's session."""
    current = sc.current_session()
    if current is None or not steps:
        return
    register: Any = client
    steps[0].session = current
    for step in steps[1:]:
        parent = step.parent.session if step.parent is not None and step.parent.session else current
        if step.parent is not None and step.parent.agent_id == step.agent_id:
            step.session = parent
            continue
        try:
            made = sc.child_session(register, agent_id=step.agent_id, name=step.name, parent=parent)
        except CoriqoAPIError as exc:
            log.warning("Coriqo did not open a session for %s (%s); its work stays in the delegating session.",
                        step.agent_id, exc.detail)
            step.session = parent
            continue
        if register is not None and not made.registered:
            register = None
        step.session = made
        if made.session_id:
            for edge in step.edges:
                edge["child_session"] = made.session_id


def _payload(tree: RunTree, step: Step, now: float, subject_type: str | None) -> dict:
    ended = step.ended if step.ended is not None else now
    return {
        "output": f"Run failed: {step.error}" if step.error else step.output,
        "tool_calls": step.tool_calls or None,
        "runtime": ({"provider": step.provider, "model": step.model, "framework": tree.framework}
                    if step.model else None),
        "token_count": step.tokens or None,
        "latency_ms": max(0, int((ended - step.started) * 1000)),
        "occurred_at": step.occurred_at,
        "trajectory_id": step.trajectory_id,
        "subject_type": subject_type,
    }


def _goal(step: Step) -> str:
    if step.parent is None:
        return step.name
    return f"{step.name}, handed over by {step.parent.name}"


def _mark(step: Step, status: str, *, only_unsent: bool = False) -> None:
    for edge in step.edges:
        if not only_unsent or edge["delegation"] == "not sent":
            edge["delegation"] = status


def _open(client: CoriqoAgentClient, step: Step) -> None:
    """Opens the step's run, linked to its parent's when it can be. Raises only
    AgentSuspendedError (this agent is suspended) or a non-API error (outage)."""
    parent = step.parent
    link: dict[str, str] = {}
    if parent is not None and parent.trajectory_id:
        key = "parent_trajectory_id" if parent.agent_id == step.agent_id else "delegated_from_trajectory_id"
        link = {key: parent.trajectory_id}
    try:
        run = client.start_trajectory(step.agent_id, goal=_goal(step), started_at=step.occurred_at, **link)
        status = ("nested" if "parent_trajectory_id" in link else "linked") if link \
            else "not linked: the delegating run was not opened"
        _mark(step, status)
    except CoriqoAPIError as exc:
        if not link:
            raise
        # The edge itself was refused, by the delegating agent's mandate or its
        # depth limit, or because the delegating agent is suspended. Record that,
        # and still open the child's own run so its work is on the record.
        _mark(step, f"refused: {exc.detail}")
        log.warning(
            "Coriqo refused the hand-off from %s to %s (%s). Check the delegating agent's "
            "delegation policy on its Enforcement tab. The child run is recorded unlinked.",
            parent.agent_id if parent else "?", step.agent_id, exc.detail,
        )
        run = client.start_trajectory(step.agent_id, goal=_goal(step), started_at=step.occurred_at)
    step.trajectory_id = (run or {}).get("trajectory_id")
    for edge in step.edges:
        edge["child_run"] = step.trajectory_id


def send(client: CoriqoAgentClient, tree: RunTree, *, subject_type: str | None = None) -> None:
    """Sends the whole tree. Never raises for an outage or a refusal; raises
    AgentSuspendedError, after everything else was sent, if any agent in the
    run is suspended."""
    now = time.monotonic()
    steps = tree.steps()
    assign_sessions(client, steps)
    suspended: AgentSuspendedError | None = None
    skipped: set[int] = set()  # steps whose own agent is suspended: Coriqo will not take their decisions

    def buffer_from(index: int, exc: Exception) -> None:
        for rest in steps[index:]:
            if id(rest) not in skipped:
                buffer_trace(rest.agent_id, _payload(tree, rest, now, subject_type), exc)

    for i, step in enumerate(steps):
        try:
            _open(client, step)
        except AgentSuspendedError as exc:
            suspended = suspended or exc
            skipped.add(id(step))
            _mark(step, "not sent: this agent is suspended", only_unsent=True)
        except CoriqoAPIError as exc:
            log.warning("Coriqo did not open a run for %s (%s); its decision is recorded without one.",
                        step.agent_id, exc.detail)
        except Exception as exc:  # outage: keep every decision locally and stop
            for s in steps:
                _mark(s, "not sent: Coriqo was unreachable", only_unsent=True)
            buffer_from(0, exc)
            if suspended:
                raise suspended
            return

    for i, step in enumerate(steps):
        if id(step) in skipped:
            continue
        payload = _payload(tree, step, now, subject_type)
        try:
            client.record_trace(step.agent_id, **payload)
        except AgentSuspendedError as exc:
            suspended = suspended or exc
        except CoriqoAPIError as exc:
            buffer_trace(step.agent_id, payload, exc)
        except Exception as exc:  # outage: this one and the rest go to the buffer
            buffer_from(i, exc)
            if suspended:
                raise suspended
            return

    for step in reversed(steps):  # children close before their parents
        if not step.trajectory_id:
            continue
        try:
            if step.error:
                client.fail_trajectory(step.agent_id, step.trajectory_id, reason=step.error[:1000])
            else:
                client.complete_trajectory(step.agent_id, step.trajectory_id)
        except AgentSuspendedError as exc:
            suspended = suspended or exc
        except Exception as exc:
            log.warning("Coriqo did not close run %s for %s: %s", step.trajectory_id, step.agent_id, exc)

    if suspended:
        raise suspended
