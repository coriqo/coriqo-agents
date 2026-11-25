"""Optional CrewAI integration: a crew run as linked Coriqo runs.

Importing `coriqo_agents` never requires CrewAI; this submodule does, and only
raises if you actually import it. Install with:

    pip install coriqo-agents[crewai]

Wrap the kickoff:

    from coriqo_agents.crewai import CoriqoCrewRecorder

    recorder = CoriqoCrewRecorder(client, agent_id="loan-crew",
                                  agent_ids={"Underwriter": "underwriting-agent"})
    result = recorder.kickoff(crew, inputs={"applicant": "a-1"})

    # or, around code that kicks the crew off itself:
    with recorder.run():
        result = crew.kickoff(inputs={"applicant": "a-1"})

What one kickoff records:

- the crew run itself, under `agent_id`, as the root run;
- each crew agent whose role is in `agent_ids` as a run of its own Coriqo
  agent. An agent that picks up a task is delegated from the crew run; an
  agent that a coworker reached through "Delegate work to coworker" or "Ask
  question to coworker" is delegated from that coworker. Agents not in
  `agent_ids` are folded into the run that handed them work, and their tool
  calls carry `agent=<role>` so a reviewer can tell who made them;
- the hand-off as a `handoff:<role>` tool call on the delegating run, with
  the scope granted: the names of the tools CrewAI gave the agent for that
  task (scopes you pass in `scopes` are used when CrewAI does not say);
- per run, the tool calls (args and results hashed locally, a tool that
  raised kept with its error), the agent's model as `runtime`, latency, and
  the agent's final answer. Crew-wide token use goes on the root run.

CrewAI hands events to listeners on a thread pool, so they can arrive out of
order. The recorder collects them while the crew runs, waits for the event
bus to drain when the kickoff returns, and puts them back in emission order
before anything is sent. That is also why recording happens in your thread,
after the kickoff: a suspended agent raises `AgentSuspendedError` from
`kickoff()` (or from the `with` block). The crew has already acted by then;
to stop a suspended agent before it acts, check `client.get_agent(agent_id)`
first. An outage or a refused hand-off never raises; see
`coriqo_agents._delegation`.

Each `run()` collects only the events emitted in its own context, so crews
kicked off concurrently in different threads or tasks are recorded apart.

Verified against crewai 1.15.28.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import threading
import time
from typing import Any, Iterator

from . import _delegation
from .client import CoriqoAgentClient

try:
    from crewai.events import crewai_event_bus
    from crewai.events.types.agent_events import (
        AgentExecutionCompletedEvent,
        AgentExecutionErrorEvent,
        AgentExecutionStartedEvent,
    )
    from crewai.events.types.crew_events import CrewKickoffCompletedEvent, CrewKickoffStartedEvent
    from crewai.events.types.tool_usage_events import (
        ToolUsageErrorEvent,
        ToolUsageFinishedEvent,
        ToolUsageStartedEvent,
    )
    _EVENT_TYPES: tuple = (
        CrewKickoffStartedEvent, CrewKickoffCompletedEvent, AgentExecutionStartedEvent,
        AgentExecutionCompletedEvent, AgentExecutionErrorEvent, ToolUsageStartedEvent,
        ToolUsageFinishedEvent, ToolUsageErrorEvent,
    )
    _CREWAI_AVAILABLE = True
except ImportError:  # pragma: no cover: exercised only without crewai installed
    _EVENT_TYPES = ()
    _CREWAI_AVAILABLE = False
# CrewAI's own coworker tools. The started event uses the display name, the
# finished event the snake_case one, so both are matched after normalising.
_DELEGATION_TOOLS = {"delegate_work_to_coworker", "ask_question_to_coworker"}

_active: contextvars.ContextVar[list | None] = contextvars.ContextVar("coriqo_crewai_events", default=None)
_install_lock = threading.Lock()
_installed = False


def _collect(source: Any, event: Any) -> None:
    events = _active.get()
    if events is not None:
        events.append(event)


def _install() -> None:
    """Registers one listener per event type, once per process. It only appends
    to the list of the run active in the emitting context, so it costs nothing
    outside a run."""
    global _installed
    with _install_lock:
        if _installed:
            return
        for event_type in _EVENT_TYPES:
            crewai_event_bus.on(event_type)(_collect)
        _installed = True


def _norm(tool_name: Any) -> str:
    return "_".join(str(tool_name or "").lower().split())


def _args(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    return raw


def _coworker(event: Any) -> str | None:
    args = _args(getattr(event, "tool_args", None))
    if isinstance(args, dict):
        name = args.get("coworker") or args.get("co_worker")
        return " ".join(str(name).split()).lower() if name else None
    return None


class _Builder:
    """Replays a run's events, in emission order, into a RunTree."""

    def __init__(self, tree: _delegation.RunTree) -> None:
        self.tree = tree
        self.active: dict[str, list[_delegation.Step]] = {}  # role -> steps it is executing (nested)
        self.pending: dict[str, list[dict]] = {}  # role -> tool calls not yet finished
        self.delegations: list[tuple[str, _delegation.Step]] = []  # (coworker, delegating step)

    def _current(self, role: str | None) -> _delegation.Step:
        stack = self.active.get(role or "")
        return stack[-1] if stack else self.tree.root

    def feed(self, event: Any) -> None:
        kind = type(event).__name__
        root = self.tree.root
        if kind == "CrewKickoffStartedEvent":
            if getattr(event, "crew_name", None):
                root.name = f"CrewAI run: {event.crew_name}"
        elif kind == "CrewKickoffCompletedEvent":
            root.tokens += int(getattr(event, "total_tokens", 0) or 0)
            out = getattr(event, "output", None)
            root.output = str(getattr(out, "raw", None) or out) if out is not None else root.output
        elif kind == "AgentExecutionStartedEvent":
            self._agent_started(event)
        elif kind in ("AgentExecutionCompletedEvent", "AgentExecutionErrorEvent"):
            role = getattr(getattr(event, "agent", None), "role", None)
            stack = self.active.get(role or "")
            if stack:
                step = stack.pop()
                if step.name == role:  # a folded agent's answer is not its host's answer
                    step.ended = time.monotonic()
                    if kind == "AgentExecutionErrorEvent":
                        step.error = str(event.error)
                    else:
                        step.output = str(event.output)
        elif kind == "ToolUsageStartedEvent":
            self._tool_started(event)
        elif kind in ("ToolUsageFinishedEvent", "ToolUsageErrorEvent"):
            self._tool_done(event, kind == "ToolUsageErrorEvent")

    def _agent_started(self, event: Any) -> None:
        agent = getattr(event, "agent", None)
        role = getattr(agent, "role", None) or "unknown agent"
        key = " ".join(role.split()).lower()
        parent = self.tree.root
        for i in range(len(self.delegations) - 1, -1, -1):
            if self.delegations[i][0] == key:
                parent = self.delegations.pop(i)[1]
                break
        tools = getattr(event, "tools", None)
        scope = [str(getattr(t, "name", t)) for t in tools] if tools is not None else None
        step = self.tree.step_for(role, parent=parent, scope=scope)
        if step.name == role:
            llm = getattr(agent, "llm", None)
            model = getattr(llm, "model", None)
            if model:
                step.model = str(model)
                step.provider = getattr(llm, "provider", None) or step.provider
        self.active.setdefault(role, []).append(step)

    def _tool_started(self, event: Any) -> None:
        role = getattr(event, "agent_role", None)
        step = self._current(role)
        name = getattr(event, "tool_name", None) or "unknown_tool"
        delegate_to = _coworker(event) if _norm(name) in _DELEGATION_TOOLS else None
        if delegate_to:
            self.delegations.append((delegate_to, step))
        self.pending.setdefault(role or "", []).append(
            {"step": step, "tool": str(name), "args": _args(event.tool_args), "delegate_to": delegate_to})

    def _tool_done(self, event: Any, failed: bool) -> None:
        role = getattr(event, "agent_role", None)
        queue = self.pending.get(role or "") or []
        name = _norm(getattr(event, "tool_name", None))
        match = next((c for c in reversed(queue) if _norm(c["tool"]) == name), queue[-1] if queue else None)
        if match is None:
            return
        queue.remove(match)
        result = None if failed else getattr(event, "output", None)
        step: _delegation.Step = match["step"]
        delegate_to = match["delegate_to"]
        child = self._mapped(delegate_to) if delegate_to else None
        if child is not None and child.edges and not failed:
            self.tree.handoff_result(child, result)
            return
        extra = {"error": str(event.error)} if failed else {}
        if role and step.name != role:
            extra["agent"] = role
        step.add_call(match["tool"], args=match["args"], result=result, **extra)

    def _mapped(self, key: str) -> _delegation.Step | None:
        """The step of the mapped agent whose role, normalised, is `key`."""
        return next((s for role, s in self.tree.by_name.items()
                     if " ".join(role.split()).lower() == key), None)


class CoriqoCrewRecorder:
    def __init__(self, client: CoriqoAgentClient, agent_id: str, *,
                 agent_ids: dict[str, str] | None = None,
                 scopes: dict[str, list[str]] | None = None,
                 subject_type: str | None = None,
                 flush_timeout: float = 30.0):
        if not _CREWAI_AVAILABLE:
            raise ImportError("CoriqoCrewRecorder requires CrewAI: pip install crewai")
        self._client = client
        self._agent_id = agent_id
        self._agent_ids = dict(agent_ids or {})
        self._scopes = dict(scopes or {})
        self._subject_type = subject_type
        self._flush_timeout = flush_timeout
        _install()

    @contextlib.contextmanager
    def run(self) -> Iterator[None]:
        events: list = []
        token = _active.set(events)
        error: BaseException | None = None
        try:
            yield
        except BaseException as exc:
            error = exc
            raise
        finally:
            _active.reset(token)
            # Handlers run on CrewAI's thread pool: wait for them before reading the list.
            crewai_event_bus.flush(timeout=self._flush_timeout)
            self._send(list(events), error)

    def kickoff(self, crew: Any, **kwargs: Any) -> Any:
        with self.run():
            return crew.kickoff(**kwargs)

    def _send(self, events: list, error: BaseException | None) -> None:
        tree = _delegation.RunTree(self._agent_id, framework="crewai", label="CrewAI run",
                                   agent_ids=self._agent_ids, scopes=self._scopes)
        builder = _Builder(tree)
        for event in sorted(events, key=lambda e: getattr(e, "emission_sequence", None) or 0):
            builder.feed(event)
        if error is not None:
            tree.root.error = str(error) or type(error).__name__
        # send() raises only AgentSuspendedError. If the crew itself raised, the
        # suspension still wins: it carries the crew's exception as __context__.
        _delegation.send(self._client, tree, subject_type=self._subject_type)
