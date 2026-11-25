"""Optional AutoGen (agentchat) integration: a team run as linked Coriqo runs.

Importing `coriqo_agents` never requires AutoGen; this submodule does, and only
raises if you actually import it. Install with:

    pip install coriqo-agents[autogen]

Run the team through the recorder:

    from coriqo_agents.autogen import CoriqoTeamRecorder

    recorder = CoriqoTeamRecorder(client, agent_id="loan-desk",
                                  agent_ids={"underwriter": "underwriting-agent"},
                                  scopes={"underwriter": ["get_credit_score"]})
    result = await recorder.run(team, task="Set a limit for applicant a-1")

    # or keep streaming to your UI; every message passes through unchanged:
    async for message in recorder.run_stream(team.run_stream(task="...")):
        ...

What one team run records:

- the team run itself, under `agent_id`, as the root run;
- each agent whose name is in `agent_ids` as a run of its own Coriqo agent.
  An agent reached by a `HandoffMessage` (a Swarm hand-off) is delegated from
  the agent that handed off; an agent the team gave the turn to (round-robin,
  selector) is delegated from the team run. Agents not in `agent_ids` are
  folded into the run that handed them work;
- the hand-off as a `handoff:<agent>` tool call on the delegating run, in
  place of AutoGen's own `transfer_to_<agent>` call, with the scope granted:
  the tool names you list in `scopes`, or "not stated" (AutoGen's messages do
  not carry an agent's tools);
- per run, the tool calls (args and results hashed locally, a tool that
  returned an error kept with it), tokens from `models_usage`, latency, and
  the agent's last message. AutoGen's messages do not name the model, so no
  `runtime` is recorded.

Recording happens in your task after the run's last message, so a suspended
agent raises `AgentSuspendedError` from `run()` or from the `async for`. The
team has already acted by then; to stop a suspended agent before it acts,
check `client.get_agent(agent_id)` first. An outage or a refused hand-off
never raises; see `coriqo_agents._delegation`. A run that raised is recorded
as failed and its exception is re-raised.

Verified against autogen-agentchat 0.7.5.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, AsyncIterator

from . import _delegation
from .client import CoriqoAgentClient

try:
    from autogen_agentchat.base import TaskResult
    from autogen_agentchat.messages import (
        BaseChatMessage,
        HandoffMessage,
        ToolCallExecutionEvent,
        ToolCallRequestEvent,
    )
    _AUTOGEN_AVAILABLE = True
except ImportError:  # pragma: no cover: exercised only without autogen-agentchat installed
    _AUTOGEN_AVAILABLE = False

_TASK_SOURCE = "user"  # the source AutoGen gives the task message


def _args(raw: Any) -> Any:
    try:
        return json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return raw


class _Builder:
    def __init__(self, tree: _delegation.RunTree) -> None:
        self.tree = tree
        self.handed: dict[str, _delegation.Step] = {}  # target agent -> step that handed off to it
        self.pending: dict[str, tuple[_delegation.Step, str, Any]] = {}  # call id -> (step, tool, args)
        self.last_text: str | None = None

    def _step(self, source: str) -> _delegation.Step:
        parent = self.handed.pop(source, None) or self.tree.root
        return self.tree.step_for(source, parent=parent)

    def feed(self, message: Any) -> None:
        if isinstance(message, TaskResult):
            return
        source = getattr(message, "source", None)
        if not source or source == _TASK_SOURCE:
            return
        step = self._step(source)
        usage = getattr(message, "models_usage", None)
        if usage is not None:
            step.tokens += int(getattr(usage, "prompt_tokens", 0) or 0) + int(getattr(usage, "completion_tokens", 0) or 0)
        if isinstance(message, ToolCallRequestEvent):
            for call in message.content:
                self.pending[call.id] = (step, call.name, _args(call.arguments))
        elif isinstance(message, ToolCallExecutionEvent):
            for res in message.content:
                owner, name, args = self.pending.pop(res.call_id, (step, res.name, None))
                if res.is_error:
                    owner.add_call(name, args=args, result=None, error=str(res.content))
                else:
                    owner.add_call(name, args=args, result=res.content)
        elif isinstance(message, HandoffMessage):
            self._handoff(step, message.target)
        if isinstance(message, BaseChatMessage):
            text = message.to_text()
            self.last_text = text
            if step.name == source:
                step.output = text
                step.ended = time.monotonic()

    def _handoff(self, step: _delegation.Step, target: str) -> None:
        # AutoGen records the hand-off as a call to its transfer tool; the edge replaces it.
        transfer = f"transfer_to_{target}".lower()
        for i in range(len(step.tool_calls) - 1, -1, -1):
            if str(step.tool_calls[i]["tool"]).lower() == transfer:
                del step.tool_calls[i]
                for n, call in enumerate(step.tool_calls, start=1):
                    call["step"] = n
                break
        self.handed[target] = step


class CoriqoTeamRecorder:
    def __init__(self, client: CoriqoAgentClient, agent_id: str, *,
                 agent_ids: dict[str, str] | None = None,
                 scopes: dict[str, list[str]] | None = None,
                 subject_type: str | None = None):
        if not _AUTOGEN_AVAILABLE:
            raise ImportError("CoriqoTeamRecorder requires AutoGen: pip install autogen-agentchat")
        self._client = client
        self._agent_id = agent_id
        self._agent_ids = dict(agent_ids or {})
        self._scopes = dict(scopes or {})
        self._subject_type = subject_type

    async def run_stream(self, stream: AsyncIterator[Any]) -> AsyncIterator[Any]:
        tree = _delegation.RunTree(self._agent_id, framework="autogen", label="AutoGen run",
                                   agent_ids=self._agent_ids, scopes=self._scopes)
        builder = _Builder(tree)
        try:
            async for message in stream:
                builder.feed(message)
                yield message
        except BaseException as exc:
            tree.root.error = str(exc) or type(exc).__name__
            await self._send(tree)
            raise
        tree.root.output = builder.last_text
        await self._send(tree)

    async def run(self, team: Any, **kwargs: Any) -> Any:
        """`team.run_stream(**kwargs)`, recorded; returns its TaskResult."""
        result = None
        async for message in self.run_stream(team.run_stream(**kwargs)):
            if isinstance(message, TaskResult):
                result = message
        return result

    async def _send(self, tree: _delegation.RunTree) -> None:
        # The client is synchronous: keep its HTTP calls off the event loop.
        await asyncio.to_thread(_delegation.send, self._client, tree, subject_type=self._subject_type)
