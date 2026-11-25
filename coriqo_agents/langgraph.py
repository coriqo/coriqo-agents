"""Optional LangGraph integration: a multi-agent graph run as linked Coriqo runs.

Importing `coriqo_agents` never requires LangGraph; this submodule needs
langchain-core (LangGraph reports through LangChain callbacks) and only raises
if you actually import it. Install with:

    pip install coriqo-agents[langgraph]

Pass the handler in the graph run's config:

    handler = CoriqoGraphCallbackHandler(
        client, agent_id="loan-desk",
        agent_ids={"triage": "triage-agent", "underwriter": "underwriting-agent"},
        scopes={"underwriter": ["get_credit_score", "set_limit"]},
    )
    graph.invoke({"messages": [...]}, config={"callbacks": [handler]})

What one top-level graph run records:

- the run itself, under `agent_id`, as the root run;
- each node named in `agent_ids` as a run of its own Coriqo agent, delegated
  from the agent node that ran just before it (or from the root run when it
  is the first). A node that runs again later adds to its first run. Nodes
  not in `agent_ids` (routers, tool nodes) do not change who handed work to
  whom, and their tool calls land on the agent node they run inside, or on
  the root run;
- the hand-off as a `handoff:<node>` tool call on the delegating run, with
  the scope granted: the tool names you list in `scopes` for that node, or
  "not stated" (LangGraph has no notion of a node's granted tools);
- per run, the tool calls (args and results hashed locally), the model that
  answered as `runtime`, tokens, latency, and the node's last output.

See `coriqo_agents._delegation` for how the tree is sent and what happens
when Coriqo refuses a hand-off or is unreachable. A suspended agent makes
`invoke` raise `AgentSuspendedError` once the graph has finished; that run has
already acted. To stop a suspended agent before it acts, check
`client.get_agent(agent_id)` first.

Verified against langgraph 1.2.16 with langchain-core 1.6.12.
"""
from __future__ import annotations

import time
from typing import Any
from uuid import UUID

from . import _delegation
from .client import CoriqoAgentClient
from .langchain import CoriqoCallbackHandler


def _node_name(kwargs: dict) -> str | None:
    """The node name when this chain run is a LangGraph node, else None."""
    meta = kwargs.get("metadata") or {}
    node = meta.get("langgraph_node")
    tags = kwargs.get("tags") or []
    if node and kwargs.get("name") == node and any(str(t).startswith("graph:step:") for t in tags):
        return str(node)
    return None


class _Graph:
    __slots__ = ("tree", "last")

    def __init__(self, tree: _delegation.RunTree) -> None:
        self.tree = tree
        self.last = tree.root  # the agent step that most recently finished a node


class CoriqoGraphCallbackHandler(CoriqoCallbackHandler):
    def __init__(self, client: CoriqoAgentClient, agent_id: str, *,
                 agent_ids: dict[str, str] | None = None,
                 scopes: dict[str, list[str]] | None = None,
                 subject_type: str | None = None):
        super().__init__(client, agent_id, subject_type=subject_type)
        self._agent_map = dict(agent_ids or {})
        self._scopes = dict(scopes or {})
        self._graphs: dict[UUID, _Graph] = {}
        self._owner: dict[UUID, tuple[UUID, _delegation.Step]] = {}  # run id -> (graph run id, step)
        self._node_runs: dict[UUID, _delegation.Step] = {}  # node run id -> the step it ran as

    # The LangChain handler's tool and model callbacks find their record through these two.
    def _enter(self, run_id: UUID, parent_run_id: UUID | None) -> _delegation.Step:
        with self._lock:
            if parent_run_id is not None and parent_run_id in self._owner:
                self._owner[run_id] = self._owner[parent_run_id]
            elif run_id not in self._owner:
                graph = _Graph(_delegation.RunTree(
                    self._agent_id, framework="langgraph", label="LangGraph run",
                    agent_ids=self._agent_map, scopes=self._scopes))
                self._graphs[run_id] = graph
                self._owner[run_id] = (run_id, graph.tree.root)
            return self._owner[run_id][1]

    def _find(self, run_id: UUID) -> _delegation.Step | None:
        with self._lock:
            owned = self._owner.get(run_id)
            return owned[1] if owned else None

    def on_chain_start(self, serialized: dict, inputs: Any, *, run_id: UUID,
                       parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        enclosing = self._enter(run_id, parent_run_id)
        node = _node_name(kwargs)
        if parent_run_id is None:
            name = kwargs.get("name") or (serialized or {}).get("name")
            if name and name != "LangGraph":
                enclosing.name = f"LangGraph run: {name}"
            return
        if node is None:
            return
        with self._lock:
            graph_id, _ = self._owner[run_id]
            graph = self._graphs[graph_id]
            # Inside an agent node, a mapped node was handed work by that agent;
            # at the top level, by the agent node that finished last.
            parent = enclosing if enclosing is not graph.tree.root else graph.last
            step = graph.tree.step_for(node, parent=parent)
            self._owner[run_id] = (graph_id, step)
            self._node_runs[run_id] = step

    def _node_done(self, run_id: UUID, *, output: str | None = None, error: str | None = None) -> None:
        with self._lock:
            step = self._node_runs.pop(run_id, None)
            if step is None:
                return
            graph = self._graphs.get(self._owner[run_id][0])
            if step.name in self._agent_map and graph is not None:
                graph.last = step
                step.ended = time.monotonic()
                if output is not None:
                    step.output = output
                if error is not None:
                    step.error = error

    def on_chain_end(self, outputs: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        if parent_run_id is None:
            self._finish(run_id, output=str(outputs))
        else:
            self._node_done(run_id, output=str(outputs))

    def on_chain_error(self, error: BaseException, *, run_id: UUID,
                       parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        if parent_run_id is None:
            self._finish(run_id, output=None, error=str(error))
        else:
            self._node_done(run_id, error=str(error))

    def _finish(self, run_id: UUID, *, output: str | None, error: str | None = None) -> None:
        with self._lock:
            graph = self._graphs.pop(run_id, None)
            for child in [k for k, v in self._owner.items() if v[0] == run_id]:
                del self._owner[child]
                self._node_runs.pop(child, None)
        if graph is None:
            return
        root = graph.tree.root
        root.output, root.error = output, error
        # raise_error is set on the base handler: AgentSuspendedError reaches invoke().
        _delegation.send(self._client, graph.tree, subject_type=self._subject_type)

