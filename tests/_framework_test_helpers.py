"""Shared by the framework handler suites: a client that records instead of
sending, and an importorskip that turns into a failure under
`make test-sdk-frameworks`."""
from __future__ import annotations

import os

import pytest

from coriqo_agents.client import CoriqoAgentClient

_REQUIRE = os.environ.get("CORIQO_REQUIRE_FRAMEWORKS") == "1"


def need(module: str):
    """importorskip, except under `make test-sdk-frameworks`, where a missing
    framework is a failure: a suite that skips everything tests nothing."""
    if _REQUIRE:
        return __import__(module, fromlist=["_"])
    return pytest.importorskip(module)


class FakeClient(CoriqoAgentClient):
    """Records what would have been sent. `fail` makes record_trace raise;
    `refuse` maps an agent id to the error start_trajectory raises when it is
    opened with a delegation link; `fail_open` makes every start_trajectory raise."""

    def __init__(self, fail: Exception | None = None, *, refuse: dict | None = None,
                 fail_open: Exception | None = None):  # no HTTP client needed
        self.calls: list[tuple[str, dict]] = []
        self.runs: list[dict] = []
        self.closed: list[tuple[str, str, str | None]] = []
        self.fail = fail
        self.refuse = refuse or {}
        self.fail_open = fail_open

    def record_trace(self, agent_id, **kwargs):
        if self.fail:
            raise self.fail
        self.calls.append((agent_id, kwargs))
        return {}

    def start_trajectory(self, agent_id, **kwargs):
        if self.fail_open:
            raise self.fail_open
        linked = kwargs.get("delegated_from_trajectory_id") or kwargs.get("parent_trajectory_id")
        if linked and agent_id in self.refuse:
            raise self.refuse[agent_id]
        run = {"trajectory_id": f"run-{len(self.runs) + 1}", "agent_id": agent_id, **kwargs}
        self.runs.append(run)
        return run

    def complete_trajectory(self, agent_id, trajectory_id, **kwargs):
        self.closed.append((agent_id, trajectory_id, None))
        return {}

    def fail_trajectory(self, agent_id, trajectory_id, *, reason):
        self.closed.append((agent_id, trajectory_id, reason))
        return {}

    # Lookups for assertions.
    def trace_of(self, agent_id: str) -> dict:
        [kw] = [kw for a, kw in self.calls if a == agent_id]
        return kw

    def run_of(self, agent_id: str) -> dict:
        [run] = [r for r in self.runs if r["agent_id"] == agent_id]
        return run
