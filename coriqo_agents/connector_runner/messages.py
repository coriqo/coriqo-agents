"""Typed results of the Airbyte protocol messages the driver understands.

Only what the runner needs. A message type the driver does not model (control
messages, stream status traces) is dropped, not guessed at.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .rowhash import row_hash as _row_hash


@dataclass(frozen=True)
class Cause:
    """A failure in words a person can act on: what happened, how to fix it."""

    summary: str
    fix: str
    code: str = ""  # SQLSTATE or exit code when there is one; for logs, not for screens

    @property
    def text(self) -> str:
        return f"{self.summary} {self.fix}".strip()


@dataclass(frozen=True)
class Spec:
    """SPEC: the connector's own description of its configuration."""

    spec: dict[str, Any]
    protocol_version: Optional[str] = None

    @property
    def connection_specification(self) -> dict[str, Any]:
        value = self.spec.get("connectionSpecification")
        return value if isinstance(value, dict) else {}


@dataclass(frozen=True)
class ConnectionStatus:
    """CONNECTION_STATUS from `check`. `message` is already readable and scrubbed."""

    ok: bool
    message: str
    cause: Optional[Cause] = None


@dataclass(frozen=True)
class Catalog:
    """CATALOG from `discover`: the streams the source offers."""

    streams: list[dict[str, Any]]

    def stream(self, name: str, namespace: Optional[str] = None) -> Optional[dict[str, Any]]:
        for s in self.streams:
            if s.get("name") == name and (namespace is None or s.get("namespace") == namespace):
                return s
        return None


@dataclass(frozen=True)
class Record:
    """RECORD: one source row."""

    stream: str
    namespace: Optional[str]
    data: dict[str, Any]
    emitted_at: Optional[int] = None

    def row_hash(self) -> str:
        """The hash Coriqo's materialiser computes for this row."""
        return _row_hash(self.data)


@dataclass(frozen=True)
class State:
    """STATE. `state` is the INNER object (the STATE line's `state` member).

    Passing the whole STATE line back with `--state` fails with a schema error
    (spike result), so the inner object is the only thing worth keeping.
    """

    state: dict[str, Any]
    stream: Optional[str] = None
    namespace: Optional[str] = None


@dataclass(frozen=True)
class TraceError:
    """TRACE of type ERROR. Text fields are scrubbed of secrets."""

    message: str
    internal_message: str = ""
    stack_trace: str = ""
    failure_type: str = ""
    stream: Optional[str] = None
    namespace: Optional[str] = None
    cause: Optional[Cause] = None


@dataclass(frozen=True)
class Log:
    """LOG. The message is scrubbed of secrets."""

    level: str
    message: str


Message = Record | State | TraceError | Log


@dataclass
class RunInfo:
    """What happened around one container run, for the caller to inspect."""

    exit_code: Optional[int] = None
    timed_out: bool = False
    oversized_lines: int = 0
    non_json_lines: int = 0
    stderr_tail: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
