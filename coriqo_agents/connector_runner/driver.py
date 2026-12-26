"""The driver interface: what the runner needs from any connector backend."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterator, Optional

from .messages import Catalog, ConnectionStatus, Message, Spec


class Driver(ABC):
    """One connector backend. All four calls are synchronous; `read` streams."""

    @abstractmethod
    def spec(self) -> Spec: ...

    @abstractmethod
    def check(self, config: dict[str, Any]) -> ConnectionStatus: ...

    @abstractmethod
    def discover(self, config: dict[str, Any]) -> Catalog: ...

    @abstractmethod
    def read(
        self,
        config: dict[str, Any],
        catalog: dict[str, Any],
        state: Optional[list[dict[str, Any]]] = None,
    ) -> Iterator[Message]:
        """Yield Record, State, TraceError and Log as the connector emits them.

        `catalog` is a configured catalog (see `configured_catalog`); `state` is
        the list of inner state objects from `StateStore.load_list`.

        Records are yielded as they arrive. State messages are yielded only after
        the run ends cleanly, so saving each State is safe: if the run raises
        (timeout, dropped oversized line, failure) no State is delivered.
        """


def configured_catalog(
    catalog: Catalog,
    streams: list[str],
    mode: str = "incremental",
    cursor_field: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Build the catalog `read` takes from a discovered one (the shape the spike used).

    A stream that does not support `mode` falls back to full refresh. The cursor
    defaults to the stream's own default cursor field.
    """
    out = []
    for name in streams:
        stream = catalog.stream(name)
        if stream is None:
            raise KeyError(f"The source does not list a table named {name}.")
        use = mode if mode in stream.get("supported_sync_modes", []) else "full_refresh"
        cursor = cursor_field or stream.get("default_cursor_field") or []
        out.append({
            "stream": stream,
            "sync_mode": use,
            "destination_sync_mode": "append",
            "cursor_field": list(cursor) if use == "incremental" else [],
            "primary_key": stream.get("source_defined_primary_key") or [],
        })
    return {"streams": out}
