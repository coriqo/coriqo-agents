"""Fallback driver for sources with no usable Airbyte image. Not built.

Phase 7 of `Internal_doc/connector_runner_spec.md`. It exists so the
interface has a second implementation named, and so a caller that picks it gets
a clear sentence instead of an AttributeError.

What a real `DltDriver` must satisfy (the `Driver` contract in `driver.py`):

- `spec()` returns a `Spec` whose `connection_specification` lists the fields,
  marking secrets with `airbyte_secret` so redaction works the same way.
- `check(config)` returns a `ConnectionStatus` and never raises for a bad
  credential: a failed login is `ok=False` with a readable `Cause`.
- `discover(config)` returns a `Catalog` of streams with `name`, `namespace`,
  `supported_sync_modes` and `source_defined_primary_key`.
- `read(config, catalog, state)` yields `Record`, `State` (inner state per
  stream) and `Log`/`TraceError`, streaming, never holding a whole table.
- Rows must hash with `rowhash.row_hash` unchanged, and no text may carry a
  config secret.
"""
from __future__ import annotations

from typing import Any, Iterator, Optional

from .driver import Driver
from .messages import Catalog, ConnectionStatus, Message, Spec

_MESSAGE = (
    "The dlt fallback driver is not built yet. Use the Airbyte driver with a pinned "
    "image, or leave this source on the hosted connector runtime."
)


class DltDriver(Driver):
    def spec(self) -> Spec:
        raise NotImplementedError(_MESSAGE)

    def check(self, config: dict[str, Any]) -> ConnectionStatus:
        raise NotImplementedError(_MESSAGE)

    def discover(self, config: dict[str, Any]) -> Catalog:
        raise NotImplementedError(_MESSAGE)

    def read(self, config: dict[str, Any], catalog: dict[str, Any],
             state: Optional[list[dict[str, Any]]] = None) -> Iterator[Message]:
        raise NotImplementedError(_MESSAGE)
