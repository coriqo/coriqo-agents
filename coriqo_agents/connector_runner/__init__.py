"""Connector runner: the client-side driver (phase 1) and the program that polls Coriqo (phase 2).

The driver runs a source connector on this machine and returns typed results. `serve`, `worker`,
`link` and `settings` are the runner program: poll, claim, signed batches and result. Run it with
`python -m coriqo_agents.connector_runner serve --settings runner.json`; see
`docs/internal/connector-runner-driver.md`.
"""
from .docker_driver import AirbyteDockerDriver, parse_image
from .dlt_driver import DltDriver
from .driver import Driver, configured_catalog
from .errors import (
    ConnectorError, ConnectorFailed, ConnectorOutputTooLarge, ConnectorTimeout, ImageRefused, ProtocolError,
)
from .messages import Catalog, Cause, ConnectionStatus, Log, Record, RunInfo, Spec, State, TraceError
from .redact import Redactor, secret_field_names, secret_values
from .rowhash import canonical_json, row_hash
from .state import PrimaryKeyDeduper, StateStore

__all__ = [
    "AirbyteDockerDriver", "Catalog", "Cause", "ConnectionStatus", "ConnectorError", "ConnectorFailed",
    "ConnectorOutputTooLarge", "ConnectorTimeout", "DltDriver", "Driver", "ImageRefused", "Log",
    "PrimaryKeyDeduper", "ProtocolError", "Record", "Redactor", "RunInfo", "Spec", "State", "StateStore",
    "TraceError", "canonical_json", "configured_catalog", "parse_image", "row_hash",
    "secret_field_names", "secret_values",
]
