"""Turn a SQLSTATE, a connector error or an exit code into a plain sentence with the fix.

Worded for a small security or GRC team with no one to call: say what failed,
name the host and port, say what to change. No SQLSTATE or snake_case code in
the sentence; the code travels separately in `Cause.code` for logs.

What the spike showed (airbyte/source-postgres 3.8.7): `check` exits 0 with a
FAILED status; a wrong password is 28P01; an unresolvable host, a refused port,
a timeout and a blocked address all arrive as the same 08001, so the sentence
says so rather than guessing which.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Optional

from .messages import Cause

_STATE_CODE = re.compile(r"State code:\s*([0-9A-Z]{5})")
_USER = re.compile(r'for user "([^"]+)"')
_STREAM_MISSING = re.compile(r"Stream '([^']+)' not found or not accessible")


def _where(config: Mapping[str, Any] | None) -> str:
    cfg = config or {}
    host, port = cfg.get("host"), cfg.get("port")
    if host and port:
        return f"{host} on port {port}"
    if host:
        return str(host)
    return "the database host"


def explain_sqlstate(code: str, text: str = "", config: Mapping[str, Any] | None = None) -> Optional[Cause]:
    where = _where(config)
    if code == "28P01":
        m = _USER.search(text)
        who = f"the user {m.group(1)}" if m else "this user"
        return Cause(
            f"{where} rejected the password for {who}.",
            "Check the password and user name in the connection settings; if unsure, reset the password in the database and enter the new one.",
            code,
        )
    if code in ("28000", "28001"):
        return Cause(
            f"{where} refused this user or this machine's address.",
            "Ask the database administrator to allow this user from the runner machine's address, then test again.",
            code,
        )
    if code in ("08001", "08006", "08004"):
        return Cause(
            f"Could not open a connection to {where}. The database reports one error for a wrong host name, a refused connection, a timeout and a blocked port, so the cause is not known.",
            "Check the host name and port are correct, the database is running and accepts connections, and the firewall or allow list lets this machine reach it.",
            code,
        )
    if code == "3D000":
        return Cause(
            f"{where} has no database with the name entered.",
            "Check the database name in the connection settings.",
            code,
        )
    if code == "42501":
        return Cause(
            "The user is not allowed to read a table the check needs.",
            "Grant the user SELECT on the schema and tables to be read. Read-only access is enough and is the least privilege to give.",
            code,
        )
    if code == "42P01":
        return Cause(
            "A table the check needs does not exist, or the user cannot see it.",
            "Check the table and schema names; if they are right, grant the user SELECT on the table.",
            code,
        )
    if code == "53300":
        return Cause(
            f"{where} has no free connections.",
            "Wait and test again, or ask the database administrator to raise the connection limit.",
            code,
        )
    return None


def explain_text(text: str, config: Mapping[str, Any] | None = None, failure_type: str = "") -> Optional[Cause]:
    """The cause for an error message: SQLSTATE first, then known connector wording."""
    m = _STATE_CODE.search(text)
    if m:
        cause = explain_sqlstate(m.group(1), text, config)
        if cause:
            return cause
    m = _STREAM_MISSING.search(text)
    if m:
        name = m.group(1)
        return Cause(
            f"The table {name} does not exist, or the user cannot read it.",
            "Check the table name; if it is right, grant the user SELECT on it. Then refresh the list of tables so removed ones drop out of the selection.",
            "missing_stream",
        )
    if failure_type == "config_error":
        return Cause(
            "The connector rejected the connection settings.",
            "Check each field in the connection settings against the source system, then test again.",
            "config_error",
        )
    return None


def explain_exit_code(code: int, memory: str = "") -> Cause:
    if code == 137:
        limit = f" ({memory})" if memory else ""
        return Cause(
            f"The connector was stopped, most likely because it used more memory than its limit{limit}.",
            "Raise the memory limit for this source or read fewer tables per run.",
            "137",
        )
    if code in (125, 126, 127):
        return Cause(
            "Docker could not start the connector.",
            "Check that Docker is running, the user running the runner may use it, and the image is present.",
            str(code),
        )
    return Cause(
        f"The connector stopped with exit code {code} and sent no explanation.",
        "Run the test again; if it repeats, check the connection settings and that the source system is reachable.",
        str(code),
    )
