"""Errors the driver raises. Every message is scrubbed and readable."""
from __future__ import annotations

from typing import Optional

from .messages import Cause


class ConnectorError(Exception):
    """Base class. `cause` carries the plain-sentence explanation when there is one."""

    def __init__(self, message: str, cause: Optional[Cause] = None):
        super().__init__(message)
        self.cause = cause


class ImageRefused(ConnectorError):
    """The image reference is not pinned by digest, or the pulled image differs."""


class ConnectorTimeout(ConnectorError):
    """The run hit its wall-clock limit and the container was killed."""


class ConnectorFailed(ConnectorError):
    """The container exited non-zero."""

    def __init__(self, message: str, exit_code: int, cause: Optional[Cause] = None):
        super().__init__(message, cause)
        self.exit_code = exit_code


class ConnectorOutputTooLarge(ConnectorError):
    """A protocol line was over the size limit and was dropped; the run is incomplete."""


class ProtocolError(ConnectorError):
    """The connector exited cleanly but did not send the message that was asked for."""
