"""Coriqo agent SDK: report AI agent decisions to Coriqo and check mandates.

Stability (semantic versioning from 1.0.0):

* Stable: every name in ``__all__``, the ``coriqo-agents`` and
  ``verify-assurance-package`` commands with their exit codes, and the request
  format sent to the Coriqo API. A breaking change to these needs a new major
  version and a deprecation warning for at least one minor version first.
* Stable, tied to the framework's own versions: the handlers in
  ``coriqo_agents.langchain``, ``.openai_agents``, ``.langgraph``, ``.crewai``
  and ``.autogen``. The supported framework range is the one in the matching
  extra in ``pyproject.toml``.
* Experimental, may change in a minor version: the Python API of
  ``coriqo_agents.runner`` (use its command line, which is stable) and its
  engine adapters. The document formats in ``coriqo_agents.openformat`` carry
  their own ``format_version`` and change only by publishing a new one.

Anything with a leading underscore is private.
"""
from importlib.metadata import PackageNotFoundError as _NotFound
from importlib.metadata import version as _version

try:
    __version__ = _version("coriqo-agents")
except _NotFound:  # running from a source checkout that was never installed
    __version__ = "0+unknown"

from .buffer import buffer_path, read_buffered_traces
from .client import (
    OUTCOMES,
    AgentSuspendedError,
    CoriqoAgentClient,
    CoriqoAPIError,
    external_ref,
    hash_subject_ref,
)
from .decorator import track_decision
from .evals import METRIC_DIRECTIONS, eval_metric, hash_eval_artifact
from .hashing import hash_value
from .session_context import (
    SessionContext,
    child_session,
    current_session,
    extract,
    extract_meta,
    inject,
    inject_meta,
    start_session,
    use_session,
)
from .webhook import handle_webhook

__all__ = [
    "__version__",
    "CoriqoAgentClient", "CoriqoAPIError", "AgentSuspendedError", "hash_value",
    "track_decision", "handle_webhook", "external_ref", "hash_subject_ref", "OUTCOMES",
    "eval_metric", "hash_eval_artifact", "METRIC_DIRECTIONS",
    "buffer_path", "read_buffered_traces",
    "SessionContext", "start_session", "child_session", "current_session", "use_session",
    "inject", "inject_meta", "extract", "extract_meta",
]
