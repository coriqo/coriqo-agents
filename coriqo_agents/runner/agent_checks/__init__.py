"""Agent checks for control workflows (CW-5): PII redaction, system prompt boundary and the tool-call gate, as task
adapters on the customer's runner. Listed apart from the 49 agent checks."""
from .catalogue import AGENT_CHECK_CATALOGUE
from .checks import AGENT_CHECK_REGISTRY, PARAMS_KEY

__all__ = ["AGENT_CHECK_CATALOGUE", "AGENT_CHECK_REGISTRY", "PARAMS_KEY"]
