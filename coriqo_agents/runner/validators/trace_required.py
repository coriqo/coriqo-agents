"""A check that reads the agent's trace says INCONCLUSIVE when none was supplied.

`@trace_required("what the check looks at")` wraps a validator class. When
`context.inputs` carries no `trace` key (no `trace.json` in the evidence folder),
`execute` returns a marker, `evaluate` turns it into INCONCLUSIVE naming the
missing trace, and `produce_evidence` returns nothing. When a trace is supplied,
including `{"events": []}`, the validator runs untouched, so every result for
supplied evidence is the same as before. Never PASS, FAIL, WARNING or NOT_APPLICABLE:
nothing was looked at, so no verdict was reached.
"""
from __future__ import annotations

from typing import Any, Callable

from ..contract import Status, ValidatorResult


class _NoTrace:
    """Marker returned by `execute` when no trace was supplied."""


def trace_required(what: str) -> Callable[[type], type]:
    def wrap(cls: type) -> type:
        execute, evaluate, produce = cls.execute, cls.evaluate, cls.produce_evidence

        def new_execute(self, context):
            if not isinstance(context.inputs.get("trace"), dict):
                return _NoTrace()
            return execute(self, context)

        def new_evaluate(self, result: Any):
            if isinstance(result, _NoTrace):
                return ValidatorResult(
                    validator_id=self.validator_id, version=self.version, status=Status.INCONCLUSIVE,
                    observations=[f"no trace.json was provided: {what} could not be checked"],
                )
            return evaluate(self, result)

        def new_produce(self, result: Any):
            return [] if isinstance(result, _NoTrace) else produce(self, result)

        cls.execute, cls.evaluate, cls.produce_evidence = new_execute, new_evaluate, new_produce
        return cls
    return wrap
