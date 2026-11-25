"""The one error a reader raises."""
from __future__ import annotations

MAX_ERRORS = 20


class SnapshotReadError(Exception):
    """The source could not become a valid snapshot. `problems` has one sentence each."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        shown = problems[:MAX_ERRORS]
        extra = f"\n...and {len(problems) - MAX_ERRORS} more" if len(problems) > MAX_ERRORS else ""
        super().__init__("\n".join(shown) + extra)
