"""What each people check needs, in the same entry shape as `validator_catalogue.CATALOGUE`.

The people checks are a separate list from the 49 agent checks: they test people
(who left, who trained), not an agent's behaviour, and read one input, the people
snapshot. `validator_catalogue` merges these entries into the capability report,
so the campaign Machine runs tab names what a people check needs the same way it
does for an agent check. `tests/test_people_checks.py` pins each entry to behaviour.

`file` is the snapshot a CSV folder or JSON file becomes: `people_snapshot.json`,
or the CSV exports in a `people` folder. `path` names `collection[].field`.
"""
from __future__ import annotations

from typing import Any

SNAPSHOT_FILE = "people_snapshot.json"
PEOPLE = "people"
INC = "INCONCLUSIVE"


def _need(path: str, holds: str, example: Any, if_missing: str = INC) -> dict[str, Any]:
    return {"file": SNAPSHOT_FILE, "path": path, "holds": holds, "example": example, "if_missing": if_missing}


PEOPLE_CATALOGUE: list[dict[str, Any]] = [
    {
        "id": "people.joiner_leaver", "name": "Joiners and leavers", "family": PEOPLE,
        "tests": "Access is removed within the leaver window after someone leaves, and given only after they start.",
        "needs": [
            _need("as_of", "the day the exports describe", "2026-11-12"),
            _need("people[].email", "each person's work email", "ada.okafor@example.test"),
            _need("people[].start_date", "each person's first day", "2026-03-02"),
            _need("people[].end_date", "each person's last day, empty while they are employed", "2026-10-30"),
            _need("access_grants[].email", "the person holding each access", "ada.okafor@example.test"),
            _need("access_grants[].system", "the system each access is to", "ledger"),
            _need("access_grants[].granted_at", "the day each access was given", "2026-03-02"),
            _need("access_grants[].revoked_at", "the day each access was removed, empty while it is active", "2026-10-31"),
        ],
        "from_trace_alone": False,
        "parameters": {"leaver_window_days": "days allowed to remove access after the last day (default 1)",
                       "access_before_start_days": "days of access allowed before the start date (default 0)"},
    },
    {
        "id": "people.training_completion", "name": "Security awareness training", "family": PEOPLE,
        "tests": "Required training is completed by its due date, and the share of people who did meets the threshold.",
        "needs": [
            _need("as_of", "the day the exports describe", "2026-11-12"),
            _need("people[].email", "each person's work email", "ada.okafor@example.test"),
            _need("training[].email", "who each course was assigned to", "ada.okafor@example.test"),
            _need("training[].course", "the course name", "Security awareness 2026"),
            _need("training[].due_at", "the day each course must be completed by", "2026-06-30"),
            _need("training[].completed_at", "the day it was completed, empty while it is not", "2026-06-12"),
        ],
        "from_trace_alone": False,
        "parameters": {"completion_threshold_percent": "share of required courses completed on time (default 100)",
                       "required_courses": "course names that count (default every course in the records)",
                       "new_joiner_grace_days": "days after starting before a missing course counts (default 30)"},
    },
]

NOT_BUILT = {
    "pii.scan": "The spec names it (sample documents, zero unmasked personal data) but does not say which "
                "document types, which patterns or how a hit is counted. Not built until that is decided.",
}
