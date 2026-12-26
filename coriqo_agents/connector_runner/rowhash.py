"""The row hash, exactly as Coriqo's materialiser computes it.

Mirror of `api/domains/evidence_connect/hashing.py` (`canonical_json`,
`sha256_hex`) as used by `materialiser._stage_batch`: drop every key starting
with `_airbyte_` at every depth, serialise with sorted keys, no whitespace and
non-ASCII left as itself, then lower-case hex sha256 of the UTF-8 bytes.

The runner and Coriqo must never disagree on a hash. `tests/
test_connector_runner_rowhash.py` pins vectors produced by the real API code;
change this file and the API together, or not at all.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

AIRBYTE_KEY_PREFIX = "_airbyte_"


def _strip(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _strip(v) for k, v in value.items()
            if not (isinstance(k, str) and k.startswith(AIRBYTE_KEY_PREFIX))
        }
    if isinstance(value, list):
        return [_strip(v) for v in value]
    return value


def canonical_json(data: dict) -> str:
    return json.dumps(_strip(data), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def row_hash(data: dict) -> str:
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()
