"""The runner and Coriqo must never disagree on a row hash.

GOLDEN_VECTORS come from the REAL API code: `materialiser._stage_batch` (which
calls `hashing.canonical_json` and `sha256_hex`) run in the coriqo-api:local
container on 2026-11-27 over these exact JSON texts. Regenerate the same way if
the API's canonical form ever changes, and change `rowhash.py` with it.
"""
from __future__ import annotations

import json

import pytest

from coriqo_agents.connector_runner import Record, canonical_json, row_hash

GOLDEN_VECTORS = [
    ('{"id":1,"name":"Alice","active":true,"score":1.5,"note":null}',
     "5fe87764f9554d3f90795f9dd3f9368fa7d0dd4774c97b6790efa5e97ab29129"),
    ('{"b":2,"a":1,"nested":{"z":[3,2,1],"y":{"_airbyte_extracted_at":5,"k":"v"}},"_airbyte_ab_id":"x"}',
     "55fcb746b5fc2fbe13be9f551faf4b113e07de9823eb265646778949c87f86f7"),
    ('{"name":"Zo\\u00eb \\u2603 caf\\u00e9","q":"say \\"hi\\" \\\\ back\\n\\t\\u0001"}',
     "7e0999b53ba0336781fc9a688c77f4c093bd419e7f4997eec46079c440c740b8"),
    ('{"big":12345678901234567890,"f":0.1,"e":1e16,"s":1.5e-07,"neg":-0.0,"i":10}',
     "4ff77747788477fda2bd2b98701a14577125beabed123f508fdb544d347af4da"),
    ('{"list":[{"_airbyte_meta":{"a":1},"id":7},{"id":8}],"empty":{},"el":[]}',
     "e653d5e0afa5dddb761c90ae910ef9910ca870e6d2daac1f2445c74d50ff5952"),
]


@pytest.mark.parametrize("text,expected", GOLDEN_VECTORS)
def test_hash_matches_the_api(text, expected):
    assert row_hash(json.loads(text)) == expected


def test_record_hash_is_the_same_function():
    text, expected = GOLDEN_VECTORS[1]
    assert Record("s", None, json.loads(text)).row_hash() == expected


def test_key_order_and_runtime_keys_do_not_change_the_hash():
    assert row_hash({"a": 1, "b": 2}) == row_hash({"b": 2, "a": 1, "_airbyte_extracted_at": 99})
    assert canonical_json({"b": [{"_airbyte_x": 1, "k": "é"}]}) == '{"b":[{"k":"é"}]}'
