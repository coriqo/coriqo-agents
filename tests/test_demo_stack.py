"""The demo helpers: a real tenant is refused, and a device is bound before it uploads."""
from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from _demo_stack import StackError, bind_device_to_agent, check_demo_tenant  # noqa: E402

ALLOWED = ["acme_bank", "coriqo_demo"]


def test_a_real_tenant_is_refused():
    with pytest.raises(StackError, match="Refused"):
        check_demo_tenant("first_national", {"schema": "t_first_national_ab12cd34", "allowed": ALLOWED})


def test_a_missing_demo_tenant_says_what_to_do():
    with pytest.raises(StackError, match="make seed"):
        check_demo_tenant("acme_bank", {"schema": None, "allowed": ALLOWED})


def test_the_schema_comes_from_the_lookup():
    assert check_demo_tenant("acme_bank", {"schema": "t_acme_bank_a7683209", "allowed": ALLOWED}) == "t_acme_bank_a7683209"


def test_bind_releases_the_old_host_then_reads_the_mandate_as_the_device():
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "GET":
            return httpx.Response(200, json=[{"device_id": "old", "bound_agent_ids": ["a1"], "label": "x"},
                                             {"device_id": "other", "bound_agent_ids": ["a2"], "label": "x"}])
        return httpx.Response(204)

    read: list[str] = []

    class Uploader:
        def _get(self, path: str) -> dict:
            read.append(path)
            return {}

    client = httpx.Client(base_url="http://t", transport=httpx.MockTransport(handler))
    bind_device_to_agent(client, Uploader(), "a1", headers={"Authorization": "Bearer x"})
    assert ("DELETE", "/api/v1/agent-runtime/devices/old/bindings/a1") in calls
    assert not any("other" in path for _, path in calls)
    assert read == ["/api/v1/agent-runtime/agents/a1/mandate"]
