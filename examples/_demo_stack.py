"""What the local demo scripts need from the running stack and cannot get over HTTP.

Both calls go through `docker exec` into the api container, so they work from any
checkout or worktree. The tenant's schema name carries a random suffix, so it is
read from `public.tenants`, never typed in.
"""
from __future__ import annotations

import json
import os
import re
import subprocess

API_CONTAINER = os.environ.get("CORIQO_API_CONTAINER", "coriqo-api-1")

_LOOKUP = """
import asyncio, json, os
from sqlalchemy import text
import api.database as d
from api.seed.remediation_demo import allowed_slugs
async def main():
    gen = d.get_tenant_db("public")
    db = await gen.__anext__()
    row = await db.execute(text("SELECT schema_name FROM public.tenants WHERE slug = :s"),
                           {"s": os.environ["DEMO_SLUG"]})
    print(json.dumps({"schema": row.scalar_one_or_none(), "allowed": sorted(allowed_slugs())}))
    await gen.aclose()
asyncio.run(main())
"""


class StackError(SystemExit):
    """The stack cannot serve the demo. The message says why and what to do."""


def _exec(env: dict[str, str], *command: str) -> str:
    flags = [part for key, value in env.items() for part in ("-e", f"{key}={value}")]
    try:
        done = subprocess.run(["docker", "exec", "-e", "PYTHONPATH=/app", *flags, API_CONTAINER, *command],
                              capture_output=True, text=True)
    except FileNotFoundError:
        raise StackError("docker is not on PATH. This demo runs against a local stack (make dev).") from None
    if done.returncode:
        raise StackError(f"The api container {API_CONTAINER!r} could not run this step. Is `make dev` up? "
                         f"Set CORIQO_API_CONTAINER if yours has another name.\n{done.stderr[-1500:]}")
    return done.stdout.strip().splitlines()[-1]


def check_demo_tenant(slug: str, found: dict) -> str:
    """The schema of a demo or local dev tenant. Any other tenant is refused."""
    if slug not in found["allowed"]:
        raise StackError(f"Refused: {slug!r} is not a demo or local dev tenant ({', '.join(found['allowed'])}).")
    if not found["schema"]:
        raise StackError(f"Tenant {slug!r} does not exist on this stack. Run the seed first (make seed).")
    return found["schema"]


def demo_tenant_schema(slug: str) -> str:
    """Read the schema and the allowed list from the stack, before anything is written."""
    if not re.fullmatch(r"[a-z0-9_-]+", slug):
        raise StackError(f"{slug!r} is not a tenant slug.")
    return check_demo_tenant(slug, json.loads(_exec({"DEMO_SLUG": slug}, "python", "-c", _LOOKUP)))


def create_execution(*, schema: str, model_id: str, version_id: str, engagement_id: str, protocol: dict,
                     environment: str) -> str:
    """One assurance execution row. No API route creates these yet; see the bootstrap script's header."""
    line = _exec({"TENANT_SCHEMA": schema, "AGENT_MODEL_ID": model_id, "AGENT_VERSION_ID": version_id,
                  "ENGAGEMENT_ID": engagement_id, "PROTOCOL_ID": protocol["id"],
                  "PROTOCOL_VERSION": protocol["version"], "ENVIRONMENT": environment},
                 "python", "-m", "api.seed.assurance_demo_bootstrap_execution")
    return json.loads(line)["execution_id"]


def bind_device_to_agent(client, uploader, agent_id: str, *, headers: dict) -> None:
    """A device gets an agent on its first signed mandate read; until then uploads get 403."""
    client.headers.update(headers)
    release_agent_from_other_hosts(client, agent_id)
    uploader._get(f"/api/v1/agent-runtime/agents/{agent_id}/mandate")


def release_agent_from_other_hosts(client, agent_id: str, *, retire_label: str | None = None) -> None:
    """One host acts for an agent at a time, so free it from any earlier run's host.

    A device with `retire_label`, left over from an earlier run of the same script,
    is revoked too, so demo runs do not pile up working keys.
    """
    for device in client.get("/api/v1/agent-runtime/devices").raise_for_status().json():
        if agent_id in device["bound_agent_ids"]:
            client.delete(f"/api/v1/agent-runtime/devices/{device['device_id']}/bindings/{agent_id}").raise_for_status()
            if retire_label and device.get("label") == retire_label and not device.get("revoked_at"):
                client.post(f"/api/v1/agent-runtime/devices/{device['device_id']}/revoke").raise_for_status()
