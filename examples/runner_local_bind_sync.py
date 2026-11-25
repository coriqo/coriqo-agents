"""LOCAL DEV ONLY: keep the local runner's device bound to the agents that need it.

Never part of a customer deployment or the production compose; it lives in docker-compose.runner.yml
under the `runner` profile, next to the runner, and logs in with the demo admin account.

The server offers a run only to a device bound to that run's agent (api/domains/assurance/runner_jobs.py), and
that rule stays. `make runner-up` binds the device once; this loop repeats the binding every
CORIQO_BIND_SYNC_INTERVAL seconds (default 30) so a campaign created later, a control moved to another agent
or a retest for a new agent is picked up with no manual step. It reads the key the runner already uses
(.local-runner/keys/device.pem, mounted read-only), creates no device and never rewrites the key, so the
runner needs no restart. Each pass binds only the agents of approved or running native campaigns that the
device does not hold yet, taking each from another local device first.

Credentials: CORIQO_BASE_URL, CORIQO_TENANT_SLUG, CORIQO_ADMIN_USERNAME, CORIQO_ADMIN_PASSWORD (the same
defaults as the demo scripts). CORIQO_DEVICE_KEY overrides the key path (default /vm/keys/device.pem).
"""
from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign_demo as cd  # noqa: E402
from coriqo_agents.runner._common import DeviceKeyError, load_device_key  # noqa: E402
from coriqo_agents.runner.signing import DeviceSigner  # noqa: E402

INTERVAL = float(os.environ.get("CORIQO_BIND_SYNC_INTERVAL", "30"))
BACKOFF_MAX = 300.0
KEY_PATH = Path(os.environ.get("CORIQO_DEVICE_KEY", "/vm/keys/device.pem"))


def say(msg: str) -> None:
    print(f"[runner-bind-sync] {msg}", flush=True)


def load_signer() -> DeviceSigner:
    mode = KEY_PATH.stat().st_mode & 0o077
    if mode:
        say(f"WARNING: {KEY_PATH} is readable by group or others; run `make runner-up` to rewrite it as 0600")
    return DeviceSigner(private_key=load_device_key(KEY_PATH))


def sync_once(client: httpx.Client, signer: DeviceSigner) -> list[str]:
    auth = cd.login(client, cd.ADMIN_USERNAME, cd.ADMIN_PASSWORD)
    return cd.bind_existing_device(client, auth, signer, cd.native_campaign_agent_ids(client, auth))


def explain(exc: Exception) -> str:
    if isinstance(exc, (FileNotFoundError, DeviceKeyError)):
        return f"no usable device key at {KEY_PATH} ({exc}). Run `make runner-up` to enrol the device."
    if isinstance(exc, LookupError):
        return "the device key is not enrolled on this tenant (database reset?). Run `make runner-up`."
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code in (401, 403):
            return (f"{exc.request.url} answered {code}: check CORIQO_ADMIN_USERNAME and CORIQO_ADMIN_PASSWORD, "
                    f"and that tenant {cd.TENANT_SLUG!r} exists.")
        return f"{exc.request.url} answered {code}: {exc.response.text[:200]}"
    return f"{cd.BASE_URL} is not reachable ({exc}). Run `make dev` and check CORIQO_BASE_URL."


def main() -> int:
    client = httpx.Client(base_url=cd.BASE_URL, timeout=httpx.Timeout(30.0, connect=5.0))
    failures = 0
    signer = None
    say(f"every {INTERVAL:.0f}s: bind device key {KEY_PATH} to the agents of native campaigns on {cd.BASE_URL}")
    while True:
        try:
            signer = signer or load_signer()
            bound = sync_once(client, signer)
            if bound or failures:
                say(f"ok; newly bound {len(bound)} agent(s)" if bound else "ok; back to normal")
            failures = 0
            delay = INTERVAL
        except (OSError, DeviceKeyError, LookupError, httpx.HTTPError) as exc:
            failures += 1
            signer = None  # re-read the key: runner-up may have replaced it
            delay = min(BACKOFF_MAX, INTERVAL * 2 ** min(failures, 4))
            say(f"attempt {failures} failed: {explain(exc)} Retrying in {delay:.0f}s.")
        time.sleep(delay * random.uniform(0.9, 1.1))


if __name__ == "__main__":
    raise SystemExit(main())
