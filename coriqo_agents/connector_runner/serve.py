"""The dial-out loop: ask Coriqo for one job, run it, repeat. One job at a time; no inbound port."""
from __future__ import annotations

import logging
import os
import random
import time
from typing import Callable, Optional

from ..runner._common import DeviceKeyError, load_device_key
from ..runner.signing import DeviceSigner
from .k8s_read import CAPABILITY, PROTOCOL
from . import ldap_read
from . import vault_read
from .link import BreakerOpen, CoriqoLink, LinkError
from .settings import RunnerSettings
from .state import StateStore
from .worker import Worker

log = logging.getLogger("coriqo.connector_runner")
DEFAULT_INTERVAL = 10.0
DEFAULT_BACKOFF_MAX = 60.0


def build_worker(settings: RunnerSettings, **link_kw) -> Worker:
    try:
        key = load_device_key(settings.device_key)
    except DeviceKeyError as exc:
        raise SystemExit(str(exc))
    signer = DeviceSigner(private_key=key)
    link = CoriqoLink(
        settings.base_url, signer, settings.tenant, timeout=settings.http_timeout_s, ca_bundle=settings.ca_bundle, **link_kw,
    )
    return Worker(settings, link, signer, StateStore(settings.state_dir), dict(os.environ))


def poll_once(worker: Worker) -> bool:
    """Ask for one job. True when a job was run. Raises LinkError or BreakerOpen when Coriqo is not reachable."""
    body = {"runner_version": _version(), "host_label": worker.settings.host_label}
    declared: dict[str, dict[str, int]] = {}
    if worker.settings.kubernetes is not None:
        declared[CAPABILITY] = {"protocol": PROTOCOL}
    if worker.settings.ldap is not None:
        declared[ldap_read.CAPABILITY] = {"protocol": ldap_read.PROTOCOL}
    if worker.settings.vault is not None:
        declared[vault_read.CAPABILITY] = {"protocol": vault_read.PROTOCOL}
    if declared:
        body["capabilities"] = declared
    resp = worker.link.request("POST", "/jobs/next", body)
    if resp.status_code == 204:
        return False
    if resp.status_code >= 300:
        raise LinkError(f"Coriqo refused the poll (HTTP {resp.status_code}). Check the device key is enrolled and not revoked.")
    job = resp.json()
    if not isinstance(job, dict) or not job.get("job_id"):
        return False
    log.info("job received job=%s kind=%s", job.get("job_id"), job.get("kind"))
    worker.handle(job)
    return True


def serve(
    worker: Worker, *, stop: Callable[[], bool] = lambda: False, sleep: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random, max_polls: Optional[int] = None,
) -> None:
    """Poll until `stop()`. The interval and back-off ceiling come from Coriqo's answers; a quiet loop makes one small request per interval."""
    idle_fail = 0
    polls = 0
    while not stop() and (max_polls is None or polls < max_polls):
        polls += 1
        link = worker.link
        floor = worker.settings.min_poll_seconds
        try:
            ran = poll_once(worker)
            idle_fail = 0
            wait = 0.0 if ran else max(link.poll_interval or DEFAULT_INTERVAL, floor)
        except BreakerOpen as exc:
            wait = exc.resume_in
        except LinkError as exc:
            idle_fail += 1
            ceiling = link.backoff_ceiling or DEFAULT_BACKOFF_MAX
            wait = min(ceiling, max(link.poll_interval or DEFAULT_INTERVAL, floor) * (2 ** idle_fail))
            log.warning("poll failed (%s); next try in %ds", str(exc)[:120], int(wait))
        sleep(wait * (0.8 + 0.4 * rng()) if wait else 0.0)  # jitter so runners do not poll in step
    worker.link.close()


def _version() -> str:
    from .. import __version__
    return __version__
