"""`python -m coriqo_agents.runner serve` — ask Coriqo for work, run it here, say what happened.

The default job source (LE-2a): outbound HTTPS only, no listening port. Every poll interval the runner makes one
signed request. Coriqo answers 204 (nothing waiting) or one job: a run id, the task `native`, and the hash of the
protocol bundle. The runner fetches that bundle once per hash, refuses it unless its hash matches the job, then
calls `run_native` exactly as `native` and `listen` do. Evidence stays on this machine by default,
unless the tenant's setting "Require evidence held by Coriqo" is on: then the job says so and this run sends it.

    python -m coriqo_agents.runner serve --evidence-dir /vm/evidence \\
        --base-url https://coriqo.example --tenant acme --device-key /vm/device.key

Etiquette: the interval and the longest back-off come from Coriqo (Settings) on every answer, a small random
jitter is added to every wait, `Retry-After` is honoured, and errors back off exponentially up to the longest
back-off. A runner with nothing to do sends one small request per interval.

What it tells Coriqo (events, signed like every request): bundle_ready, started, check_done per check,
evidence_kept, uploaded, finished, error. `claimed` is written by Coriqo. Each carries a plain sentence and
statuses, counts and check names only. A failed event post is logged and never stops a run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

from ._common import DeviceKeyError, load_device_key
from .engine import RUNNER_VERSION
from .evidence_sources import resolve_inputs
from .native import NativeUsageError, run_native
from .signing import DeviceSigner
from .uploader import ExecutionUploader

PREFIX = "/api/v1/agent-runtime/runner"
DEFAULT_INTERVAL = 10.0
DEFAULT_BACKOFF_MAX = 300.0
RETRY_AFTER_CAP = 3600.0
JITTER = 0.2
BATCH = 50
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_HASH = re.compile(r"^[0-9a-f]{64}$")


class BundleRefused(Exception):
    """A bundle this runner will not run, with the reason in a sentence."""


def canonical_hash(template: Any) -> str:
    return hashlib.sha256(
        json.dumps(template, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def check_bundle(bundle: Any, expected_hash: str) -> dict:
    """The bundle when it is the one the job named, else BundleRefused. Both the hash Coriqo states and the hash
    of the template itself must equal the job's, so a bundle cannot claim a hash it does not have."""
    if not isinstance(bundle, dict) or not isinstance(bundle.get("template"), dict):
        raise BundleRefused("the bundle Coriqo sent is not a protocol bundle")
    stated = str(bundle.get("bundle_hash") or "").removeprefix("sha256:")
    if stated != expected_hash or canonical_hash(bundle["template"]) != expected_hash:
        raise BundleRefused("the bundle does not match the hash in the job, so it was not run")
    return bundle


class EventSink:
    """Collects events for one job and posts them in batches. Never raises: a failed post is logged and the
    events are kept for the next flush (up to a cap), because losing the timeline must not stop a run.

    Live posting (so the campaign's Machine runs tab fills in while the checks run): `bundle_ready`,
    `started`, `evidence_kept` and `uploaded` go out at once, and `check_done` events go out as a batch at
    most once every LIVE_GAP seconds, at most LIVE_POSTS_MAX times for one job. After a failed post live
    posting pauses with exponential back-off, jitter and any `Retry-After`; the events wait and go out with
    the next post. `flush()` (the end of the job) always makes one last try, so the timeline is complete
    either way. A job's cost to Coriqo is therefore a handful of small requests, never one per check."""

    LIVE_GAP = 2.0
    LIVE_POSTS_MAX = 25
    BACKOFF_BASE = 4.0
    BACKOFF_CAP = 120.0
    _MILESTONES = ("bundle_ready", "started", "evidence_kept", "uploaded")

    def __init__(self, uploader, job: dict, log: Callable[[str], None], *,
                 clock: Callable[[], float] = time.monotonic, rng: Callable[[], float] = random.random) -> None:
        self._uploader, self._job, self._log = uploader, job, log
        self._clock, self._rng = clock, rng
        self._pending: list[dict] = []
        self._last_post = -1e9
        self._hold_until = 0.0
        self._live_posts = 0
        self._failures = 0

    def add(self, kind: str, message: str, detail: dict | None = None) -> None:
        event: dict[str, Any] = {"execution_id": self._job["job_id"], "attempt": self._job["attempt"],
                                 "kind": kind, "message": message[:300]}
        if detail:
            event["detail"] = detail
        self._pending.append(event)
        if kind in self._MILESTONES:
            self._post(live=False)
        elif kind == "check_done":
            self._post(live=True)

    def _post(self, *, live: bool) -> None:
        now = self._clock()
        if live and (self._live_posts >= self.LIVE_POSTS_MAX or now < self._hold_until
                     or now - self._last_post < self.LIVE_GAP):
            return
        if not live and now < self._hold_until:
            return
        if self._send():
            self._last_post = now
            self._live_posts += int(live)

    def _hold(self, response=None) -> None:
        self._failures += 1
        wait = min(self.BACKOFF_CAP, self.BACKOFF_BASE * (2 ** (self._failures - 1)))
        if response is not None:
            try:
                wait = max(wait, min(RETRY_AFTER_CAP, float(response.headers.get("Retry-After", 0))))
            except (ValueError, AttributeError):
                pass
        self._hold_until = self._clock() + wait * (1 + JITTER * self._rng())

    def flush(self) -> None:
        """End of the job: send what is left, whatever the live limits said."""
        self._send()

    def _send(self) -> bool:
        """Post everything pending in batches. True when every batch was accepted or refused for good."""
        while self._pending:
            chunk = self._pending[:BATCH]
            try:
                response = self._uploader.request("POST", f"{PREFIX}/events", {"events": chunk})
            except RuntimeError as exc:
                self._log(f"events not sent yet: {exc}")
                self._hold()
                break
            if response.status_code >= 400:
                self._log(f"Coriqo refused {len(chunk)} events ({response.status_code}): {response.text[:200]}")
                if response.status_code in (429, 500, 502, 503, 504):
                    self._hold(response)
                    break  # a busy Coriqo may take them later
                self._pending = self._pending[BATCH:]  # any other refusal will not change on retry
                continue
            self._failures = 0
            self._pending = self._pending[BATCH:]
        del self._pending[500:]
        return not self._pending


class Server:
    def __init__(
        self, *, uploader, evidence_dir: Path, bundle_dir: Path, base_url: str, tenant: str, device_key: Path,
        evidence_upload: str = "hashes", run: Callable[..., int] = run_native, log=print,
        sleep: Callable[[float], None] = time.sleep, rng: Callable[[], float] = random.random,
        environment_kind: str | None = None, image_digest: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.uploader, self.evidence_dir, self.bundle_dir = uploader, evidence_dir, bundle_dir
        self.base_url, self.tenant, self.device_key = base_url, tenant, device_key
        self.evidence_upload, self._run, self._log = evidence_upload, run, log
        self._sleep, self._rng, self._clock = sleep, rng, clock
        self.environment_kind, self.image_digest = environment_kind, image_digest
        self.interval, self.backoff_max = DEFAULT_INTERVAL, DEFAULT_BACKOFF_MAX
        self._failures = 0

    # -- timing ---------------------------------------------------------------

    def _learn(self, response) -> None:
        for header, attr in (("X-Coriqo-Poll-Interval", "interval"), ("X-Coriqo-Poll-Backoff-Max", "backoff_max")):
            try:
                value = float(response.headers.get(header, ""))
            except ValueError:
                continue
            if value > 0:
                setattr(self, attr, value)

    def _jittered(self, seconds: float) -> float:
        return seconds * (1 + JITTER * self._rng())

    def _wait_after(self, response) -> float:
        """How long to wait before the next poll: the interval, or after trouble an exponential back-off
        (never below `Retry-After`), always with jitter."""
        if response is not None and response.status_code in (200, 204):
            self._failures = 0
            return self._jittered(self.interval)
        self._failures += 1
        delay = min(self.backoff_max, self.interval * (2 ** self._failures))
        if response is not None:
            try:
                delay = max(delay, min(RETRY_AFTER_CAP, float(response.headers.get("Retry-After", 0))))
            except ValueError:
                pass
        return self._jittered(delay)

    # -- one poll ---------------------------------------------------------------

    def poll_once(self) -> float:
        """Ask for a job, run it if one comes, and return the seconds to wait before the next poll."""
        try:
            response = self.uploader.request("POST", f"{PREFIX}/jobs/next", {})
        except RuntimeError as exc:
            self._log(str(exc))
            return self._wait_after(None)
        self._learn(response)
        if response.status_code == 204:
            return self._wait_after(response)
        if response.status_code != 200:
            hint = " The device key may be revoked or not bound to an agent." if response.status_code in (401, 403) else ""
            self._log(f"Coriqo answered the job request with {response.status_code}.{hint}")
            return self._wait_after(response)
        try:
            job = self._valid_job(response.json())
        except (ValueError, KeyError, TypeError) as exc:
            self._log(f"the job from Coriqo could not be used: {exc}")
            return self._wait_after(response)
        self.handle_job(job)
        return self._wait_after(response)

    @staticmethod
    def _valid_job(job: Any) -> dict:
        if not isinstance(job, dict) or job.get("task") != "native":
            raise ValueError("this runner only handles the native task")
        for key in ("job_id", "campaign_id"):
            if not _SAFE_ID.match(str(job.get(key) or "")):
                raise ValueError(f"{key} is not in a form this runner accepts")
        if not _HASH.match(str(job.get("bundle_hash") or "")):
            raise ValueError("bundle_hash is not a sha256 digest")
        attempt = job.get("attempt")
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
            raise ValueError("attempt is missing")
        return job

    # -- one job ----------------------------------------------------------------

    def _bundle(self, bundle_hash: str) -> dict:
        cached = self.bundle_dir / f"{bundle_hash}.json"
        if cached.is_file():
            try:
                return check_bundle(json.loads(cached.read_text(encoding="utf-8")), bundle_hash)
            except (OSError, ValueError, BundleRefused):
                pass  # a damaged or altered cache entry is fetched again
        try:
            response = self.uploader.request("GET", f"{PREFIX}/bundles/{bundle_hash}")
        except RuntimeError as exc:
            raise BundleRefused(str(exc)) from exc
        if response.status_code != 200:
            raise BundleRefused(f"Coriqo would not send the bundle ({response.status_code})")
        bundle = check_bundle(response.json(), bundle_hash)
        try:
            self.bundle_dir.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps(bundle, sort_keys=True), encoding="utf-8")
        except OSError as exc:
            self._log(f"the bundle could not be cached in {self.bundle_dir}: {exc}")
        return bundle

    def _evidence_path(self, campaign_id: str) -> Path:
        per_campaign = self.evidence_dir / campaign_id
        return per_campaign if per_campaign.is_dir() else self.evidence_dir

    def handle_job(self, job: dict) -> int:
        run_id = job["job_id"]
        sink = EventSink(self.uploader, job, self._log, clock=self._clock, rng=self._rng)
        self._log(f"run {run_id} (attempt {job['attempt']}): picked up")
        try:
            bundle = self._bundle(job["bundle_hash"])
        except BundleRefused as exc:
            sink.add("error", f"The protocol bundle was not used: {exc}.")
            sink.flush()
            self._log(f"run {run_id}: {exc}")
            return 1
        detail = {"runner_version": RUNNER_VERSION, "bundle_hash": job["bundle_hash"]}
        if self.environment_kind:
            detail["environment_kind"] = self.environment_kind
        if self.image_digest:
            detail["image_digest"] = self.image_digest
        sink.add("bundle_ready", "Protocol bundle fetched and its hash matches the job.", detail)
        # Settings can require Coriqo-held evidence: the job says so, and it wins over this machine's default.
        upload = "full" if job.get("require_evidence_upload") is True else self.evidence_upload
        if upload != self.evidence_upload:
            self._log(f"run {run_id}: Coriqo requires evidence to be sent and sealed, so this run uploads it")
        # People-check thresholds the tenant set in Settings ride in the job; absent means the checks' defaults.
        extra = {"task_params": job["task_params"]} if isinstance(job.get("task_params"), dict) else {}
        evidence_dir = self._evidence_path(job["campaign_id"])
        resolution = None
        if isinstance(job.get("evidence_inputs"), dict):
            # The campaign named where its inputs come from: build them in a scratch folder first, from Coriqo's
            # records and the evidence folder in the order given. A job without the field reads the folder as always.
            resolution = resolve_inputs(job, evidence_dir, self.uploader, self._log, sleep=self._sleep, rng=self._rng)
            extra.update(evidence_inputs=resolution.provenance, hash_only_trace=resolution.hash_only_trace,
                         source_detail=resolution.source_detail(), keep_dir=evidence_dir / "runs" / run_id,
                         evidence_folder=evidence_dir)
        try:
            code = self._run(
                execution_id=run_id, bundle=bundle,
                evidence_dir=resolution.scratch if resolution is not None else evidence_dir,
                base_url=self.base_url, tenant=self.tenant, device_key=self.device_key,
                evidence_upload=upload, on_event=sink.add, **extra,
            )
        except NativeUsageError as exc:
            code = 1
            self._log(str(exc))
        except Exception as exc:  # noqa: BLE001 - a crashed run is reported, never allowed to stop the loop
            code = 1
            self._log(f"run {run_id} failed: {type(exc).__name__}: {exc}")
        finally:
            if resolution is not None:
                resolution.cleanup()
        if code == 0:
            sink.add("finished", "The run finished and its results are with Coriqo.", {"exit_code": 0})
        else:
            sink.add("error", f"The run stopped with exit code {code}. The runner's log on this machine says why.",
                     {"exit_code": code})
        sink.flush()
        self._log(f"run {run_id}: finished with exit code {code}")
        return code

    def serve_forever(self, max_polls: int | None = None) -> None:
        polls = 0
        while max_polls is None or polls < max_polls:
            wait = self.poll_once()
            polls += 1
            if wait and (max_polls is None or polls < max_polls):
                self._sleep(wait)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m coriqo_agents.runner serve",
        description="Ask Coriqo for native runs, run them on this machine, and report what happened. Outbound HTTPS only.",
    )
    p.add_argument("--evidence-dir", required=True, type=Path,
                   help="Evidence folder, or a folder with one subfolder per campaign id. Never uploaded.")
    p.add_argument("--bundle-dir", type=Path, default=Path("bundles"), help="Where fetched protocol bundles are cached.")
    p.add_argument("--base-url", required=True, help="Coriqo base URL.")
    p.add_argument("--tenant", required=True, help="Tenant slug.")
    p.add_argument("--device-key", required=True, type=Path, help="PEM file with this host's enrolled Ed25519 key.")
    p.add_argument("--evidence-upload", choices=("full", "hashes"), default="hashes",
                   help="hashes: keep the evidence records here and send ids only (default). full: send them for Coriqo to seal.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        private_key = load_device_key(args.device_key)
    except DeviceKeyError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    uploader = ExecutionUploader(base_url=args.base_url, signer=DeviceSigner(private_key=private_key),
                                 tenant_slug=args.tenant)
    server = Server(
        uploader=uploader, evidence_dir=args.evidence_dir, bundle_dir=args.bundle_dir, base_url=args.base_url,
        tenant=args.tenant, device_key=args.device_key, evidence_upload=args.evidence_upload,
        log=lambda m: print(m, flush=True), environment_kind=os.environ.get("CORIQO_RUNNER_ENVIRONMENT_KIND"),
        image_digest=os.environ.get("CORIQO_RUNNER_IMAGE_DIGEST"),
    )
    print(f"asking {args.base_url} for work (outbound only); Ctrl+C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
