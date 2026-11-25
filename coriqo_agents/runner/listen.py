"""`python -m coriqo_agents.runner listen` — wait on this machine for Coriqo's
signed "a run is due" message and start the native run it names.

Coriqo never starts a run on your machine and never fetches your evidence. When a
run is created on a campaign that has a run trigger, Coriqo sends one signed POST
to the URL you gave it. The message carries only the campaign, the execution id
and the engine. This process checks the signature, finds the compiled protocol
bundle and the evidence folder that already sit on this machine, runs the
validators, and uploads the signed verdicts (`native.py`).

    CORIQO_TRIGGER_SECRET=cqt_... python -m coriqo_agents.runner listen \\
        --bundle-dir /vm/bundles --evidence-dir /vm/evidence \\
        --base-url https://coriqo.example --tenant acme --device-key /vm/device.key

Where things are looked up, per campaign id `C` named in the message:

    bundle    <bundle-dir>/C.json, else --bundle
    evidence  <evidence-dir>/C/, else <evidence-dir> itself
    secret    $CORIQO_TRIGGER_SECRETS (a JSON object {C: secret}), else $CORIQO_TRIGGER_SECRET

The secret is the one shown on the campaign page under the run trigger. A message
with a wrong or missing signature, or one older than five minutes, is refused.
Only the `native` engine is handled here; any other engine is acknowledged and
left to whatever runs it. The same execution id is never run twice.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from .native import _read_object, NativeUsageError, run_native

RUN_DUE_EVENT = "coriqo.assurance.run_due"
TEST_EVENT = "coriqo.assurance.test"
SIGNATURE_HEADER = "X-Coriqo-Signature"
MAX_AGE_SECONDS = 300
MAX_BODY_BYTES = 16_384
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def verify_signature(secret: str, header: str | None, body: bytes, *, now: float | None = None) -> str | None:
    """None when the signature is good, else the reason it is refused."""
    if not header:
        return f"missing {SIGNATURE_HEADER} header"
    parts = dict(p.split("=", 1) for p in header.split(",") if "=" in p)
    try:
        stamp = int(parts["t"])
        given = parts["v1"]
    except (KeyError, ValueError):
        return f"{SIGNATURE_HEADER} must look like t=<seconds>,v1=<hex>"
    if abs((time.time() if now is None else now) - stamp) > MAX_AGE_SECONDS:
        return "the message is older than five minutes"
    want = hmac.new(secret.encode(), f"{stamp}.".encode() + body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(want, given):
        return "the signature does not match the trigger secret"
    return None


class Listener:
    """Holds the lookup rules and the one-run-at-a-time queue. The HTTP handler is
    a thin shell over `handle`, so tests call it without a socket."""

    def __init__(
        self, *, bundle_dir: Path | None, bundle: Path | None, evidence_dir: Path, base_url: str,
        tenant: str, device_key: Path, secrets: dict[str, str], default_secret: str | None,
        run: Callable[..., int] = run_native, log=print, background: bool = True, evidence_upload: str = "hashes",
    ) -> None:
        self.bundle_dir, self.bundle, self.evidence_dir = bundle_dir, bundle, evidence_dir
        self.base_url, self.tenant, self.device_key = base_url, tenant, device_key
        self.secrets, self.default_secret = secrets, default_secret
        self._run, self._log, self._background = run, log, background
        self.evidence_upload = evidence_upload
        self._seen: set[str] = set()
        self._lock = threading.Lock()      # one run at a time on this machine
        self._guard = threading.Lock()     # protects _seen

    def _secret_for(self, campaign_id: str) -> str | None:
        return self.secrets.get(campaign_id) or self.default_secret

    def _bundle_path(self, campaign_id: str) -> Path | None:
        if self.bundle_dir and (self.bundle_dir / f"{campaign_id}.json").is_file():
            return self.bundle_dir / f"{campaign_id}.json"
        return self.bundle if self.bundle and self.bundle.is_file() else None

    def _evidence_path(self, campaign_id: str) -> Path:
        per_campaign = self.evidence_dir / campaign_id
        return per_campaign if per_campaign.is_dir() else self.evidence_dir

    def handle(self, header: str | None, body: bytes) -> tuple[int, dict[str, Any]]:
        """(HTTP status, JSON answer). Never raises."""
        if len(body) > MAX_BODY_BYTES:
            return 413, {"error": "message too large"}
        try:
            message = json.loads(body)
            campaign_id = str(message["campaign_id"])
        except (ValueError, KeyError, TypeError):
            return 400, {"error": "the message is not a Coriqo run-due message"}
        if not _SAFE_ID.match(campaign_id):
            return 400, {"error": "the campaign id is not in a form this runner accepts"}
        secret = self._secret_for(campaign_id)
        if not secret:
            return 403, {"error": f"no trigger secret is set for campaign {campaign_id}; "
                                  "set CORIQO_TRIGGER_SECRET or CORIQO_TRIGGER_SECRETS"}
        refusal = verify_signature(secret, header, body)
        if refusal:
            return 401, {"error": refusal}
        if message.get("event") == TEST_EVENT:
            return 200, {"ok": True, "note": "test message received; no run started"}
        if message.get("event") != RUN_DUE_EVENT:
            return 400, {"error": f"unknown event {message.get('event')!r}"}
        execution_id = str(message.get("execution_id") or "")
        if not _SAFE_ID.match(execution_id):
            return 400, {"error": "the execution id is not in a form this runner accepts"}
        if message.get("engine") != "native":
            return 202, {"ok": True, "note": f"engine {message.get('engine')!r} is not run by this listener"}
        bundle = self._bundle_path(campaign_id)
        if bundle is None:
            return 404, {"error": f"no protocol bundle for campaign {campaign_id}: put {campaign_id}.json "
                                  "in the bundle folder, or pass --bundle"}
        with self._guard:
            if execution_id in self._seen:
                return 200, {"ok": True, "note": "this run was already received"}
            self._seen.add(execution_id)
        job = (execution_id, campaign_id, bundle, self._evidence_path(campaign_id), message.get("agent_version_ref"))
        if self._background:
            threading.Thread(target=self._execute, args=job, daemon=True).start()
        else:
            self._execute(*job)
        return 202, {"ok": True, "execution_id": execution_id, "note": "run started on this machine"}

    def _execute(self, execution_id, campaign_id, bundle_path, evidence_dir, agent_version_ref) -> None:
        with self._lock:
            self._log(f"run {execution_id} (campaign {campaign_id}): starting, evidence in {evidence_dir}")
            try:
                code = self._run(
                    execution_id=execution_id, bundle=_read_object(bundle_path, "the protocol bundle"),
                    evidence_dir=evidence_dir, base_url=self.base_url, tenant=self.tenant,
                    device_key=self.device_key, agent_version_ref=agent_version_ref,
                    evidence_upload=self.evidence_upload,
                )
            except NativeUsageError as exc:
                code = 1
                self._log(str(exc))
            except Exception as exc:  # noqa: BLE001 - a crashed run must be logged, never kill the listener
                code = 1
                self._log(f"run {execution_id} failed: {type(exc).__name__}: {exc}")
            self._log(f"run {execution_id}: finished with exit code {code}")


def _handler(listener: Listener):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - http.server's name
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0:
                self._answer(400, {"error": "Content-Length must be a number"})
                return
            body = self.rfile.read(min(length, MAX_BODY_BYTES + 1))
            status, answer = listener.handle(self.headers.get(SIGNATURE_HEADER), body)
            self._answer(status, answer)

        def do_GET(self):  # noqa: N802 - a plain health answer for the container
            self._answer(200, {"ok": True})

        def _answer(self, status: int, answer: dict) -> None:
            payload = json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):  # noqa: A002 - quiet: the listener logs what matters itself
            return
    return Handler


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m coriqo_agents.runner listen",
        description="Wait for Coriqo's signed run-due message and run the native validators on this machine.",
    )
    p.add_argument("--host", default="0.0.0.0", help="Interface to listen on.")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--bundle-dir", type=Path, help="Folder of compiled bundles named <campaign id>.json.")
    p.add_argument("--bundle", type=Path, help="One bundle for every campaign, if --bundle-dir has no match.")
    p.add_argument("--evidence-dir", required=True, type=Path)
    p.add_argument("--base-url", required=True, help="Coriqo base URL.")
    p.add_argument("--tenant", required=True, help="Tenant slug.")
    p.add_argument("--device-key", required=True, type=Path, help="PEM file with this host's enrolled Ed25519 key.")
    p.add_argument("--evidence-upload", choices=("full", "hashes"), default="hashes",
                   help="hashes: keep the evidence records here and send ids only (default). full: send them for Coriqo to seal.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.bundle_dir and not args.bundle:
        print("pass --bundle-dir or --bundle so a run has a protocol to evaluate", file=sys.stderr)
        return 1
    secrets: dict[str, str] = {}
    raw = os.environ.get("CORIQO_TRIGGER_SECRETS")
    if raw:
        try:
            parsed = json.loads(raw)
            secrets = {str(k): str(v) for k, v in parsed.items()}
        except (ValueError, AttributeError):
            print("CORIQO_TRIGGER_SECRETS must be a JSON object {campaign id: secret}", file=sys.stderr)
            return 1
    default_secret = os.environ.get("CORIQO_TRIGGER_SECRET")
    if not secrets and not default_secret:
        print("set CORIQO_TRIGGER_SECRET (the secret on the campaign's run trigger) before starting", file=sys.stderr)
        return 1
    listener = Listener(
        bundle_dir=args.bundle_dir, bundle=args.bundle, evidence_dir=args.evidence_dir, base_url=args.base_url,
        tenant=args.tenant, device_key=args.device_key, secrets=secrets, default_secret=default_secret,
        log=lambda m: print(m, flush=True), evidence_upload=args.evidence_upload,
    )
    server = ThreadingHTTPServer((args.host, args.port), _handler(listener))
    print(f"listening on {args.host}:{args.port} for Coriqo run-due messages", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
