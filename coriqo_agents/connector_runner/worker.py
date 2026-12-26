"""Run one connector job on this machine and report it to Coriqo.

Three job kinds: `connector_sync` (read, send signed batches, close with a signed result),
`connector_check` (the connector's own check, then discover; no rows) and `entitlement_read` (AE-9a: list
Kubernetes RBAC for named ServiceAccounts with the kubeconfig on this machine; see `k8s_read.py`). Contract:
`Internal_doc/connector_runner_spec.md` sections 2.1, 2.2, 3, 6 and 7.

Rules held here:
- The job carries no credentials. Connection settings come from `RunnerSettings` only; `config_public` is
  advisory: ignored unless the source lists `public_keys`, scalars only, never network or secret keys.
- The job's `job_hash` must match; its image must equal the digest pinned locally, or the job is
  refused with `image not pinned on this runner`.
- Events carry statuses, counts and stream names only. Failure text goes in the signed result, scrubbed.
- A cursor is saved only after every batch was acknowledged and Coriqo accepted the result, and never
  for a stream that stopped at a cap (its cursor would skip rows).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional

from .. import __version__
from ..runner.manifest import canonical_bytes
from ..runner.signing import DeviceSigner
from .docker_driver import AirbyteDockerDriver, parse_image
from .driver import Driver, configured_catalog
from . import k8s_read, ldap_read, vault_read
from .errors import ConnectorError
from .link import CoriqoLink, LinkError
from .messages import Log, Record, State, TraceError
from .redact import Redactor, secret_field_names, secret_values
from .rowhash import row_hash
from .settings import RunnerSettings, SettingsError, SourceSetup
from .state import StateStore

log = logging.getLogger("coriqo.connector_runner")
KINDS = ("connector_sync", "connector_check")
KIND_ENTITLEMENT = k8s_read.KIND
PAYLOAD_MODES = ("rows", "hashes_only")
NOT_PINNED = "image not pinned on this runner"
EVENT_STATUSES = {"claimed", "refused", "running", "streaming", "succeeded", "failed", "state_lost", "paused_by_breaker"}
_EVENT_KEYS = {"status", "code", "stream", "records", "batches", "bytes", "seconds", "streams"}


_FORBIDDEN = ("host", "hostname", "port", "url", "endpoint", "tunnel", "ssl", "jdbc_url_params", "replication_method", "proxy",
              "password", "secret", "token", "key", "credential", "auth")


def _forbidden_key(name: str) -> bool:
    """Network, transport and secret-looking names: Coriqo may never set these, whatever the customer allows."""
    return any(name == f or name.startswith(f) or name.endswith("_" + f) or (f in ("password", "secret", "token", "credential") and f in name)
               for f in _FORBIDDEN)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_job_hash(job: Mapping[str, Any]) -> str:
    """`sha256:` plus the hash of the job's canonical JSON, without the `job_hash` member itself."""
    return "sha256:" + hashlib.sha256(canonical_bytes({k: v for k, v in job.items() if k != "job_hash"})).hexdigest()


def clean_event(event: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only statuses, counts and names; any other key or a nested value is dropped."""
    out: dict[str, Any] = {}
    for key, value in event.items():
        if key in _EVENT_KEYS and isinstance(value, (str, int, float, bool)) and not isinstance(value, bytes):
            out[key] = value if not isinstance(value, str) else value[:80]
    if out.get("status") not in EVENT_STATUSES:
        out["status"] = "failed"
    return out


def record_id_of(primary_key: list[list[str]], data: dict[str, Any], digest: str) -> str:
    """The row's id: its primary key values joined with `|`; with no usable key, the row hash itself."""
    parts = []
    for path in primary_key or []:
        cur: Any = data
        for step in path:
            cur = cur.get(step) if isinstance(cur, dict) else None
        if cur is None:
            return digest
        parts.append(str(cur))
    return "|".join(parts) if parts else digest


def stream_hashes(lines: set[str], ids: set[str]) -> tuple[str, str]:
    """(stream_hash, seen_ids_hash): sha256 over the sorted `record_id:row_sha256` lines, and over the sorted ids.

    Same construction as `seen_ids_hash` in `api/domains/evidence_connect/receipts.py`."""
    return ("sha256:" + sha("\n".join(sorted(lines))), "sha256:" + sha("\n".join(sorted(ids))))


class JobAborted(Exception):
    """The job cannot finish; `code` is the short reason for events, `message` is for the signed result."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass
class _Stream:
    name: str
    namespace: Optional[str]
    primary_key: list[list[str]]
    mode: str
    cursor: list[str]
    lines: set[str] = field(default_factory=set)
    ids: set[str] = field(default_factory=set)
    buffer: list[dict[str, Any]] = field(default_factory=list)
    buffer_bytes: int = 0
    seq: int = 0
    stopped_by_cap: Optional[str] = None
    state: Optional[State] = None
    state_lost: bool = False


@dataclass
class Worker:
    settings: RunnerSettings
    link: CoriqoLink
    signer: DeviceSigner
    store: StateStore
    environ: Mapping[str, str] = field(default_factory=lambda: os.environ)
    driver_factory: Optional[Callable[..., Driver]] = None
    clock: Callable[[], float] = None  # type: ignore[assignment]
    breaker: dict[str, tuple[int, float]] = field(default_factory=dict)  # source -> (failures in a row, paused until)
    kube_sleep: Any = None
    vault_transport: Any = None  # AE-9c: tests hand an httpx transport that answers as Vault; None means the real network
    kube_transport: Any = None  # tests hand an httpx transport that answers as the cluster; None means the real network
    ldap_directory: Any = None  # tests hand a function (setup, password) -> Directory; None means the real ldap3 client
    _pending: dict[str, State] = field(default_factory=dict)  # cursors read this run, saved only once Coriqo accepts the result

    def __post_init__(self) -> None:
        self.clock = self.clock or time.time

    # ---- wire helpers ---------------------------------------------------

    def _path(self, job_id: str, tail: str) -> str:
        return f"/jobs/{job_id}/{tail}"

    def event(self, job: Mapping[str, Any], **fields: Any) -> None:
        """Best effort: an event that cannot be sent never fails the job."""
        body = {"events": [{**clean_event(fields), "at": now_iso()}]}
        try:
            self.link.request("POST", self._path(str(job["job_id"]), "events"), body)
        except LinkError:
            log.warning("event not sent job=%s status=%s", job.get("job_id"), fields.get("status"))

    def _sign(self, body: dict[str, Any]) -> dict[str, Any]:
        body = {**body, "public_key": self.signer.public_key_hex}
        return {**body, "signature": self.signer.private_key.sign(canonical_bytes(body)).hex()}

    def _result_base(self, job: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "job_id": job.get("job_id"), "job_hash": job.get("job_hash"), "kind": job.get("kind"),
            "attempt": job.get("attempt"), "runner_version": __version__,
            "environment": {"kind": "customer_runner", "host_label": self.settings.host_label},
        }

    def _post_result(self, job: Mapping[str, Any], body: dict[str, Any]) -> bool:
        resp = self.link.request("POST", self._path(str(job["job_id"]), "result"), self._sign(body))
        if resp.status_code >= 300:
            log.warning("result refused job=%s http=%s", job.get("job_id"), resp.status_code)
        return resp.status_code < 300

    # ---- entry ----------------------------------------------------------

    def handle(self, job: dict[str, Any]) -> str:
        """Run one job to its end. Returns the final status."""
        kind = job.get("kind")
        started = now_iso()
        self.event(job, status="claimed")
        if kind == KIND_ENTITLEMENT:
            return self._entitlement(job, started)
        try:
            setup = self._vet(job)
        except JobAborted as refusal:
            return self._refuse(job, refusal)
        source = setup.source_id
        failures, paused_until = self.breaker.get(source, (0, 0.0))
        if self.clock() < paused_until and kind == "connector_sync":
            resumes = datetime.fromtimestamp(paused_until, timezone.utc).isoformat().replace("+00:00", "Z")
            self.event(job, status="paused_by_breaker", code="breaker")
            self._post_result(job, {**self._result_base(job), "status": "paused_by_breaker", "resumes_at": resumes,
                                    "failure": {"code": "breaker", "message": f"Paused after {failures} failed syncs in a row. It resumes at {resumes}."},
                                    "started_at": started, "finished_at": now_iso()})
            return "paused_by_breaker"
        redactor = Redactor()
        self._pending = {}
        try:
            config = setup.load_config(self.environ)
            redactor = Redactor(secret_values(config))
            driver = self._driver(setup, job)
            spec = driver.spec()
            redactor = Redactor(secret_values(config, secret_field_names(spec.spec)))
            config = self._with_public(job, setup, config, spec.spec)
            self.event(job, status="running")
            if kind == "connector_check":
                body = self._check(job, driver, config)
                body["image_digest"] = parse_image(setup.image)[1]  # Coriqo refuses a succeeded result that does not name the pinned digest
                body["connector_version"], body["protocol_version"] = _tag(setup.image), spec.protocol_version
            else:
                body = self._sync(job, setup, driver, config, spec, started)
            status = body["status"]
        except JobAborted as aborted:
            body, status = self._failed(job, aborted.code, redactor(aborted.message), started), "failed"
        except ConnectorError as exc:
            cause = getattr(exc, "cause", None)
            body, status = self._failed(job, type(exc).__name__, redactor(cause.text if cause else str(exc)), started), "failed"
        except LinkError:
            raise
        except Exception as exc:  # never let one job stop the loop; the type name is safe, the text may not be
            log.error("job failed job=%s type=%s", job.get("job_id"), type(exc).__name__)
            body, status = self._failed(job, "runner_error", "The runner hit an unexpected error: " + type(exc).__name__ + ".", started), "failed"
        body["finished_at"] = now_iso()
        accepted = self._post_result(job, body)
        if kind == "connector_sync":
            self._breaker_note(source, status in ("succeeded", "state_lost"))
        if status == "succeeded" and accepted:
            self._commit_states(source)
        self.event(job, status=status, code=(body.get("failure") or {}).get("code") or "", records=sum(s.get("records", 0) for s in body.get("streams", [])))
        return status

    # ---- entitlement read (AE-9a) -----------------------------------------

    def _entitlement(self, job: Mapping[str, Any], started: str) -> str:
        """Read Kubernetes RBAC with the kubeconfig on this machine. The job names ServiceAccounts, never a credential."""
        if job.get("source") == ldap_read.SOURCE:
            return self._entitlement_ldap(job, started)
        if job.get("source") == vault_read.SOURCE:
            return self._entitlement_vault(job, started)
        setup = self.settings.kubernetes
        redactor = Redactor()
        try:
            if job.get("job_hash") != compute_job_hash(job):
                raise JobAborted("job_hash_mismatch", "The job's hash does not match its contents, so it was not run.")
            if job.get("source") != k8s_read.SOURCE:
                raise JobAborted("unsupported_source", "This runner reads Kubernetes RBAC only.")
            if setup is None:
                raise JobAborted("k8s_not_configured", "This runner has no kubernetes settings. Add kubeconfig and cluster_label "
                                                       "under kubernetes in the runner settings.")
            try:
                principals = k8s_read.principals_of(job.get("agents"))
            except k8s_read.KubeError as exc:
                raise JobAborted("bad_job", str(exc)) from None
        except JobAborted as refusal:
            return self._refuse(job, refusal)
        self.event(job, status="running")
        client = None
        try:
            target = k8s_read.load_kubeconfig(setup.kubeconfig, setup.context)
            redactor = Redactor(set(target.secrets) | {setup.kubeconfig})
            client = k8s_read.KubeClient(target, timeout=self.settings.http_timeout_s, transport=self.kube_transport,
                                         sleep=self.kube_sleep or time.sleep)
            out = k8s_read.read_rbac(client, principals, k8s_read.Limits.from_job(job.get("limits")))
            body = {**self._result_base(job), "started_at": started, "status": "succeeded", "read_at": now_iso(),
                    "capability": k8s_read.CAPABILITY, "protocol": k8s_read.PROTOCOL, "cluster_label": setup.cluster_label,
                    "scope": job.get("scope"), "cluster_fingerprint": k8s_read.fingerprint(target.server, target.ca_sha256, target.context,
                                                                   k8s_read.runner_secret(self.store.dir)),
                    "tls_verified": not target.insecure, **out}
            if target.insecure:     # the cluster was never verified: the read can show a different cluster's bindings
                body["complete"] = False
                body["incomplete"] = (body.get("incomplete") or []) + [
                    "TLS verification is off in the kubeconfig (insecure-skip-tls-verify), so the cluster was not verified"]
            if not target.ca_sha256 and not target.insecure:
                body["complete"] = False
                body["incomplete"] = (body.get("incomplete") or []) + [
                    "The kubeconfig names no cluster CA certificate, so the cluster's identity could not be established"]
            status = "succeeded"
        except k8s_read.KubeError as exc:
            body, status = self._failed(job, "k8s_read_failed", redactor(str(exc)), started), "failed"
        except Exception as exc:  # the type name is safe, the text may hold the cluster address or a token
            log.error("entitlement read failed job=%s type=%s", job.get("job_id"), type(exc).__name__)
            body, status = self._failed(job, "runner_error", "The runner hit an unexpected error: " + type(exc).__name__ + ".", started), "failed"
        finally:
            if client is not None:
                client.close()
        return self._finish_entitlement(job, body, status)

    def _entitlement_ldap(self, job: Mapping[str, Any], started: str) -> str:
        """Read Active Directory groups with the bind account on this machine (AE-9b). The job names accounts, never a credential."""
        setup = self.settings.ldap
        principals, refused = self._vet_entitlement(
            job, setup, "ldap_not_configured", "This runner has no ldap settings. Add server, base_dn, bind_dn and "
            "directory_label under ldap in the runner settings.", ldap_read.principals_of, ldap_read.LdapError)
        if refused:
            return refused
        self.event(job, status="running")
        directory, redactor = None, Redactor()
        try:
            password = setup.password(self.environ)
            redactor = Redactor({password, setup.bind_dn, setup.server})
            make = self.ldap_directory or (lambda st, pw: ldap_read.Ldap3Directory(st, pw, timeout=self.settings.http_timeout_s))
            directory = make(setup, password)
            out = ldap_read.read_memberships(directory, principals, ldap_read.Limits.from_job(job.get("limits")))
            body = {**self._result_base(job), "started_at": started, "status": "succeeded", "read_at": now_iso(),
                    "capability": ldap_read.CAPABILITY, "protocol": ldap_read.PROTOCOL, "directory_label": setup.directory_label,
                    "scope": job.get("scope"), **out}
            status = "succeeded"
        except (ldap_read.LdapError, SettingsError) as exc:
            body, status = self._failed(job, "ldap_read_failed", redactor(str(exc)), started), "failed"
        except Exception as exc:  # the type name is safe, the text may hold the server address or the account
            log.error("entitlement read failed job=%s type=%s", job.get("job_id"), type(exc).__name__)
            body, status = self._failed(job, "runner_error", "The runner hit an unexpected error: " + type(exc).__name__ + ".", started), "failed"
        finally:
            if directory is not None:
                directory.close()
        return self._finish_entitlement(job, body, status)

    def _entitlement_vault(self, job: Mapping[str, Any], started: str) -> str:
        """AE-9c: read Vault policies with the token on this machine. The job names `mount/role` values, never a credential."""
        setup = self.settings.vault
        principals, refused = self._vet_entitlement(
            job, setup, "vault_not_configured", "This runner has no vault settings. Add address, cluster_label and "
            "token_file (or token_env) under vault in the runner settings.", vault_read.principals_of, vault_read.VaultError)
        if refused:
            return refused
        self.event(job, status="running")
        client, redactor = None, Redactor()
        try:
            target = vault_read.load_target(setup.address, token_file=setup.token_file, token_env=setup.token_env,
                                            ca_file=setup.ca_file, environ=dict(self.environ))
            redactor = Redactor(set(target.secrets) | {setup.address, setup.token_file or ""})
            client = vault_read.VaultClient(target, timeout=self.settings.http_timeout_s, transport=self.vault_transport,
                                            sleep=self.kube_sleep or time.sleep)
            out = vault_read.read_vault(client, principals, vault_read.Limits.from_job(job.get("limits")))
            body = {**self._result_base(job), "started_at": started, "status": "succeeded", "read_at": now_iso(),
                    "capability": vault_read.CAPABILITY, "protocol": vault_read.PROTOCOL, "cluster_label": setup.cluster_label,
                    "scope": job.get("scope"), "cluster_fingerprint": vault_read.fingerprint(target.address, target.ca_sha256),
                    **out}
            status = "succeeded"
        except vault_read.VaultError as exc:
            body, status = self._failed(job, "vault_read_failed", redactor(str(exc)), started), "failed"
        except Exception as exc:  # the type name is safe, the text may hold the Vault address or the token
            log.error("entitlement read failed job=%s type=%s", job.get("job_id"), type(exc).__name__)
            body, status = self._failed(job, "runner_error", "The runner hit an unexpected error: " + type(exc).__name__ + ".", started), "failed"
        finally:
            if client is not None:
                client.close()
        return self._finish_entitlement(job, body, status)

    def _vet_entitlement(self, job: Mapping[str, Any], setup: Any, code: str, missing: str, principals_of: Any,
                         error: type[Exception]) -> tuple[Any, Optional[str]]:
        """(principals, None), or (None, "refused") after the refusal was recorded: the hash must match, the source must be set up
        on this machine and the job must name only identities this reader can read."""
        try:
            if job.get("job_hash") != compute_job_hash(job):
                raise JobAborted("job_hash_mismatch", "The job's hash does not match its contents, so it was not run.")
            if setup is None:
                raise JobAborted(code, missing)
            try:
                return principals_of(job.get("agents")), None
            except error as exc:
                raise JobAborted("bad_job", str(exc)) from None
        except JobAborted as refusal:
            return None, self._refuse(job, refusal)

    def _finish_entitlement(self, job: Mapping[str, Any], body: dict[str, Any], status: str) -> str:
        body["finished_at"] = now_iso()
        self._post_result(job, body)
        self.event(job, status=status, code=(body.get("failure") or {}).get("code") or "", records=len(body.get("bindings", [])))
        return status

    # ---- vetting --------------------------------------------------------

    def _refuse(self, job: Mapping[str, Any], refusal: JobAborted) -> str:
        self.event(job, status="refused", code=refusal.code)
        self._post_result(job, {**self._result_base(job), "status": "refused", "reason": refusal.message,
                                "failure": {"code": refusal.code, "message": refusal.message},
                                "started_at": now_iso(), "finished_at": now_iso()})
        return "refused"

    def _vet(self, job: Mapping[str, Any]) -> SourceSetup:
        if job.get("kind") not in KINDS:
            raise JobAborted("unsupported_kind", "This runner does not run jobs of kind " + str(job.get("kind"))[:40] + ".")
        if job.get("job_hash") != compute_job_hash(job):
            raise JobAborted("job_hash_mismatch", "The job's hash does not match its contents, so it was not run.")
        ref = str(job.get("config_ref") or "")
        sid = ref.removeprefix("source:") if ref.startswith("source:") else str(job.get("source_id") or "")
        setup = self.settings.sources.get(sid)
        if setup is None:
            raise JobAborted("source_not_set_up", f"This runner has no settings for source {sid}. Add it under sources in the runner settings.")
        try:
            repo, digest = parse_image(str(job.get("image_ref") or ""))
        except ConnectorError:
            raise JobAborted("image_not_pinned", NOT_PINNED) from None
        if (repo, digest) != parse_image(setup.image):
            raise JobAborted("image_not_pinned", NOT_PINNED)
        if job.get("kind") == "connector_sync" and job.get("payload_mode", "rows") not in PAYLOAD_MODES:
            raise JobAborted("payload_mode_unsupported", "This runner does not support the payload mode " + str(job.get("payload_mode"))[:30] + ".")
        return setup

    def _driver(self, setup: SourceSetup, job: Mapping[str, Any]) -> Driver:
        caps = job.get("caps") or {}
        lease = float(job.get("lease_seconds") or 1800)
        budget = min(float(caps.get("max_seconds") or lease), max(lease - 30.0, 10.0))
        make = self.driver_factory or AirbyteDockerDriver
        return make(
            setup.image, network=self.settings.network, memory=self.settings.memory, timeout_s=budget,
            pull_policy=self.settings.pull_policy, docker_bin=self.settings.docker_bin,
        )

    def _with_public(self, job: Mapping[str, Any], setup: SourceSetup, config: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
        """Add Coriqo's advisory non-secret fields. The local config must be complete on its own.

        A key is merged only if the customer listed it in this source's `public_keys`, it is a scalar, it is not
        already set locally, and it is not secret-named or a network/transport key. Refused names go in one event."""
        if not setup.public_keys:
            return config
        resp = self.link.request("GET", self._path(str(job["job_id"]), "config_public"))
        if resp.status_code >= 300:
            return config
        try:
            public = resp.json()
        except ValueError:
            return config
        if isinstance(public, dict) and isinstance(public.get("config_public"), dict):
            public = public["config_public"]
        secret = {n.lower() for n in secret_field_names(spec)}
        allowed = set(setup.public_keys)
        merged, refused = dict(config), []
        for key, value in (public if isinstance(public, dict) else {}).items():
            low = str(key).lower()
            ok = (key in allowed and isinstance(value, (str, int, float, bool)) and low not in secret
                  and not _forbidden_key(low))
            if not ok:
                refused.append(str(key)[:30])
            elif key not in merged:
                merged[key] = value
        if refused:
            self.event(job, status="running", code="config_public_refused", streams=",".join(sorted(refused))[:80], records=len(refused))
        return merged

    # ---- check ----------------------------------------------------------

    def _check(self, job: Mapping[str, Any], driver: Driver, config: dict[str, Any]) -> dict[str, Any]:
        started = now_iso()
        status = driver.check(config)
        body = {**self._result_base(job), "started_at": started, "ok": status.ok, "message": status.message,
                "status": "succeeded" if status.ok else "failed", "streams": []}
        if not status.ok:
            body["failure"] = {"code": "check_failed", "message": status.message}
            return body
        body["streams"] = [
            {"name": s.get("name"), "namespace": s.get("namespace"), "supported_sync_modes": s.get("supported_sync_modes", []),
             "primary_key": s.get("source_defined_primary_key") or [], "json_schema": s.get("json_schema") or {}}
            for s in driver.discover(config).streams
        ]
        return body

    # ---- sync -----------------------------------------------------------

    def _plan(self, job: Mapping[str, Any], driver: Driver, config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, _Stream]]:
        wanted = job.get("streams") or []
        if not wanted:
            raise JobAborted("no_streams", "The job names no tables to read.")
        catalog = driver.discover(config)
        entries: list[dict[str, Any]] = []
        streams: dict[str, _Stream] = {}
        for item in wanted:
            try:
                cat = configured_catalog(catalog, [item["name"]], item.get("sync_mode") or "incremental",
                                         [item["cursor_field"]] if isinstance(item.get("cursor_field"), str) else item.get("cursor_field"))
            except KeyError:
                raise JobAborted("table_not_found", f"The source does not list a table named {item['name']}.") from None
            entry = cat["streams"][0]
            entries.append(entry)
            s = entry["stream"]
            streams[item["name"]] = _Stream(item["name"], s.get("namespace"), entry["primary_key"], entry["sync_mode"], entry["cursor_field"])
        return {"streams": entries}, streams

    def _sync(self, job: Mapping[str, Any], setup: SourceSetup, driver: Driver, config: dict[str, Any], spec: Any, started: str) -> dict[str, Any]:
        catalog, streams = self._plan(job, driver, config)
        wanted = {s["name"]: s for s in job["streams"]}
        lost = []
        for name, st in streams.items():
            expected = wanted[name].get("last_state_hash")
            if st.mode == "incremental" and expected and self._state_hash(setup, st) != expected:
                st.state_lost = True
                lost.append(name)
        if lost and not job.get("resume_after_state_lost"):
            self.event(job, status="state_lost", streams=",".join(lost)[:80])
            return {**self._result_base(job), "started_at": started, "status": "state_lost", "payload_mode": job.get("payload_mode", "rows"),
                    "streams": [self._stream_row(s, wanted[s.name]) for s in streams.values()],
                    "failure": {"code": "state_lost", "message": "This runner has no saved position for " + ", ".join(lost) + ". Nothing was read. Resume in Coriqo to read the table from the start."}}
        for st in streams.values():
            if st.state_lost:  # an admin chose Resume: read from the start, and the result says so
                st.mode = "full_refresh"
                for entry in catalog["streams"]:
                    if entry["stream"]["name"] == st.name:
                        entry["sync_mode"], entry["cursor_field"] = "full_refresh", []
        saved = self.store.load_list(setup.source_id, [(s.namespace, s.name) for s in streams.values() if not s.state_lost])
        caps = job.get("caps") or {}
        max_rows, max_bytes = int(caps.get("max_rows_per_stream") or 0), int(caps.get("max_bytes") or 0)
        full = (job.get("payload_mode") or "rows") == "rows"
        total_bytes = batches = 0
        gen = driver.read(config, catalog, saved or None)
        try:
            for msg in gen:
                if isinstance(msg, Record):
                    st = streams.get(msg.stream)
                    if st is None or st.stopped_by_cap:
                        continue
                    digest = row_hash(msg.data)
                    rid = record_id_of(st.primary_key, msg.data, digest)
                    if rid in st.ids:
                        continue
                    if max_rows and len(st.ids) >= max_rows:
                        st.stopped_by_cap = "rows"
                        if all(s.stopped_by_cap for s in streams.values()):
                            break
                        continue
                    size = len(json.dumps(msg.data, default=str))
                    if max_bytes and total_bytes + size > max_bytes:
                        for s in streams.values():
                            s.stopped_by_cap = s.stopped_by_cap or "bytes"
                        break
                    total_bytes += size
                    st.ids.add(rid)
                    st.lines.add(f"{rid}:{digest}")
                    item = {"record_id": rid, "row_sha256": digest, "extracted_at": _emitted(msg.emitted_at)}
                    if full:
                        item["row"] = msg.data
                    st.buffer.append(item)
                    st.buffer_bytes += size
                    if len(st.buffer) >= self.settings.batch_rows or st.buffer_bytes >= self.settings.batch_bytes:
                        batches += self._flush(job, st)
                elif isinstance(msg, State):
                    st = streams.get(msg.stream or "")
                    if st is not None:
                        st.state = msg
                elif isinstance(msg, TraceError):
                    log.warning("connector error job=%s stream=%s type=%s", job.get("job_id"), msg.stream, msg.failure_type)
                elif isinstance(msg, Log):
                    log.debug("connector log level=%s", msg.level)
        finally:
            gen.close()  # kills the container when a cap stopped the read early
        for st in streams.values():
            batches += self._flush(job, st)
        self.event(job, status="streaming", batches=batches, bytes=total_bytes)
        self._pending = {s.name: s.state for s in streams.values() if s.state is not None and not s.stopped_by_cap}
        return {**self._result_base(job), "started_at": started, "status": "succeeded",
                "image_digest": parse_image(setup.image)[1], "connector_version": _tag(setup.image),
                "protocol_version": spec.protocol_version, "payload_mode": job.get("payload_mode", "rows"),
                "streams": [self._stream_row(s, wanted[s.name]) for s in streams.values()]}

    def _stream_row(self, st: _Stream, want: Mapping[str, Any]) -> dict[str, Any]:
        stream_hash, seen = stream_hashes(st.lines, st.ids)
        row = {"name": st.name, "records": len(st.ids), "stream_hash": stream_hash, "seen_ids_hash": seen,
               "state_hash": ("sha256:" + self._hash_state(st.state)) if st.state is not None and not st.stopped_by_cap else None,
               "stopped_by_cap": st.stopped_by_cap, "sync_mode": st.mode, "log_position_first": None, "log_position_last": None}
        if st.state_lost:
            row.update(state_lost=True, full_reread=True)
        return row

    def _flush(self, job: Mapping[str, Any], st: _Stream) -> int:
        if not st.buffer:
            return 0
        body = {"stream": st.name, "seq": st.seq, "records": st.buffer,
                "batch_sha256": sha(canonical_bytes({"records": st.buffer}).decode("utf-8"))}
        resp = self.link.request("POST", self._path(str(job["job_id"]), "batches"), body)
        if resp.status_code >= 300:  # no acknowledgement: stop here, the cursor stays where it was
            raise JobAborted("batch_not_acknowledged", f"Coriqo did not accept batch {st.seq} of {st.name} (HTTP {resp.status_code}).")
        st.seq += 1
        st.buffer, st.buffer_bytes = [], 0
        return 1

    def _failed(self, job: Mapping[str, Any], code: str, message: str, started: str) -> dict[str, Any]:
        return {**self._result_base(job), "started_at": started, "status": "failed", "streams": [],
                "failure": {"code": code, "message": message[:600]}}

    # ---- state ----------------------------------------------------------

    @staticmethod
    def _hash_state(state: Optional[State]) -> str:
        return sha(canonical_bytes({"state": state.state if state else None}).decode("utf-8"))

    def _state_hash(self, setup: SourceSetup, st: _Stream) -> Optional[str]:
        inner = self.store.load(setup.source_id, st.namespace, st.name)
        return None if inner is None else "sha256:" + self._hash_state(State(inner, st.name, st.namespace))

    def _commit_states(self, source: str) -> None:
        for state in self._pending.values():
            self.store.save(source, state)
        self._pending = {}

    def _breaker_note(self, source: str, ok: bool) -> None:
        failures, until = self.breaker.get(source, (0, 0.0))
        if ok:
            self.breaker.pop(source, None)
            return
        failures += 1
        until = self.clock() + self.settings.breaker_cooldown_s if failures >= self.settings.breaker_failures else until
        self.breaker[source] = (0 if failures >= self.settings.breaker_failures else failures, until)


def _emitted(ms: Optional[int]) -> Optional[str]:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat().replace("+00:00", "Z")


def _tag(image: str) -> Optional[str]:
    repo = image.partition("@")[0]
    return repo.rsplit(":", 1)[1] if ":" in repo.rsplit("/", 1)[-1] else None
