"""Run an Airbyte source connector image directly with `docker run`, no platform.

Per the spike (`Internal_doc/connector_runner_spec.md`, "Spike result"). Each
call is one `docker run --rm -i`; stdout is JSON protocol lines.

Rules this driver holds to:
- The image is `repo@sha256:digest`. A tag-only reference is refused, and the
  pulled image's digest must match before anything runs.
- Config, catalog and state reach the container as read-only mounted files
  (0600) in a private temp directory removed afterwards; never on the command
  line or in the environment.
- Every run has a wall-clock limit; at the limit the container is killed.
- The container runs read-only with a tmpfs /tmp, no capabilities, no new
  privileges and a memory limit.
- Text from the connector (LOG, TRACE, stderr, errors) is scrubbed of config
  secrets and of every field the spec marks `airbyte_secret`.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Iterator, Optional

from .causes import explain_exit_code, explain_text
from .driver import Driver
from .errors import (
    ConnectorError, ConnectorFailed, ConnectorOutputTooLarge, ConnectorTimeout, ImageRefused, ProtocolError,
)
from .messages import (
    Catalog, ConnectionStatus, Log, Message, Record, RunInfo, Spec, State, TraceError,
)
from .redact import Redactor, secret_field_names, secret_values

_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:\-]*$")
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
PULL_POLICIES = ("missing", "always", "never")
_STDERR_TAIL = 8192


def parse_image(image: str) -> tuple[str, str]:
    """Split `repo[:tag]@sha256:digest` into (repo, digest); refuse anything else."""
    repo, sep, digest = image.partition("@")
    if not sep or not repo or not _REPO.match(repo) or not _DIGEST.match(digest):
        raise ImageRefused(
            "The connector image must be pinned by digest, written repository@sha256:<64 hex characters>. "
            "A tag such as :3.8.7 can be moved to different code, so it is refused. "
            "Look the digest up with the image's registry and enter it in the runner's source settings."
        )
    return repo, digest


def _d(value: Any, what: str) -> dict[str, Any]:
    """A nested protocol member that must be an object (absent counts as empty)."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    raise ProtocolError(f"The connector sent a {what} message with an unexpected shape, so the run was stopped.")


class AirbyteDockerDriver(Driver):
    def __init__(
        self,
        image: str,
        *,
        network: str = "bridge",
        memory: str = "512m",
        timeout_s: float = 600.0,
        pull_policy: str = "missing",
        docker_bin: str = "docker",
        max_line_bytes: int = 16 * 1024 * 1024,
        spec: Optional[Spec] = None,
        user: Optional[str] = None,
    ):
        self._repo, self._digest = parse_image(image)
        if pull_policy not in PULL_POLICIES:
            raise ValueError(f"pull_policy must be one of {PULL_POLICIES}.")
        self.image = image
        self.network = network
        self.memory = memory
        self.timeout_s = timeout_s
        self.pull_policy = pull_policy
        self.docker_bin = docker_bin
        self.max_line_bytes = max_line_bytes
        self._spec = spec
        self._image_verified = False
        # A 0600 file mounted from a Linux host is only readable by the container
        # user if the uids match, so on Linux the container runs as the host user.
        if user is None and sys.platform.startswith("linux") and hasattr(os, "getuid"):
            user = f"{os.getuid()}:{os.getgid()}"
        self.user = user
        self.last_run = RunInfo()

    # ---- image pinning -------------------------------------------------

    def _docker(self, *args: str, timeout: float = 600.0) -> subprocess.CompletedProcess:
        try:
            return subprocess.run([self.docker_bin, *args], capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError:
            raise ConnectorError(
                f"The docker command was not found ({self.docker_bin}). Install Docker on this machine or give the full path to it."
            ) from None
        except subprocess.TimeoutExpired:
            raise ConnectorTimeout(f"Docker did not finish `{args[0]}` within {int(timeout)} seconds.") from None

    def _local_digests(self) -> Optional[list[str]]:
        p = self._docker("image", "inspect", "--format", "{{json .RepoDigests}}", "--", self.image, timeout=60)
        if p.returncode != 0:
            return None
        try:
            value = json.loads(p.stdout.strip() or "[]")
        except ValueError:
            return []
        return [str(v) for v in value] if isinstance(value, list) else []

    def ensure_image(self) -> None:
        """Pull per policy, then refuse unless the local image has the pinned digest."""
        if self._image_verified:
            return
        digests = None if self.pull_policy == "always" else self._local_digests()
        if digests is None:
            if self.pull_policy == "never":
                raise ImageRefused(
                    "The connector image is not on this machine and the pull policy is never. Pull it first or change the pull policy."
                )
            p = self._docker("pull", "--quiet", "--", self.image)
            if p.returncode != 0:
                raise ConnectorError(
                    "Docker could not pull the connector image. Check the machine can reach the registry and the digest is right. "
                    + (p.stderr.strip().splitlines() or [""])[-1][:200]
                )
            digests = self._local_digests() or []
        if not any(d.endswith("@" + self._digest) or d == self._digest for d in digests):
            raise ImageRefused(
                f"The image on this machine does not have the pinned digest {self._digest}. It was not run. "
                "Remove the local image and pull again, or update the pinned digest if the change is expected."
            )
        self._image_verified = True

    # ---- one container run ----------------------------------------------

    def _redactor(self, config: Optional[dict[str, Any]]) -> Redactor:
        if config is None:
            return Redactor()
        names = secret_field_names(self._spec.spec) if self._spec is not None else set()
        return Redactor(secret_values(config, names))

    def _run(
        self,
        command: list[str],
        files: dict[str, Any],
        redact: Redactor,
        config: Optional[dict[str, Any]],
    ) -> Iterator[dict[str, Any] | Log]:
        """Yield each parsed JSON object (a dict) or a Log for a line that was not JSON.

        Raises at the end if the run timed out, exited non-zero without a result
        the caller handles, or dropped an oversized line. `self.last_run` is set.
        """
        self.ensure_image()
        info = self.last_run = RunInfo()
        name = "cr-connector-" + secrets.token_hex(6)
        tmpdir = tempfile.mkdtemp(prefix="cr-run-")
        proc: Optional[subprocess.Popen] = None
        timer: Optional[threading.Timer] = None
        # Rolling byte buffer of stderr: bounded no matter how the connector writes (no newline, endless output).
        # It keeps more than the tail by the longest secret form, so redacting the whole buffer before the final
        # cut can never leave half a secret at the edge of what is shown.
        stderr_keep = _STDERR_TAIL * 4 + redact.longest + 64
        stderr_buf = bytearray()
        try:
            os.chmod(tmpdir, 0o700)
            args = [
                self.docker_bin, "run", "--rm", "-i", "--name", name,
                "--read-only", "--tmpfs", "/tmp", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges",
                "--memory", self.memory, "--memory-swap", self.memory, "--pids-limit", "512",
                "--network", self.network,
            ]
            if self.user:
                args += ["--user", self.user]
            for fname, content in files.items():
                path = os.path.join(tmpdir, fname)
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(content, fh)
                args += ["-v", f"{path}:/secrets/{fname}:ro"]
            args += ["--", self.image, *command]
            try:
                proc = subprocess.Popen(
                    args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
            except FileNotFoundError:
                raise ConnectorError(
                    f"The docker command was not found ({self.docker_bin}). Install Docker on this machine or give the full path to it."
                ) from None

            def kill() -> None:
                info.timed_out = True
                try:
                    subprocess.run([self.docker_bin, "kill", name], capture_output=True, timeout=30)
                except Exception:
                    pass
                try:
                    proc.kill()  # type: ignore[union-attr]
                except Exception:
                    pass

            timer = threading.Timer(self.timeout_s, kill)
            timer.daemon = True
            timer.start()

            def drain() -> None:
                assert proc is not None and proc.stderr is not None
                while True:
                    chunk = proc.stderr.read1(65536)
                    if not chunk:
                        break
                    stderr_buf.extend(chunk)
                    if len(stderr_buf) > stderr_keep:
                        del stderr_buf[: len(stderr_buf) - stderr_keep]

            t_err = threading.Thread(target=drain, daemon=True)
            t_err.start()

            assert proc.stdout is not None
            limit = self.max_line_bytes
            while True:
                raw = proc.stdout.readline(limit + 1)
                if not raw:
                    break
                if len(raw) > limit and not raw.endswith(b"\n"):
                    info.oversized_lines += 1
                    while True:  # discard the rest of the line without keeping it
                        rest = proc.stdout.readline(limit)
                        if not rest or rest.endswith(b"\n"):
                            break
                    yield Log("ERROR", f"A line over {limit} bytes from the connector was dropped.")
                    continue
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except (ValueError, RecursionError):
                    info.non_json_lines += 1
                    yield Log("WARN", "Ignored a line that is not protocol JSON: " + redact(line)[:200])
                    continue
                if isinstance(obj, dict):
                    yield obj
            proc.wait()
            t_err.join(timeout=5)
            info.exit_code = proc.returncode
            info.stderr_tail = redact(bytes(stderr_buf).decode("utf-8", "replace"))[-_STDERR_TAIL:]
            if info.timed_out:
                raise ConnectorTimeout(
                    f"The connector did not finish within {int(self.timeout_s)} seconds and was stopped. "
                    "Raise the time limit for this source or read fewer tables per run."
                )
            if info.oversized_lines:
                raise ConnectorOutputTooLarge(
                    f"{info.oversized_lines} line(s) from the connector were over {self.max_line_bytes} bytes and dropped, so this run is incomplete. "
                    "Raise the line size limit or exclude the table with very large rows."
                )
        finally:
            if timer is not None:
                timer.cancel()
            if proc is not None:
                if proc.poll() is None or info.timed_out:
                    # Unconditional: a kill that raced container creation leaves a live container.
                    for verb in (("kill",), ("rm", "-f")):
                        try:
                            subprocess.run([self.docker_bin, *verb, name], capture_output=True, timeout=30)
                        except Exception:
                            pass
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
            if proc is not None:
                for stream in (proc.stdout, proc.stderr):
                    try:
                        if stream:
                            stream.close()
                    except Exception:
                        pass
            shutil.rmtree(tmpdir, ignore_errors=True)

    # ---- protocol -------------------------------------------------------

    def _trace_error(self, obj: dict[str, Any], redact: Redactor, config: Optional[dict[str, Any]]) -> Optional[TraceError]:
        trace = _d(obj.get("trace"), "TRACE")
        if trace.get("type") != "ERROR":
            return None
        err = _d(trace.get("error"), "TRACE")
        message = redact(str(err.get("message") or ""))
        internal = redact(str(err.get("internal_message") or ""))
        failure = str(err.get("failure_type") or "")
        desc = _d(err.get("stream_descriptor"), "TRACE")
        return TraceError(
            message=message,
            internal_message=internal,
            stack_trace=redact(str(err.get("stack_trace") or "")),
            failure_type=redact(failure),
            stream=redact(str(desc["name"])) if desc.get("name") is not None else None,
            namespace=redact(str(desc["namespace"])) if desc.get("namespace") is not None else None,
            cause=explain_text(message + "\n" + internal, config, failure),
        )

    def _messages(
        self, command: list[str], files: dict[str, Any], config: Optional[dict[str, Any]],
    ) -> Iterator[Any]:
        """Typed messages. Yields Spec/ConnectionStatus/Catalog too; raises ConnectorFailed
        on a non-zero exit after the stream ends."""
        redact = self._redactor(config)
        last_error: Optional[TraceError] = None
        got_status = False
        for obj in self._run(command, files, redact, config):
            if isinstance(obj, Log):
                yield obj
                continue
            kind = obj.get("type")
            if kind == "LOG":
                log = _d(obj.get("log"), "LOG")
                yield Log(str(log.get("level") or "INFO"), redact(str(log.get("message") or "")))
            elif kind == "RECORD":
                rec = _d(obj.get("record"), "RECORD")
                data = rec.get("data")
                if not isinstance(data, dict):
                    raise ProtocolError("The connector sent a row whose data is not an object, so the run was stopped.")
                yield Record(str(rec.get("stream") or ""), rec.get("namespace"), data, rec.get("emitted_at"))
            elif kind == "STATE":
                inner = obj.get("state")
                if isinstance(inner, dict):
                    desc = _d(_d(inner.get("stream"), "STATE").get("stream_descriptor"), "STATE")
                    yield State(inner, desc.get("name"), desc.get("namespace"))
            elif kind == "TRACE":
                te = self._trace_error(obj, redact, config)
                if te is not None:
                    last_error = te
                    yield te
            elif kind == "SPEC":
                spec = _d(obj.get("spec"), "SPEC")
                yield Spec(spec, spec.get("protocol_version"))
            elif kind == "CONNECTION_STATUS":
                got_status = True
                cs = _d(obj.get("connectionStatus"), "CONNECTION_STATUS")
                ok = cs.get("status") == "SUCCEEDED"
                raw_msg = redact(str(cs.get("message") or ""))
                cause = None if ok else explain_text(raw_msg, config)
                if ok:
                    text = "The connection works."
                elif cause is not None:
                    text = cause.text
                else:
                    text = raw_msg or "The connector reported that the connection failed and gave no reason."
                yield ConnectionStatus(ok, text, cause)
            elif kind == "CATALOG":
                yield Catalog(list(_d(obj.get("catalog"), "CATALOG").get("streams") or []))
        code = self.last_run.exit_code or 0
        if code != 0 and not got_status:
            cause = (last_error.cause if last_error and last_error.cause else None) or explain_exit_code(code, self.memory)
            detail = self.last_run.stderr_tail.strip().splitlines()[-1:] or [""]
            raise ConnectorFailed(f"{cause.text} (exit code {code}) {detail[0][:200]}".strip(), code, cause)

    def _one(self, kind: type, command: list[str], files: dict[str, Any], config: Optional[dict[str, Any]]) -> Any:
        found = None
        for m in self._messages(command, files, config):
            if isinstance(m, kind):
                found = m
        if found is None:
            raise ProtocolError(f"The connector finished without sending the expected {kind.__name__} result.")
        return found

    def spec(self) -> Spec:
        if self._spec is None:
            self._spec = self._one(Spec, ["spec"], {}, None)
        assert self._spec is not None
        return self._spec

    def _ensure_spec_for_redaction(self) -> None:
        if self._spec is None:
            try:
                self.spec()
            except ConnectorError:
                pass  # fall back to the name heuristic alone

    def check(self, config: dict[str, Any]) -> ConnectionStatus:
        self._ensure_spec_for_redaction()
        try:
            return self._one(ConnectionStatus, ["check", "--config", "/secrets/config.json"], {"config.json": config}, config)
        except ConnectorFailed as exc:
            return ConnectionStatus(False, str(exc), exc.cause)
        except ProtocolError as exc:
            return ConnectionStatus(False, str(exc))

    def discover(self, config: dict[str, Any]) -> Catalog:
        self._ensure_spec_for_redaction()
        return self._one(Catalog, ["discover", "--config", "/secrets/config.json"], {"config.json": config}, config)

    def read(
        self,
        config: dict[str, Any],
        catalog: dict[str, Any],
        state: Optional[list[dict[str, Any]]] = None,
    ) -> Iterator[Message]:
        self._ensure_spec_for_redaction()
        files: dict[str, Any] = {"config.json": config, "catalog.json": catalog}
        cmd = ["read", "--config", "/secrets/config.json", "--catalog", "/secrets/catalog.json"]
        if state:
            files["state.json"] = state
            cmd += ["--state", "/secrets/state.json"]
        # A State is held back until the run ends cleanly, so a caller that saves each
        # State never stores a cursor for a run that timed out, dropped lines or failed.
        held: list[State] = []
        for m in self._messages(cmd, files, config):
            if isinstance(m, State):
                held.append(m)
            elif isinstance(m, (Record, TraceError, Log)):
                yield m
        yield from held
