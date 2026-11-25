"""A minimal MCP client that lists every tool one server offers.

Used by `coriqo-agents mandate lock|diff|check --offline` (tool pinning). It
speaks just enough of the protocol: initialize, the initialized notification,
and tools/list across every page. Two transports:

* stdio: the launcher `command` is started with a scrubbed environment and
  newline-delimited JSON-RPC 2.0 goes over stdin and stdout.
* Streamable HTTP: one POST per message, JSON or a single-event SSE reply, the
  session id carried forward, https only (plain http only to the local machine
  so tests can run), bounded retries with backoff, jitter and Retry-After.

Running a stdio server runs that server's code. That is why the environment it
sees is scrubbed to the variable names the launcher file lists.

Every failure is one ProbeError with a message a person can act on; the
commands turn it into exit code 2 ("could not ask").
"""
from __future__ import annotations

import json
import os
import queue
import random
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

PROTOCOL_VERSION = "2025-06-18"
MAX_PAGES = 100
MAX_LINE_BYTES = 4 * 1024 * 1024   # one JSON-RPC line from a stdio server
MAX_BODY_BYTES = 4 * 1024 * 1024   # one HTTP reply
OVERALL_FACTOR = 4                 # the whole probe ends within timeout_s * 4
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_RETRY_STATUS = {429, 502, 503, 504}
_sleep = time.sleep  # tests replace this so backoff costs no time


class ProbeError(Exception):
    """The server could not be asked. The message says which server and why."""


@dataclass
class ProbeResult:
    protocol_version: str
    tools: list[dict] = field(default_factory=list)


def _client_version() -> str:
    from . import __version__
    return __version__


def safe_text(value: Any, limit: int = 120) -> str:
    """Text from a server we do not trust, made safe to print: every character that
    is not printable (terminal escape codes, newlines) becomes ?, and it is bounded."""
    t = "".join(c if c.isprintable() else "?" for c in str(value))
    return t if len(t) <= limit else t[: limit - 1] + "…"


def _short(value: Any, limit: int = 200) -> str:
    """Server-supplied text shown in an error: one line, printable, bounded."""
    return safe_text(" ".join(str(value).split()), limit)


def scrubbed_env(entry: dict, environ: dict[str, str] | None = None) -> dict[str, str]:
    """The only variables a stdio server sees: the names in the launcher entry's
    `env` (when set here), a minimal PATH, CI=1. HOME is added by the caller
    because it is a fresh temporary directory."""
    src = os.environ if environ is None else environ
    env = {name: src[name] for name in entry.get("env", []) if name in src}
    env["PATH"] = _minimal_path(entry, src)
    env["CI"] = "1"
    return env


def _minimal_path(entry: dict, src: dict[str, str]) -> str:
    parts = ["/usr/local/bin", "/usr/bin", "/bin"]
    cmd = entry.get("command") or []
    if cmd:
        found = _resolve(cmd[0], src)
        if found:  # keep the directory of the launcher's own program (node, python) reachable
            d = os.path.dirname(found)
            if d and d not in parts:
                parts.insert(0, d)
    return os.pathsep.join(parts)


def _resolve(program: str, src: dict[str, str]) -> str | None:
    if os.sep in program or (os.altsep and os.altsep in program):
        return program if os.path.exists(program) else None
    return shutil.which(program, path=src.get("PATH") or os.defpath)


class _Budget:
    """One wall-clock limit for a whole probe: every page and every retry."""

    def __init__(self, name: str, timeout: float):
        self.name, self.timeout = name, timeout
        self.limit = timeout * OVERALL_FACTOR
        self.end = time.monotonic() + self.limit

    def left(self) -> float:
        left = self.end - time.monotonic()
        if left <= 0:
            raise ProbeError(f"server {self.name}: did not finish within {self.limit:g} seconds in total "
                             f"(4 times timeout_s of {self.timeout:g}). It is answering too slowly; raise "
                             "timeout_s in the launcher file only if that is expected.")
        return left

    def request_window(self) -> float:
        """Seconds one request may take: timeout_s, never past the overall end."""
        return min(self.timeout, self.left())


def _id_matches(msg: Any, rid: int) -> bool:
    # bool and float are not ids: True == 1 and 1.0 == 1 in Python
    return isinstance(msg, dict) and type(msg.get("id")) is int and msg["id"] == rid


def probe(name: str, entry: dict, environ: dict[str, str] | None = None) -> ProbeResult:
    """Ask one launcher entry for its full tool list."""
    try:
        if entry.get("transport") == "http":
            return _probe_http(name, entry, os.environ if environ is None else environ)
        return _probe_stdio(name, entry, os.environ if environ is None else environ)
    except ProbeError:
        raise
    except Exception as exc:  # never let a library error escape as a traceback
        raise ProbeError(f"server {name}: could not be asked: {_short(exc)}") from exc


def _check_result(name: str, method: str, msg: Any) -> dict:
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        raise ProbeError(f"server {name}: the reply to {method} is not JSON-RPC 2.0")
    if "error" in msg:
        err = msg["error"] if isinstance(msg["error"], dict) else {}
        raise ProbeError(f"server {name}: returned an error to {method}: "
                         f"{_short(err.get('message', 'no message'))} (code {_short(err.get('code', '?'), 20)})")
    res = msg.get("result")
    if not isinstance(res, dict):
        raise ProbeError(f"server {name}: the reply to {method} has no result object")
    return res


def _initialize_params() -> dict:
    return {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
            "clientInfo": {"name": "coriqo-agents", "version": _client_version()}}


def _collect(name: str, request, notify) -> ProbeResult:
    """The protocol steps, independent of transport. `request(method, params)`
    returns the parsed JSON-RPC reply; `notify(method)` sends a notification."""
    init = _check_result(name, "initialize", request("initialize", _initialize_params()))
    version = init.get("protocolVersion")
    if not isinstance(version, str) or not version:
        raise ProbeError(f"server {name}: initialize did not say which protocol version it speaks")
    notify("notifications/initialized")
    tools: list[dict] = []
    seen: set[str] = set()
    cursor = None
    for _ in range(MAX_PAGES):
        res = _check_result(name, "tools/list", request("tools/list", {"cursor": cursor} if cursor else {}))
        page = res.get("tools")
        if not isinstance(page, list):
            raise ProbeError(f"server {name}: tools/list did not return a list of tools")
        for t in page:
            if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not t["name"]:
                raise ProbeError(f"server {name}: tools/list returned a tool with no name")
            if t["name"] in seen:
                raise ProbeError(f"server {name}: lists the tool {_short(t['name'], 80)} twice, "
                                 "so a pin could not tell the two apart")
            seen.add(t["name"])
            tools.append(t)
        cursor = res.get("nextCursor")
        if not cursor:
            return ProbeResult(version, tools)
        if not isinstance(cursor, str):
            raise ProbeError(f"server {name}: tools/list returned a page cursor that is not text")
    raise ProbeError(f"server {name}: tools/list went on for more than {MAX_PAGES} pages; stopping")


# ---------------------------------------------------------------- stdio

def _probe_stdio(name: str, entry: dict, src: dict[str, str]) -> ProbeResult:
    cmd = list(entry["command"])
    timeout = float(entry.get("timeout_s", 30))
    program = _resolve(cmd[0], src)
    if program is None:
        raise ProbeError(f"server {name}: cannot start: the program {_short(cmd[0], 80)} was not found. "
                         "Check the command in the launcher file.")
    home = tempfile.mkdtemp(prefix="coriqo-probe-home-")
    env = scrubbed_env(entry, src)
    env["HOME"] = home
    kwargs: dict[str, Any] = {}
    if os.name == "posix":
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen([program] + cmd[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, env=env, **kwargs)
    except OSError as exc:
        shutil.rmtree(home, ignore_errors=True)
        raise ProbeError(f"server {name}: cannot start: {_short(exc)}. Check the command in the launcher file.") from exc
    lines: queue.Queue = queue.Queue(maxsize=64)
    stop = threading.Event()
    budget = _Budget(name, timeout)

    def put(item: Any) -> None:
        while not stop.is_set():
            try:
                lines.put(item, timeout=0.2)
                return
            except queue.Full:
                continue

    def pump() -> None:
        try:
            while not stop.is_set():
                raw = proc.stdout.readline(MAX_LINE_BYTES + 1)  # type: ignore[union-attr]
                if not raw:
                    break
                if len(raw) > MAX_LINE_BYTES and not raw.endswith(b"\n"):
                    put(False)  # a line past the cap: stop reading, the caller raises
                    return
                put(raw)
        except Exception:
            pass
        put(None)

    threading.Thread(target=pump, daemon=True).start()
    next_id = [0]

    def send(obj: dict) -> None:
        try:
            proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))  # type: ignore[union-attr]
            proc.stdin.flush()  # type: ignore[union-attr]
        except (OSError, ValueError) as exc:
            raise ProbeError(f"server {name}: stopped listening before it was asked ({_short(exc)}); "
                             f"it exited with code {proc.poll()}") from exc

    def request(method: str, params: dict) -> Any:
        next_id[0] += 1
        rid = next_id[0]
        send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        deadline = time.monotonic() + budget.request_window()
        while True:
            budget.left()
            left = deadline - time.monotonic()
            if left <= 0:
                raise ProbeError(f"server {name}: did not answer {method} within {timeout:g} seconds. "
                                 "Raise timeout_s in the launcher file if the server is slow to start.")
            try:
                raw = lines.get(timeout=left)
            except queue.Empty:
                continue
            if raw is False:
                raise ProbeError(f"server {name}: wrote a single line longer than {MAX_LINE_BYTES // (1024 * 1024)} MiB "
                                 f"while answering {method}; stopping. A tool list that large is not expected.")
            if raw is None:
                code = proc.wait(timeout=5)
                raise ProbeError(
                    f"server {name}: stopped before it answered {method} (exit code {code}). "
                    "A server is started with only the variables its launcher entry lists under env; "
                    "if it needs one, add its name there.")
            text = raw.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                msg = json.loads(text)
            except ValueError as exc:
                raise ProbeError(f"server {name}: wrote text that is not JSON on its output "
                                 f"while answering {method}") from exc
            if _id_matches(msg, rid) and ("result" in msg or "error" in msg):
                return msg
            if not isinstance(msg, (dict, list)):
                raise ProbeError(f"server {name}: the reply to {method} is not JSON-RPC 2.0")
            # a notification, or a request from the server: not the answer, keep waiting

    def notify(method: str) -> None:
        send({"jsonrpc": "2.0", "method": method})

    try:
        return _collect(name, request, notify)
    finally:
        stop.set()
        _kill(proc)
        shutil.rmtree(home, ignore_errors=True)


def _kill(proc: subprocess.Popen) -> None:
    try:
        if proc.stdin:
            proc.stdin.close()
    except OSError:
        pass
    if proc.poll() is None:
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except (OSError, ProcessLookupError):
            pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    try:
        if proc.stdout:
            proc.stdout.close()
    except OSError:
        pass


# ---------------------------------------------------------------- http

def _check_url(name: str, url: str) -> None:
    u = urlparse(url)
    if u.scheme == "https" and u.hostname:
        return
    if u.scheme == "http" and u.hostname in _LOCAL_HOSTS:
        return
    raise ProbeError(f"server {name}: the URL must start with https:// (plain http is allowed only for "
                     "localhost). Fix url in the launcher file.")


def _sse_reply(text: str, rid: int) -> Any:
    for block in text.replace("\r\n", "\n").split("\n\n"):
        data = "\n".join(ln[5:].lstrip(" ") for ln in block.split("\n") if ln.startswith("data:"))
        if not data:
            continue
        try:
            msg = json.loads(data)
        except ValueError:
            continue
        if _id_matches(msg, rid):
            return msg
    return None


def _read_reply(name: str, r: Any, payload: dict, budget_end: float) -> Any:
    """Read one reply under a byte cap and a wall-clock deadline. An event stream is
    left as soon as the reply with the matching id has arrived."""
    method = payload["method"]
    sse = "text/event-stream" in r.headers.get("Content-Type", "").lower()
    buf = bytearray()
    for chunk in r.iter_bytes():
        buf.extend(chunk)
        if len(buf) > MAX_BODY_BYTES:
            raise ProbeError(f"server {name}: the reply to {method} is larger than "
                             f"{MAX_BODY_BYTES // (1024 * 1024)} MiB; stopping.")
        if time.monotonic() > budget_end:
            raise ProbeError(f"server {name}: did not finish sending the reply to {method} in time. "
                             "Raise timeout_s in the launcher file if the server is slow.")
        if sse and b"\n\n" in bytes(buf[-(len(chunk) + 4):]).replace(b"\r\n", b"\n"):
            msg = _sse_reply(buf.decode("utf-8", errors="replace"), payload["id"])
            if msg is not None:
                return msg
    text = buf.decode("utf-8", errors="replace")
    if sse:
        msg = _sse_reply(text + "\n\n", payload["id"])
        if msg is None:
            raise ProbeError(f"server {name}: the event stream held no reply to {method}")
        return msg
    try:
        return json.loads(text)
    except ValueError as exc:
        raise ProbeError(f"server {name}: the reply to {method} is not JSON") from exc


def _probe_http(name: str, entry: dict, src: dict[str, str]) -> ProbeResult:
    import httpx

    url = entry["url"]
    timeout = float(entry.get("timeout_s", 30))
    attempts = int(entry.get("max_attempts", 3))
    _check_url(name, url)
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json",
               "User-Agent": f"coriqo-agents/{_client_version()}"}
    env_names = entry.get("env") or []
    token_var = env_names[0] if env_names else None
    if token_var:
        token = src.get(token_var)
        if not token:
            raise ProbeError(f"server {name}: needs a token and the environment variable {token_var} is not set. "
                             f"Set {token_var} in this shell or in the job's secrets, then run it again.")
        headers["Authorization"] = f"Bearer {token}"
    state: dict[str, Any] = {"id": 0}
    budget = _Budget(name, timeout)

    def post(client: "httpx.Client", payload: dict, want_reply: bool) -> Any:
        last = "no attempt was made"
        for attempt in range(1, attempts + 1):
            delay = None
            window = budget.request_window()
            end = time.monotonic() + window
            try:
                with client.stream("POST", url, content=json.dumps(payload), headers=headers,
                                   timeout=httpx.Timeout(window)) as r:
                    if r.status_code in _RETRY_STATUS:
                        last = f"HTTP {r.status_code}"
                        try:
                            delay = max(0.0, min(float(r.headers.get("Retry-After", "")), timeout))
                        except ValueError:
                            delay = None
                    elif r.status_code in (401, 403):
                        hint = (f"check the token in {token_var}" if token_var
                                else "it needs a token: list the variable that holds it in env in the launcher file")
                        raise ProbeError(f"server {name}: refused the request (HTTP {r.status_code}); {hint}.")
                    elif r.status_code >= 400:
                        raise ProbeError(f"server {name}: answered HTTP {r.status_code}. "
                                         "Check url in the launcher file.")
                    else:
                        sid = r.headers.get("Mcp-Session-Id")
                        if sid:
                            headers["Mcp-Session-Id"] = sid
                        if not want_reply:
                            return None
                        return _read_reply(name, r, payload, end)
            except httpx.TimeoutException:
                last = f"no answer within {window:g} seconds"
            except httpx.HTTPError as exc:
                last = f"connection failed ({_short(type(exc).__name__)})"
            if attempt < attempts:
                if delay is None:
                    delay = min(timeout, 0.5 * (2 ** (attempt - 1))) * (0.5 + random.random() / 2)
                _sleep(min(delay, budget.left()))
        raise ProbeError(f"server {name}: could not be reached after {attempts} attempts (last: {last}).")

    with httpx.Client(timeout=httpx.Timeout(timeout), follow_redirects=False) as client:
        def request(method: str, params: dict) -> Any:
            state["id"] += 1
            msg = post(client, {"jsonrpc": "2.0", "id": state["id"], "method": method, "params": params}, True)
            if method == "initialize" and isinstance(msg, dict) and isinstance(msg.get("result"), dict):
                v = msg["result"].get("protocolVersion")
                if isinstance(v, str):
                    headers["MCP-Protocol-Version"] = v
            return msg

        def notify(method: str) -> None:
            post(client, {"jsonrpc": "2.0", "method": method}, False)

        return _collect(name, request, notify)
