"""A fake `docker` executable that replays recorded Airbyte protocol lines.

The scenario is JSON in CORIQO_FAKE_SCENARIO; every call is appended to the log
named by CORIQO_FAKE_LOG, including, for `run`, the argv and the content and
mode of each mounted file at the moment the container started.
"""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

DIGEST = "sha256:" + "ab" * 32
IMAGE = f"airbyte/source-postgres@{DIGEST}"

FAKE = r'''#!{python}
import json, os, sys, time
sc = json.load(open(os.environ["CORIQO_FAKE_SCENARIO"]))
log = os.environ["CORIQO_FAKE_LOG"]
args = sys.argv[1:]
def note(entry):
    with open(log, "a") as f:
        f.write(json.dumps(entry) + "\n")
sub = args[0] if args else ""
if sub == "image":
    note({"call": "inspect"})
    if sc.get("no_image") and not os.path.exists(log + ".pulled"):
        sys.exit(1)
    print(json.dumps(sc.get("repo_digests", [])))
    sys.exit(0)
if sub == "pull":
    note({"call": "pull"}); open(log + ".pulled", "w").write("1"); sys.exit(sc.get("pull_rc", 0))
if sub == "kill":
    note({"call": "kill", "name": args[1]}); sys.exit(0)
if sub == "run":
    mounts = {}
    i = 0
    while i < len(args):
        if args[i] == "-v":
            host, cont = args[i + 1].split(":")[0], args[i + 1].split(":")[1]
            mounts[cont] = {"content": open(host).read(), "mode": oct(os.stat(host).st_mode & 0o777),
                            "dirmode": oct(os.stat(os.path.dirname(host)).st_mode & 0o777), "host": host}
        i += 1
    cmd = next(a for a in args if a in ("spec", "check", "discover", "read"))
    note({"call": "run", "cmd": cmd, "argv": args, "mounts": mounts, "env": {k: v for k, v in os.environ.items() if k.startswith("CORIQO_SECRET")}})
    c = sc["commands"][cmd]
    sys.stderr.write(c.get("stderr", ""))
    sys.stderr.flush()
    for line in c.get("lines", []):
        if line.startswith("RAW:"):
            print(line[4:])
        else:
            print(line)
        sys.stdout.flush()
    if c.get("big"):
        sys.stdout.write("x" * c["big"] + "\n"); sys.stdout.flush()
        for line in c.get("after_big", []):
            print(line)
    if c.get("sleep"):
        time.sleep(c["sleep"])
    sys.exit(c.get("rc", 0))
sys.exit(2)
'''


class FakeDocker:
    def __init__(self, tmp_path: Path, monkeypatch, scenario: dict):
        self.dir = tmp_path / "bin"
        self.dir.mkdir()
        self.log = tmp_path / "fake.log"
        self.scenario = tmp_path / "scenario.json"
        self.scenario.write_text(json.dumps(scenario))
        exe = self.dir / "docker"
        exe.write_text(FAKE.replace("{python}", sys.executable))
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
        monkeypatch.setenv("PATH", f"{self.dir}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setenv("CORIQO_FAKE_SCENARIO", str(self.scenario))
        monkeypatch.setenv("CORIQO_FAKE_LOG", str(self.log))

    def calls(self, kind: str | None = None) -> list[dict]:
        if not self.log.exists():
            return []
        rows = [json.loads(x) for x in self.log.read_text().splitlines()]
        return [r for r in rows if kind is None or r["call"] == kind]


def line(**kw) -> str:
    return json.dumps(kw)


def log_line(level: str, message: str) -> str:
    return line(type="LOG", log={"level": level, "message": message})


def record_line(stream: str, data: dict) -> str:
    return line(type="RECORD", record={"namespace": "public", "stream": stream, "data": data, "emitted_at": 1})


def state_line(stream: str, cursor: int) -> str:
    return line(type="STATE", state={
        "type": "STREAM",
        "stream": {"stream_descriptor": {"name": stream, "namespace": "public"},
                   "stream_state": {"version": 3, "state_type": "cursor_based", "cursors": {"id": cursor}}},
    }, sourceStats={"recordCount": 1.0})


def status_line(ok: bool, message: str = "") -> str:
    return line(type="CONNECTION_STATUS", connectionStatus={"status": "SUCCEEDED" if ok else "FAILED", "message": message})


def trace_error_line(message: str, internal: str = "", stack: str = "", failure_type: str = "system_error", stream=None) -> str:
    err = {"message": message, "internal_message": internal, "stack_trace": stack, "failure_type": failure_type}
    if stream:
        err["stream_descriptor"] = {"name": stream, "namespace": "public"}
    return line(type="TRACE", trace={"type": "ERROR", "emitted_at": 1, "error": err})


SPEC_LINE = line(type="SPEC", spec={
    "protocol_version": "0.2.0",
    "connectionSpecification": {"type": "object", "properties": {
        "host": {"type": "string"}, "port": {"type": "integer"},
        "password": {"type": "string", "airbyte_secret": True},
        "api_blob": {"type": "string", "airbyte_secret": True},
    }},
})
CATALOG_LINE = line(type="CATALOG", catalog={"streams": [{
    "name": "spike_items", "namespace": "public", "supported_sync_modes": ["full_refresh", "incremental"],
    "source_defined_primary_key": [["id"]], "default_cursor_field": [],
}]})
CONFIG = {"host": "db.example.test", "port": 5432, "username": "ro", "password": "hunter2-secret", "api_blob": "blobvalue-xyz"}
