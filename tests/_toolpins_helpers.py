"""Shared set-up for the tool-pinning tests: a fake stdio MCP server, a launcher
file and a mandate file in a temporary directory. No coriqo_agents.runner here."""
from __future__ import annotations

import json
import os
import sys

SERVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "fake_mcp_server.py")
FAKE_ENV = ["FAKE_MCP_TOOLS", "FAKE_MCP_PAGE_SIZE", "FAKE_MCP_PROTOCOL", "FAKE_MCP_HANG",
            "FAKE_MCP_CRASH", "FAKE_MCP_ECHO_ENV", "FAKE_MCP_HUGE", "FAKE_MCP_PAGE_DELAY",
            "FAKE_MCP_ERROR_TEXT", "FAKE_MCP_BOOL_ID"]

MANDATE = """\
# Mandate for the refund agent: edited by hand, comments must survive
spec: coriqo.mandate/v1.4   # keep this line
agent:
  name: refund-agent
mode: shadow
tools:
  allowed: [refund, search]   # the two tools it needs
max_steps_per_run: 20
"""


def tool(name, desc="Does a thing.", props=None, required=None, ann=None, **extra):
    t = {"name": name, "description": desc,
         "inputSchema": {"type": "object", "properties": props or {"q": {"type": "string"}},
                         "required": required if required is not None else ["q"]}}
    if ann is not None:
        t["annotations"] = ann
    t.update(extra)
    return t


def base_tools():
    return [tool("refund", ann={"readOnlyHint": True, "destructiveHint": False}), tool("search")]


class Project:
    """Files for one test. Paths are explicit so no test changes directory."""

    def __init__(self, tmp_path, monkeypatch, tools=None, mandate=MANDATE, timeout=10):
        self.dir = tmp_path
        self.monkeypatch = monkeypatch
        self.mandate = str(tmp_path / "coriqo.mandate.yaml")
        self.launcher = str(tmp_path / "coriqo.mcp-servers.yaml")
        self.lock = str(tmp_path / "coriqo.mandate.lock.json")
        self.tools_file = tmp_path / "tools.json"
        self.set_tools(tools if tools is not None else base_tools())
        monkeypatch.setenv("FAKE_MCP_TOOLS", str(self.tools_file))
        for name in FAKE_ENV[1:]:
            monkeypatch.delenv(name, raising=False)
        if mandate is not None:
            self.write(self.mandate, mandate)
        self.write_launcher([sys.executable, SERVER], timeout)

    def set_tools(self, tools):
        self.tools_file.write_text(json.dumps(tools), encoding="utf-8")

    def write(self, path, text):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)

    def read(self, path):
        with open(path, encoding="utf-8") as fh:
            return fh.read()

    def write_launcher(self, command, timeout=10, name="fake", env=None):
        self.write(self.launcher, "servers:\n"
                   f"  {name}:\n    transport: stdio\n    command: {json.dumps(command)}\n"
                   f"    env: {json.dumps(env if env is not None else FAKE_ENV)}\n    timeout_s: {timeout}\n")

    def args(self, *extra):
        return ["--mandate-file", self.mandate, "--launcher", self.launcher, *extra]
