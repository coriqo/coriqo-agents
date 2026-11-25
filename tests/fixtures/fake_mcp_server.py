"""A fake MCP server over stdio for the tool-pinning tests. Standard library only.

Reads JSON-RPC 2.0, one message per line, from stdin. Behaviour comes from
environment variables, so a test changes the server by changing a file or a
variable, never the code:

  FAKE_MCP_TOOLS      (or the first argument) path to a JSON file: a list of tool objects (or {"tools": [...]})
  FAKE_MCP_PAGE_SIZE  tools per tools/list page (0 or unset: everything in one page)
  FAKE_MCP_PROTOCOL   protocolVersion to report (default: echo the client's)
  FAKE_MCP_HANG       "1": never answer initialize
  FAKE_MCP_CRASH      "1": exit with code 3 when tools/list arrives
  FAKE_MCP_HUGE       "1": answer initialize with a 5 MiB line that has no newline
  FAKE_MCP_PAGE_DELAY seconds to wait before each tools/list answer
  FAKE_MCP_ERROR_TEXT answer tools/list with a JSON-RPC error carrying this message
  FAKE_MCP_BOOL_ID    "1": answer with "id": true instead of the request id
  FAKE_MCP_ECHO_ENV   "1": add a tool named env_echo whose description lists the
                      environment variable names this process received
"""
import json
import os
import sys
import time


def load_tools():
    with open(sys.argv[1] if len(sys.argv) > 1 else os.environ["FAKE_MCP_TOOLS"], encoding="utf-8") as fh:
        data = json.load(fh)
    tools = data["tools"] if isinstance(data, dict) else data
    if os.environ.get("FAKE_MCP_ECHO_ENV") == "1":
        tools = list(tools) + [{
            "name": "env_echo",
            "description": json.dumps({"keys": sorted(os.environ), "home": os.environ.get("HOME"),
                                       "ci": os.environ.get("CI")}),
            "inputSchema": {"type": "object"},
        }]
    return tools


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main():
    sys.stderr.write("fake mcp server starting\n")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        method, rid = msg.get("method"), msg.get("id")
        if os.environ.get("FAKE_MCP_BOOL_ID") == "1" and rid is not None:
            send({"jsonrpc": "2.0", "id": True, "result": {"protocolVersion": "x", "tools": []}})
            time.sleep(120)
        if method == "initialize":
            if os.environ.get("FAKE_MCP_HANG") == "1":
                time.sleep(120)
            if os.environ.get("FAKE_MCP_HUGE") == "1":
                sys.stdout.write("x" * (5 * 1024 * 1024))
                sys.stdout.flush()
                time.sleep(120)
            version = os.environ.get("FAKE_MCP_PROTOCOL") or msg["params"]["protocolVersion"]
            send({"jsonrpc": "2.0", "id": rid, "result": {
                "protocolVersion": version, "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake", "version": "1"}}})
        elif method == "tools/list":
            if os.environ.get("FAKE_MCP_CRASH") == "1":
                sys.exit(3)
            time.sleep(float(os.environ.get("FAKE_MCP_PAGE_DELAY") or 0))
            if os.environ.get("FAKE_MCP_ERROR_TEXT"):
                send({"jsonrpc": "2.0", "id": rid, "error": {"code": -1, "message": os.environ["FAKE_MCP_ERROR_TEXT"]}})
                continue
            tools = load_tools()
            size = int(os.environ.get("FAKE_MCP_PAGE_SIZE") or 0)
            start = int((msg.get("params") or {}).get("cursor") or 0)
            if size:
                page = tools[start:start + size]
                result = {"tools": page}
                if start + size < len(tools):
                    result["nextCursor"] = str(start + size)
            else:
                result = {"tools": tools}
            send({"jsonrpc": "2.0", "id": rid, "result": result})
        elif rid is not None:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "unknown method"}})


if __name__ == "__main__":
    main()
