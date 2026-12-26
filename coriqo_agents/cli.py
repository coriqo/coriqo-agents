"""`coriqo-agents` console entry point.

Thin dispatcher, not a second argument parser: `coriqo-agents runner run
...` and `coriqo-agents runner ci ...` hand off to
`coriqo_agents.runner`'s own `main()`, which already knows how to tell the
two apart (see that module's `_CI_SUBCOMMAND` dispatch) — this file only
strips the leading `runner` so `python -m coriqo_agents.runner ci ...` and
`coriqo-agents runner ci ...` run the identical code path.
"""
from __future__ import annotations

import sys


def _receipt_verify(args: list[str]) -> int:
    """Fetch (or load with --file) a receipt and verify it offline.
    Exit 0 verified against a pinned key, 1 a check failed or the receipt is
    incomplete, 2 not yet sealed or usage error, 3 valid but the key was not
    pinned (add --pubkey, or --allow-unpinned to accept the bundle's key)."""
    import argparse
    import json
    import os

    p = argparse.ArgumentParser(prog="coriqo-agents receipt verify")
    p.add_argument("event_hash", nargs="?")
    p.add_argument("--file", help="verify a saved bundle instead of fetching")
    p.add_argument("--pubkey", help="PEM file for a signing key you pinned yourself")
    p.add_argument("--wait", type=float, default=None, help="seconds to wait for sealing")
    p.add_argument("--base-url", default=os.environ.get("CORIQO_BASE_URL"))
    p.add_argument("--api-key", default=os.environ.get("CORIQO_API_KEY"),
                   help="discouraged: visible in `ps`; set CORIQO_API_KEY instead")
    p.add_argument("--allow-unpinned", action="store_true",
                   help="accept the key inside the bundle (proves consistency only)")
    p.add_argument("--tenant", default=os.environ.get("CORIQO_TENANT_SLUG"))
    ns = p.parse_args(args)
    from .receipts import verify_receipt

    if ns.file:
        try:
            with open(ns.file) as fh:
                bundle = json.load(fh)
        except (OSError, ValueError) as exc:
            print(f"cannot read {ns.file}: {exc}", file=sys.stderr)
            return 2
        if not isinstance(bundle, dict):
            print(f"{ns.file} is not a receipt: expected a JSON object", file=sys.stderr)
            return 2
    elif ns.event_hash:
        if not (ns.base_url and ns.api_key and ns.tenant):
            print("need --base-url, --api-key, --tenant (or CORIQO_BASE_URL, "
                  "CORIQO_API_KEY, CORIQO_TENANT_SLUG)", file=sys.stderr)
            return 2
        from .client import CoriqoAgentClient
        with CoriqoAgentClient(ns.base_url, ns.api_key, ns.tenant) as c:
            bundle = c.get_receipt(ns.event_hash, wait=ns.wait)
        if bundle is None:
            print("pending: no checkpoint covers this event yet", file=sys.stderr)
            return 2
    else:
        p.error("give an event_hash or --file")
    pem = None
    if ns.pubkey:
        try:
            with open(ns.pubkey) as fh:
                pem = fh.read()
        except OSError as exc:
            print(f"cannot read {ns.pubkey}: {exc}", file=sys.stderr)
            return 2
    res = verify_receipt(bundle, pem, allow_unpinned=ns.allow_unpinned)
    for name, c in res["checks"].items():
        print(f"{name:16} {c['status']:12} {c['reason']}")
    if res["ok"]:
        print("RESULT: verified" + ("" if pem else " (key NOT pinned, --allow-unpinned)"))
        return 0 if (pem or ns.allow_unpinned) else 3
    unpinned_only = (
        pem is None and not any(c["status"] == "fail" for c in res["checks"].values())
        and all(res["checks"][n]["status"] == "pass"
                for n in ("leaf_inclusion", "root_in_sth", "signature")))
    if unpinned_only:
        print("RESULT: valid but not pinned: the key came from the bundle. "
              "Pass --pubkey, or --allow-unpinned to accept it.")
        return 3
    print("RESULT: not verified")
    return 1


def _read_mandate_document(path: str, text: str) -> tuple[dict | None, int | None]:
    """(document, None) for a coriqo.mandate.yaml file that passes the v1
    checks; (None, None) for a plain-text mandate; (None, exit code) when it
    is a mandate file that cannot be used (2 unreadable, 1 invalid)."""
    from . import mandate_format as mf
    if mf.SPEC_NAME + "/" not in text:
        return None, None
    try:
        doc = mf.parse_text(text)
    except mf.MandateFileError as exc:
        print(f"cannot read {path}: {exc}", file=sys.stderr)
        return None, 2
    if not isinstance(doc, dict) or "spec" not in doc:
        return None, None
    errors, warnings = mf.check(doc)
    for w in warnings:
        print(f"note: {path}: {w}")
    if errors:
        for e in errors:
            print(f"mandate_file   FAIL  {e}")
        print(f"BLOCKED: {path} is not a valid {mf.SPEC_ID} file. "
              "The format is MANDATE_SPEC.md in the coriqo-seal-verifier repository.")
        return None, 1
    return doc, None


def _check_file_against_coriqo(file_doc: dict, held: dict, res: dict) -> None:
    """Add a matches_file check to a deploy-check result: every field the
    file states must equal what Coriqo holds (fields it leaves out are not
    compared, the same rule an import follows)."""
    from . import mandate_format as mf
    diff = mf.changes(held, mf.merge(held, file_doc))
    named = (file_doc.get("agent") or {}).get("id")
    if named and named != held["agent"].get("id"):
        detail = f"The file is for agent {named}, not this one."
    elif diff:
        detail = ("The file differs from the mandate Coriqo holds in: "
                  + ", ".join(c["field"] for c in diff)
                  + ". Import the file on the agent's page, or export Coriqo's copy into the repository.")
    else:
        detail = "Every field the file states matches the mandate Coriqo holds."
    passed = detail.startswith("Every")
    res.setdefault("checks", []).append({"id": "matches_file", "passed": passed, "detail": detail})
    if not passed:
        res["allowed"] = False


def _mandate_check(args: list[str]) -> int:
    """Ask Coriqo whether an agent may be deployed. Put it in a release
    pipeline: the pipeline fails when this does.

    Exit 0 allowed, 1 blocked (including an agent Coriqo has never heard of),
    2 could not ask (missing settings, network, bad key), so a pipeline can
    tell "not approved" from "could not check"."""
    import argparse
    import os

    p = argparse.ArgumentParser(prog="coriqo-agents mandate check")
    p.add_argument("--agent-id", help="the agent's id in Coriqo (required unless --offline)")
    p.add_argument("--offline", action="store_true",
                   help="check the tools the servers in the launcher file offer against the pins in the mandate "
                        "file; no Coriqo account, URL or key. Starts each server (runs its code).")
    p.add_argument("--live-tools", action="store_true",
                   help="also run the offline tool-pin check first (exit 1 on drift, 2 if a server cannot be asked)")
    p.add_argument("--upload", action="store_true",
                   help="with --offline: also post the result to Coriqo as a receipt on --agent-id (needs "
                        "--base-url, --api-key, --tenant). Without --upload the check stays account-free.")
    p.add_argument("--launcher", help="with --offline or --live-tools: how to start the servers "
                                      "(default coriqo.mcp-servers.yaml next to the mandate file)")
    p.add_argument("--policy", help="with --offline: JSON or YAML of per-class actions (fail, flag, ignore)")
    p.add_argument("--format", choices=("text", "github"), default="text",
                   help="with --offline: plain text or a Markdown pull request comment")
    p.add_argument("--mandate-file", help="your repository's coriqo.mandate.yaml (or a plain-text mandate); "
                                         "what it states must match what Coriqo holds")
    p.add_argument("--allow-unapproved", action="store_true",
                   help="do not require a named person's approval (the mandate must still exist)")
    p.add_argument("--base-url", default=os.environ.get("CORIQO_BASE_URL"))
    p.add_argument("--api-key", default=os.environ.get("CORIQO_API_KEY"),
                   help="discouraged: visible in `ps`; set CORIQO_API_KEY instead")
    p.add_argument("--tenant", default=os.environ.get("CORIQO_TENANT_SLUG"))
    ns = p.parse_args(args)
    if not ns.offline and not ns.agent_id:
        # Not argparse's required=True: that would show --agent-id as required in
        # --help, but the offline check does not need it. Same message and exit code.
        p.error("the following arguments are required: --agent-id")

    if ns.upload and not ns.offline:
        p.error("--upload goes with --offline")
    if ns.offline:
        from .client import CoriqoAgentClient
        from .toolpins import report_payload, run_check
        on_report = None
        if ns.upload:
            if not ns.agent_id:
                p.error("--upload needs --agent-id")
            if not (ns.base_url and ns.api_key and ns.tenant):
                print("--upload needs --base-url, --api-key, --tenant (or CORIQO_BASE_URL, CORIQO_API_KEY, "
                      "CORIQO_TENANT_SLUG). Run without --upload to check with no account.", file=sys.stderr)
                return 2

            def on_report(rep):
                try:
                    with CoriqoAgentClient(ns.base_url, ns.api_key, ns.tenant) as c:
                        c.upload_check_receipt(ns.agent_id, report_payload(rep))
                    print("uploaded: the result is recorded in Coriqo as reported by this tool")
                except Exception as exc:  # the check's own result still decides the exit code
                    print(f"not uploaded: {exc}", file=sys.stderr)
        return run_check(mandate_file=ns.mandate_file, launcher_file=ns.launcher, policy_file=ns.policy,
                         fmt=ns.format, on_report=on_report)

    if not (ns.base_url and ns.api_key and ns.tenant):
        print("need --base-url, --api-key, --tenant (or CORIQO_BASE_URL, "
              "CORIQO_API_KEY, CORIQO_TENANT_SLUG)", file=sys.stderr)
        return 2

    if ns.live_tools:
        from .toolpins import run_check
        print("tool-pin policy: Coriqo's built-in defaults (--policy applies to --offline only)")
        code = run_check(mandate_file=ns.mandate_file, launcher_file=ns.launcher)
        if code != 0:
            return code

    claimed = None
    file_doc = None
    if ns.mandate_file:
        from .hashing import mandate_sha256
        try:
            with open(ns.mandate_file, encoding="utf-8") as fh:
                text = fh.read()
        except (OSError, UnicodeDecodeError) as exc:
            print(f"cannot read {ns.mandate_file}: {exc}", file=sys.stderr)
            return 2
        file_doc, code = _read_mandate_document(ns.mandate_file, text)
        if code is not None:
            return code
        if file_doc is None:
            # A plain-text mandate: compare its text with the one Coriqo holds.
            claimed = mandate_sha256(text)
        elif file_doc.get("mandate") is not None:
            claimed = mandate_sha256(file_doc["mandate"])

    from .client import CoriqoAgentClient, CoriqoAPIError
    try:
        with CoriqoAgentClient(ns.base_url, ns.api_key, ns.tenant) as c:
            res = c.deploy_check(ns.agent_id, mandate_sha256=claimed,
                                 require_approved=not ns.allow_unapproved)
            if file_doc is not None:
                _check_file_against_coriqo(file_doc, c.export_mandate(ns.agent_id)["document"], res)
    except CoriqoAPIError as exc:
        if exc.status_code == 404:
            print(f"BLOCKED: Coriqo has no agent with id {ns.agent_id}. "
                  "Register it and get its mandate approved before it ships.")
            return 1
        print(f"could not check: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # network down, DNS, TLS: the pipeline must see "could not ask"
        print(f"could not reach Coriqo: {exc}", file=sys.stderr)
        return 2

    for chk in res.get("checks", []):
        print(f"{chk['id']:14} {'pass' if chk['passed'] else 'FAIL':5} {chk['detail']}")
    for note in res.get("notes", []):
        print(f"note: {note}")
    if res.get("allowed"):
        print(f"ALLOWED: {res['agent']['name']} may be deployed.")
        return 0
    print(f"BLOCKED: {res['agent']['name']} may not be deployed yet. Fix it at {res['fix_url']}")
    return 1


_MANDATE_USAGE = (
    "       coriqo-agents mandate check --agent-id ID [--mandate-file PATH] [--live-tools]\n"
    "       coriqo-agents mandate check --offline --upload --agent-id ID  (also post the result to Coriqo)\n"
    "       coriqo-agents mandate check --offline [--mandate-file PATH] [--launcher PATH] [--policy PATH] "
    "[--format text|github]\n"
    "       coriqo-agents mandate lock [--server NAME [-- COMMAND...]] [--init] [--accept TOOL] [--verify]\n"
    "       coriqo-agents mandate diff [--server NAME] [--format text|github]\n"
    "       coriqo-agents mandate push --agent ID|NAME [--mandate-file PATH] [--lock PATH] [--apply --reason TEXT]\n"
)

_USAGE = (
    "usage: coriqo-agents runner <run|ci|native|listen|serve|watch|verify|bench|conformance> [options]\n"
    "       coriqo-agents receipt verify <event_hash> | --file bundle.json\n"
    + _MANDATE_USAGE +
    "       coriqo-agents registry check [--register PATH] [--public-key PEM] [PATH...]\n"
    "       coriqo-agents prompts push [--glob PATTERN] [--dry-run]\n"
    "       coriqo-agents --version\n"
    "\n"
    "Each command takes --help. Exit codes are part of the stable interface:\n"
    "mandate check 0 allowed, 1 blocked, 2 could not ask.\n"
    "registry check 0 every tool found is approved, 1 one is not approved, expired, revoked or changed, 2 could not check.\n"
    "mandate push 0 dry run ok, nothing to push, staged or already pending; 1 refused; 2 could not ask.\n"
    "mandate lock/diff/check --offline 0 no drift, 1 drift, 2 could not ask. They start the servers named in\n"
    "the launcher file, which runs those servers' code."
)


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if raw_argv[:1] in (["--version"], ["version"]):
        from . import __version__
        print(f"coriqo-agents {__version__}")
        return 0
    if raw_argv[:2] == ["receipt", "verify"]:
        return _receipt_verify(raw_argv[2:])
    if raw_argv[:2] == ["mandate", "check"]:
        return _mandate_check(raw_argv[2:])
    if raw_argv[:2] == ["mandate", "lock"]:
        from .toolpins import lock_main
        return lock_main(raw_argv[2:])
    if raw_argv[:2] == ["mandate", "diff"]:
        from .toolpins import diff_main
        return diff_main(raw_argv[2:])
    if raw_argv[:2] == ["mandate", "push"]:
        from .mandate_push import main as mandate_push
        return mandate_push(raw_argv[2:])
    if raw_argv[:2] == ["registry", "check"]:
        from .registry_check import main as registry_check
        return registry_check(raw_argv[2:])
    if raw_argv[:2] == ["prompts", "push"]:
        from .prompts_push import main as prompts_push
        return prompts_push(raw_argv[2:])
    if raw_argv[:1] in (["-h"], ["--help"], ["help"]):
        print(_USAGE)
        return 0
    if raw_argv[:1] != ["runner"]:
        print(
            "usage: coriqo-agents runner <run|ci|native|listen|serve|watch|verify|bench|conformance> [options]\n"
            "       coriqo-agents receipt verify <event_hash> | --file bundle.json\n"
            + _MANDATE_USAGE +
            "       coriqo-agents registry check [--register PATH] [--public-key PEM] [PATH...]\n"
            "       coriqo-agents prompts push [--glob PATTERN] [--dry-run]\n"
            "       coriqo-agents --version",
            file=sys.stderr,
        )
        return 1
    from .runner.__main__ import main as runner_main
    return runner_main(raw_argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
