"""`python -m coriqo_agents.connector_runner`: run connector jobs for Coriqo on this machine.

    serve   --settings runner.json    poll Coriqo and run jobs until stopped (the default way to run it)
    once    --settings runner.json    poll one time, run the job if there is one, then exit
    doctor  --settings runner.json    check the settings file, pinned images and credentials files; no network
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from typing import Optional

from .errors import ConnectorError
from .serve import build_worker, poll_once, serve
from .settings import RunnerSettings


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="coriqo_agents.connector_runner", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("serve", "once", "doctor"))
    p.add_argument("--settings", required=True, help="Path to the runner settings JSON file.")
    p.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    try:
        settings = RunnerSettings.load(args.settings)
    except ConnectorError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.command == "doctor":
        problems = 0
        for sid, src in settings.sources.items():
            try:
                src.load_config(os.environ)
                print(f"source {sid}: image pinned, connection settings readable, config_public keys allowed: {', '.join(src.public_keys) or 'none (ignored)'}")
            except ConnectorError as exc:
                problems += 1
                print(f"source {sid}: {exc}")
        print(f"{len(settings.sources)} source(s) set up.")
        return 1 if problems else 0
    worker = build_worker(settings)
    if args.command == "once":
        try:
            ran = poll_once(worker)
        finally:
            worker.link.close()
        print("ran one job" if ran else "no job waiting")
        return 0
    stopping = False

    def _stop(*_: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    serve(worker, stop=lambda: stopping)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
