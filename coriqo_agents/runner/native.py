"""`python -m coriqo_agents.runner native` — run a campaign's native validators on
this machine, against evidence that lives on this machine, and upload only the
signed verdicts.

What crosses the wire is the job (an execution id, which the caller names) and,
coming back, the signed manifest and results: statuses, counts, observations
and hashes of the inputs. The trace, the configuration and the reference data
stay in `--evidence-dir`; only their hashes reach Coriqo (the engine puts them
in the manifest's `input_dataset_hashes`).

    python -m coriqo_agents.runner native \\
        --execution ex_123 --bundle bundle.json --evidence-dir ./evidence \\
        --base-url https://coriqo.example --tenant acme --device-key ./device.key

`--evidence-dir` holds up to three files:

    trace.json          one agent execution trace, in Coriqo's trace shape or an
                        OTLP/JSON export (a `trace/` folder of exports also works)
    configuration.json  what the agent was allowed: authorized_tools, caps,
                        allowed MCP servers, mandated resources, and so on
    inputs.json         reference data some checks grade: rag, model, genai,
                        security, chain, policy_rules

Evidence the validators produce (the specific events and values behind a verdict)
stays on this machine by default (`--evidence-upload hashes`): it is written to
`--keep-dir`, and only the verdicts and each piece of evidence's content-addressed
id are uploaded, so a reviewer on site can match the files you keep against the
sealed ids. The signed manifest says so (`evidence_custody: "runner"`).
`--evidence-upload full` sends the evidence records too, and Coriqo seals them.

`--check` runs every validator and prints a verdict table without signing or
uploading anything. A check that cannot be assessed says what is missing; it is
never reported as a pass.

Exit codes: 0 ran and uploaded (or `--check` finished); 1 a usage or input
error; 2 the upload was rejected.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

from ._common import DeviceKeyError, load_device_key
from .contract import ValidatorContext
from .engine import InvalidBundleError, RunnerEngine, UnknownValidatorError
from .evidence_folder import list_folder
from .signing import DeviceSigner
from .uploader import ExecutionUploader
from .validator_catalogue import PEOPLE_BY_ID, describe_needs
from .validators import resolve_validators

EXIT_OK = 0
EXIT_USAGE_ERROR = 1
EXIT_UPLOAD_REJECTED = 2

TRACE_FILE = "trace.json"
TRACE_DIR = "trace"
CONFIGURATION_FILE = "configuration.json"
INPUTS_FILE = "inputs.json"


#: Result statuses an `uploaded` event may count (the server accepts exactly these keys).
_STATUS_COUNT_KEYS = ("pass", "fail", "warning", "inconclusive", "error")


class NativeUsageError(Exception):
    """A bad input the runner can name before touching the network."""


def _read_object(path: Path, what: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise NativeUsageError(f"{what} could not be read from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise NativeUsageError(f"{what} in {path} must be a JSON object")
    return value


def _load_trace(evidence_dir: Path) -> dict[str, Any] | None:
    """The trace in `trace.json` (Coriqo shape or one OTLP/JSON export) or the
    OTLP exports under `trace/`. None when there is neither: a run without a
    trace still evaluates every check that does not need one."""
    single = evidence_dir / TRACE_FILE
    folder = evidence_dir / TRACE_DIR
    if single.is_file():
        data = _read_object(single, "the trace")
        if "events" in data and "resourceSpans" not in data:
            return data
    elif folder.is_dir():
        single = folder
    else:
        return None
    from .ci import CiUsageError, _load_trace as load_otlp
    try:
        return load_otlp(single)
    except CiUsageError as exc:
        raise NativeUsageError(str(exc)) from exc


PEOPLE_SOURCE_FILE = "people_source.json"
PEOPLE_SOURCES = ("csv", "entra", "okta", "google")


def _add_people_evidence(evidence_dir: Path, inputs: dict, configuration: dict,
                         people_source: str | None = None) -> tuple[dict, dict]:
    """The people snapshot and the people checks' parameters (`task_params.json`, one entry per check id; a
    job's task carries these in a dial-out run). The snapshot is `people_snapshot.json` or the CSV exports in
    `people/`, or, when `--people-source entra|okta|google` (or `"reader"` in `people_source.json`) names a
    customer system, a live read with the customer's credentials from the environment. Read on this machine,
    never uploaded."""
    from .people import PARAMS_KEY, REMOTE_READERS, SNAPSHOT_KEY, SnapshotReadError, read_snapshot
    settings_path = evidence_dir / PEOPLE_SOURCE_FILE
    settings = _read_object(settings_path, "the people source settings") if settings_path.is_file() else {}
    reader = people_source or settings.get("reader")
    if reader is not None and reader not in PEOPLE_SOURCES:
        raise NativeUsageError(f"the people source {reader!r} is not one of {', '.join(PEOPLE_SOURCES)}")
    source: Any = next((p for p in (evidence_dir / "people_snapshot.json", evidence_dir / "people") if p.exists()), None)
    if reader in REMOTE_READERS:
        source = {**settings, "reader": reader}
    if source is not None:
        try:
            inputs[SNAPSHOT_KEY] = read_snapshot(source)
        except SnapshotReadError as exc:
            where = f"the {reader} people source" if reader in REMOTE_READERS else f"the people snapshot in {source}"
            raise NativeUsageError(f"{where} could not be read:\n{exc}") from exc
    params_path = evidence_dir / "task_params.json"
    if params_path.is_file() and PARAMS_KEY not in configuration:
        configuration[PARAMS_KEY] = _read_object(params_path, "the task parameters")
    return inputs, configuration


def load_evidence(evidence_dir: Path, people_source: str | None = None) -> tuple[dict[str, Any] | None, dict[str, Any], dict[str, Any]]:
    """(trace, configuration, inputs) from the evidence folder. Missing files are
    fine: they are `None` / empty, and each check that needs them says so."""
    if not evidence_dir.is_dir():
        raise NativeUsageError(
            f"the evidence folder {evidence_dir} does not exist. Create it and put trace.json, "
            "configuration.json and inputs.json in it (see the sample under examples/native_vm)."
        )
    configuration_path = evidence_dir / CONFIGURATION_FILE
    inputs_path = evidence_dir / INPUTS_FILE
    configuration = _read_object(configuration_path, "the configuration") if configuration_path.is_file() else {}
    inputs = _read_object(inputs_path, "the inputs file") if inputs_path.is_file() else {}
    if "trace" in inputs:
        raise NativeUsageError(f"{INPUTS_FILE} must not carry a 'trace' key; put the trace in {TRACE_FILE}")
    inputs, configuration = _add_people_evidence(evidence_dir, dict(inputs), dict(configuration), people_source)
    return _load_trace(evidence_dir), configuration, inputs


def build_context(
    *, execution_id: str, evidence_dir: Path, agent_model_id: str = "",
    agent_version_ref: str | None = None, environment: str | None = None, task_params: dict | None = None,
    people_source: str | None = None,
) -> ValidatorContext:
    trace, configuration, inputs = load_evidence(evidence_dir, people_source)
    if task_params:
        # The parameters Coriqo put in the job win over a task_params.json left in the evidence folder.
        configuration = {**configuration, "task_params": task_params}
    all_inputs = dict(inputs)
    if trace is not None:
        all_inputs["trace"] = trace
    return ValidatorContext(
        execution_id=execution_id, agent_model_id=agent_model_id, agent_version_ref=agent_version_ref,
        environment=environment, configuration=configuration, inputs=all_inputs,
    )


def verdict_table(results) -> str:
    """One line per validator: its status and, when the check could not be
    assessed, what it needs in plain words (from the validator catalogue: the
    key, the file it goes in and what it holds), then the first thing the check
    itself says is missing."""
    width = max((len(r.validator_id) for r in results), default=0)
    lines = []
    for r in results:
        status = str(r.status)
        note = ""
        if status != "PASS" and r.observations:
            note = f"  {r.observations[0]}"
        if status == "INCONCLUSIVE" and r.validator_id in PEOPLE_BY_ID and r.observations:
            # A people check names every field it could not read; that is the fix list.
            note = "  could not be assessed: " + "; ".join(str(o) for o in r.observations)
        elif status == "INCONCLUSIVE":
            needs = describe_needs(r.validator_id)
            if needs:
                note = f"  {needs}" + (f". It said: {r.observations[0]}" if r.observations else "")
        lines.append(f"{r.validator_id.ljust(width)}  {status:<14}{note}")
    counts: dict[str, int] = {}
    for r in results:
        key = str(r.status)
        counts[key] = counts.get(key, 0) + 1
    lines.append("")
    lines.append("  ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    return "\n".join(lines)


def run_native(
    *, execution_id: str, bundle: dict, evidence_dir: Path, base_url: str | None = None,
    tenant: str | None = None, device_key: Path | None = None, agent_model_id: str = "",
    agent_version_ref: str | None = None, environment: str | None = None, check: bool = False,
    evidence_upload: str = "hashes", keep_dir: Path | None = None, out=None, err=None,
    on_event: Callable[[str, str, dict | None], None] | None = None, task_params: dict | None = None,
    people_source: str | None = None, evidence_inputs: dict | None = None, hash_only_trace: bool = False,
    source_detail: dict | None = None, evidence_folder: Path | None = None,
) -> int:
    """Evaluate the bundle's validators over the evidence and, unless `check`,
    upload the signed manifest and results. Returns the process exit code.

    `on_event(kind, message, detail)` is how the dial-out loop (`serve.py`) tells Coriqo what happened:
    `started`, one `check_done` per check, `evidence_kept`, `uploaded`. Details hold statuses, counts and
    check names only, never an observation or a piece of evidence.

    `evidence_inputs`, `hash_only_trace` and `source_detail` come from `evidence_sources.resolve_inputs` when the
    campaign named sources: the provenance block for the signed manifest, whether the trace is Coriqo's
    hash-only one (checks that need content are then inconclusive), and the source names for the `started` event.

    `evidence_folder` is the folder as configured, when `evidence_dir` is a scratch copy built from it; the signed
    manifest lists that folder's files (names, sizes, hashes, never content) so the run page can show them."""
    def emit(kind: str, message: str, detail: dict | None = None) -> None:
        if on_event is not None:
            on_event(kind, message, detail)

    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    try:
        engine = RunnerEngine(bundle)
        validators = resolve_validators(bundle)
        if hash_only_trace:
            from .evidence_sources import guard_validators
            validators = guard_validators(validators)
        context = build_context(
            execution_id=execution_id, evidence_dir=evidence_dir, agent_model_id=agent_model_id,
            agent_version_ref=agent_version_ref, environment=environment, task_params=task_params,
            people_source=people_source,
        )
    except (InvalidBundleError, KeyError, NativeUsageError) as exc:
        print(str(exc.args[0] if isinstance(exc, KeyError) and exc.args else exc), file=err)
        return EXIT_USAGE_ERROR
    emit("started", f"Running {len(validators)} checks on this machine.",
         {"checks": len(validators), **(source_detail or {})})
    try:
        results, manifest, evidence, failure_scenarios = engine.run(
            validators, context, evidence_custody="runner" if evidence_upload == "hashes" else "coriqo",
            evidence_inputs=evidence_inputs,
            evidence_folder=list_folder(evidence_folder or evidence_dir, [v.validator_id for v in validators]),
            on_result=lambda r: emit(
                "check_done", f"{r.validator_id}: {r.status}", {"check_id": r.validator_id, "status": str(r.status)}))
    except UnknownValidatorError as exc:
        print(str(exc), file=err)
        return EXIT_USAGE_ERROR

    print(verdict_table(results), file=out)
    if check:
        return EXIT_OK

    if not (base_url and tenant and device_key):
        missing = [n for n, v in (("--base-url", base_url), ("--tenant", tenant), ("--device-key", device_key)) if not v]
        print(f"{', '.join(missing)} are required unless --check is passed", file=err)
        return EXIT_USAGE_ERROR
    try:
        private_key = load_device_key(device_key)
    except DeviceKeyError as exc:
        print(str(exc), file=err)
        return EXIT_USAGE_ERROR
    if evidence_upload == "hashes":
        kept = keep_dir or (evidence_dir / "runs" / execution_id)
        try:
            kept.mkdir(parents=True, exist_ok=True)
            (kept / "evidence.json").write_text(json.dumps(evidence, indent=2, sort_keys=True), encoding="utf-8")
        except OSError as exc:
            print(f"the evidence could not be kept in {kept}: {exc}. Nothing was uploaded; "
                  "give --keep-dir a folder this process can write to.", file=err)
            return EXIT_USAGE_ERROR
        print(f"evidence kept in {kept}; uploading verdicts and evidence ids only", file=out)
        emit("evidence_kept", f"{len(evidence)} evidence records kept on this machine.",
             {"count": len(evidence), "custody": "runner"})
        evidence = {}
    uploader = ExecutionUploader(base_url=base_url, signer=DeviceSigner(private_key=private_key), tenant_slug=tenant)
    try:
        uploader.upload_manifest(execution_id, manifest)
        uploader.upload_results(execution_id, [r.to_dict() for r in results], evidence, failure_scenarios)
    except RuntimeError as exc:
        print(str(exc), file=err)
        return EXIT_UPLOAD_REJECTED
    print(f"uploaded {len(results)} signed results for the run", file=out)
    counts = {k: sum(1 for r in results if str(r.status).lower() == k) for k in _STATUS_COUNT_KEYS}
    emit("uploaded", f"Uploaded {len(results)} signed results.", {"count": len(results), **counts})
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m coriqo_agents.runner native",
        description="Run native validators on this machine against local evidence and upload the signed verdicts.",
    )
    p.add_argument("--execution", required=True, help="The run to attach to (from Coriqo's run-due message).")
    p.add_argument("--bundle", required=True, type=Path, help="Compiled protocol bundle JSON.")
    p.add_argument("--evidence-dir", required=True, type=Path,
                   help="Folder with trace.json, configuration.json and inputs.json. Never uploaded.")
    p.add_argument("--agent-model-id", default="", help="Agent under test, for the result context.")
    p.add_argument("--agent-version-ref", default=None, help="Version of the agent under test.")
    p.add_argument("--environment", default=None, help="Where the agent runs: STAGING, SANDBOX, PRODUCTION.")
    p.add_argument("--base-url", help="Coriqo base URL. Required unless --check.")
    p.add_argument("--tenant", help="Tenant slug. Required unless --check.")
    p.add_argument("--device-key", type=Path, help="PEM file with this host's enrolled Ed25519 key. Required unless --check.")
    p.add_argument("--evidence-upload", choices=("full", "hashes"), default="hashes",
                   help="hashes: keep the evidence records here and send ids only (default). full: send them for Coriqo to seal.")
    p.add_argument("--keep-dir", type=Path, help="Where --evidence-upload hashes keeps the evidence. Default: <evidence-dir>/runs/<execution>.")
    p.add_argument("--people-source", choices=PEOPLE_SOURCES, default=None,
                   help="Where the people snapshot comes from: csv (people_snapshot.json or people/ in the evidence "
                        "folder, the default), or a live read of entra, okta or google with your own credentials "
                        "from the environment and non-secret settings in people_source.json. Nothing read is uploaded.")
    p.add_argument("--check", action="store_true",
                   help="Print the verdict table and stop: nothing is signed or uploaded.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        bundle = _read_object(args.bundle, "the protocol bundle")
    except NativeUsageError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE_ERROR
    return run_native(
        execution_id=args.execution, bundle=bundle, evidence_dir=args.evidence_dir, base_url=args.base_url,
        tenant=args.tenant, device_key=args.device_key, agent_model_id=args.agent_model_id,
        agent_version_ref=args.agent_version_ref, environment=args.environment, check=args.check,
        evidence_upload=args.evidence_upload, keep_dir=args.keep_dir, people_source=args.people_source,
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
