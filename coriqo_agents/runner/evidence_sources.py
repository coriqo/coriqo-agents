"""Where a native run's three inputs come from (runner evidence sources, packet 1).

A campaign may name an order of sources for each input. When a job carries `evidence_inputs`, the runner builds
`trace.json`, `configuration.json` and `inputs.json` in a scratch folder before any check runs, trying each input's
sources in order and falling to the next when one is empty or refused:

    trace          coriqo_traces   the run's agent's decision traces, read from Coriqo (hashes only)
                   folder          trace.json or trace/ in the evidence folder (today's behaviour)
    configuration  agent_mandate   built by Coriqo from the agent's approved mandate
                   folder          configuration.json in the evidence folder
    inputs         folder          inputs.json in the evidence folder

A job without `evidence_inputs` never reaches this module: the evidence folder is read exactly as before.

An input no source supplies is absent. The checks that need it say "could not be assessed" with the existing
"needs ..." text; a run with a missing input still starts and is never a pass.

Hash-only limit. Coriqo keeps a hash of each decision's input and of each tool call's arguments and result, never
the text. The trace built from Coriqo therefore carries tool names, timestamps and hashes only. A check that reads
anything else from the trace is marked inconclusive, with the field it needs named (`RawContentGuard`); only the
checks in `GRADED_ON_HASHES` are graded on it.

Etiquette toward Coriqo (see .claude/rules/upstream-etiquette.md): every read has a timeout (the uploader's), at
most `ATTEMPTS` tries with exponential back-off, jitter and `Retry-After`, only for 408, 429 and 5xx or a network
failure; a 4xx is final for that source. The server bounds the window, the pages and the reads per minute.

Nothing here prints or logs a credential: the only request headers are the device signature the uploader adds.
Pure stdlib besides the uploader.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .contract import Status, Validator, ValidatorContext, ValidatorResult
from .validator_catalogue import BY_ID, TRACE

PREFIX = "/api/v1/agent-runtime/runner"
INPUTS = ("trace", "configuration", "inputs")
FILE_OF = {"trace": "trace.json", "configuration": "configuration.json", "inputs": "inputs.json"}
DEFAULT_ORDER = {name: ["folder"] for name in INPUTS}
ATTEMPTS = 3
BACKOFF_BASE = 2.0
BACKOFF_CAP = 30.0
RETRY_AFTER_CAP = 120.0
#: Pages one read may take: a window is at most 5000 decisions in pages of 500, so ten; a little over for safety.
MAX_PAGES = 12
#: The trace checks that read only what a Coriqo decision trace carries (tool names, timestamps and hashes).
GRADED_ON_HASHES = frozenset({"tool_authorization", "record_completeness"})
_RETRYABLE = (408, 429, 500, 502, 503, 504)


class SourceUnavailable(Exception):
    """A source gave nothing usable. `outcome` is `empty`, `refused` or `unreachable`; the message is the plain
    sentence, for the runner's log."""

    def __init__(self, outcome: str, message: str) -> None:
        super().__init__(message)
        self.outcome = outcome


@dataclass
class Resolution:
    scratch: Path
    provenance: dict[str, dict] = field(default_factory=dict)
    hash_only_trace: bool = False

    def source_detail(self) -> dict[str, Any]:
        """Source names and a record count for the `started` event: names and numbers, never content."""
        detail: dict[str, Any] = {f"{name}_source": entry["source"] for name, entry in self.provenance.items()}
        records = (self.provenance.get("trace", {}).get("reference") or {}).get("events")
        if isinstance(records, int):
            detail["records"] = records
        return detail

    def cleanup(self) -> None:
        shutil.rmtree(self.scratch, ignore_errors=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tree_hash(path: Path) -> str:
    """sha256 over a folder's files: each relative name and the hash of its bytes, in name order."""
    digest = hashlib.sha256()
    for item in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(item.relative_to(path).as_posix().encode())
        digest.update(sha256_bytes(item.read_bytes()).encode())
    return digest.hexdigest()


class CoriqoReader:
    """Signed GETs of a run's Coriqo-held inputs, with bounded retries."""

    def __init__(self, uploader, job_id: str, log: Callable[[str], None], *,
                 sleep: Callable[[float], None] = time.sleep, rng: Callable[[], float] = random.random) -> None:
        self._uploader, self._job_id, self._log, self._sleep, self._rng = uploader, job_id, log, sleep, rng

    def _get(self, path: str) -> dict:
        last = ""
        for attempt in range(1, ATTEMPTS + 1):
            retry_after = 0.0
            try:
                response = self._uploader.request("GET", path)
            except RuntimeError as exc:
                last = f"Coriqo could not be reached ({exc})"
            else:
                if response.status_code == 200:
                    try:
                        body = response.json()
                    except ValueError:
                        raise SourceUnavailable("refused", "Coriqo's answer was not JSON.") from None
                    if isinstance(body, dict):
                        return body
                    raise SourceUnavailable("refused", "Coriqo's answer was not an object.")
                detail = _detail(response)
                if response.status_code not in _RETRYABLE:
                    raise SourceUnavailable("refused", f"Coriqo refused the read ({response.status_code}): {detail}")
                last = f"Coriqo answered {response.status_code}"
                try:
                    retry_after = min(RETRY_AFTER_CAP, float(response.headers.get("Retry-After", 0)))
                except (ValueError, AttributeError):
                    pass
            if attempt < ATTEMPTS:
                wait = max(retry_after, min(BACKOFF_CAP, BACKOFF_BASE * 2 ** (attempt - 1)))
                self._sleep(wait * (1 + 0.2 * self._rng()))
        raise SourceUnavailable("unreachable", f"{last} after {ATTEMPTS} tries.")

    def configuration(self) -> dict:
        return self._get(f"{PREFIX}/jobs/{self._job_id}/inputs/configuration")

    def trace(self) -> dict:
        """Every page of the window, joined: the first answer with all the events."""
        first = self._get(f"{PREFIX}/jobs/{self._job_id}/inputs/trace")
        events = list(first.get("events") or [])
        decisions = int(first.get("decisions") or 0)
        marker, pages = first.get("next_after"), 1
        while marker and pages < MAX_PAGES:
            page = self._get(f"{PREFIX}/jobs/{self._job_id}/inputs/trace?after={marker}")
            events.extend(page.get("events") or [])
            decisions += int(page.get("decisions") or 0)
            marker, pages = page.get("next_after"), pages + 1
        return {**first, "events": events, "decisions": decisions, "pages": pages,
                "truncated": bool(first.get("truncated")) or bool(marker)}


def _detail(response) -> str:
    try:
        body = response.json()
        return str(body.get("detail") or "")[:300]
    except (ValueError, AttributeError):
        return ""


# -- the sources ---------------------------------------------------------------------------------

def _write(scratch: Path, name: str, value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    (scratch / FILE_OF[name]).write_bytes(raw)
    return sha256_bytes(raw)


def _from_coriqo_traces(reader: CoriqoReader, scratch: Path) -> tuple[dict, bool]:
    answer = reader.trace()
    events = answer["events"]
    if answer.get("status") != "ok" or not events:
        raise SourceUnavailable("empty", str(answer.get("reason") or "Coriqo holds no decisions for this agent."))
    events.sort(key=lambda e: (str(e.get("timestamp") or ""), str(e.get("event_id") or "")))
    ref = answer.get("reference") or {}
    trace = {"source": "coriqo_traces", "trace_id": f"coriqo-{ref.get('agent_id', '')}", "agent_id": ref.get("agent_id"),
             "content": "hashes_only", "events": events}
    digest = _write(scratch, "trace", trace)
    reference = {k: ref.get(k) for k in ("agent_id", "days", "from", "to") if ref.get(k) is not None}
    reference.update({"decisions": answer["decisions"], "events": len(events), "truncated": answer["truncated"]})
    return {"source": "coriqo_traces", "reference": reference, "sha256": digest}, True


def _from_agent_mandate(reader: CoriqoReader, scratch: Path) -> tuple[dict, bool]:
    answer = reader.configuration()
    configuration = answer.get("configuration")
    if answer.get("status") != "ok" or not isinstance(configuration, dict) or not configuration:
        raise SourceUnavailable("empty", str(answer.get("reason") or "The mandate gave no configuration."))
    ref = answer.get("reference") or {}
    digest = _write(scratch, "configuration", configuration)
    reference = {k: ref.get(k) for k in ("agent_id", "mandate_source", "keys") if ref.get(k) is not None}
    return {"source": "agent_mandate", "reference": reference, "sha256": digest}, False


def _from_folder(name: str, evidence_dir: Path, scratch: Path) -> dict:
    single = evidence_dir / FILE_OF[name]
    if single.is_file():
        shutil.copyfile(single, scratch / single.name)
        return {"source": "folder", "reference": {"path": single.name}, "sha256": sha256_bytes(single.read_bytes())}
    folder = evidence_dir / "trace"
    if name == "trace" and folder.is_dir():
        shutil.copytree(folder, scratch / "trace")
        return {"source": "folder", "reference": {"path": "trace/"}, "sha256": _tree_hash(folder)}
    raise SourceUnavailable("empty", f"{FILE_OF[name]} is not in the evidence folder.")


def _link_rest(evidence_dir: Path, scratch: Path) -> None:
    """The other entries in the evidence folder (people snapshot, task parameters) stay readable from the scratch
    folder. `runs/` is not linked: kept evidence is written to the real folder."""
    skip = {*FILE_OF.values(), "trace", "runs"}
    for entry in evidence_dir.iterdir():
        if entry.name in skip:
            continue
        try:
            os.symlink(entry.resolve(), scratch / entry.name)
        except OSError:
            pass  # a source that cannot be linked is simply not read; its check says what it needs


def resolve_inputs(job: dict, evidence_dir: Path, uploader, log: Callable[[str], None], *,
                   sleep: Callable[[float], None] = time.sleep,
                   rng: Callable[[], float] = random.random) -> Resolution:
    """Build the three inputs in a scratch folder from the job's ordered sources. The caller runs the checks on
    `Resolution.scratch` and calls `cleanup()` after."""
    order = {**DEFAULT_ORDER, **{k: v for k, v in (job.get("evidence_inputs") or {}).items()
                                 if k in INPUTS and isinstance(v, list)}}
    scratch = Path(tempfile.mkdtemp(prefix="coriqo-inputs-"))
    resolution = Resolution(scratch=scratch)
    reader = CoriqoReader(uploader, str(job["job_id"]), log, sleep=sleep, rng=rng)
    if evidence_dir.is_dir():
        _link_rest(evidence_dir, scratch)
    for name in INPUTS:
        tried: list[dict[str, str]] = []
        for source in order[name]:
            try:
                if source == "coriqo_traces":
                    entry, hashed = _from_coriqo_traces(reader, scratch)
                    resolution.hash_only_trace = hashed
                elif source == "agent_mandate":
                    entry, _ = _from_agent_mandate(reader, scratch)
                elif source == "folder":
                    entry = _from_folder(name, evidence_dir, scratch) if evidence_dir.is_dir() else _no_folder(name)
                else:
                    raise SourceUnavailable("refused", f"{source!r} is not a source this runner knows.")
            except SourceUnavailable as exc:
                log(f"{name}: {source} gave nothing ({exc.outcome}): {exc}")
                tried.append({"source": source, "outcome": exc.outcome})
                continue
            if tried:
                entry["tried"] = tried
            resolution.provenance[name] = entry
            log(f"{name}: read from {source}")
            break
        else:
            resolution.provenance[name] = {"source": "none", "reference": None, "sha256": None, "tried": tried}
            log(f"{name}: no source supplied it, so checks that need it cannot be assessed")
    return resolution


def _no_folder(name: str) -> dict:
    raise SourceUnavailable("empty", f"the evidence folder does not exist, so {FILE_OF[name]} was not read.")


# -- the hash-only limit ---------------------------------------------------------------------------

class RawContentGuard(Validator):
    """Stands in for a check that reads trace content Coriqo does not hold. Never runs the check: the answer is
    inconclusive, with the field the check needs."""

    def __init__(self, inner: Validator, needs: str) -> None:
        super().__init__(getattr(inner, "bundle", None))
        self.validator_id, self.version, self._needs = inner.validator_id, inner.version, needs

    def execute(self, context: ValidatorContext) -> Any:
        return None

    def evaluate(self, result: Any) -> ValidatorResult:
        return ValidatorResult(
            validator_id=self.validator_id, version=self.version, status=Status.INCONCLUSIVE,
            observations=[
                "could not be assessed on Coriqo decision traces, which hold tool names, timestamps and hashes only. "
                f"This check needs events in trace.json: {self._needs}. Use a trace.json from the evidence folder."])

    def produce_evidence(self, result: Any) -> list[dict[str, Any]]:
        return []


def guard_validators(validators: list[Validator]) -> list[Validator]:
    """The validators with every trace-reading check outside GRADED_ON_HASHES replaced by a guard."""
    out: list[Validator] = []
    for v in validators:
        entry = BY_ID.get(v.validator_id)
        trace_need = next((n for n in (entry or {}).get("needs", []) if n["file"] == TRACE), None)
        if trace_need is not None and v.validator_id not in GRADED_ON_HASHES:
            out.append(RawContentGuard(v, trace_need["holds"]))
        else:
            out.append(v)
    return out
