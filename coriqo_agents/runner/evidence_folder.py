"""A listing of the evidence folder for the signed manifest (runner 0.2.0).

Coriqo cannot browse the folder: it lives on the machine that runs the checks. So the runner says what was in
it when the run started: the folder path as configured, and per file its name, size, sha256 and modified time,
plus which checks read it, and which of the expected files (trace.json, configuration.json, inputs.json) were
missing. Names and hashes only, never a byte of content.

`runs/` (evidence the runner keeps from earlier runs) is skipped, and the listing stops at MAX_FILES so a folder
someone filled by mistake cannot bloat the manifest; `truncated` says when that happened.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .validator_catalogue import ADJUNCT_CATALOGUE, CATALOGUE, FILES, TRACE

MAX_FILES = 200
SKIPPED_DIRS = frozenset({"runs"})


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _top_level(name: str) -> str:
    """`trace/0001.json` is read as the trace, so it counts as trace.json for "which checks read it"."""
    head = name.split("/", 1)[0]
    return TRACE if head == "trace" else head


def readers_by_file(check_ids: list[str] | None = None) -> dict[str, list[str]]:
    """File name -> ids of the checks (of those run, when given) whose catalogue entry reads it."""
    wanted = set(check_ids) if check_ids is not None else None
    readers: dict[str, list[str]] = {}
    for entry in CATALOGUE + ADJUNCT_CATALOGUE:
        if wanted is not None and entry["id"] not in wanted:
            continue
        for file in sorted({n["file"] for n in entry["needs"]}):
            readers.setdefault(file, []).append(entry["id"])
    return readers


def list_folder(folder: Path, check_ids: list[str] | None = None, *, max_files: int = MAX_FILES) -> dict[str, Any]:
    """The `evidence_folder` block. Never raises for a missing or unreadable folder: it says so instead."""
    readers = readers_by_file(check_ids)
    block: dict[str, Any] = {"path": str(folder), "exists": folder.is_dir(), "files": [], "missing": [],
                             "truncated": False}
    present: set[str] = set()
    if block["exists"]:
        paths = sorted(p for p in folder.rglob("*")
                       if p.is_file() and p.relative_to(folder).parts[0] not in SKIPPED_DIRS)
        block["truncated"] = len(paths) > max_files
        for path in paths[:max_files]:
            name = path.relative_to(folder).as_posix()
            try:
                stat = path.stat()
                sha = _sha256_file(path)
            except OSError:
                continue
            present.add(_top_level(name))
            block["files"].append({
                "name": name,
                "size": stat.st_size,
                "sha256": sha,
                "modified_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                "read_by": readers.get(_top_level(name), []),
            })
    block["missing"] = [{"name": f, "read_by": readers.get(f, [])} for f in FILES if f not in present]
    return block
