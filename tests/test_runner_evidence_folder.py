"""The evidence-folder listing in the signed manifest: names and hashes, never content."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from coriqo_agents.runner.evidence_folder import list_folder, readers_by_file
from coriqo_agents.runner.manifest import build_manifest


def test_lists_files_with_hash_size_and_readers(tmp_path):
    body = b'{"events": []}'
    (tmp_path / "trace.json").write_bytes(body)
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "runs" / "old").mkdir(parents=True)
    (tmp_path / "runs" / "old" / "kept.json").write_text("{}")
    block = list_folder(tmp_path)

    assert block["exists"] is True and block["path"] == str(tmp_path)
    names = [f["name"] for f in block["files"]]
    assert names == ["notes.txt", "trace.json"]  # runs/ skipped
    trace = block["files"][1]
    assert trace["sha256"] == hashlib.sha256(body).hexdigest()
    assert trace["size"] == len(body)
    assert trace["read_by"] and trace["read_by"] == readers_by_file()["trace.json"]
    assert block["files"][0]["read_by"] == []
    assert [m["name"] for m in block["missing"]] == ["configuration.json", "inputs.json"]
    # No content anywhere in the block.
    assert "events" not in json.dumps(block)


def test_trace_folder_counts_as_trace(tmp_path):
    (tmp_path / "trace").mkdir()
    (tmp_path / "trace" / "a.json").write_text("{}")
    block = list_folder(tmp_path, ["no-such-check"])
    assert block["files"][0]["name"] == "trace/a.json"
    assert block["files"][0]["read_by"] == []  # only checks that ran are named
    assert "trace.json" not in [m["name"] for m in block["missing"]]


def test_missing_folder_is_reported_not_raised(tmp_path):
    block = list_folder(tmp_path / "nope")
    assert block["exists"] is False and block["files"] == []
    assert len(block["missing"]) == 3


def test_truncates_at_cap(tmp_path):
    for i in range(5):
        (tmp_path / f"f{i}.json").write_text("{}")
    block = list_folder(tmp_path, max_files=3)
    assert block["truncated"] is True and len(block["files"]) == 3


def _manifest(**extra):
    now = datetime.now(timezone.utc)
    return build_manifest(runner_version="0.2.0", protocol_id="p", protocol_version="1", bundle_hash="h",
                          validators=[], system_version_ref=None, configuration_snapshot=None, input_datasets=None,
                          results=[], started_at=now, completed_at=now, **extra)


def test_manifest_carries_block_only_when_given(tmp_path):
    assert "evidence_folder" not in _manifest()
    block = list_folder(tmp_path)
    assert _manifest(evidence_folder=block)["evidence_folder"] == block
