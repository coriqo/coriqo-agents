from __future__ import annotations

import json
import os
import stat

from coriqo_agents.connector_runner import PrimaryKeyDeduper, State, StateStore
import pytest

INNER = {"type": "STREAM", "stream": {"stream_descriptor": {"name": "t", "namespace": "public"},
                                      "stream_state": {"cursors": {"id": 5}}}}


def test_round_trip_is_inner_state_and_0600(tmp_path):
    store = StateStore(tmp_path / "state")
    store.save("src1", State(INNER, "t", "public"))
    files = [p for p in (tmp_path / "state").glob("*.json")]
    assert len(files) == 1
    assert stat.S_IMODE(files[0].stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / "state").stat().st_mode) == 0o700
    assert store.load("src1", "public", "t") == INNER
    assert store.load_list("src1", [("public", "t"), ("public", "other")]) == [INNER]


def test_sources_and_streams_are_separate(tmp_path):
    store = StateStore(tmp_path)
    store.save("a", State(INNER, "t", "public"))
    assert store.load("b", "public", "t") is None
    assert store.load("a", "public", "u") is None


def test_missing_and_corrupt_files_mean_fresh_start(tmp_path):
    store = StateStore(tmp_path)
    assert store.load("a", "public", "t") is None
    store.save("a", State(INNER, "t", "public"))
    path = next(tmp_path.glob("*.json"))
    for bad in ("", "{not json", "[]", '{"format": 1, "source": "a", "state": 5}', '{"format": 9}', "\x00\xff"):
        path.write_bytes(bad.encode("latin-1"))
        assert store.load("a", "public", "t") is None
        assert store.load_list("a", [("public", "t")]) == []


def test_atomic_write_leaves_old_value_when_the_write_fails(tmp_path, monkeypatch):
    store = StateStore(tmp_path)
    store.save("a", State(INNER, "t", "public"))
    newer = {**INNER, "stream": {**INNER["stream"], "stream_state": {"cursors": {"id": 9}}}}

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        store.save("a", State(newer, "t", "public"))
    monkeypatch.undo()
    assert store.load("a", "public", "t") == INNER
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".state-")] == []


def test_dedupe_drops_the_inclusive_boundary_row():
    d = PrimaryKeyDeduper([["id"]], known=[(json.dumps(5),)])
    rows = [{"id": 5, "v": "again"}, {"id": 6}, {"id": 6}, {"id": 7}]
    assert [r["id"] for r in rows if d.keep(r)] == [6, 7]


def test_dedupe_composite_and_nested_keys():
    d = PrimaryKeyDeduper([["a"], ["b", "c"]])
    assert d.keep({"a": 1, "b": {"c": 2}}) and not d.keep({"a": 1, "b": {"c": 2}}) and d.keep({"a": 1, "b": {"c": 3}})


def test_dedupe_needs_a_key_and_can_skip_remembering():
    with pytest.raises(ValueError):
        PrimaryKeyDeduper([])
    d = PrimaryKeyDeduper([["id"]], remember_new=False)
    assert d.keep({"id": 1}) and d.keep({"id": 1})


def test_image_with_leading_dash_is_refused():
    import pytest
    from coriqo_agents.connector_runner.docker_driver import parse_image
    from coriqo_agents.connector_runner import ImageRefused
    with pytest.raises(ImageRefused):
        parse_image("-v/:/h@sha256:" + "a" * 64)


def test_state_key_has_no_nul_collision_and_global_state_reloads(tmp_path):
    from coriqo_agents.connector_runner import StateStore
    from coriqo_agents.connector_runner.messages import State
    st = StateStore(tmp_path)
    assert st._path("s", "a\0", "b") != st._path("s", "a", "\0b")
    assert st._path("s", None, "x") != st._path("s", "", "x")
    st.save("s", State({"type": "GLOBAL"}, None, None))
    assert st.load_list("s", []) == [{"type": "GLOBAL"}]
