"""AirbyteDockerDriver against a fake `docker` on PATH: no Docker needed."""
from __future__ import annotations

import json
import os
import time

import pytest

from _connector_runner_helpers import (
    CATALOG_LINE, CONFIG, DIGEST, IMAGE, SPEC_LINE, FakeDocker, log_line, record_line, state_line, status_line,
    trace_error_line,
)
from coriqo_agents.connector_runner import (
    AirbyteDockerDriver, Catalog, ConnectionStatus, ConnectorFailed, ConnectorOutputTooLarge, ConnectorTimeout,
    DltDriver, ImageRefused, Log, Record, Spec, State, TraceError, configured_catalog, parse_image,
)

GOOD_DIGESTS = [f"airbyte/source-postgres@{DIGEST}"]


def fake(tmp_path, monkeypatch, commands, **extra):
    return FakeDocker(tmp_path, monkeypatch, {"repo_digests": GOOD_DIGESTS, "commands": commands, **extra})


def driver(**kw):
    return AirbyteDockerDriver(IMAGE, **kw)


def test_spec(tmp_path, monkeypatch):
    f = fake(tmp_path, monkeypatch, {"spec": {"lines": [log_line("INFO", "hi"), SPEC_LINE]}})
    spec = driver().spec()
    assert isinstance(spec, Spec) and spec.protocol_version == "0.2.0"
    assert "host" in spec.connection_specification["properties"]
    assert f.calls("run")[0]["cmd"] == "spec"


def test_check_ok_and_hardening_flags(tmp_path, monkeypatch):
    f = fake(tmp_path, monkeypatch, {
        "spec": {"lines": [SPEC_LINE]},
        "check": {"lines": [log_line("INFO", "x"), status_line(True)]},
    })
    st = driver(network="crit-net", memory="256m").check(CONFIG)
    assert isinstance(st, ConnectionStatus) and st.ok
    argv = f.calls("run")[-1]["argv"]
    for flag in ("--rm", "-i", "--read-only", "--cap-drop", "ALL", "no-new-privileges"):
        assert flag in argv
    assert argv[argv.index("--tmpfs") + 1] == "/tmp"
    assert argv[argv.index("--memory") + 1] == "256m"
    assert argv[argv.index("--network") + 1] == "crit-net"
    assert IMAGE in argv


def test_secrets_only_in_private_files(tmp_path, monkeypatch):
    f = fake(tmp_path, monkeypatch, {"spec": {"lines": [SPEC_LINE]}, "check": {"lines": [status_line(True)]}})
    driver().check(CONFIG)
    run = f.calls("run")[-1]
    assert "hunter2-secret" not in json.dumps(run["argv"]) and "hunter2-secret" not in json.dumps(run["env"])
    mount = run["mounts"]["/secrets/config.json"]
    assert mount["mode"] == "0o600" and mount["dirmode"] == "0o700"
    assert json.loads(mount["content"])["password"] == "hunter2-secret"
    assert any(a.endswith(":/secrets/config.json:ro") for a in run["argv"])
    assert not os.path.exists(mount["host"]) and not os.path.exists(os.path.dirname(mount["host"]))


def test_check_failed_wrong_password_is_readable(tmp_path, monkeypatch):
    msg = 'Could not connect with provided configuration. Error: State code: 28P01; Message: FATAL: password authentication failed for user "ro"'
    fake(tmp_path, monkeypatch, {"spec": {"lines": [SPEC_LINE]}, "check": {"lines": [status_line(False, msg)]}})
    st = driver().check(CONFIG)
    assert not st.ok
    assert "rejected the password for the user ro" in st.message and "28P01" not in st.message
    assert "db.example.test on port 5432" in st.message


def test_check_failed_connection_names_host_port_and_firewall(tmp_path, monkeypatch):
    msg = "Could not connect with provided configuration. Error: State code: 08001; Message: The connection attempt failed."
    fake(tmp_path, monkeypatch, {"spec": {"lines": [SPEC_LINE]}, "check": {"lines": [status_line(False, msg)]}})
    st = driver().check(CONFIG)
    m = st.message
    assert "db.example.test on port 5432" in m and "firewall" in m
    assert "timeout" in m and "refused" in m and "host name" in m
    assert "08001" not in m


def test_check_nonzero_exit_is_a_failed_status_not_a_crash(tmp_path, monkeypatch):
    fake(tmp_path, monkeypatch, {"spec": {"lines": [SPEC_LINE]}, "check": {"lines": [], "rc": 137}})
    st = driver(memory="512m").check(CONFIG)
    assert not st.ok and "memory" in st.message


def test_discover_and_configured_catalog(tmp_path, monkeypatch):
    fake(tmp_path, monkeypatch, {"spec": {"lines": [SPEC_LINE]}, "discover": {"lines": [CATALOG_LINE]}})
    cat = driver().discover(CONFIG)
    assert isinstance(cat, Catalog) and cat.stream("spike_items")
    cfg = configured_catalog(cat, ["spike_items"])
    s = cfg["streams"][0]
    assert s["sync_mode"] == "incremental" and s["primary_key"] == [["id"]] and s["destination_sync_mode"] == "append"
    with pytest.raises(KeyError):
        configured_catalog(cat, ["nope"])


def test_read_streams_records_state_and_passes_inner_state_file(tmp_path, monkeypatch):
    f = fake(tmp_path, monkeypatch, {
        "spec": {"lines": [SPEC_LINE]},
        "read": {"lines": [log_line("INFO", "start"), record_line("spike_items", {"id": 1, "_airbyte_x": 2}),
                           record_line("spike_items", {"id": 2}), state_line("spike_items", 2)]},
    })
    inner = [{"type": "STREAM", "stream": {"stream_descriptor": {"name": "spike_items"}, "stream_state": {"cursors": {"id": 1}}}}]
    gen = driver().read(CONFIG, {"streams": []}, inner)
    assert iter(gen) is gen  # a generator: nothing buffered up front
    out = list(gen)
    recs = [m for m in out if isinstance(m, Record)]
    assert [r.data["id"] for r in recs] == [1, 2] and len(recs[0].row_hash()) == 64
    st = [m for m in out if isinstance(m, State)][0]
    assert st.stream == "spike_items" and st.state["type"] == "STREAM" and "stream_state" in st.state["stream"]
    run = f.calls("run")[-1]
    assert json.loads(run["mounts"]["/secrets/state.json"]["content"]) == inner
    assert "--state" in run["argv"]


def test_read_is_lazy_and_closing_early_kills_nothing_left(tmp_path, monkeypatch):
    fake(tmp_path, monkeypatch, {
        "spec": {"lines": [SPEC_LINE]},
        "read": {"lines": [record_line("s", {"id": i}) for i in range(50)]},
    })
    gen = driver().read(CONFIG, {"streams": []})
    first = next(gen)
    assert isinstance(first, Record)
    gen.close()  # consumer stops early: temp files are removed by the finally block


def test_garbage_line_is_tolerated(tmp_path, monkeypatch):
    fake(tmp_path, monkeypatch, {
        "spec": {"lines": [SPEC_LINE]},
        "read": {"lines": ["RAW:this is not json {", record_line("s", {"id": 1}), "RAW:[1,2]"]},
    })
    d = driver()
    out = list(d.read(CONFIG, {"streams": []}))
    assert sum(isinstance(m, Record) for m in out) == 1
    assert any(isinstance(m, Log) and "not protocol JSON" in m.message for m in out)
    assert d.last_run.non_json_lines == 1


def test_oversized_line_is_dropped_and_the_run_is_marked_incomplete(tmp_path, monkeypatch):
    fake(tmp_path, monkeypatch, {
        "spec": {"lines": [SPEC_LINE]},
        "read": {"lines": [record_line("s", {"id": 1})], "big": 50_000, "after_big": [record_line("s", {"id": 2})]},
    })
    d = driver(max_line_bytes=1024)
    got = []
    with pytest.raises(ConnectorOutputTooLarge):
        for m in d.read(CONFIG, {"streams": []}):
            got.append(m)
    assert [m.data["id"] for m in got if isinstance(m, Record)] == [1, 2]  # lines around it still arrive
    assert d.last_run.oversized_lines == 1


def test_trace_error_missing_table_is_readable(tmp_path, monkeypatch):
    fake(tmp_path, monkeypatch, {
        "spec": {"lines": [SPEC_LINE]},
        "read": {"lines": [trace_error_line(
            "Stream 'public.no_such_table' not found or not accessible in source. To continue syncing this stream, restore access to it.",
            failure_type="config_error", stream="no_such_table")]},
    })
    out = list(driver().read(CONFIG, {"streams": []}))
    te = [m for m in out if isinstance(m, TraceError)][0]
    assert te.stream == "no_such_table" and te.cause is not None
    assert "public.no_such_table does not exist" in te.cause.text and "SELECT" in te.cause.text
    assert "config_error" not in te.cause.text


def test_nonzero_exit_after_trace_raises_with_the_cause(tmp_path, monkeypatch):
    msg = "Could not connect with provided configuration. Error: State code: 28P01; Message: FATAL: password authentication failed"
    fake(tmp_path, monkeypatch, {"spec": {"lines": [SPEC_LINE]}, "read": {"lines": [trace_error_line(msg)], "rc": 1}})
    got = []
    with pytest.raises(ConnectorFailed) as e:
        for m in driver().read(CONFIG, {"streams": []}):
            got.append(m)
    assert e.value.exit_code == 1 and "rejected the password" in str(e.value)
    assert any(isinstance(m, TraceError) for m in got)


def test_timeout_kills_the_container(tmp_path, monkeypatch):
    f = fake(tmp_path, monkeypatch, {"spec": {"lines": [SPEC_LINE]}, "read": {"lines": [record_line("s", {"id": 1})], "sleep": 30}})
    d = driver(timeout_s=0.7)
    t0 = time.time()
    with pytest.raises(ConnectorTimeout) as e:
        list(d.read(CONFIG, {"streams": []}))
    assert time.time() - t0 < 10
    assert "stopped" in str(e.value)
    kills = f.calls("kill")
    runs = [r for r in f.calls("run") if r["cmd"] == "read"]
    assert len(kills) >= 1 and kills[0]["name"] == runs[0]["argv"][runs[0]["argv"].index("--name") + 1]
    assert d.last_run.timed_out


# ---- image pinning --------------------------------------------------------

@pytest.mark.parametrize("image", ["airbyte/source-postgres:3.8.7", "airbyte/source-postgres", "airbyte/source-postgres@sha256:abc",
                                   "@" + DIGEST, "airbyte/source-postgres@md5:" + "a" * 32])
def test_tag_only_or_malformed_reference_is_refused(image):
    with pytest.raises(ImageRefused) as e:
        AirbyteDockerDriver(image)
    assert "digest" in str(e.value)


def test_parse_image_accepts_tag_plus_digest():
    assert parse_image("airbyte/source-postgres:3.8.7@" + DIGEST) == ("airbyte/source-postgres:3.8.7", DIGEST)


def test_refuses_to_run_when_pulled_digest_differs(tmp_path, monkeypatch):
    f = FakeDocker(tmp_path, monkeypatch, {
        "repo_digests": ["airbyte/source-postgres@sha256:" + "cd" * 32],
        "commands": {"spec": {"lines": [SPEC_LINE]}},
    })
    with pytest.raises(ImageRefused) as e:
        driver().spec()
    assert "pinned digest" in str(e.value)
    assert f.calls("run") == []


def test_pull_policy_missing_pulls_then_verifies(tmp_path, monkeypatch):
    f = FakeDocker(tmp_path, monkeypatch, {"no_image": True, "repo_digests": GOOD_DIGESTS,
                                           "commands": {"spec": {"lines": [SPEC_LINE]}}})
    driver(pull_policy="missing").spec()
    assert len(f.calls("pull")) == 1 and len(f.calls("run")) == 1


def test_pull_policy_never_refuses_a_missing_image(tmp_path, monkeypatch):
    f = FakeDocker(tmp_path, monkeypatch, {"no_image": True, "repo_digests": GOOD_DIGESTS,
                                           "commands": {"spec": {"lines": [SPEC_LINE]}}})
    with pytest.raises(ImageRefused):
        driver(pull_policy="never").spec()
    assert f.calls("pull") == [] and f.calls("run") == []


def test_pull_policy_always_pulls_even_when_present(tmp_path, monkeypatch):
    f = fake(tmp_path, monkeypatch, {"spec": {"lines": [SPEC_LINE]}})
    driver(pull_policy="always").spec()
    assert len(f.calls("pull")) == 1


def test_dlt_driver_is_a_stub_with_a_clear_message():
    d = DltDriver()
    for call in (d.spec, lambda: d.check({}), lambda: d.discover({}), lambda: d.read({}, {})):
        with pytest.raises(NotImplementedError) as e:
            call()
        assert "not built yet" in str(e.value)


@pytest.mark.parametrize("after", [8182, 8185, 8190, 8192, 8200, 12000])
def test_a_secret_split_by_the_stderr_cut_is_not_left_half_visible(tmp_path, monkeypatch, after):
    """Security review: stderr was cut to its last 8 KB per line BEFORE redaction, so a secret straddling the cut
    left a fragment that no redaction pattern matched. The whole buffer is redacted first, then cut."""
    secret = "hunter2-secret"
    line = "a" * 5000 + secret + "b" * after
    fake(tmp_path, monkeypatch, {"spec": {"lines": [SPEC_LINE]},
                                 "read": {"lines": [record_line("t", {"id": 1})], "stderr": line, "rc": 1}})
    d = driver()
    with pytest.raises(ConnectorFailed):
        list(d.read(CONFIG, {"streams": []}))
    tail = d.last_run.stderr_tail
    assert len(tail) <= 8192
    for n in range(4, len(secret) + 1):
        for i in range(len(secret) - n + 1):
            assert secret[i:i + n] not in tail, f"fragment {secret[i:i + n]!r} of the secret reached stderr_tail"


def test_endless_stderr_without_a_newline_is_bounded_and_does_not_block_the_run(tmp_path, monkeypatch):
    fake(tmp_path, monkeypatch, {"spec": {"lines": [SPEC_LINE]},
                                 "read": {"lines": [record_line("t", {"id": 1})], "stderr": "x" * 3_000_000, "rc": 1}})
    d = driver()
    with pytest.raises(ConnectorFailed):
        list(d.read(CONFIG, {"streams": []}))
    assert len(d.last_run.stderr_tail) <= 8192
