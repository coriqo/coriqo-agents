"""A secret planted in config never appears in anything the driver shows or stores."""
from __future__ import annotations

import json


from _connector_runner_helpers import (
    CONFIG, IMAGE, SPEC_LINE, FakeDocker, DIGEST, log_line, record_line, status_line, trace_error_line,
)
from coriqo_agents.connector_runner import (
    AirbyteDockerDriver, ConnectorFailed, Log, Redactor, TraceError, secret_field_names, secret_values,
)

PW = CONFIG["password"]
BLOB = CONFIG["api_blob"]  # secret only because the spec flags it, its name has no hint
STACK = f'Traceback (most recent call last):\n  File "x.py", line 1\n    connect(password="{PW}", blob="{BLOB}")\nPSQLException: FATAL'


def make(tmp_path, monkeypatch, read_lines, rc=0, stderr="", with_spec=True):
    FakeDocker(tmp_path, monkeypatch, {
        "repo_digests": [f"airbyte/source-postgres@{DIGEST}"],
        "commands": {"spec": {"lines": [SPEC_LINE]},
                     "check": {"lines": read_lines, "rc": rc, "stderr": stderr},
                     "read": {"lines": read_lines, "rc": rc, "stderr": stderr}},
    })
    return AirbyteDockerDriver(IMAGE)


def everything(obj) -> str:
    return repr(obj)


def test_secret_in_log_line_and_stack_trace_never_appears(tmp_path, monkeypatch):
    lines = [
        log_line("ERROR", f"connecting with password={PW} and token {BLOB}"),
        log_line("INFO", f"url postgres://ro:{PW}@db/x"),
        trace_error_line(f"failed using {PW}", internal=f"internal {BLOB}", stack=STACK),
        "RAW:not json but has " + PW,
    ]
    d = make(tmp_path, monkeypatch, lines, rc=1, stderr=f"fatal: {PW} {BLOB}\n")
    out = []
    err = None
    try:
        for m in d.read(CONFIG, {"streams": []}):
            out.append(m)
    except ConnectorFailed as exc:
        err = exc
    assert err is not None
    blob = everything(out) + str(err) + d.last_run.stderr_tail + repr(d.last_run)
    assert PW not in blob and BLOB not in blob
    assert "[redacted]" in blob
    assert any(isinstance(m, TraceError) and "[redacted]" in m.stack_trace for m in out)
    assert any(isinstance(m, Log) and "[redacted]" in m.message for m in out)


def test_secret_in_check_status_message_is_scrubbed(tmp_path, monkeypatch):
    d = make(tmp_path, monkeypatch, [status_line(False, f"bad thing with {PW}")])
    st = d.check(CONFIG)
    assert PW not in st.message and PW not in repr(st)


def test_flagged_field_is_scrubbed_even_without_a_name_hint(tmp_path, monkeypatch):
    d = make(tmp_path, monkeypatch, [log_line("INFO", f"value {BLOB}")])
    out = list(d.read(CONFIG, {"streams": []}))
    assert BLOB not in everything(out)


def test_json_escaped_and_url_quoted_forms_are_scrubbed():
    secret = 'p@ss"word\\1/2'
    r = Redactor([secret])
    assert secret not in r(f"raw {secret}")
    assert secret not in r("json " + json.dumps(secret))
    assert "p%40ss" not in r("url p%40ss%22word%5C1%2F2")


def test_records_are_data_and_are_not_touched(tmp_path, monkeypatch):
    d = make(tmp_path, monkeypatch, [record_line("s", {"id": 1, "note": "plain"})])
    rec = list(d.read(CONFIG, {"streams": []}))[0]
    assert rec.data == {"id": 1, "note": "plain"}


def test_secret_field_names_walks_oneof_and_nested():
    spec = {"connectionSpecification": {"properties": {
        "a": {"airbyte_secret": True},
        "tunnel": {"oneOf": [{"properties": {"ssh_key": {"airbyte_secret": True}, "host": {}}}]},
    }}}
    assert secret_field_names(spec) == {"a", "ssh_key"}
    assert secret_values({"a": "valuea1", "tunnel": {"ssh_key": "KEYDATA", "host": "h"}}, {"a", "ssh_key"}) == {"valuea1", "KEYDATA"}


def test_name_heuristic_catches_unflagged_secret():
    assert "s3cr3tvalue" in secret_values({"client_secret": "s3cr3tvalue", "host": "db"})


def test_short_values_are_not_scrubbed_by_design():
    assert Redactor(["ab"])("ab cd") == "ab cd"


def test_unflagged_long_value_and_trace_fields_are_scrubbed(tmp_path, monkeypatch):
    cfg = dict(CONFIG, jdbc_url_params="sslkey=SuperSecretKeyMaterial9")
    d = make(tmp_path, monkeypatch, [log_line("INFO", "x sslkey=SuperSecretKeyMaterial9")])
    out = list(d.read(cfg, {"streams": []}))
    assert "SuperSecretKeyMaterial9" not in everything(out)


def test_no_spec_run_still_uses_name_heuristic(tmp_path, monkeypatch):
    d = make(tmp_path, monkeypatch, [log_line("INFO", f"v {PW}")], with_spec=False)
    assert PW not in everything(list(d.read(CONFIG, {"streams": []})))
