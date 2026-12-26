from __future__ import annotations

import re

from coriqo_agents.connector_runner.causes import explain_exit_code, explain_sqlstate, explain_text

CFG = {"host": "db.corp.test", "port": 5433}


def test_every_known_code_has_a_sentence_and_a_fix_without_the_code():
    for code in ("28P01", "28000", "08001", "08006", "3D000", "42501", "42P01", "53300"):
        c = explain_sqlstate(code, "", CFG)
        assert c and c.summary.endswith(".") and c.fix and c.code == code
        assert code not in c.text


def test_connection_failure_covers_every_reason_and_names_where():
    t = explain_sqlstate("08001", "", CFG).text
    assert "db.corp.test on port 5433" in t
    for word in ("host name", "refused", "timeout", "firewall"):
        assert word in t


def test_wrong_password_names_the_user():
    c = explain_text('State code: 28P01; Message: FATAL: password authentication failed for user "auditor"', CFG)
    assert "auditor" in c.summary


def test_select_grant_and_missing_table():
    assert "SELECT" in explain_sqlstate("42501").fix
    c = explain_text("Stream 'public.items' not found or not accessible in source.", CFG)
    assert "public.items" in c.summary and "SELECT" in c.fix and "missing_stream" not in c.text


def test_unknown_returns_none_and_exit_codes_read_plainly():
    assert explain_text("something odd") is None
    assert "memory" in explain_exit_code(137, "512m").summary and "512m" in explain_exit_code(137, "512m").summary
    assert "Docker" in explain_exit_code(125).summary
    assert not re.search(r"[a-z]+_[a-z]+", explain_exit_code(1).text)
