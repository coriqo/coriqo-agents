"""One real run: airbyte/source-postgres against a throwaway postgres:16.

Skipped unless CORIQO_RUNNER_DOCKER=1. Pulls a ~680 MB image if absent. The
source database is seeded ONLY through a mounted init SQL file (no psql, no
shell role or grant commands). The test removes exactly what it creates: its
two containers, its network, and the connector image if it was not on the
machine beforehand. It never prunes and never touches other containers.
"""
from __future__ import annotations

import json
import os
import secrets
import subprocess
import time

import pytest

from coriqo_agents.connector_runner import (
    AirbyteDockerDriver, ConnectorTimeout, PrimaryKeyDeduper, Record, State, StateStore, TraceError, configured_catalog,
)

pytestmark = pytest.mark.skipif(os.environ.get("CORIQO_RUNNER_DOCKER") != "1", reason="set CORIQO_RUNNER_DOCKER=1 to run against real Docker")

# airbyte/source-postgres:3.8.7, arm64 pull, digest recorded by the 2026-11-27 spike.
IMAGE = "airbyte/source-postgres@sha256:2346b4484a537c614abbef19123419d9ed98cf5e0584d3becff84922138d2b36"


def docker(*args, check=True, timeout=300):
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check, timeout=timeout)


def test_postgres_through_the_driver(tmp_path):
    tag = secrets.token_hex(4)
    net, pg = f"crit-net-{tag}", f"crit-pg-{tag}"
    su_pw, ro_pw = secrets.token_hex(12), secrets.token_hex(12)
    init = tmp_path / "init.sql"
    init.write_text(
        "CREATE TABLE public.spike_items (id integer PRIMARY KEY, name text, amount numeric);\n"
        "INSERT INTO public.spike_items VALUES (1,'a',1.5),(2,'b',2.5),(3,'c',3.5),(4,'d',4.5),(5,'e',5.5);\n"
        f"CREATE ROLE ro_user LOGIN PASSWORD '{ro_pw}';\n"
        "GRANT USAGE ON SCHEMA public TO ro_user;\nGRANT SELECT ON public.spike_items TO ro_user;\n"
    )
    init.chmod(0o644)
    had_image = docker("image", "inspect", IMAGE, check=False).returncode == 0
    made_net = made_pg = False
    try:
        docker("network", "create", net); made_net = True
        docker("run", "-d", "--name", pg, "--network", net, "-e", f"POSTGRES_PASSWORD={su_pw}", "-e", "POSTGRES_DB=spikedb",
               "-v", f"{init}:/docker-entrypoint-initdb.d/init.sql:ro", "postgres:16"); made_pg = True
        for _ in range(60):  # init scripts run on a temporary server, then the real one starts
            logs = docker("logs", pg, check=False)
            ready = (logs.stdout + logs.stderr).count("ready to accept connections")
            if ready >= 2 and docker("exec", pg, "pg_isready", "-U", "postgres", check=False).returncode == 0:
                break
            time.sleep(1)
        else:
            pytest.fail("throwaway postgres did not become ready")

        cfg = {"host": pg, "port": 5432, "database": "spikedb", "username": "ro_user", "password": ro_pw,
               "schemas": ["public"], "ssl_mode": {"mode": "disable"}, "replication_method": {"method": "Standard"},
               "tunnel_method": {"tunnel_method": "NO_TUNNEL"}}
        d = AirbyteDockerDriver(IMAGE, network=net, memory="512m", timeout_s=180)
        seen_text: list[str] = []

        spec = d.spec()
        assert "password" in spec.connection_specification["properties"]

        st = d.check(cfg)
        assert st.ok, st.message

        bad = d.check({**cfg, "password": "wrong-" + ro_pw})
        assert not bad.ok and "rejected the password" in bad.message and "ro_user" in bad.message
        seen_text.append(bad.message)
        nohost = d.check({**cfg, "host": "no-such-host.invalid"})
        assert not nohost.ok and "no-such-host.invalid on port 5432" in nohost.message and "firewall" in nohost.message

        cat = d.discover(cfg)
        assert cat.stream("spike_items")
        conf = configured_catalog(cat, ["spike_items"], "incremental", ["id"])

        store = StateStore(tmp_path / "state")
        recs, last = [], None
        for m in d.read(cfg, conf, store.load_list("src", [("public", "spike_items")])):
            seen_text.append(repr(m))
            if isinstance(m, Record):
                recs.append(m)
            elif isinstance(m, State):
                last = m
        assert [r.data["id"] for r in recs] == [1, 2, 3, 4, 5] and all(len(r.row_hash()) == 64 for r in recs)
        assert last is not None
        store.save("src", last)

        # Resume: the cursor is inclusive, so the boundary row comes back; the deduper drops it.
        dedupe = PrimaryKeyDeduper([["id"]], known=[PrimaryKeyDeduper([["id"]]).key_of(recs[-1].data)])
        again = [m for m in d.read(cfg, conf, store.load_list("src", [("public", "spike_items")])) if isinstance(m, Record)]
        assert [r.data["id"] for r in again] == [5]
        assert [r for r in again if dedupe.keep(r.data)] == []

        # Missing table: readable cause.
        fake_stream = json.loads(json.dumps(conf))
        fake_stream["streams"][0]["stream"]["name"] = "no_such_table"
        traces = [m for m in d.read(cfg, fake_stream) if isinstance(m, TraceError)]
        assert traces and traces[0].cause and "no_such_table" in traces[0].cause.summary

        # Timeout kills the container.
        slow = AirbyteDockerDriver(IMAGE, network=net, timeout_s=0.3)
        with pytest.raises(ConnectorTimeout):
            list(slow.read(cfg, conf))
        time.sleep(2)
        assert docker("ps", "-a", "--filter", "name=cr-connector-", "--format", "{{.Names}}").stdout.strip() == ""

        assert ro_pw not in "".join(seen_text)
    finally:
        if made_pg:
            docker("rm", "-f", pg, check=False)
        if made_net:
            docker("network", "rm", net, check=False)
        if not had_image:
            docker("rmi", IMAGE, check=False)
