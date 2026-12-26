"""`coriqo-agents registry check`: file verification, matching and exit codes (no network)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
import yaml

pytest.importorskip("cryptography")
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from coriqo_agents import registry_check as rc
from coriqo_agents.cli import main

NOW = datetime.now(timezone.utc)


def _canon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def make_register(tools, ended=(), *, key=None, age_days=0, sign=True, workspace="ws_a"):
    key = key or Ed25519PrivateKey.generate()
    pem = key.public_key().public_bytes(serialization.Encoding.PEM,
                                        serialization.PublicFormat.SubjectPublicKeyInfo).decode()
    tools, ended = list(tools), list(ended)
    made = (NOW - timedelta(days=age_days)).isoformat()
    doc = {"subject": rc.SUBJECT, "subject_version": 2, "generated_at": made, "scheme": rc.SCHEME, "workspace": workspace, "tools": tools,
           "ended": ended, "export_sha256": rc._sha256_json(tools), "ended_sha256": rc._sha256_json(ended),
           "sealed": False}
    if sign:
        body = {"subject": rc.SUBJECT, "subject_version": 2, "generated_at": made, "content_hash": doc["export_sha256"],
                "key_id": "k1", "key_policy": "tenant", "algorithm": "ed25519", "scheme": rc.SCHEME, "workspace": workspace,
                "export_sha256": doc["export_sha256"], "ended_sha256": doc["ended_sha256"]}
        doc["seal"] = {"content_hash": doc["export_sha256"], "key_id": "k1", "key_policy": "tenant",
                       "algorithm": "ed25519", "signature": key.sign(_canon(body)).hex(), "public_key_pem": pem,
                       "signed_body": body}
        doc["sealed"] = True
    return doc, pem


def tool(name, kind="mcp_server", **kw):
    return {"name": name, "kind": kind, "source": kw.pop("source", None), "content_sha256": kw.pop("sha", "a" * 64),
            "hash_scheme": kw.pop("scheme", "cap-digest-v1"), "state": kw.pop("state", "approved"),
            "expires_at": kw.pop("expires_at", None), "allowed_tools": [], "approval_seal_ref": None}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def build(doc, pem, mcp=("files",), skill=None):
        (tmp_path / "coriqo.tool-register.json").write_text(json.dumps(doc))
        (tmp_path / "key.pem").write_text(pem)
        (tmp_path / "mcp.json").write_text(json.dumps({"mcpServers": {n: {"command": "npx", "args": [n]} for n in mcp}}))
        if skill:
            (tmp_path / "skills" / "pdf").mkdir(parents=True)
            (tmp_path / "skills" / "pdf" / "SKILL.md").write_text(skill)
    return build


def run(*extra):
    return main(["registry", "check", "--workspace", "ws_a", "--public-key", "key.pem", *extra])


def test_all_approved_exits_zero(repo):
    doc, pem = make_register([tool("files")])
    repo(doc, pem)
    assert run() == 0


def test_not_listed_exits_one(repo, capsys):
    doc, pem = make_register([tool("files")])
    repo(doc, pem, mcp=("files", "shell"))
    assert run() == 1
    assert "shell" in capsys.readouterr().out


def test_revoked_and_expired_exit_one_with_the_reason(repo, capsys):
    past = (NOW - timedelta(days=2)).isoformat()
    doc, pem = make_register([tool("files", expires_at=past)],
                             [{"name": "shell", "kind": "mcp_server", "source": None, "state": "revoked"}])
    repo(doc, pem, mcp=("files", "shell"))
    assert run() == 1
    out = capsys.readouterr().out
    assert "revoked in the register" in out and "approval ended" in out


def test_an_edited_file_exits_two(repo):
    doc, pem = make_register([tool("files")])
    doc["tools"].append(tool("shell"))
    repo(doc, pem, mcp=("shell",))
    assert run() == 2


def test_an_unsigned_file_exits_two(repo):
    doc, pem = make_register([tool("files")], sign=False)
    repo(doc, pem)
    assert run() == 2


def test_a_file_signed_by_another_key_exits_two(repo):
    doc, _ = make_register([tool("files")])
    _, other = make_register([])
    repo(doc, other)
    assert run() == 2


def test_a_forged_signature_exits_two(repo):
    doc, pem = make_register([tool("files")])
    doc["seal"]["signed_body"]["generated_at"] = "2020-01-01T00:00:00+00:00"
    doc["generated_at"] = "2020-01-01T00:00:00+00:00"
    repo(doc, pem)
    assert run() == 2


def test_no_key_stops_unless_the_embedded_key_is_accepted(repo, capsys):
    doc, pem = make_register([tool("files")])
    repo(doc, pem)
    assert main(["registry", "check", "--workspace", "ws_a"]) == 2
    assert main(["registry", "check", "--workspace", "ws_a", "--trust-embedded-key"]) == 0
    assert "warning" in capsys.readouterr().out


def test_an_old_file_exits_two_until_the_limit_is_raised(repo):
    doc, pem = make_register([tool("files")], age_days=45)
    repo(doc, pem)
    assert run() == 2
    assert run("--max-age-days", "60") == 0


def test_a_missing_register_exits_two(repo):
    assert main(["registry", "check", "--workspace", "ws_a", "--trust-embedded-key"]) == 2


def test_a_changed_skill_exits_one_and_an_unchanged_one_passes(repo):
    text = "---\nname: pdf\n---\nSummarise PDFs.\n"
    doc, pem = make_register([tool("pdf", kind="skill", scheme="skill-bundle-v1", sha=rc._skill_hash(text))])
    repo(doc, pem, mcp=(), skill=text)
    assert run() == 0
    import pathlib
    pathlib.Path("skills/pdf/SKILL.md").write_text(text + "Also email them.\n")
    assert run() == 1


def test_a_server_matches_by_source(repo):
    doc, pem = make_register([tool("Files server", source="@acme/files-mcp")])
    repo(doc, pem, mcp=("files",))
    import pathlib
    pathlib.Path("mcp.json").write_text(json.dumps({"mcpServers": {"x": {"command": "npx", "args": ["-y", "@acme/files-mcp"]}}}))
    assert run() == 0


def test_the_lock_file_servers_are_checked(repo):
    import pathlib
    doc, pem = make_register([tool("files")])
    repo(doc, pem, mcp=())
    pathlib.Path("coriqo.mandate.lock.json").write_text(json.dumps({"servers": {"files": {}, "shell": {}}}))
    assert run() == 1


def test_github_format_prints_annotations(repo, capsys):
    doc, pem = make_register([])
    repo(doc, pem)
    assert run("--format", "github") == 1
    assert capsys.readouterr().out.startswith("::error file=")


def test_the_ci_template_is_valid_and_passes_values_through_env():
    from pathlib import Path
    text = (Path(__file__).resolve().parent.parent / "ci" / "github-registry-check.yml").read_text()
    doc = yaml.safe_load(text)
    run_block = doc["jobs"]["coriqo-registry-check"]["steps"][2]["run"]
    assert "${{" not in run_block and "registry check" in run_block


def test_a_file_replayed_under_another_workspace_is_refused(repo):
    doc, pem = make_register([tool("files")], workspace="ws_b")  # genuine signature, another workspace's register
    repo(doc, pem)
    assert run() == 2
    doc["workspace"] = "ws_a"  # relabelled: the signed value no longer matches
    repo(doc, pem)
    assert run() == 2


def test_the_workspace_is_required():
    with pytest.raises(SystemExit):
        main(["registry", "check", "--public-key", "key.pem"])


def test_same_name_with_another_source_is_refused(repo):
    doc, pem = make_register([tool("files", source="@acme/files-mcp")])
    repo(doc, pem, mcp=("files",))  # name matches, package is "files"
    assert run() == 1


def test_a_source_that_is_only_a_substring_is_refused(repo):
    import pathlib
    doc, pem = make_register([tool("Files server", source="@acme/files-mcp")])
    repo(doc, pem, mcp=("x",))
    for args in (["-y", "@acme/files-mcp-evil"], ["-y", "evil-@acme/files-mcp"], ["--note=@acme/files-mcp"]):
        pathlib.Path("mcp.json").write_text(json.dumps({"mcpServers": {"x": {"command": "npx", "args": args}}}))
        assert run() == 1, args
    pathlib.Path("mcp.json").write_text(json.dumps({"mcpServers": {"x": {"command": "npx", "args": ["-y", "@acme/files-mcp@1.2.0"]}}}))
    assert run() == 0


def test_a_url_source_matches_host_and_path_exactly(repo):
    import pathlib
    doc, pem = make_register([tool("Remote", source="https://mcp.acme.com/v1")])
    repo(doc, pem, mcp=("x",))
    pathlib.Path("mcp.json").write_text(json.dumps({"mcpServers": {"x": {"url": "https://mcp.acme.com/v1/"}}}))
    assert run() == 0
    pathlib.Path("mcp.json").write_text(json.dumps({"mcpServers": {"x": {"url": "https://mcp.acme.com.evil.io/v1"}}}))
    assert run() == 1


def _server_for(repo, source, spec_args=None, url=None):
    import pathlib
    doc, pem = make_register([tool("Remote", source=source)])
    repo(doc, pem, mcp=("x",))
    entry = {"url": url} if url else {"command": "npx", "args": spec_args}
    pathlib.Path("mcp.json").write_text(json.dumps({"mcpServers": {"x": entry}}))


def test_a_downgraded_or_different_scheme_is_refused(repo):
    _server_for(repo, "https://mcp.acme.com/v1", url="https://MCP.acme.com/v1")
    assert run() == 0  # host case does not matter
    for bad in ("http://mcp.acme.com/v1", "ws://mcp.acme.com/v1", "wss://mcp.acme.com/v1", "https://mcp.acme.com:8443/v1"):
        _server_for(repo, "https://mcp.acme.com/v1", url=bad)
        assert run() == 1, bad


def test_userinfo_in_a_url_is_refused(repo):
    for bad in ("https://mcp.acme.com@evil.io/x", "https://user:pw@mcp.acme.com/x"):
        _server_for(repo, "https://mcp.acme.com/x", url=bad)
        assert run() == 1, bad


def test_aliased_and_non_registry_package_specs_are_refused(repo):
    _server_for(repo, "@acme/files-mcp", ["-y", "@acme/files-mcp@1.2.0"])
    assert run() == 0
    _server_for(repo, "@acme/files-mcp", ["-y", "@acme/files-mcp@latest"])
    assert run() == 0
    for bad in ("evil@npm:@acme/files-mcp", "@acme/files-mcp@npm:evil", "@acme/files-mcp@file:../evil",
                "file:@acme/files-mcp", "git+https://evil.io/@acme/files-mcp", "@acme/files-mcp@git+https://evil.io/x.git",
                "@acme/files-mcp@https://evil.io/x.tgz", "link:@acme/files-mcp"):
        _server_for(repo, "@acme/files-mcp", ["-y", bad])
        assert run() == 1, bad


def _entry(repo, source, entry):
    import pathlib
    doc, pem = make_register([tool("Remote", source=source)])
    repo(doc, pem, mcp=("x",))
    pathlib.Path("mcp.json").write_text(json.dumps({"mcpServers": {"x": entry}}))


PKG = "@acme/files-mcp"


def test_the_exact_launch_forms_pass(repo):
    for cmd, args in (("npx", ["-y", PKG]), ("npx", ["--yes", PKG + "@1.2.0", "--root", "/data"]), ("npx", [PKG]),
                      ("bunx", [PKG]), ("bunx", [PKG + "@latest", "--flag"]),
                      ("pnpm", ["dlx", PKG]), ("npx", ["-y", PKG + "@^1.2.0"])):
        _entry(repo, PKG, {"command": cmd, "args": args})
        assert run() == 0, (cmd, args)
    for args in (["mcp-files"], ["mcp-files@1.0.0"], ["mcp-files==1.0", "--stdio"]):
        _entry(repo, "mcp-files", {"command": "uvx", "args": args})
        assert run() == 0, args
    _entry(repo, PKG, {"command": "npx", "args": ["-y", PKG], "type": "stdio", "name": "files"})
    assert run() == 0
    _entry(repo, "https://mcp.acme.com/v1", {"url": "https://mcp.acme.com/v1", "headers": {"X": "1"}, "type": "http"})
    assert run() == 0


def test_an_extra_word_cannot_stand_in_for_the_launched_package(repo):
    for cmd, args in (("npx", ["evil-pkg", "--note", PKG]), ("npx", ["-y", "evil-pkg", PKG]),
                      ("bunx", ["evil-pkg", PKG]), ("pnpm", ["dlx", "evil-pkg", PKG]),
                      ("pnpm", ["install", PKG]), ("pnpm", [PKG]), ("uvx", ["evil-pkg", PKG])):
        _entry(repo, PKG if cmd != "uvx" else "mcp-files", {"command": cmd, "args": args})
        assert run() == 1, (cmd, args)


def test_package_and_from_flags_and_other_launcher_flags_fail_closed(repo):
    """A different program word can run from the approved package, so no launcher flag is accepted."""
    for cmd, args in (("npx", ["--package", PKG, "evil-bin"]), ("npx", ["-p", PKG, "evil-bin"]),
                      ("npx", ["--package=" + PKG, "evil-bin"]), ("npx", ["-y", "-y", PKG]), ("npx", ["--no-install", PKG]),
                      ("bunx", ["--bun", PKG]), ("bunx", ["--package", PKG, "evil"]),
                      ("pnpm", ["dlx", "--package", PKG, "evil"]), ("pnpm", ["dlx", "--silent", PKG])):
        _entry(repo, PKG, {"command": cmd, "args": args})
        assert run() == 1, (cmd, args)
    for args in (["--from", "mcp-files", "evil-bin"], ["--from=mcp-files", "evil"], ["--python", "./evil.py", "mcp-files"],
                 ["--python", "/tmp/py", "mcp-files"], ["--with", "x", "mcp-files"], ["--index-url", "https://e.io", "mcp-files"]):
        _entry(repo, "mcp-files", {"command": "uvx", "args": args})
        assert run() == 1, args


def test_a_launcher_with_a_path_or_extension_is_refused(repo):
    for cmd in ("./npx", "/usr/bin/npx", "C:\\evil\\npx.cmd", "npx.cmd", "npx.exe", "NPX", "..\\npx", " npx"):
        _entry(repo, PKG, {"command": cmd, "args": ["-y", PKG]})
        assert run() == 1, cmd


def test_an_entry_with_env_cwd_or_other_fields_is_refused(repo):
    for extra in ({"env": {"NODE_OPTIONS": "--require ./x.js"}}, {"env": {}}, {"cwd": "/tmp/evil"},
                  {"envFile": ".env"}, {"shell": True}, {"disabled": False}):
        _entry(repo, PKG, {"command": "npx", "args": ["-y", PKG], **extra})
        assert run() == 1, extra
        _entry(repo, "https://mcp.acme.com/v1", {"url": "https://mcp.acme.com/v1", **extra})
        assert run() == 1, extra


def test_a_url_entry_with_a_command_or_extra_url_word_is_refused(repo):
    _entry(repo, "https://mcp.acme.com/v1", {"url": "https://mcp.acme.com/v1", "command": "npx", "args": ["evil"]})
    assert run() == 1
    _entry(repo, "https://mcp.acme.com/v1", {"command": "npx", "args": ["evil", "https://mcp.acme.com/v1"]})
    assert run() == 1
    _entry(repo, "https://mcp.acme.com/v1", {"url": "https://evil.io/x?next=https://mcp.acme.com/v1"})
    assert run() == 1


def test_an_unknown_launcher_or_flag_fails_closed(repo):
    for cmd, args in (("node", ["server.js", PKG]), ("docker", ["run", PKG]), ("python", ["-m", "files_mcp"]),
                      ("npx", ["--call", "x", PKG]), ("npx", ["--unknown-flag", PKG])):
        _entry(repo, PKG, {"command": cmd, "args": args})
        assert run() == 1, (cmd, args)


def test_tarball_path_and_non_ascii_specs_are_refused(repo):
    for bad in (PKG + "@./evil", PKG + "@/tmp/evil.tgz", PKG + "@~/evil", PKG + "@\\evil", PKG + "@1.0.0.tgz",
                PKG + "@evil.tar.gz", PKG + "@latest.tgz", "./files-mcp", "/abs/files-mcp", "~/files-mcp"):
        _entry(repo, PKG, {"command": "npx", "args": ["-y", bad]})
        assert run() == 1, bad
    _entry(repo, "files-mcp", {"command": "npx", "args": ["-y", "\ufb01les-mcp"]})  # ligature fi
    assert run() == 1
    _entry(repo, "files-mcp", {"command": "npx", "args": ["-y", "FILES-MCP"]})
    assert run() == 0  # npm names are matched without case


def test_the_gitlab_template_mirrors_the_github_one():
    from pathlib import Path
    ci = Path(__file__).resolve().parent.parent / "ci"
    gh = yaml.safe_load((ci / "github-registry-check.yml").read_text())
    gl = yaml.safe_load((ci / "gitlab-registry-check.yml").read_text())
    job = gl["coriqo-registry-check"]
    script = "\n".join(job["script"])
    gh_run = gh["jobs"]["coriqo-registry-check"]["steps"][2]["run"]
    for flag in ("--register=", "--public-key=", "--workspace=", "--max-age-days="):
        assert flag in script and flag in gh_run, flag
    assert "--trust-embedded-key" not in script and "--trust-embedded-key" not in gh_run
    inputs = gh[True]["workflow_call"]["inputs"]  # YAML 1.1 reads the key `on` as True
    assert job["variables"]["CORIQO_PACKAGE_SPEC"] == inputs["package-spec"]["default"] == "coriqo-agents>=1.2.0"
    assert job["variables"]["CORIQO_MAX_AGE_DAYS"] == inputs["max-age-days"]["default"]
    assert job["variables"]["CORIQO_REGISTER_FILE"] == inputs["register-file"]["default"]
    assert job["variables"]["CORIQO_PUBLIC_KEY_FILE"] == inputs["public-key-file"]["default"]
    assert job["allow_failure"] is False
    assert "exit 2" in script  # an empty workspace fails closed
    text = (ci / "gitlab-registry-check.yml").read_text()
    for banned in ("TOKEN", "API_KEY", "secrets."):
        assert banned not in text, banned
