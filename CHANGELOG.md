# Changelog

All notable changes to `coriqo-agents`. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project follows
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.2.0] - 2026-12-25

If you verify receipts with this package, upgrade: see Security. Nothing was removed, and code written for 1.1
runs unchanged.

### Security
- `verify_receipt` now checks that a timestamp's signature covers the timestamp's own content (RFC 5652
  `messageDigest`). Version 1.1.0 and earlier accept a genuine timestamp signature whose hash was rewritten to match
  another record, so a false time could pass for a real one. The check of the seal itself was not affected. If you
  relied on a timestamp check made with an earlier version, run it again with this one.

### Added
- **Sessions.** `coriqo_agents.session_context` gives an agent's work one session id that travels with it.
  - `start_session`, `child_session` (a delegated agent's own session, with its parent and the same trace) and
    `use_session`, which sets the current session for a block of code.
  - `inject` and `extract` carry it in HTTP headers (`traceparent`, `X-Coriqo-Session-ID`,
    `X-Coriqo-Parent-Session-ID`, `X-Coriqo-Workflow-ID`); `inject_meta` and `extract_meta` carry it in an MCP
    request's `_meta`.
  - `CoriqoAgentClient.create_session` and `append_session_event`. Inside `use_session`, every client call carries the
    current session as headers.
  - The LangGraph, CrewAI and AutoGen handlers open a child session for each delegated agent and record
    `child_session` on the hand-off.
  - An outage never raises. The session comes back unregistered and one line goes to `coriqo_sessions_buffer.jsonl`
    (`CORIQO_SESSION_BUFFER_PATH`).
- **`coriqo-agents registry check`** fails a build when an MCP server or skill is not approved in your Coriqo tool
  register.
  - It reads the signed offline file (`GET /api/v1/tool-register/export-offline`) and checks its hash and signature
    with no network. It looks at `mcp.json`, `SKILL.md` and the mandate lock file.
  - Exit 1: a tool is not approved, expired or revoked, or a skill changed since approval. Exit 2: the file cannot be
    trusted, or is older than `--max-age-days` (30 by default).
  - `--workspace` is required, and a file signed for another workspace is refused. Pin the signing key with
    `--public-key`.
  - A server must be launched in one of a few exact shapes (`npx [-y] pkg`, `bunx pkg`, `pnpm dlx pkg`, `uvx pkg`, or a
    url). Any other launcher or flag, and any entry with `env`, `cwd` or similar fields, counts as not approved.
  - Ready CI jobs: `ci/github-registry-check.yml` and `ci/gitlab-registry-check.yml`.
- **`coriqo-agents mandate push`** sends a mandate file and its lock file to Coriqo as a pending change that a named
  person approves there.
  - It is a dry run unless you pass `--apply --reason`. Tool texts and the key are never printed.
  - Exit 0: dry run ok, nothing to push, staged or already pending. Exit 1: refused. Exit 2: could not ask.
  - The service account needs the `mandate:propose` role. Retries are bounded and honor `Retry-After`.
- **`coriqo-agents mandate check --offline --upload --agent-id ID`** also records the result in Coriqo, marked as
  reported by the tool. It sends the kind of each finding, never tool text, and does not change the exit code. Without
  `--upload` the check still needs no account. The client method is `upload_check_receipt`.
- **Mandate format 1.5:** `data_scope` (permitted and restricted data names) and `valid_from` (start time). A document
  that sets neither keeps its hash. A 1.1.0 reader warns and ignores both fields, so upgrade every pipeline that checks
  the file before you use them.
- A tool call's `data_names` list (up to 50 names of up to 64 characters) is sent as names instead of being hashed, so
  Coriqo can check the data scope. Send names only, never the data.
- `CoriqoAgentClient.import_mandate` takes `lock=` (the lock file's text), `find_agents(search)` looks agents up by
  name, and `CoriqoAPIError` carries `retry_after`.
- **Connector runner (experimental):** `python -m coriqo_agents.connector_runner serve|once|doctor` runs connector jobs
  on your own machine. It asks Coriqo for work, so it opens no inbound port, and credentials stay on the machine. Its
  settings and Python interface may change in a minor release.
  - Runs pinned Airbyte source images and sends signed batches and a signed result.
  - Reads what an agent's accounts may do, read only: Kubernetes role bindings, Active Directory or LDAP groups (the
    new `ldap` extra) and HashiCorp Vault policies. It never reads a Kubernetes Secret or a Vault secret.
  - `docker/Dockerfile.connector-runner` in the repository builds an image.

### Changed
- The README no longer registers the agent from code. Coriqo has refused the approver role to service accounts since
  2026-11-19, so `register_agent` with a key answers 403. A person registers the agent and your code uses its id.

## [1.1.0] - 2026-11-24

### Added
- Mandate file format v1.4: an optional `tool_pins` block holds the hash of each
  approved MCP tool's definition, by server and tool name. The reader checks it
  (every pinned tool is allowed, a tool name is pinned under one server only) and
  includes it in the document hash only when it is set, so every earlier file
  keeps its hash. `coriqo_agents.mandate_format` gains `jcs`,
  `tool_definition_sha256` and `tool_annotations_sha256` (RFC 8785 canonical
  JSON). A reader older than v1.4 warns and ignores `tool_pins`.
- Offline tool pinning, which needs no Coriqo account:
  - `coriqo-agents mandate lock` starts each MCP server named in
    `coriqo.mcp-servers.yaml`, hashes the tools it lists and writes the pins into
    the mandate file, with the tool texts in `coriqo.mandate.lock.json`.
    `--init` creates a starting mandate, `--accept TOOL` re-pins one tool after
    review, `--verify` hash-checks the lock file.
  - `coriqo-agents mandate check --offline` and `mandate diff` fail (exit 1) when
    a tool is new, wider, reworded, marked riskier or launched differently, exit 2
    when a server cannot be asked. `--policy FILE` changes what each kind of
    change does; `--format github` prints a pull request comment.
  - `mandate check --live-tools` runs the same check before the existing online
    check. Without it the online check never starts a server.
  - `ci/github-tool-pins.yml`, a ready job that posts what changed and needs no
    Coriqo secret.
  - The check runs the server's code and gives it only the environment variables
    its launcher entry names.

### Changed
- `coriqo-agents mandate check --offline --policy FILE` accepts a policy file
  exported from a connected Coriqo workspace: it ignores the settings only that
  workspace uses (`on_drift`, `repin_roles`, `require_pins_for_enforce`) and prints
  one line saying so. `on_unpinned` is `flag` or `fail`.

### Fixed
- `coriqo-agents mandate lock` no longer refuses a mandate file whose only fault is a stale
  pin. After a tool is taken out of `tools.allowed`, running `lock` again now drops that
  tool's pin; before, it stopped with "fix these first". `mandate check --offline` and
  `mandate diff` on such a file now say to run `mandate lock` to refresh the pins.

## [1.0.0] - 2026-11-17

First release on PyPI and the first stable version. Nothing in the API changes
from 0.2.0; 1.0.0 is the point from which the stability promise below applies.

### Added
- `coriqo_agents.__version__`, and `coriqo-agents --version`, `coriqo-agents --help`.
- A written stability statement in the `coriqo_agents` module docstring.
- Project URLs, classifiers and keywords on PyPI. Tested on Python 3.10, 3.11, 3.12 and 3.13.

### Changed
- Development status is now Production/Stable (was a source-only package at 0.2.0).
- The standalone package's tests skip, with a stated reason, the three checks that compare
  the code to documents kept in the Coriqo repository.

## [0.2.0]

Source-only release (not on PyPI). The runner reports the evidence folder listing.

## Versioning and deprecation policy

Versions are `MAJOR.MINOR.PATCH`.

- **Patch**: bug fixes and security fixes. Safe to take without reading.
- **Minor**: new features and new optional extras. Existing code keeps working.
  Names and options may be deprecated in a minor version.
- **Major**: the only place a stable name, command, exit code or request format
  may be removed or change meaning.

What is stable is listed in the `coriqo_agents` module docstring: every name in
`__all__`, the `coriqo-agents` and `verify-assurance-package` commands with their
exit codes, the framework handlers (within the framework versions each extra names)
and the request format sent to the Coriqo API. The Python API of `coriqo_agents.runner`
and its engine adapters are experimental and may change in a minor version; use the
`coriqo-agents runner` command line, which is stable. The open document formats carry
their own `format_version`.

**Deprecation.** A stable name is deprecated for at least one minor version, with a
`DeprecationWarning` and a line in this file, before a major version removes it.
Security fixes are the exception and may remove behaviour in a patch.

**Compatibility with the Coriqo service.** The client sends requests the Coriqo API
accepts today and keeps sending them for the life of a major version. Coriqo adds
fields to responses without notice; the client ignores fields it does not know.
A route Coriqo retires is announced in the Coriqo release notes and keeps working for
the whole deprecation window above. A test in the Coriqo repository
(`test_api_route_compat.py`) fails if the client calls a route the service no longer has.

**Supported versions.** The latest release receives fixes. Python versions are
supported until their end of life, and dropping one happens in a minor version with
notice here.
