# Security policy

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately, either way:

- GitHub: [open a private advisory](https://github.com/coriqo/coriqo-agents/security/advisories/new)
  on this repository.
- Email: **security@coriqo.io**.

Include the version (`pip show coriqo-agents`), the steps to reproduce it, and what it lets
someone do. We acknowledge the report, keep you told while we fix it, and agree the
disclosure date with you. The advisory credits you by name unless you ask us not to.

## What we most want to hear about

This client promises that raw data stays in your process. A way around that matters most:

- a tool call's arguments or result, a `subject_ref`, or a tool output that a check flagged,
  leaving the process in readable form (they are hashed, or reduced to rule ids, before
  anything is sent);
- the local outage buffer holding more than the wire would carry, or being readable by
  other users on the machine;
- an API key written to a log, an error message or the buffer;
- `AgentSuspendedError` being swallowed, so a suspended agent's run carries on without its
  code being told;
- `coriqo-agents mandate check` reporting "allowed" for an agent Coriqo would block.

## Reported elsewhere

- **The Coriqo service** the client talks to: security@coriqo.io.
- **A sealed record that verifies after being changed**: the open challenge at
  <https://coriqo.io/break-the-seal.html>.

## Supported versions

The latest release on PyPI. Fixes land in the newest minor release of the current major version and are not
backported to earlier ones.
