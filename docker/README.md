# The native runner image

A small image (about 170 MB) that runs Coriqo's 49 native checks on a machine you
control. Build it from `sdk/coriqo-agents`:

```
make runner-image                      # from the repo root
docker run --rm coriqo-runner:local    # all 49 checks on the built-in sample; uploads nothing
```

## What it holds, and what you mount

The image holds the checks and a sample (`/vm/sample`). Your own files are mounted at
run time, never baked in:

```
/vm/evidence/<campaign id>/    trace.json, configuration.json, inputs.json
/vm/bundles/<campaign id>.json the campaign's compiled protocol bundle
/vm/keys/device.pem            the key enrolled for this agent in Coriqo
```

`trace.json` is one agent trace (or OpenTelemetry exports under `trace/`).
`configuration.json` says what the agent may do (authorized tools, caps, allowed MCP
servers). `inputs.json` carries the reference data some checks grade (`rag`, `model`,
`genai`, `security`, `chain`, `policy_rules`). `examples/native_vm/evidence` is a full
working set; copy it and replace the values.

## People controls

Put `people_snapshot.json`, or a `people/` folder of CSV exports (`people.csv`, `access_grants.csv`, `training.csv`, optional `snapshot.json` with `as_of`), in the evidence folder, and name `people.joiner_leaver` or `people.training_completion` in the bundle. Thresholds go in `task_params.json`. `make demo-people-vm` runs three synthetic sets from `/vm/people-sample`. Format: `docs/specs/people-snapshot.md`.

To read the snapshot live from Entra ID, Okta or Google Workspace instead, pass `--people-source entra|okta|google` to `native` and put the non-secret settings (tenant, domain, limits) in `people_source.json` in the evidence folder. Credentials go in environment variables (or `NAME_FILE` paths), never in a file in the evidence folder. Scopes per vendor and the request limits are in `docs/admin/assurance-automated-testing.md`. These readers have not been run against a live tenant.

## Commands

```
# See every verdict, upload nothing
docker run --rm -v "$PWD/vm:/vm" coriqo-runner:local native --check \
  --execution test --bundle /vm/bundles/<campaign>.json --evidence-dir /vm/evidence/<campaign>

# Run a Coriqo run and upload the signed verdicts
docker run --rm -v "$PWD/vm:/vm" coriqo-runner:local native \
  --execution <run id> --bundle /vm/bundles/<campaign>.json --evidence-dir /vm/evidence/<campaign> \
  --base-url https://coriqo.example --tenant <slug> --device-key /vm/keys/device.pem \
  [--evidence-upload full]

# Ask Coriqo for work (the default way to run it: outbound HTTPS only, no open port)
docker run -d --restart unless-stopped -v "$PWD/vm:/vm" \
  -e CORIQO_RUNNER_ENVIRONMENT_KIND=confidential_vm -e CORIQO_RUNNER_IMAGE_DIGEST=<image digest> \
  coriqo-runner:local serve --evidence-dir /vm/evidence --bundle-dir /vm/bundles \
  --base-url https://coriqo.example --tenant <slug> --device-key /vm/keys/device.pem

# Or wait for Coriqo's signed "a run is due" message and start the run
docker run -d -p 8765:8765 -v "$PWD/vm:/vm" -e CORIQO_TRIGGER_SECRET=<secret on the campaign> \
  coriqo-runner:local listen --bundle-dir /vm/bundles --evidence-dir /vm/evidence \
  --base-url https://coriqo.example --tenant <slug> --device-key /vm/keys/device.pem
```

`serve` needs no run trigger and no open port: every few seconds it makes one signed request
and Coriqo answers with nothing or one run (the interval, lease and back-off are set under
Settings → Oversight & assurance → Runners and reach the runner on every answer). It fetches the
protocol bundle once, checks its hash, runs the checks and posts a short event log that the
campaign's "Machine runs" tab shows while the checks run (a few spaced-out requests per run, with back-off). When the tenant requires evidence held by Coriqo (Settings, Oversight & assurance, Runners), the job says so and `serve` sends the evidence for that run whatever `--evidence-upload` says. `make runner-image` rebuilds the image and fails if it has no `serve` command. `CORIQO_RUNNER_ENVIRONMENT_KIND` and
`CORIQO_RUNNER_IMAGE_DIGEST` are what that tab shows for where the machine runs.

The `listen` form is for a machine that can take an inbound HTTPS connection: the campaign's run
trigger must be an HTTPS address Coriqo can reach, so put TLS in front of the listener. Coriqo refuses private addresses unless the platform
administrator allows the range.

## Where the inputs come from

A job that carries `evidence_inputs` (the campaign named sources) makes `serve` build `trace.json`, `configuration.json` and
`inputs.json` in a scratch folder before the checks run, trying each input's sources in order and falling to the next when one is
empty or refused (`coriqo_agents/runner/evidence_sources.py`):

- `trace`: `coriqo_traces` (this run's agent's decision traces, read from Coriqo over the device-signed
  `GET .../runner/jobs/<run>/inputs/trace`, hashes only) then `folder` (`trace.json` or `trace/`).
- `configuration`: `agent_mandate` (built by Coriqo from the approved mandate, `.../inputs/configuration`) then `folder`.
- `inputs`: `folder`.

The scratch folder also links the rest of the evidence folder (people snapshot, task parameters), is removed after the run, and
kept evidence is still written to `<evidence folder>/runs/<run id>/`. A job without `evidence_inputs` reads the folder exactly as
before. An input no source supplies is absent: its checks say what they need and are never a pass. Checks that read trace content
Coriqo does not hold (it keeps hashes) are inconclusive on a Coriqo trace and name the field. Reads time out, retry three times
with back-off and `Retry-After`, and never log a credential. The signed manifest gets an `evidence_inputs` block: source,
non-secret reference and sha256 per input.

## What leaves the machine

The signed manifest, each check's verdict and notes, a hash of every input, and the id
of each piece of evidence. The conversation never leaves, and by default neither do the
evidence records behind a verdict: they are kept in
`/vm/evidence/<campaign>/runs/<run id>/evidence.json` and the signed manifest says so
(`evidence_custody: runner`). Coriqo still verifies the manifest and computes the control
results. `--evidence-upload full` sends the records for Coriqo to seal instead.

## Alongside the local stack

`make dev` ends with `make runner-up`: it enrols one device, binds it to the agent of every approved,
running or under-review campaign on the native engine (a finished campaign sits in `review`, and Retest starts there) (plus a small "Local Runner Agent"), then starts `serve` from
`docker-compose.runner.yml` against `http://api:8000` (`examples/runner_local_enrol.py`). Start run on a
campaign page, and a campaign's daily or weekly schedule, both create a pending native run; the runner claims it
within one poll interval and the campaign's "Machine runs" tab shows it. The key and the cached bundles live in
one runner home, the main checkout's `.local-runner/` (git-ignored; `make` finds it from any worktree, so there is
one key, not one per worktree). **A campaign is graded only on its own evidence**, in
`.local-runner/evidence/<campaign id>/` (`trace.json`, `configuration.json`, `inputs.json` for the agent that campaign
tests). With no folder every check says what it needs and returns inconclusive, never a pass. `make runner-up` prints
each campaign, its agent and whether its folder exists; `make runner-sample-evidence CAMPAIGN=<id>` copies the sample in
to see the checks run (its verdicts describe the sample, not the agent).
`make runner-logs` follows it, `make runner-down` stops it. Run `make runner-up` again after a database reset or
after a database reset. A second service, `runner-bind-sync` (local development only, never part of a customer
deployment or the production compose), repeats the binding every 30 seconds with the same key mounted read-only
(`examples/runner_local_bind_sync.py`), so a campaign created later, a control moved to another agent or a retest for
a new agent is picked up with no manual step and no runner restart. An agent has one device at a time, so each pass
takes the agent from any other local device (`make demo-native-vm` takes it back for its own agent; the next pass
takes it again). If it cannot bind it logs why and where to fix it (`make runner-logs`) and retries with back-off.
The admin login is `CORIQO_ADMIN_USERNAME` / `CORIQO_ADMIN_PASSWORD` (default `admin` / `admin123`).

## Local end to end

`make demo-native-vm` (needs `make up`) enrols a device, creates and approves a
campaign, runs it twice on this image (evidence with defects, then fixed) and prints
the control determinations.
