"""Enrol the local runner: one device bound to every agent that has a native campaign, and a key, in the runner
home (./.local-runner, or CORIQO_RUNNER_HOME; `make` points it at the main checkout so every worktree shares one).

`serve` is offered a run only for an agent its device is bound to, so the device is bound to the agent of each
approved, running or under-review campaign on the native engine (Start run, the schedule and Retest create the runs),
plus a small "Local Runner Agent" so a fresh tenant still has one. A campaign created after this ran needs
`make runner-up` again. An agent has one device at a time, so this takes the agent from any other local device.

Run by `make runner-up` once the local stack is healthy. Re-running is safe: the agent is
registered by external id and the device binding is released first, so the key it writes
replaces the old one (restart the runner to pick it up).

Writes (nothing is baked into the image):
    .local-runner/keys/device.pem     the key enrolled for the agent
    .local-runner/evidence/<campaign id>/   that campaign's own evidence; none is created for you. A campaign with
                                      no folder is graded on nothing, so every check says what it needs (inconclusive,
                                      never a pass). `--sample-for <campaign id>` copies the sample in for a test.
    .local-runner/bundles/            where `serve` caches the protocol bundles it fetches
"""
from __future__ import annotations

import argparse
import filecmp
import os
import shutil
import sys
from pathlib import Path

import httpx
from cryptography.hazmat.primitives import serialization

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign_demo as cd  # noqa: E402  (reuses the demo's login, agent and device helpers)

SAMPLE = Path(__file__).resolve().parent / "native_vm" / "evidence"
WORK = Path(os.environ.get("CORIQO_RUNNER_HOME") or ".local-runner").resolve()




def copy_sample_for(campaign_id: str) -> int:
    if not campaign_id.replace("-", "").isalnum():
        print(f"{campaign_id!r} is not a campaign id (letters, digits and dashes only).", file=sys.stderr)
        return 1
    target = WORK / "evidence" / campaign_id
    if target.exists():
        print(f"{target} already exists; leaving it as it is.", file=sys.stderr)
        return 1
    shutil.copytree(SAMPLE, target)
    print(f"Sample evidence copied to {target}. Its verdicts describe the sample, not the agent: replace the files "
          "with the agent's own trace.json, configuration.json and inputs.json.")
    return 0


def clear_shared_sample() -> None:
    """Earlier versions copied the sample into the evidence root, where `serve` grades any campaign that has no folder
    of its own. Remove our own untouched copy; say so when the files were edited."""
    root = WORK / "evidence"
    loose = [f for f in SAMPLE.iterdir() if (root / f.name).is_file()]
    if not loose:
        return
    if all(filecmp.cmp(f, root / f.name, shallow=False) for f in loose):
        for f in loose:
            (root / f.name).unlink()
        print(f"Removed the sample files from {root}: a campaign is graded only on its own folder now.")
    else:
        print(f"WARNING: {root} holds evidence files directly. `serve` grades every campaign without its own folder "
              "on them. Move them into a folder named for the campaign id.", file=sys.stderr)


def show_mapping(campaigns: list[dict]) -> None:
    print("\nCampaign -> agent the runner will run it for -> evidence folder:")
    for c in campaigns:
        folder = WORK / "evidence" / c["id"]
        state = "evidence present" if (folder / "trace.json").is_file() else "NO EVIDENCE: checks will be inconclusive"
        print(f"  {c['name']!r} [{c['status']}] agent {c['agent_name']!r}\n    {folder}  ({state})")
    if campaigns:
        print("For a test with the sample: make runner-sample-evidence CAMPAIGN=<campaign id>")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample-for", metavar="CAMPAIGN_ID", help="Copy the sample evidence into this campaign's folder and stop.")
    args = parser.parse_args()
    if args.sample_for:
        return copy_sample_for(args.sample_for)
    client = httpx.Client(base_url=cd.BASE_URL, timeout=30.0)
    try:
        creator = cd.login(client, cd.ADMIN_USERNAME, cd.ADMIN_PASSWORD)
    except httpx.HTTPError as exc:
        print(f"Could not log in to {cd.BASE_URL} as {cd.ADMIN_USERNAME!r} on tenant {cd.TENANT_SLUG!r}: {exc}\n"
              "Run `make dev` first and check CORIQO_BASE_URL, CORIQO_TENANT_SLUG and the admin credentials.",
              file=sys.stderr)
        return 1
    r = client.post("/api/v1/agents", headers=creator, json={
        "name": "Local Runner Agent", "external_id": "local-runner-agent",
        "allowed_tools": ["loan_system", "payments_api"],
    })
    r.raise_for_status()
    agent_id = r.json()["agent_id"]
    campaigns = cd.native_campaigns(client, creator)
    campaign_agents = list(dict.fromkeys(c["agent_id"] for c in campaigns))
    signer = cd.enrol_runner_device(client, creator, agent_id, "local-runner", more_agent_ids=campaign_agents)
    print(f"Bound to {len(campaign_agents)} agent(s) with a native campaign that can still run (approved, running or under review).")

    # Owner-only: the container runs as this host user (RUNNER_UID in docker-compose.runner.yml), so no
    # group or world bits are needed on the key or the folders.
    WORK.mkdir(mode=0o700, exist_ok=True)
    for sub in ("keys", "bundles"):
        (WORK / sub).mkdir(mode=0o700, exist_ok=True)
    pem = signer.private_key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    key_path = WORK / "keys" / "device.pem"
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(pem)
    os.chmod(key_path, 0o600)  # os.open's mode is ignored when the file already existed
    (WORK / "evidence").mkdir(mode=0o700, exist_ok=True)
    clear_shared_sample()
    print(f"Runner enrolled for agent {agent_id}; key and evidence are in {WORK}")
    show_mapping(campaigns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
