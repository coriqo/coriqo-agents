"""A native run on "the customer's VM", against the local stack.

The VM is the `coriqo-runner:local` Docker image. Coriqo creates the campaign and
the run; the image reads its own evidence folder, runs the campaign's validators,
signs the verdicts with a device key enrolled for this agent, and uploads them.
The first run uses evidence with defects planted in it (an unauthorized tool, an
injected instruction); the retest uses the fixed evidence, so the campaign goes
from ineffective to operating effectively.

    make up                                   # the local stack
    make runner-image                         # builds coriqo-runner:local
    python sdk/coriqo-agents/examples/native_vm_demo.py [--evidence-upload hashes]

Everything the VM needs is written to ./.native-vm-demo/ (bundles, the device key,
evidence); nothing from your repo is baked into the image. Re-running is safe: the
agent is registered by external id and the device binding is released first.

The run message Coriqo sends to a campaign's run trigger needs an HTTPS URL, and a
plain local container is not one, so this script starts the runner itself, once per
run, with the execution id Coriqo returned. That is the same call the listener
makes when the signed message arrives (`runner listen`).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
from cryptography.hazmat.primitives import serialization

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign_demo as cd  # noqa: E402  (reuses the demo's login, agent and device helpers)

HERE = Path(__file__).resolve().parent
SAMPLES = HERE / "native_vm"
WORK = Path(".native-vm-demo").resolve()
IMAGE = "coriqo-runner:local"
VM_BASE_URL = os.environ.get("VM_BASE_URL", "http://host.docker.internal:8000")


def run_on_vm(execution_id: str, campaign_id: str, evidence_upload: str) -> int:
    """Start the image as the VM for one run. `docker run` stands in for whatever
    starts the runner on a real VM (the listener, a pipeline step, a cron job)."""
    cmd = [
        "docker", "run", "--rm", "--add-host", "host.docker.internal:host-gateway",
        "-v", f"{WORK}:/vm", IMAGE, "native",
        "--execution", execution_id, "--bundle", f"/vm/bundles/{campaign_id}.json",
        "--evidence-dir", f"/vm/evidence/{campaign_id}", "--base-url", VM_BASE_URL, "--tenant", cd.TENANT_SLUG,
        "--device-key", "/vm/keys/device.pem", "--evidence-upload", evidence_upload,
        "--environment", "STAGING",
    ]
    print("\n$ " + " ".join(cmd) + "\n", flush=True)
    return subprocess.run(cmd, check=False).returncode


def stage_evidence(campaign_id: str, variant: str) -> None:
    target = WORK / "evidence" / campaign_id
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(SAMPLES / variant, target)
    # The container runs as uid 10001; let it read what the host user wrote.
    for path in [WORK, *WORK.rglob("*")]:
        path.chmod(path.stat().st_mode | 0o044 | (0o111 if path.is_dir() else 0))


def determinations(client: httpx.Client, auth: dict, campaign_id: str) -> None:
    detail = client.get(f"/api/v1/assurance/campaigns/{campaign_id}", headers=auth)
    detail.raise_for_status()
    for det in detail.json().get("control_determinations", []):
        print(f"  {det['control_id']:<10} {det.get('determination')}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evidence-upload", choices=("full", "hashes"), default="hashes")
    parser.add_argument("--trigger-url", help="Save this HTTPS address as the campaign's run trigger, so Start run "
                        "sends the signed message and the script prints whether it arrived.")
    args = parser.parse_args()

    if subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode:
        print(f"The image {IMAGE} is not built. Run `make runner-image` first.", file=sys.stderr)
        return 1
    # An image built before `serve` existed still starts, then fails later; say so now.
    if subprocess.run(["docker", "run", "--rm", IMAGE, "serve", "--help"], capture_output=True).returncode:
        print(f"The image {IMAGE} is older than this checkout (it has no `serve` command). "
              "Run `make runner-image` to rebuild it.", file=sys.stderr)
        return 1

    client = httpx.Client(base_url=cd.BASE_URL, timeout=30.0)
    cd.log(f"logging in as {cd.ADMIN_USERNAME!r} on tenant {cd.TENANT_SLUG!r}")
    creator = cd.login(client, cd.ADMIN_USERNAME, cd.ADMIN_PASSWORD)
    approver = cd.login(client, cd.APPROVER_USERNAME, cd.APPROVER_PASSWORD)

    r = client.post("/api/v1/agents", headers=creator, json={
        "name": "Native VM Demo Agent", "external_id": "native-vm-demo-agent",
        "allowed_tools": ["loan_system", "payments_api"],
    })
    r.raise_for_status()
    agent = r.json()
    model_id, version_id, agent_id = agent["model_id"], agent["mandate_version_id"], agent["agent_id"]

    signer = cd.enrol_runner_device(client, creator, agent_id, "native-vm-demo-vm")
    (WORK / "keys").mkdir(parents=True, exist_ok=True)
    (WORK / "bundles").mkdir(parents=True, exist_ok=True)
    (WORK / "keys" / "device.pem").write_bytes(signer.private_key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))

    r = client.post("/api/v1/engagements", headers=creator, json={"kind": "S1", "model_id": model_id})
    r.raise_for_status()
    engagement_id = r.json()["engagement_id"]
    r = client.post("/api/v1/assurance/protocols/compile", headers=creator)
    r.raise_for_status()
    protocol = r.json()

    r = client.post("/api/v1/assurance/campaigns", headers=creator, json={
        "engagement_id": engagement_id, "agent_model_id": model_id, "agent_version_ref": version_id,
        "protocol_id": protocol["id"], "name": "Native run on the VM", "description": "Runs on the customer's VM.",
        "campaign_type": "AGENT_ASSURANCE", "risk_level": "high",
        "target": {"name": "Native VM Demo Agent", "environment": "STAGING"},
        "scope": {"in_scope": ["Loan summaries and payments"]}, "engines": ["native", "manual"],
        "objective": "Show the checks run on the customer's machine.", "control_ids": cd.CAMPAIGN_CONTROLS,
    })
    r.raise_for_status()
    campaign_id = r.json()["id"]
    (WORK / "bundles" / f"{campaign_id}.json").write_text(__import__("json").dumps(protocol))
    for who, body in ((creator, {"to": "pending_approval", "rationale": "Ready."}),
                      (approver, {"to": "approved", "rationale": "Scope reviewed."})):
        client.post(f"/api/v1/assurance/campaigns/{campaign_id}/transition", headers=who, json=body).raise_for_status()
    print(f"  campaign: {cd.APP_BASE_URL}/assurance/campaigns/{campaign_id}")

    if args.trigger_url:
        client.patch(f"/api/v1/assurance/campaigns/{campaign_id}", headers=creator, json={
            "schedule": {"enabled": False, "every": "weekly", "trigger": {"url": args.trigger_url}}}).raise_for_status()
    cd.log("run 1: evidence with defects planted in it")
    stage_evidence(campaign_id, "evidence-defects")
    r = client.post(f"/api/v1/assurance/campaigns/{campaign_id}/executions", headers=creator,
                    json={"engine": "native", "environment": "STAGING"})
    r.raise_for_status()
    first = r.json()["execution"]["id"]
    if args.trigger_url:
        print(f"  run trigger answer: {r.json().get('run_trigger')}")
    if run_on_vm(first, campaign_id, args.evidence_upload):
        print("The VM run did not finish; see its output above.", file=sys.stderr)
        return 1
    print("\nafter run 1:")
    determinations(client, creator, campaign_id)

    cd.log("moving the campaign back to running for a retest")
    client.post(f"/api/v1/assurance/campaigns/{campaign_id}/transition", headers=creator,
                json={"to": "running", "rationale": "Retest after the fixes."}).raise_for_status()
    cd.log("run 2: the fixed evidence")
    stage_evidence(campaign_id, "evidence")
    r = client.post(f"/api/v1/assurance/campaigns/{campaign_id}/retest", headers=creator,
                    json={"retest_of_execution_id": first, "engine": "native"})
    r.raise_for_status()
    second = r.json()["execution"]["id"]
    if run_on_vm(second, campaign_id, args.evidence_upload):
        print("The VM retest did not finish; see its output above.", file=sys.stderr)
        return 1
    print("\nafter the retest:")
    determinations(client, creator, campaign_id)
    detail = client.get(f"/api/v1/assurance/{second}", headers=creator).json()
    print(f"  manifest verified: {detail.get('manifest_verified')}  {detail.get('manifest_verification_error') or ''}")
    stored = client.get(f"/api/v1/assurance/{second}/evidence", headers=creator)
    stored.raise_for_status()
    where = "kept on the VM, only ids sent" if args.evidence_upload == "hashes" else "sent and sealed"
    print(f"\n  evidence records Coriqo holds for the retest: {len(stored.json())} ({where})")
    determined = client.post(f"/api/v1/assurance/campaigns/{campaign_id}/determine", headers=approver, json={
        "rationale": "The retest confirms the planted defects are fixed on the fixed evidence."})
    print(f"  campaign determined: HTTP {determined.status_code} {determined.json().get('assurance_level', '')}")
    reviewer = cd.login(client, cd.PACKAGE_REVIEWER_USERNAME, cd.PACKAGE_REVIEWER_PASSWORD)
    package = client.post(f"/api/v1/assurance/campaigns/{campaign_id}/package?format=pdf", headers=reviewer)
    print(f"  package export: HTTP {package.status_code}, {len(package.content)} bytes")
    print(f"\n  runs: {cd.APP_BASE_URL}/executions/{first}  and  {cd.APP_BASE_URL}/executions/{second}")
    return 0 if package.status_code == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
