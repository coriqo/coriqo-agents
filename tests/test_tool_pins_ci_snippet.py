"""The tool-pin pipeline example must not let an input inject flags, and must
not hand a token to the code it runs.

Same flag hazard as test_mandate_check_ci_snippets.py: runs the real script
block from ci/github-tool-pins.yml under bash with hostile values and a stub
`coriqo-agents` that records exactly the arguments it was given, and asserts
every value arrives as ONE argument.

The check starts an MCP server from a launcher file that, on a pull request,
comes from the pull request. So the check job holds a read-only token and no
secret, the checkout does not keep the token on disk, and the only write
permission sits in a second job that runs no server code.

    python sdk/coriqo-agents/tests/test_tool_pins_ci_snippet.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_mandate_check_ci_snippets import _run  # noqa: E402

CI = Path(__file__).resolve().parent.parent / "ci" / "github-tool-pins.yml"
HOSTILE = "x --policy=/etc/passwd --format=json"
CHECK_JOB, COMMENT_JOB = "coriqo-tool-pins", "coriqo-tool-pins-comment"


def _doc() -> dict:
    return yaml.safe_load(CI.read_text())


def _steps(job: str) -> list[dict]:
    return _doc()["jobs"][job]["steps"]


def _script() -> str:
    return next(s["run"] for s in _steps(CHECK_JOB) if s.get("name") == "Check the pinned tools")


def _run_check(**over: str) -> tuple[list[str], str]:
    tmp = tempfile.mkdtemp()
    out = os.path.join(tmp, "github_output")
    env = {"MANDATE_FILE": "m.yaml", "LAUNCHER_FILE": "l.yaml", "POLICY_FILE": "", "RUNNER_TEMP": tmp,
           "GITHUB_OUTPUT": out, **over}
    argv = _run(_script(), "bash", env)
    return argv, Path(out).read_text()


def test_a_hostile_input_stays_one_argument() -> None:
    for var, flag in (("MANDATE_FILE", "--mandate-file="), ("LAUNCHER_FILE", "--launcher=")):
        argv, _ = _run_check(**{var: HOSTILE})
        assert f"{flag}{HOSTILE}" in argv, argv
        assert "--policy=/etc/passwd" not in argv and "--format=json" not in argv, argv
    argv, _ = _run_check(POLICY_FILE=HOSTILE)
    assert f"--policy={HOSTILE}" in argv and argv.count("--format=github") == 1, argv


def test_the_default_arguments_are_offline_and_github_format() -> None:
    argv, output = _run_check()
    assert argv == ["mandate", "check", "--offline", "--mandate-file=m.yaml", "--launcher=l.yaml",
                    "--format=github"], argv
    assert output.strip() == "code=0"


def test_the_check_job_holds_no_token_and_no_write_permission() -> None:
    doc, text = _doc(), CI.read_text()
    check = doc["jobs"][CHECK_JOB]
    assert doc["permissions"] == {"contents": "read"} and check["permissions"] == {"contents": "read"}
    checkout = next(s for s in check["steps"] if str(s.get("uses", "")).startswith("actions/checkout"))
    assert checkout["with"]["persist-credentials"] is False
    # No step of the check job names a token or a secret.
    for step in check["steps"]:
        blob = yaml.safe_dump(step)
        assert "GH_TOKEN" not in blob and "github.token" not in blob and "secrets." not in blob, step
    assert "CORIQO_API_KEY" not in text.split("name: coriqo-tool-pins", 1)[1]
    assert "${{ inputs." not in _script()


def test_only_the_comment_job_can_write_and_it_runs_no_server_code() -> None:
    comment = _doc()["jobs"][COMMENT_JOB]
    assert comment["permissions"] == {"pull-requests": "write"}
    assert comment["needs"] == CHECK_JOB
    blob = yaml.safe_dump(comment["steps"])
    assert "coriqo-agents" not in blob and "actions/checkout" not in blob and "pip install" not in blob


def test_server_text_cannot_issue_workflow_commands() -> None:
    script = _script()
    assert script.index("::stop-commands::") < script.index("coriqo-agents ") < script.index('echo "::$token::"')
    assert 'cat "$report"' in script


def test_the_job_needs_no_coriqo_secret_and_keeps_a_minimum_version() -> None:
    doc = _doc()
    call = doc[True]["workflow_call"] if True in doc else doc["on"]["workflow_call"]
    assert "secrets" not in call
    assert ">=" in call["inputs"]["package-spec"]["default"]


if __name__ == "__main__":
    for fn in (test_a_hostile_input_stays_one_argument, test_the_default_arguments_are_offline_and_github_format,
               test_the_check_job_holds_no_token_and_no_write_permission,
               test_only_the_comment_job_can_write_and_it_runs_no_server_code,
               test_server_text_cannot_issue_workflow_commands,
               test_the_job_needs_no_coriqo_secret_and_keeps_a_minimum_version):
        fn()
        print("  ok  " + fn.__name__)
