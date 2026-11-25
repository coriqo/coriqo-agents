"""The 1.0 promise: what is exported, that the version is readable, and that the command line answers."""
import io
import contextlib
import re
from pathlib import Path

import coriqo_agents
from coriqo_agents import cli


def test_every_exported_name_exists():
    for name in coriqo_agents.__all__:
        assert hasattr(coriqo_agents, name), name


def test_the_version_matches_pyproject_when_installed_from_source():
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    declared = re.search(r'^version = "(.*)"$', text, re.M).group(1)
    assert coriqo_agents.__version__ in (declared, "0+unknown")


def test_version_and_help_exit_zero():
    for argv in (["--version"], ["version"], ["--help"]):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert cli.main(argv) == 0
        assert out.getvalue().strip()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cli.main(["--version"])
    assert out.getvalue().strip() == f"coriqo-agents {coriqo_agents.__version__}"


def test_unknown_command_is_a_usage_error():
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert cli.main(["nonsense"]) == 1
    assert "usage:" in err.getvalue()


def test_the_runner_records_the_package_version():
    from coriqo_agents.runner.engine import RUNNER_VERSION
    assert RUNNER_VERSION == coriqo_agents.__version__
