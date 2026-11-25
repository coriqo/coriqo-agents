"""Check the built sdist and wheel before anything is published.

    python scripts/check_dist.py dist/

Fails (exit 1) when a distribution is missing, holds a file that must not ship
(.env, keys, tests, local settings), lacks the licence files, or carries a
different version from pyproject.toml. Reads archives only; it never extracts
or runs anything from them.
"""
from __future__ import annotations

import re
import sys
import tarfile
import zipfile
from pathlib import Path

FORBIDDEN = re.compile(
    r"(^|/)(\.env[^/]*|[^/]*\.pem|[^/]*\.key|id_rsa[^/]*|\.git[^/]*|\.pytest_cache|__pycache__|tests|examples|ci|docker)(/|$)"
    r"|\.(pyc|db|sqlite3?)$"
)
REQUIRED_SDIST = {"LICENSE", "NOTICE", "README.md", "SECURITY.md", "TRADEMARKS.md", "CHANGELOG.md", "pyproject.toml"}
REQUIRED_WHEEL_DIST_INFO = {"METADATA", "entry_points.txt"}


def _declared_version(root: Path) -> str:
    m = re.search(r'^version = "(.*)"$', (root / "pyproject.toml").read_text(), re.M)
    if not m:
        raise SystemExit("version not found in pyproject.toml")
    return m.group(1)


def main(argv: list[str]) -> int:
    dist = Path(argv[0] if argv else "dist")
    root = Path(__file__).resolve().parents[1]
    version = _declared_version(root)
    problems: list[str] = []
    sdists = sorted(dist.glob("*.tar.gz"))
    wheels = sorted(dist.glob("*.whl"))
    if len(sdists) != 1 or len(wheels) != 1:
        problems.append(f"expected one sdist and one wheel in {dist}, found {len(sdists)} and {len(wheels)}")
    for sd in sdists:
        if f"-{version}." not in sd.name:
            problems.append(f"{sd.name} does not carry version {version}")
        with tarfile.open(sd) as tf:
            names = [n.split("/", 1)[1] for n in tf.getnames() if "/" in n]
        for n in names:
            if FORBIDDEN.search(n):
                problems.append(f"sdist holds {n}")
        top = {n for n in names if "/" not in n}
        for req in sorted(REQUIRED_SDIST - top):
            problems.append(f"sdist is missing {req}")
    for wh in wheels:
        if f"-{version}-" not in wh.name:
            problems.append(f"{wh.name} does not carry version {version}")
        with zipfile.ZipFile(wh) as zf:
            names = zf.namelist()
        for n in names:
            if FORBIDDEN.search(n):
                problems.append(f"wheel holds {n}")
        info = [n for n in names if ".dist-info/" in n]
        have = {n.rsplit("/", 1)[1] for n in info}
        for req in sorted(REQUIRED_WHEEL_DIST_INFO - have):
            problems.append(f"wheel is missing dist-info {req}")
        licences = {n.rsplit("/", 1)[1] for n in info if "/licenses/" in n or n.endswith(("LICENSE", "NOTICE"))}
        for req in ("LICENSE", "NOTICE"):
            if req not in licences:
                problems.append(f"wheel does not carry {req}")
        if not any(n.endswith("openformat/schemas/") or "openformat/schemas/" in n and n.endswith(".json") for n in names):
            problems.append("wheel is missing the open-format JSON Schemas")
    if problems:
        print("dist check FAILED:\n  " + "\n  ".join(problems))
        return 1
    print(f"dist check ok: {', '.join(p.name for p in sdists + wheels)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
