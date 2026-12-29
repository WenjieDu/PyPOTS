"""Build the sdist and the wheel and check what they ship.

The check fails when a file the package needs at run time is missing, or when anything that must not ship is present:
tests, notebooks, local configuration, .env files, editor folders, internal/, openspec/ or build caches. Pass
``--dist DIR`` to check one wheel and one sdist that are already built instead of building them.
"""

# License: BSD-3-Clause

import argparse
import fnmatch
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "pypots"
# Data files the package reads at run time: the CLI contract registries and their locks.
RUNTIME_DATA = ("utils/reasons.json", "utils/reasons.lock.json", "utils/payloads.json", "utils/payloads.lock.json")
# Tracked package directories that are deliberately left out of the distributions: the model templates.
UNSHIPPED = ("pypots/*/template/*",)
# Files the sdist needs to build the wheel: the dynamic dependency declarations.
SDIST_BUILD_INPUTS = (
    "pyproject.toml",
    "README.md",
    "LICENSE",
    "requirements/requirements.txt",
    "requirements/requirements_dev.txt",
)
# The only top-level entries each distribution may hold.
WHEEL_TOP = {PACKAGE}
SDIST_TOP = {PACKAGE, f"{PACKAGE}.egg-info", "requirements", "LICENSE", "README.md", "PKG-INFO", "pyproject.toml"}
SDIST_TOP |= {"MANIFEST.in", "setup.cfg"}  # setuptools adds both; setup.cfg holds the egg_info tag
# Never shipped, at any depth.
FORBIDDEN_DIRS = {
    "tests",
    "test",
    "testing_results",
    "notebooks",
    "internal",
    "openspec",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".hypothesis",
    ".ipynb_checkpoints",
    ".idea",
    ".vscode",
    ".devcontainer",
    ".git",
    ".venv",
    "venv",
    ".tox",
    ".nox",
    "htmlcov",
    "build",
    "dist",
}
FORBIDDEN_FILES = ("*.ipynb", "*.pyc", "*.pyo", ".env", ".env.*", "*.env", ".DS_Store", ".coverage", ".coverage.*")
FORBIDDEN_FILES += ("*.local.toml", "*.local.json", "*.local.yaml", ".python-version", "*.swp", "*~")


def build(outdir):
    """Build the sdist and then the wheel from that sdist, as a release would."""
    egg_info = ROOT / f"{PACKAGE}.egg-info"
    existed = egg_info.exists()
    try:
        subprocess.run([sys.executable, "-m", "build", "--outdir", str(outdir), str(ROOT)], check=True)
    finally:
        if not existed and egg_info.is_dir():
            shutil.rmtree(egg_info)  # setuptools writes it into the checkout; leave the checkout as it was


def tracked_modules():
    """The package's tracked Python modules, or its modules on disk outside a Git checkout."""
    try:
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--", f"{PACKAGE}/"], cwd=ROOT, capture_output=True, check=True
        ).stdout.decode()
        paths = [path for path in listed.split("\0") if path]
    except (OSError, subprocess.CalledProcessError):
        paths = [path.relative_to(ROOT).as_posix() for path in (ROOT / PACKAGE).rglob("*")]
    return sorted(
        path
        for path in paths
        if path.endswith(".py") and not any(fnmatch.fnmatch(path, pattern) for pattern in UNSHIPPED)
    )


def members(dist):
    """File names in the one wheel and the one sdist, relative to each distribution's root."""
    wheels, sdists = sorted(dist.glob("*.whl")), sorted(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise SystemExit(f"FAIL: expected one wheel and one sdist in {dist}, found {len(wheels)} and {len(sdists)}")
    with zipfile.ZipFile(wheels[0]) as archive:
        wheel = [name for name in archive.namelist() if not name.endswith("/")]
    with tarfile.open(sdists[0]) as archive:
        sdist = [PurePosixPath(*PurePosixPath(m.name).parts[1:]).as_posix() for m in archive.getmembers() if m.isfile()]
    return wheels[0].name, wheel, sdists[0].name, sdist


def unwanted(names, allowed_top, name):
    problems = []
    for path in names:
        parts = PurePosixPath(path).parts
        top = parts[0]
        if top.endswith(".dist-info") and name.endswith(".whl"):
            continue
        if any(part in FORBIDDEN_DIRS for part in parts[:-1]) or any(
            fnmatch.fnmatch(parts[-1], pattern) for pattern in FORBIDDEN_FILES
        ):
            problems.append(f"{name}: must not ship {path}")
        elif top not in allowed_top:
            problems.append(f"{name}: unexpected top-level entry {path}")
    return problems


def missing(names, required, name):
    present = set(names)
    return [f"{name}: missing {path}" for path in required if path not in present]


def check(dist):
    wheel_name, wheel, sdist_name, sdist = members(dist)
    runtime = [f"{PACKAGE}/{name}" for name in RUNTIME_DATA] + tracked_modules()
    problems = missing(wheel, runtime, wheel_name) + missing(sdist, [*runtime, *SDIST_BUILD_INPUTS], sdist_name)
    problems += unwanted(wheel, WHEEL_TOP, wheel_name) + unwanted(sdist, SDIST_TOP, sdist_name)
    for problem in problems:
        print(f"FAIL: {problem}")
    if problems:
        raise SystemExit(f"FAIL: {len(problems)} packaging problem(s)")
    print(f"PASS: {wheel_name} ({len(wheel)} files) and {sdist_name} ({len(sdist)} files)")
    print(f"PASS: {len(runtime)} runtime files present, including {', '.join(RUNTIME_DATA)}")
    print("PASS: no tests, notebooks, local configuration, editor folders, internal/, openspec/ or build caches")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, help="check the wheel and sdist in this directory instead of building")
    args = parser.parse_args()
    if args.dist is not None:
        check(args.dist)
        return
    with tempfile.TemporaryDirectory(prefix=f"{PACKAGE}-dist-") as outdir:
        build(Path(outdir))
        check(Path(outdir))


if __name__ == "__main__":
    main()
