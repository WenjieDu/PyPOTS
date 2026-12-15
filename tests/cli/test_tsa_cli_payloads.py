"""Check this repository's payload registry and lock against its command tree (round 8, D§12).

This file is identical in AI4TS, PyPOTS and AgenticTSA.
"""

import importlib
import importlib.util
import json
from pathlib import Path

import click

HERE = Path(__file__).resolve().parent
ROOT = next(path for path in HERE.parents if (path / "pyproject.toml").is_file())
CORE_PATH = next(
    path
    for pattern in ("*/tsa_cli_core.py", "*/utils/tsa_cli_core.py", "src/*/core/tsa_cli_core.py")
    for path in ROOT.glob(pattern)
)
REGISTRY = json.loads((CORE_PATH.parent / "payloads.json").read_text(encoding="utf-8"))
LOCK = json.loads((CORE_PATH.parent / "payloads.lock.json").read_text(encoding="utf-8"))
ROOTS = {"ai4ts-cli": "ai4ts.cli:cli", "pypots-cli": "pypots.cli.pypots_cli:cli", "agentictsa": "agentictsa.cli:cli"}

spec = importlib.util.spec_from_file_location("tsa_cli_core_under_test", CORE_PATH)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


def leaves():
    module, name = ROOTS[REGISTRY["origin"]].split(":")
    found = set()

    def walk(command, prefix):
        if isinstance(command, click.Group):
            context = click.Context(command)
            for name in command.list_commands(context):
                walk(command.get_command(context, name), [*prefix, name])
        else:
            found.add(" ".join(prefix))

    walk(getattr(importlib.import_module(module), name), [])
    return found


def test_the_payload_registry_declares_real_commands():
    assert core.payload_problems(REGISTRY, leaves=leaves()) == []


def test_the_payload_lock_holds():
    assert core.payload_lock_problems(REGISTRY, LOCK) == []


def test_the_payload_registry_ships_with_the_package():
    package = ".".join(CORE_PATH.parent.relative_to(ROOT).parts).removeprefix("src.")
    line = next(
        line
        for line in (ROOT / "pyproject.toml").read_text(encoding="utf-8").splitlines()
        if line.startswith(f'"{package}" = [')
    )
    assert '"payloads.json"' in line and '"payloads.lock.json"' in line
