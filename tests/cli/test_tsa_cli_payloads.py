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


def command_leaves(root):
    found = set()

    def walk(command, prefix):
        if isinstance(command, click.Group):
            context = click.Context(command)
            for name in set(command.list_commands(context)) | command.commands.keys():
                child = command.get_command(context, name)
                assert child is not None, f"{name} is listed but cannot be resolved"
                walk(child, [*prefix, name])
        else:
            found.add(" ".join(prefix))

    walk(root, [])
    return found


def leaves():
    module, name = ROOTS[REGISTRY["origin"]].split(":")
    return command_leaves(getattr(importlib.import_module(module), name))


def leaf_registry_diff(actual, declared):
    return {"missing": sorted(actual - declared), "extra": sorted(declared - actual)}


def test_the_payload_registry_declares_real_commands():
    real = leaves()
    assert leaf_registry_diff(real, REGISTRY["commands"].keys()) == {"missing": [], "extra": []}
    assert core.payload_problems(REGISTRY, leaves=real) == []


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


def test_a_missing_declaration_including_hidden_alias_is_rejected():
    @click.group()
    def root():
        pass

    @root.command("main")
    def active():
        pass

    @root.command("old", hidden=True)
    def hidden_alias():
        pass

    real = command_leaves(root)
    assert real == {"main", "old"}
    assert leaf_registry_diff(real, {"main", "stale"}) == {"missing": ["old"], "extra": ["stale"]}
    assert leaf_registry_diff(real, {"main", "old"}) == {"missing": [], "extra": []}
