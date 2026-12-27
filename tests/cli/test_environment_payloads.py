"""Real env, info, doc and dev responses on all transports, with local stand-ins for every external tool."""

import json
import os
import platform
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.utils import tsa_cli_core as core
from pypots.version import __version__

GOLDEN = Path(__file__).with_name("golden")
# Case: (arguments, outcome, a synthetic checkout root, stand-in tools and their exit codes).
CASES = {
    "info": ("info", "ok", False, {}),
    "info-broken-import": ("info", "error", False, {}),
    "env-conda": ("env --install dev --tool conda", "ok", True, {"conda": 0}),
    "env-outside": ("env --install dev --tool conda", "error", False, {"conda": 0}),
    "env-conda-fails": ("env --install dev --tool conda", "error", True, {"conda": 7}),
    "doc": ("doc", "ok", True, {}),
    "doc-html-fails": ("doc --gene-html", "error", True, {"make": 2}),
    "doc-outside": ("doc", "error", False, {}),
    "dev": ("dev", "ok", True, {}),
    "dev-tests": ("dev --run-tests", "ok", True, {"pytest": 0}),
    "dev-outside": ("dev", "error", False, {}),
}
GOLDENS = {"info", "env-conda", "env-outside", "doc", "dev", "info-broken-import"}
TRANSPORTS = ("in-process", "subprocess", "compact")


def _prepare(case, tmp_path, monkeypatch):
    _, _, root, tools = CASES[case]
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    if root:
        for name in (".github", "docs", "pypots"):
            (work / name).mkdir()
        (work / "pyproject.toml").write_text("[project]\nname = 'fixture'\n")
    # Only the stand-ins are found: no real installer, build or test run is reachable. They use shell builtins only,
    # say something on both streams, and leave a marker that they ran.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool, code in tools.items():
        stand_in = bin_dir / tool
        marker = tmp_path / f"{tool}.ran"
        if os.name == "nt":
            stand_in.with_suffix(".cmd").write_text(
                f'@echo off\ntype nul > "{marker}"\necho {tool} stand-in\necho {tool} stand-in >&2\nexit /b {code}\n'
            )
            continue
        stand_in.write_text(f"#!/bin/sh\n: > '{marker}'\necho {tool} stand-in\necho {tool} stand-in >&2\nexit {code}\n")
        stand_in.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    if case == "info-broken-import":
        # An optional accelerator package that fails with more than an ImportError.
        (work / "torch_npu.py").write_text("raise RuntimeError('broken optional package')\n")
        monkeypatch.syspath_prepend(str(work))
        monkeypatch.delitem(sys.modules, "torch_npu", raising=False)


def _run(args, transport):
    if transport == "subprocess":
        result = subprocess.run(
            [sys.executable, "-c", "from pypots.cli.pypots_cli import main; main()", *args],
            capture_output=True,
            check=False,
            timeout=600,
        )
        raw, code = result.stdout, result.returncode
    else:
        result = CliRunner().invoke(cli, args)
        raw, code = result.stdout_bytes, result.exit_code
    doc = core.load_child(raw)
    shown = json.loads(raw)
    if transport == "compact":
        assert not shown["complete"] and shown["payloads"] == 1 and shown["data"] == {}
    return doc, code


def _normalize(doc):
    doc = json.loads(json.dumps(doc).replace(os.getcwd(), "<cwd>"))
    if doc["command"] == "info" and doc["status"] == "ok":
        doc["data"] = {key: "<runtime>" for key in doc["data"]}
    return doc


@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("case", CASES)
def test_environment_payload(tmp_path, monkeypatch, case, transport):
    from tsa_cli_matrix import witness

    _prepare(case, tmp_path, monkeypatch)
    if transport == "compact":
        monkeypatch.setattr(core, "render", partial(core.render, bound=128))
    arguments, outcome, _, _ = CASES[case]
    args = arguments.split()
    with witness(case, transport):
        doc, code = _run([*args, "--json"], transport)
    assert (doc["command"], doc["status"], code) == (args[0], outcome, int(outcome == "error")), doc
    assert doc["payloads"] == 1 and not doc["questions"] and "stage" not in doc["data"]
    errors = [item for item in doc["diagnostics"] if item["severity"] == "error"]
    assert len(errors) == (outcome == "error")
    if case == "info":
        # The three identity strings of this runtime, nothing else (Gate A decision 1).
        assert doc["data"] == {"version": __version__, "python": platform.python_version(), "os": platform.system()}
    else:
        assert doc["data"] == {}
    if case.endswith("-outside"):
        assert errors[0]["category"] == "ENVIRONMENT"
    for tool in CASES[case][3]:
        # Outside a checkout the command refuses before any tool; otherwise the stand-in, not a host tool, ran.
        assert (tmp_path / f"{tool}.ran").exists() is not case.endswith("-outside")
        assert "stand-in" not in json.dumps(doc)  # child output is never republished
    if case in GOLDENS:
        golden = GOLDEN / f"environment-{case}.json"
        if os.environ.get("PYPOTS_WRITE_GOLDEN") and transport == "in-process":
            golden.write_text(json.dumps(_normalize(doc), indent=2, ensure_ascii=False) + "\n")
        from golden_index import assert_golden

        assert_golden(golden, _normalize(doc))


@pytest.mark.parametrize("args", [["env"], ["info", "--unknown-option"], ["doc", "--help"], ["dev", "--bogus"]])
def test_controls_are_unmarked(args):
    result = CliRunner().invoke(cli, [*args, "--json"])
    assert "payloads" not in core.load_child(result.stdout_bytes)
    assert result.exit_code == (0 if "--help" in args else 2)


def test_pip_extras_are_quoted_for_both_shells(monkeypatch):
    from pypots.cli import env

    commands = []
    monkeypatch.setattr(env, "execute_command", commands.append)
    monkeypatch.setattr(env, "check_if_under_root_dir", lambda **kwargs: True)
    env.env.callback("dev", "pip")
    assert ' -e ".[optional]" ' in commands[0]
    assert commands[1].endswith(' -e ".[dev]"')
