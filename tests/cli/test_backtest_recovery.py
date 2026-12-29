"""Executable recovery belongs only to a bound local forecast lock refusal."""

# License: BSD-3-Clause

import shlex
from pathlib import Path

import pytest
from click.testing import CliRunner
from filelock import FileLock

from pypots.cli.pypots_cli import cli
from pypots.utils import tsa_cli_core as core
from tests.cli.test_backtest_payloads import PLAN, _inputs


def _invoke(args, *, code=0, machine=True):
    result = CliRunner().invoke(cli, [*map(str, args), *(["--json"] if machine else [])])
    assert result.exit_code == code, (result.output, result.exception)
    return core.load_child(result.stdout) if machine else result.output


def _refusal(args, reason, *, code=1):
    doc = _invoke(args, code=code)
    assert doc["status"] == "error" and not doc["next_steps"] and not doc["questions"]
    assert [d.get("reason") for d in doc["diagnostics"]] == [reason]
    return doc["diagnostics"][0]


@pytest.fixture
def selection(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    run = Path("sensor 'east' & west")
    args = [
        "backtest",
        "select",
        "--input",
        _inputs("forecast"),
        "--plan",
        PLAN,
        "--output_dir",
        run,
        "--baselines_only",
    ]
    _invoke(args, machine=False)
    return run, args


def _assert_status(args, *run_args):
    refusal = _refusal(args, "WORKFLOW_OCCUPIED")
    expected = ["pypots-cli", "backtest", "status", *run_args, "--json"]
    assert refusal["requires_approval"] is False
    assert refusal["fix_commands"] == [
        {
            "command": shlex.join(expected),
            "argv": expected,
            "requires_approval": False,
            "why": "Inspect current progress before waiting.",
        }
    ]
    return _invoke(expected[1:-1])["data"]


def test_only_forecast_lock_can_offer_bound_inspection(selection):
    run, select = selection
    before = (run / "manifest.json").read_bytes()
    with FileLock(run / ".lock"):
        for args in (select, ["backtest", "test", "--run", run], ["backtest", "verify", "--run", run]):
            assert _assert_status(args, "--run", str(run))["stage"] == "selected"
        for task in ("anomaly", "imputation", "classification", "clustering"):
            # The task of the run is checked before its lock.
            refusal = _refusal(["backtest", task, "verify", "--run", run], "BACKTEST_RECORD_INVALID")
            assert "fix_commands" not in refusal
    assert (run / "manifest.json").read_bytes() == before
    _invoke(["backtest", "test", "--run", run, "--bootstrap", 3, "--block", 1], machine=False)
    with FileLock(run / ".lock"):
        assert _assert_status(["backtest", "verify", "--run", run], "--run", str(run))["stage"] == "tested"


def test_in_progress_uses_bound_run_not_saved_invocation(selection):
    run, _ = selection
    active = Path("-other 'sensor'")
    active.mkdir()
    for name in ("run.json", "plan.json"):
        (active / name).write_bytes((run / name).read_bytes())
    (active / "progress.jsonl").write_text((run / "progress.jsonl").read_text().splitlines()[0] + "\n")
    args = ["backtest", "verify", f"--run={active}"]
    with FileLock(active / ".lock"):
        data = _assert_status(args, f"--run={active}")
        assert data["stage"] == "selecting" and data["process"]["state"] == "running"
        (active / "plan.json").write_bytes(b"{}")
        assert "fix_commands" not in _refusal(args, "WORKFLOW_OCCUPIED")


def test_occupied_without_verified_forecast_never_offers_status(selection):
    run, _ = selection
    other = Path("other")
    other.mkdir()
    args = ["backtest", "verify", "--run", other]
    with FileLock(other / ".lock"):
        assert "fix_commands" not in _refusal(args, "WORKFLOW_OCCUPIED")
    configs = Path("configs")
    configs.mkdir()
    (configs / "FITS.json").write_text('{"training":{"epoch":1}}')
    _invoke(
        [
            "backtest",
            "select",
            "--input",
            "input.csv",
            "--plan",
            PLAN,
            "--output_dir",
            other,
            "--estimate_only",
            "--configs",
            configs,
            "--candidates",
            "FITS",
        ],
        machine=False,
    )
    with FileLock(other / ".lock"):
        assert _invoke(["backtest", "status", "--run", other])["data"]["stage"] == "estimated"
        assert "fix_commands" not in _refusal(args, "WORKFLOW_OCCUPIED")
    with FileLock(run / ".lock"):
        for file in (".selection-commit.json", "selection.json"):
            target = run / file
            target.write_bytes(b"{}")
            assert "fix_commands" not in _refusal(["backtest", "verify", "--run", run], "WORKFLOW_OCCUPIED")
            if file.startswith("."):
                target.unlink()


def test_choices_and_report_checks_never_supply_mutating_commands(selection):
    run, select = selection
    assert "fix_commands" not in _refusal([*select, "--resume", "--seed", 17], "RUN_RESUME_MISMATCH")
    assert "fix_commands" not in _refusal(
        ["backtest", "test", "--run", run, "--retry", "--exploratory"], "TEST_ATTEMPT_OPTIONS_INVALID", code=2
    )
    target = Path("comparison.md")
    args = ["backtest", "report", "--run", run, "--output", target]
    for flags in ([], ["--validation-only"]):
        check = [*args, "--check", *flags]
        assert "fix_commands" not in _refusal(check, "REPORT_MISMATCH")
        assert not target.exists()
        target.write_bytes(b"preserve\n")
        assert "fix_commands" not in _refusal(check, "REPORT_MISMATCH")
        assert target.read_bytes() == b"preserve\n"
        target.unlink()
        _invoke([*args, *flags])
        before = target.read_bytes()
        assert not _invoke(check)["next_steps"] and target.read_bytes() == before
        target.unlink()


def test_occupied_imputation_is_not_a_forecasting_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = Path("sensor")
    _invoke(
        [
            "backtest",
            "imputation",
            "select",
            "--input",
            _inputs("imputation"),
            "--plan",
            PLAN,
            "--output_dir",
            run,
            "--bootstrap",
            3,
            "--block",
            1,
        ],
        machine=False,
    )
    with FileLock(run / ".lock"):
        for prefix, reason in (
            (["backtest"], "BACKTEST_RECORD_INVALID"),
            (["backtest", "imputation"], "WORKFLOW_OCCUPIED"),
        ):
            assert "fix_commands" not in _refusal([*prefix, "verify", "--run", run], reason)
