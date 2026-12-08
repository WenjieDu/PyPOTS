"""Producing cases for output lifecycle refusals."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json

from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced, assert_producing_coverage, fix_reference_problems


def test_lifecycle_producing_coverage():
    # OUTPUT_OCCUPIED is witnessed in test_actionable_errors.test_command_validation_remedies.
    assert_producing_coverage(
        REGISTRY,
        [("OUTPUT_OCCUPIED", "rerun"), ("OUTPUT_PATH_UNSAFE", "fresh"), ("WORKFLOW_OCCUPIED", "wait")],
        ["lifecycle_confirmation"],
    )


def test_report_refuses_output_inside_sealed_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    existing = run / "keep.txt"
    existing.write_text("untouched")
    target = run / "report.md"
    args = ["backtest", "imputation", "report", "--run", str(run), "--output", str(target)]
    human = CliRunner().invoke(cli, args)
    assert human.exit_code == 1
    machine = CliRunner().invoke(cli, [*args, "--json"])
    assert machine.exit_code == 1, machine.output
    document = json.loads(machine.stdout)
    assert_produced(document, REGISTRY, "OUTPUT_PATH_UNSAFE", "fresh")
    assert not fix_reference_problems(document, {"pypots-cli": cli})
    assert existing.read_text() == "untouched" and not target.exists()


def test_occupied_run_verification_reports_real_state(tmp_path):
    from pypots.forecasting.backtest.artifacts import run_lock

    for task in ([], ["imputation"], ["classification"], ["clustering"], ["anomaly"]):
        with run_lock(tmp_path):
            args = ["backtest", *task, "verify", "--run", str(tmp_path)]
            for mode in ([], ["--json"]):
                result = CliRunner().invoke(cli, [*args, *mode])
                assert result.exit_code == 1 and "Another" in result.output
                if mode:
                    assert_produced(
                        json.loads(result.stdout),
                        REGISTRY,
                        "WORKFLOW_OCCUPIED",
                        "wait",
                        details={"workflow": "backtest"},
                    )
    assert not (tmp_path / "manifest.json").exists()
