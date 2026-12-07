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
        REGISTRY, [("OUTPUT_OCCUPIED", "rerun"), ("OUTPUT_PATH_UNSAFE", "fresh")], ["lifecycle_confirmation"]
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
