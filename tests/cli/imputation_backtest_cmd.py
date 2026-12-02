"""Imputation backtest CLI, point checkpoint, and the single held-out access."""

import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli


@pytest.fixture
def setup(tmp_path):
    from ai4ts.data_protocols.ingestion import create_ingestion_plan

    source = tmp_path / "raw.csv"
    pd.DataFrame({"x": np.sin(np.arange(160)), "y": np.arange(160, dtype=float)}).to_csv(source, index=False)
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            create_ingestion_plan(
                source,
                "imputation",
                roles={"sample_id_col": None, "timestamp_col": None, "label_col": None, "feature_cols": ["x", "y"]},
                split_policy="row_order",
                window_size=24,
                missing_rate=0.5,
            )
        )
    )
    return source, plan, tmp_path / "run"


def invoke(command, *args):
    return CliRunner().invoke(cli, ["backtest", "imputation", command, *map(str, args)])


def test_imputation_workflow(setup, tmp_path):
    source, plan, run = setup
    selected = invoke(
        "select",
        "--input",
        source,
        "--plan",
        plan,
        "--output_dir",
        run,
        "--candidates",
        "DLinear,CSDI",
        "--max_epochs",
        1,
        "--json",
    )
    assert selected.exit_code == 0, selected.output
    rows = {row["method"]: row for row in json.loads(selected.stdout)["candidates"]}
    assert set(rows) == {"LOCF", "Mean", "Lerp", "DLinear", "CSDI"}
    assert rows["DLinear"]["status"] == "evaluated", rows["DLinear"]
    assert rows["DLinear"]["epochs"] == 1
    assert rows["CSDI"]["status"] == "ineligible"
    assert not (run / "test_imputations.csv").exists()
    assert invoke("verify", "--run", run).exit_code == 0
    for command in ("test", "verify", "show"):
        result = invoke(command, "--run", run, "--json")
        assert result.exit_code == 0, result.output
    repeated = invoke("test", "--run", run)
    assert repeated.exit_code != 0 and "already accessed" in repeated.output
    assert invoke("test", "--run", run, "--force_reevaluate").exit_code == 0
    report = tmp_path / "report.md"
    assert invoke("report", "--run", run, "--output", report).exit_code == 0
    assert "Per-feature MAE" in report.read_text()
    (run / "test_imputations.csv").write_text("tampered\n")
    result = invoke("verify", "--run", run)
    assert result.exit_code != 0 and "Artifact hash mismatch" in result.output


@pytest.mark.parametrize(
    "subcommand",
    (
        ("select",),
        ("imputation", "select"),
        ("anomaly", "select"),
        ("classification", "select"),
        ("clustering", "select"),
    ),
)
def test_select_rejects_an_output_below_an_existing_run(tmp_path, subcommand):
    source = tmp_path / "source.csv"
    source.touch()
    parent = tmp_path / "backtest"
    parent.mkdir()
    (parent / "manifest.json").write_text(json.dumps({"selection_status": "completed", "test_access": []}))
    output = parent / "deep" / "nested"
    args = ["backtest", *subcommand, "--input", str(source), "--output_dir", str(output)]
    if subcommand[0] != "anomaly":
        args += ["--plan", str(source)]
    if subcommand[0] in ("classification", "clustering"):
        args += ["--candidates", "example"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code != 0
    assert "inside an existing backtest run" in result.output
    assert "sibling" in result.output
    assert not output.parent.exists()
