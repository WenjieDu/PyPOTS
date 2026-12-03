"""Temporal CLI and exact derived-data preparation, without models."""

import json

import h5py
import pandas as pd
from ai4ts.cli import cli as ai4ts_cli
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli


def test_derived_cli_plan_prepare_and_train_analysis_scope(tmp_path):
    from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan

    source = tmp_path / "source.csv"
    origin = pd.Timestamp("2024-01-01T00:00:00Z")
    source.write_text(
        "id,time,x\n" + "".join(f"001,{(origin + pd.Timedelta(minutes=5 * i)).isoformat()},{i}\n" for i in range(40))
    )
    roles = {"sample_id_col": "id", "timestamp_col": "time", "feature_cols": ["x"], "label_col": None}
    prior = create_ingestion_plan(source, "imputation", roles=roles, split_policy="entity_chronological", window_size=2)
    (tmp_path / "prior.json").write_text(json.dumps(prior))
    runner = CliRunner()
    result = runner.invoke(
        ai4ts_cli,
        [
            "data",
            "temporal",
            "plan",
            "--input",
            str(source),
            "--output",
            str(tmp_path / "p"),
            "--mode",
            "aggregate",
            "--frequency",
            "10min",
            "--reducers",
            "x=mean",
            "--confirmed-plan",
            str(tmp_path / "prior.json"),
            "--split-plan",
            str(tmp_path / "prior.json"),
        ],
    )
    assert result.exit_code == 0, result.output
    result_dir = tmp_path / "result"
    result = runner.invoke(
        ai4ts_cli,
        [
            "data",
            "temporal",
            "run",
            "--input",
            str(source),
            "--plan",
            str(tmp_path / "p/plan.json"),
            "--output",
            str(result_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    plan_dir = tmp_path / "ingestion"
    result = runner.invoke(
        ai4ts_cli,
        [
            "data",
            "plan",
            "--input",
            str(result_dir / "data.csv"),
            "--output",
            str(plan_dir),
            "--task",
            "imputation",
            "--window_size",
            "2",
            "--temporal-result",
            str(result_dir),
        ],
    )
    assert result.exit_code == 0 and json.loads(result.stdout)["status"] == "ready", result.output
    plan = json.loads((plan_dir / "plan.json").read_text())
    result = runner.invoke(
        cli,
        [
            "data",
            "prepare",
            "--input",
            str(result_dir / "data.csv"),
            "--output",
            str(tmp_path / "train.h5"),
            "--set_type",
            "train",
            "--plan",
            str(plan_dir / "plan.json"),
        ],
    )
    assert result.exit_code == 0, result.output
    with h5py.File(tmp_path / "train.h5") as data:
        assert data.attrs["ingestion_plan_sha256"] == plan["sha256"]
        assert list(data["X"].shape) == plan["preview"]["train"]["X_shape"]
    result = runner.invoke(
        ai4ts_cli,
        [
            "analyze",
            "plan",
            "--input",
            str(result_dir / "data.csv"),
            "--output",
            str(tmp_path / "analysis"),
            "--temporal-result",
            str(result_dir),
            "--scope",
            "train",
        ],
    )
    assert result.exit_code == 0, result.output
    analysis = json.loads((tmp_path / "analysis/plan.json").read_text())
    assert analysis["selected_rows"] == plan["split"]["rows"]["train"]


def test_pypots_data_does_not_expose_ai4ts_preprocessing_commands():
    runner = CliRunner()
    for name in ("temporal", "reshape", "merge", "profile", "plan", "time-basis"):
        result = runner.invoke(cli, ["data", name, "--help"])
        assert result.exit_code == 2 and f"No such command '{name}'" in result.output
    result = runner.invoke(cli, ["data", "prepare", "--help"])
    assert result.exit_code == 0, result.output
