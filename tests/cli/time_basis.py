"""PyPOTS consumption of AI4TS time-selection plans."""

import json

import h5py
from ai4ts.cli import cli as ai4ts_cli
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli as pypots_cli


def test_prepare_consumes_ai4ts_time_plan(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text(
        "time,x\n" + "".join(f"2024-01-01T00:{row + (2 if row >= 5 else 0):02d}:00Z,{row}\n" for row in range(24))
    )
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "kind": "observation_index",
                "reason": "Use record steps on the irregular clock",
                "impact_acknowledged": True,
                "context": {"task": "imputation"},
            }
        )
    )
    plan_dir = tmp_path / "plan"
    runner = CliRunner()
    result = runner.invoke(
        ai4ts_cli,
        [
            "data",
            "plan",
            "--input",
            str(source),
            "--output",
            str(plan_dir),
            "--task",
            "imputation",
            "--timestamp",
            "time",
            "--features",
            "x",
            "--split-policy",
            "chronological",
            "--window-size",
            "2",
            "--time-selection",
            str(selection),
        ],
    )
    assert result.exit_code == 0, result.output
    plan_path = plan_dir / "plan.json"
    plan = json.loads(plan_path.read_text())
    assert plan["version"] == 2
    assert plan["time_selection"]["context"]["task"] == "imputation"
    output = tmp_path / "train.h5"
    result = runner.invoke(
        pypots_cli,
        [
            "data",
            "prepare",
            "--input",
            str(source),
            "--plan",
            str(plan_path),
            "--set_type",
            "train",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    with h5py.File(output) as data:
        assert data.attrs["ingestion_plan_sha256"] == plan["sha256"]
        assert list(data["X"].shape) == plan["preview"]["train"]["X_shape"]
