"""Real long-to-wide CLI and downstream preparation; no model execution."""

import csv
import json

import h5py
import pytest
from ai4ts.cli import cli as ai4ts_cli
from ai4ts.data_protocols import create_reshape_plan
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli


def fixture(tmp_path, count=1):
    path = tmp_path / "long.csv"
    import pandas as pd

    start = pd.Timestamp("2024-01-01T00:00:00Z")
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "time", "metric", "value", "unit"])
        for i in range(count):
            for variable, value in [("a", i), ("b,C", i + 10)]:
                writer.writerow(
                    [
                        "001",
                        (start + pd.Timedelta(minutes=5 * i)).isoformat(),
                        variable,
                        value,
                        "C" if variable == "a" else "kPa",
                    ]
                )
    return path


def make_result(tmp_path, count=1):
    source = fixture(tmp_path, count)
    runner = CliRunner()
    args = [
        "data",
        "reshape",
        "plan",
        "--input",
        str(source),
        "--output",
        str(tmp_path / "plan"),
        "--sample-id",
        "id",
        "--timestamp",
        "time",
        "--variable",
        "metric",
        "--value",
        "value",
        "--unit-column",
        "unit",
        "--feature",
        "b,C",
        "--feature",
        "a",
    ]
    result = runner.invoke(ai4ts_cli, args)
    assert result.exit_code == 0, result.output
    saved = json.loads((tmp_path / "plan/plan.json").read_text())
    direct = create_reshape_plan(
        source,
        roles={
            "sample_id_col": "id",
            "timestamp_col": "time",
            "variable_col": "metric",
            "value_col": "value",
            "unit_col": "unit",
        },
        variables=["b,C", "a"],
    )
    assert saved == direct
    root = tmp_path / "result"
    result = runner.invoke(
        ai4ts_cli,
        [
            "data",
            "reshape",
            "run",
            "--input",
            str(source),
            "--plan",
            str(tmp_path / "plan/plan.json"),
            "--output",
            str(root),
        ],
    )
    assert result.exit_code == 0 and json.loads(result.stdout)["status"] == "success", result.output
    return runner, root


def test_plan_run_inspect_preserves_quoted_features_and_json(tmp_path):
    runner, root = make_result(tmp_path)
    result = runner.invoke(ai4ts_cli, ["data", "inspect", "--result", str(root)])
    assert result.exit_code == 0 and json.loads(result.stdout)["roles"]["feature_cols"] == ["b,C", "a"]
    with (root / "data.csv").open() as stream:
        rows = list(csv.reader(stream))
    assert rows == [["id", "time", "b,C", "a"], ["001", "2024-01-01T00:00:00Z", "10", "0"]]


def test_clarification_parse_errors_and_budget_are_one_json(tmp_path):
    source = fixture(tmp_path)
    runner = CliRunner()
    result = runner.invoke(
        ai4ts_cli, ["data", "reshape", "plan", "--input", str(source), "--output", str(tmp_path / "pending")]
    )
    assert result.exit_code == 0 and json.loads(result.stdout)["status"] == "needs_clarification"
    for args in [["--bad"], ["run", "--bad"], ["inspect"], ["inspect", "--result", str(tmp_path), "--seconds", "31"]]:
        result = runner.invoke(ai4ts_cli, ["data", "reshape", *args])
        assert result.exit_code == 2 and json.loads(result.stdout)["status"] == "failed", result.output
    assert runner.invoke(ai4ts_cli, ["data", "reshape", "--help"]).exit_code == 0
    assert runner.invoke(cli, ["data", "prepare", "--help"]).exit_code == 0


def test_prepare_without_a_plan_refuses_a_saved_result(tmp_path):
    # Arrays from a saved result keep its lineage and units only through a plan bound to it.
    runner, root = make_result(tmp_path, 40)
    output = tmp_path / "raw.h5"
    result = runner.invoke(
        cli,
        [
            "data",
            "prepare",
            "--input",
            str(root / "data.csv"),
            "--task",
            "imputation",
            "--output",
            str(output),
            "--json",
        ],
    )
    assert result.exit_code == 1, result.output
    cause = json.loads(result.stdout)["diagnostics"][0]["cause"]
    assert (cause["origin"], cause["reason"], cause["category"]) == ("ai4ts-cli", "RESULT_INPUT_UNSUPPORTED", "INPUT")
    assert cause["details"]["path"] == str(root) and "data plan --result" in cause["fix"]
    assert "pypots-cli data prepare --plan" in cause["fix"]
    assert cause["fix"] not in json.loads(result.stdout)["diagnostics"][0]["message"]  # the fix stays out of messages
    assert not output.exists()
    human = runner.invoke(
        cli, ["data", "prepare", "--input", str(root / "data.csv"), "--task", "imputation", "--output", str(output)]
    )
    assert human.exit_code == 1 and isinstance(human.exception, SystemExit) and "Error:" in human.output
    assert "pypots-cli data prepare --plan" in " ".join(human.output.split())  # human mode shows the fix


@pytest.mark.parametrize("position", ["train", "val", "test"])
@pytest.mark.parametrize("receipt", ["valid", "undecodable"])
@pytest.mark.parametrize("machine", [True, False])
def test_batch_preparation_refuses_a_saved_result_before_writing(tmp_path, position, receipt, machine):
    runner, root = make_result(tmp_path, 40)
    if receipt == "undecodable":
        (root / "result.json").write_text("{")
    raw = tmp_path / "raw.csv"
    raw.write_text((root / "data.csv").read_text())
    roles = tmp_path / "roles.json"
    roles.write_text(json.dumps({"sample_id_col": "id", "timestamp_col": "time", "feature_cols": ["b,C", "a"]}))
    inputs = {split: str(root / "data.csv" if split == position else raw) for split in ("train", "val", "test")}
    output = tmp_path / "batch"
    args = ["data", "prepare", "--task", "imputation", "--window_size", "4", "--schema_mapping", str(roles)]
    args += [item for split, path in inputs.items() for item in (f"--{split}", path)]
    result = runner.invoke(cli, [*args, "--output_dir", str(output), *(["--json"] if machine else [])])
    assert result.exit_code == 1, result.output
    assert not output.exists()  # refused before any split is written
    if machine:
        cause = json.loads(result.stdout)["diagnostics"][0]["cause"]
        reason = "RESULT_INPUT_UNSUPPORTED" if receipt == "valid" else "RESULT_RECEIPT_INVALID"
        assert (cause["origin"], cause["reason"]) == ("ai4ts-cli", reason)
    else:
        assert isinstance(result.exception, SystemExit) and "Traceback" not in result.output
        assert "Error:" in result.output
        shown = " ".join(result.output.split())
        assert ("data plan --result" if receipt == "valid" else "Restore the result's original result.json") in shown


def test_reshape_reference_reaches_ingestion_prepare_analysis_and_time(tmp_path):
    runner, root = make_result(tmp_path, 40)
    result = runner.invoke(
        ai4ts_cli,
        [
            "data",
            "plan",
            "--input",
            str(root / "data.csv"),
            "--result",
            str(root),
            "--task",
            "imputation",
            "--split-policy",
            "entity_chronological",
            "--window-size",
            "2",
            "--output",
            str(tmp_path / "intake"),
        ],
    )
    assert result.exit_code == 0, result.output
    intake = json.loads((tmp_path / "intake/plan.json").read_text())
    assert [len(v) for v in intake["split"]["rows"].values()] == [28, 4, 8]
    prepared = tmp_path / "train.h5"
    result = runner.invoke(
        cli,
        [
            "data",
            "prepare",
            "--input",
            str(root / "data.csv"),
            "--plan",
            str(tmp_path / "intake/plan.json"),
            "--set_type",
            "train",
            "--output",
            str(prepared),
        ],
    )
    assert result.exit_code == 0, result.output
    with h5py.File(prepared) as stream:
        assert stream["X"].shape == (14, 2, 2)
    result = runner.invoke(
        ai4ts_cli,
        [
            "analyze",
            "plan",
            "--input",
            str(root / "data.csv"),
            "--result",
            str(root),
            "--output",
            str(tmp_path / "profile"),
        ],
    )
    assert result.exit_code == 0, result.output
    profile = json.loads((tmp_path / "profile/plan.json").read_text())
    assert profile["selected_rows"] == list(range(40)) and profile["reshape_result"]
    assert profile["feature_semantics"]["units"] == {"a": "C", "b,C": "kPa"}
    result = runner.invoke(
        ai4ts_cli,
        [
            "data",
            "temporal",
            "plan",
            "--input",
            str(root / "data.csv"),
            "--result",
            str(root),
            "--mode",
            "regularize",
            "--frequency",
            "5min",
            "--output",
            str(tmp_path / "grid"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads((tmp_path / "grid/plan.json").read_text())["reshape_result"]
    for name, command in [("data", ["data", "plan", "--task", "imputation"]), ("analyze", ["analyze", "plan"])]:
        conflict = runner.invoke(
            ai4ts_cli,
            [
                *command,
                "--input",
                str(root / "data.csv"),
                "--result",
                str(root),
                "--timestamp",
                "wrong",
                "--output",
                str(tmp_path / (name + "-conflict")),
            ],
        )
        assert conflict.exit_code == 1, conflict.output
        assert json.loads((tmp_path / (name + "-conflict/plan.json")).read_text())["status"] == "blocked"
