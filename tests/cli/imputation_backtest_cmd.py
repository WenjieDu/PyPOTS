"""Imputation backtest CLI, point checkpoint, and the single held-out access."""

import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli


@pytest.fixture
def setup(tmp_path):
    from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan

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


def test_imputation_workflow(setup, tmp_path, monkeypatch):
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
    first = invoke("test", "--run", run, "--json")
    assert first.exit_code == 0, first.output
    manifest_path = run / "manifest.json"
    first_manifest = manifest_path.read_bytes()
    for command, options in (("verify", ()), ("show", ("--section", "test"))):
        result = invoke(command, "--run", run, *options, "--json")
        assert result.exit_code == 0, result.output
        assert manifest_path.read_bytes() == first_manifest
    repeated = invoke("test", "--run", run)
    assert repeated.exit_code != 0 and "--exploratory" in repeated.output
    assert invoke("test", "--run", run, "--exploratory").exit_code != 0
    rescored = invoke("test", "--run", run, "--exploratory", "--reason", "Check scoring.")
    assert rescored.exit_code == 0, rescored.output
    manifest = json.loads(manifest_path.read_bytes())
    attempts = manifest["test_access"]
    assert len(attempts) == 2 and attempts[1]["reason"] == "Check scoring."
    assert attempts[0]["selection_sha256"] == attempts[1]["selection_sha256"]

    from pypots.imputation.backtest import run as backend

    def fail(*args):
        raise ValueError("Synthetic scoring failure.")

    with monkeypatch.context() as patch:
        patch.setattr(backend, "baseline_tables", fail)
        failed = invoke("test", "--run", run, "--exploratory", "--reason", "Exercise recovery.")
    assert failed.exit_code != 0 and "Synthetic scoring failure." in failed.output
    assert invoke("verify", "--run", run).exit_code == 0
    viewed = invoke("show", "--run", run, "--section", "test", "--json")
    assert json.loads(viewed.stdout)["test_attempts"][-1]["status"] == "failed"
    assert json.loads(manifest_path.read_bytes())["active_test"] == 0

    from hashlib import sha256

    selection = run / "selection.json"
    original_selection, original_manifest = selection.read_bytes(), manifest_path.read_bytes()
    altered = json.loads(original_selection)
    altered["note"] = "This produces a different selection digest."
    selection.write_text(json.dumps(altered))
    changed = json.loads(original_manifest)
    changed["artifacts"]["selection.json"] = sha256(selection.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(changed))
    denied = invoke("test", "--run", run, "--exploratory", "--reason", "Changed selection.")
    assert denied.exit_code != 0 and "selection digest" in denied.output
    selection.write_bytes(original_selection)
    manifest_path.write_bytes(original_manifest)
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


def test_natural_holdout_transfers_training_lengths_and_groups_only(tmp_path):
    from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan

    from pypots.imputation.backtest.holdout import build_positions

    frame = pd.DataFrame({"x": np.arange(480, dtype=float), "y": np.arange(480, dtype=float)})
    for start in range(8, 365, 12):
        frame.loc[start : start + 1, "x"] = np.nan
        frame.loc[start : start + 3, "y"] = np.nan
    frame.loc[360:, :] = np.arange(120)[:, None]
    source = tmp_path / "natural.csv"

    def plan_for(data):
        data.to_csv(source, index=False)
        return create_ingestion_plan(
            source,
            "imputation",
            roles={"feature_cols": ["x", "y"]},
            split_policy="row_order",
            window_size=24,
            missing_rate=0.2,
            seed=7,
        )

    plan = plan_for(frame)
    assert max(plan["split"]["rows"]["train"]) >= 320
    test_rows = plan["split"]["rows"]["test"]
    validation, _ = build_positions(source, plan, "val", pattern="natural")
    test, _ = build_positions(source, plan, "test", pattern="natural")
    for positions in (validation, test):
        assert positions.settings["gap_lengths"]["x"] == {"2": sum(positions.settings["gap_lengths"]["x"].values())}
        assert positions.settings["gap_lengths"]["y"] == {"4": sum(positions.settings["gap_lengths"]["y"].values())}
        assert set(positions.settings["co_missing_groups"][0]["features"]) == {"x", "y"}
        assert positions.settings["realised_rate"] == positions.counts["held_out"] / positions.counts["observed"]
        by_feature = positions.frame.groupby("feature")["time_row"].apply(list)
        for feature, length in (("x", 2), ("y", 4)):
            rows = by_feature[feature]
            spans = np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1)
            assert {len(span) for span in spans} == {length}
            if feature == "x":
                assert list(by_feature.index) == ["x", "y"]
        assert set(by_feature["x"]).issubset(by_feature["y"])

    changed = frame.copy()
    changed.loc[test_rows[::3], "x"] = np.nan
    altered = plan_for(changed)
    revalidated, _ = build_positions(source, altered, "val", pattern="natural")
    assert revalidated.settings == validation.settings
    pd.testing.assert_frame_equal(revalidated.frame, validation.frame)


def test_natural_holdout_requires_training_gaps(setup):
    from pypots.imputation.backtest.holdout import build_positions

    source, plan, _ = setup
    with pytest.raises(ValueError, match="training.*points.*blocks"):
        build_positions(source, json.loads(plan.read_text()), "val", pattern="natural")
