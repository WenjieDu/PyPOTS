"""Imputation backtest CLI, point checkpoint, and the single held-out access."""

import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.utils.tsa_cli_core import load_child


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


def test_retrospective_bootstrap_preserves_point_scores_and_predictions(setup):
    source, plan, path = setup
    payloads, predictions = [], []
    for suffix, settings in (("legacy", ()), ("bootstrap", ("--bootstrap", 10, "--block", 1))):
        run = path.with_name(suffix)
        selected = invoke("select", "--input", source, "--plan", plan, "--output_dir", run, *settings)
        assert selected.exit_code == 0, selected.output
        tested = invoke("test", "--run", run)
        assert tested.exit_code == 0, tested.output
        payloads.append(json.loads((run / "test.json").read_text()))
        predictions.append((run / "test_imputations.csv").read_bytes())

    assert set(payloads[1]) - set(payloads[0]) == {"bootstrap", "comparison"}
    assert payloads[0] == {key: payloads[1][key] for key in payloads[0]}
    assert predictions[0] == predictions[1]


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
        "--bootstrap",
        40,
        "--block",
        1,
        "--json",
    )
    assert selected.exit_code == 0, selected.output
    rows = {row["method"]: row for row in load_child(selected.stdout)["data"]["candidates"]}
    assert set(rows) == {"LOCF", "Mean", "Lerp", "DLinear", "CSDI"}
    assert rows["DLinear"]["status"] == "evaluated", rows["DLinear"]
    assert rows["DLinear"]["epochs"] == 1
    assert rows["CSDI"]["status"] == "ineligible"
    assert not (run / "test_imputations.csv").exists()
    assert invoke("verify", "--run", run).exit_code == 0
    first = invoke("test", "--run", run, "--json")
    assert first.exit_code == 0, first.output
    tested = json.loads((run / "test.json").read_text())
    assert tested["bootstrap"] == json.loads((run / "run.json").read_text())["bootstrap"]
    assert tested["bootstrap"]["block_count"] == 32
    assert tested["bootstrap"]["scheme"] == "shared_time_blocks"
    assert all(set(row["per_feature"]) == {"x", "y"} for row in tested["comparison"].values())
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
    assert load_child(viewed.stdout)["data"]["test_accesses"] == 3
    assert json.loads(manifest_path.read_bytes())["test_access"][-1]["status"] == "failed"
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

    from hashlib import sha256

    plan_path, run = tmp_path / "plan.json", tmp_path / "run"
    plan_path.write_text(json.dumps(plan_for(frame)))
    select = invoke(
        "select",
        "--input",
        source,
        "--plan",
        plan_path,
        "--output_dir",
        run,
        "--holdout_pattern",
        "natural",
        "--bootstrap",
        10,
        "--block",
        1,
    )
    assert select.exit_code == 0, select.output
    tested = invoke("test", "--run", run)
    assert tested.exit_code == 0, tested.output
    assert invoke("verify", "--run", run).exit_code == 0
    test_path, manifest_path = run / "test.json", run / "manifest.json"
    report, manifest = (json.loads(path.read_text()) for path in (test_path, manifest_path))
    interval = next(iter(report["comparison"].values()))["macro_mae"]["interval_95"]
    interval[0] -= 1
    test_path.write_text(json.dumps(report))
    digest = sha256(test_path.read_bytes()).hexdigest()
    manifest["artifacts"]["test.json"] = digest
    manifest["test_access"][manifest["active_test"]]["artifacts"]["test.json"] = digest
    manifest_path.write_text(json.dumps(manifest))
    invalid = invoke("verify", "--run", run)
    assert invalid.exit_code != 0 and "test.comparison" in invalid.output


def test_natural_holdout_requires_training_gaps(setup):
    from pypots.imputation.backtest.holdout import build_positions

    source, plan, _ = setup
    with pytest.raises(ValueError, match="training period.*at least two"):
        build_positions(source, json.loads(plan.read_text()), "val", pattern="natural")


def test_causal_selection_test_and_verification_bind_the_delay(setup, tmp_path):
    source, plan, run = setup
    selected = invoke(
        "select",
        "--input",
        source,
        "--plan",
        plan,
        "--output_dir",
        run,
        "--context",
        "causal",
        "--delay",
        2,
        "--candidates",
        "DLinear",
        "--max_epochs",
        1,
        "--bootstrap",
        40,
        "--block",
        1,
        "--json",
    )
    assert selected.exit_code == 0, selected.output
    selection = load_child(selected.stdout)["data"]
    rows = {row["method"]: row for row in selection["candidates"]}
    assert set(rows) == {"LOCF", "Mean", "DLinear"}
    assert rows["DLinear"]["status"] == "evaluated", rows["DLinear"]
    assert selection["holdout"]["context"] == "causal" and selection["holdout"]["delay"] == 2
    val = pd.read_csv(run / "val_imputations.csv")
    assert selection["counts"]["queries"] == val[["entity", "time_row"]].drop_duplicates().shape[0]

    path = run / "run.json"
    original = path.read_bytes()
    state = json.loads(original)
    assert state["holdout"]["context"] == "causal" and state["holdout"]["delay"] == 2
    state["holdout"]["delay"] = 1
    path.write_text(json.dumps(state))
    rejected = invoke("test", "--run", run)
    assert rejected.exit_code != 0 and "context and delay" in rejected.output
    manifest_path = run / "manifest.json"
    assert not json.loads(manifest_path.read_bytes())["test_access"]
    path.write_bytes(original)

    result = invoke("test", "--run", run, "--json")
    assert result.exit_code == 0, result.output
    tested = load_child(result.stdout)["data"]
    assert tested["holdout"]["delay"] == 2 and tested["counts"]["queries"] > 0
    assert tested["bootstrap"] == selection["bootstrap"]
    assert tested["bootstrap"].items() <= state["bootstrap"].items()
    assert {r["baseline"] for r in tested["comparisons"]} == {"LOCF", "Mean", "DLinear"} - {tested["selected_method"]}
    verified = invoke("verify", "--run", run, "--json")
    assert verified.exit_code == 0, verified.output
    manifest = json.loads(manifest_path.read_bytes())
    checks = load_child(verified.stdout)["data"]["checks"]
    assert [item["check"] for item in checks] == [
        "backtest",
        "causal_val_cutoff",
        "causal_val_held_out",
        "causal_test_cutoff",
        "causal_test_held_out",
    ]
    assert all(item["state"] == "passed" for item in checks)
    for role in ("val", "test"):
        saved = manifest["imputation_protocol"][role]["causal_check"]
        assert saved["cutoff"] == saved["held_out"] == "passed"
    report = tmp_path / "causal.md"
    result = invoke("report", "--run", run, "--output", report)
    assert result.exit_code == 0, result.output
    text = report.read_text()
    assert "Lerp" in text and "later anchor" in text
    assert "delay 2" in text and "queries" in text and "training masks" in text

    manifest["imputation_protocol"]["val"]["causal_check"]["cutoff"] = "failed"
    manifest_path.write_text(json.dumps(manifest))
    rejected = invoke("verify", "--run", run)
    assert rejected.exit_code != 0 and "val.causal_check.cutoff" in rejected.output


def test_causal_mean_does_not_pool_earlier_and_later_queries(setup):
    from dataclasses import replace

    from ai4ts.evaluation.imputation import ImputationSplit, build_causal_queries, build_positions, prepare_training

    from pypots.imputation.backtest.candidates import baseline_tables

    source, plan_path, _ = setup
    plan = json.loads(plan_path.read_text())
    _, scaler = prepare_training(source, plan)
    positions, _ = build_positions(source, plan, "val", context="causal")
    queries = build_causal_queries(source, plan, "val", positions, window=24, delay=0)
    earliest = ImputationSplit(queries.values[:1], queries.rows[:1], queries.entities[:1], queries.features)
    first = positions.query_indices()[0] == 0
    early = replace(positions, frame=positions.frame[first], mask=positions.mask[first], truth=positions.truth[first])
    alone = baseline_tables(earliest, early, scaler)["Mean"].values
    pooled = baseline_tables(queries, positions, scaler)["Mean"].values[first]
    np.testing.assert_array_equal(alone, pooled)


@pytest.mark.parametrize("window", [6, 24])
def test_simple_methods_fill_each_series_of_a_split_as_one_line(tmp_path, window):
    """The scores must not depend on where windows are cut, on other series or on another split."""
    from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan
    from ai4ts.evaluation.imputation import build_positions, prepare_training

    from pypots.imputation.backtest.candidates import baseline_tables

    rows = np.arange(240)
    parts = [
        pd.DataFrame(
            {"line": name, "time": pd.date_range("2024-01-01", periods=240, freq="h"), "x": level + rows * step}
        )
        for name, level, step in (("a", 0.0, 1.0), ("b", 1000.0, -3.0))
    ]
    source = tmp_path / "source.csv"
    pd.concat(parts).to_csv(source, index=False)
    roles = {"sample_id_col": "line", "timestamp_col": "time", "label_col": None, "feature_cols": ["x"]}
    plan = create_ingestion_plan(
        source, "imputation", roles=roles, split_policy="chronological", window_size=window, timezone="UTC"
    )
    _, scaler = prepare_training(source, plan)
    positions, masked = build_positions(source, plan, "val", pattern="blocks", block_length=5, rate=0.3, seed=1)
    tables = baseline_tables(masked, positions, scaler)
    middle = scaler["mean"][0]  # stands in before the first known value of a series
    rules = {
        "LOCF": lambda line: line.ffill().fillna(middle),
        "Lerp": lambda line: line.interpolate(limit_direction="both"),
        "Mean": lambda line: line.fillna(line.mean()),
    }
    for name, rule in rules.items():
        filled = {}
        for entity, indices in masked.entity_indices():
            line = rule(pd.Series(masked.values[indices][:, 0]))
            filled.update({(entity, row): value for row, value in zip(masked.rows[indices], line)})
        expected = [filled[key] for key in zip(positions.frame["entity"], positions.frame["time_row"])]
        np.testing.assert_allclose(tables[name].values, expected, err_msg=name)
