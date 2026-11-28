"""Forecasting backtest protocol coverage."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from ai4ts.data_protocols.ingestion import create_ingestion_plan
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli


def _plan(source, path, split_policy="entity_chronological"):
    plan = create_ingestion_plan(
        source,
        task="forecasting",
        roles={
            "sample_id_col": "station",
            "timestamp_col": "time",
            "label_col": None,
            "feature_cols": ["aux", "y"],
        },
        split_policy=split_policy,
        window_size=6,
        horizon=2,
        targets=["y"],
        window_stride=2,
        missing_rate=0.4,
    )
    assert plan["status"] == "ready", plan["errors"]
    path.write_text(json.dumps(plan))
    return plan


@pytest.fixture
def source_plan(tmp_path):
    source = tmp_path / "source.csv"
    times = pd.date_range("2024-01-01", periods=100, freq="6h")
    frame = pd.concat(
        [
            pd.DataFrame({"station": name, "time": times, "aux": -100 - np.arange(100), "y": base + np.arange(100) % 4})
            for name, base in (("b", 20), ("a", 2))
        ],
        ignore_index=True,
    )
    frame.loc[[68, 69, 165, 178], "y"] = np.nan
    frame.to_csv(source, index=False)
    path = tmp_path / "plan.json"
    return source, path, _plan(source, path)


def _args(source, plan, output, *args, candidates="DLinear,MixLinear", max_epochs=1):
    return [
        "backtest",
        "select",
        "--input",
        str(source),
        "--plan",
        str(plan),
        "--candidates",
        candidates,
        "--output_dir",
        str(output),
        "--max_epochs",
        str(max_epochs),
        "--device",
        "cpu",
        "--json",
        *args,
    ]


def _invoke(args):
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, (result.output, result.exception)
    return json.loads(result.stdout)


def _read(path):
    return json.loads(path.read_text())


def test_select_artifacts_and_registry_alignment(source_plan, tmp_path):
    from ai4ts.data_protocols.pipeline import prepare_for_pypots

    source, plan_path, plan = source_plan
    output = tmp_path / "run"
    summary = _invoke(_args(source, plan_path, output))
    selection = _read(output / "selection.json")
    records = {row["method"]: row for row in selection["candidates"]}
    assert records["DLinear/full"]["status"] == "ineligible"
    for method in ("DLinear/targets_only", "MixLinear/full", "MixLinear/targets_only"):
        assert records[method]["status"] == "trained", records[method]
        assert records[method]["epochs"] == 1
        assert records[method]["elapsed_seconds"] > 0
        directory = output / "candidates" / method
        assert (directory / "model.pypots").is_file()
        assert (directory / "predictions.npy").is_file()
    assert all(
        "per_entity" in row["validation"] and "per_horizon" in row["validation"] for row in selection["baselines"]
    )
    assert summary["status"] == selection["status"]
    assert selection["protocol"]["seasonal_period"] == {"steps": 4, "source": "default", "value": "24h"}

    val = prepare_for_pypots(
        source,
        "forecasting",
        set_type="val",
        missing_rate=0.4,
        seed=2024,
        task_state=prepare_for_pypots(source, "forecasting", missing_rate=0.4, ingestion_plan=plan)["task_state"],
        ingestion_plan=plan,
    )
    raw = pd.read_csv(source)
    forecasts = pd.read_csv(output / "val_forecasts.csv")
    for entry in val["registry"].entries:
        rows = forecasts.loc[
            (forecasts.entity == entry.original_sample_id) & (forecasts.origin_row == entry.row_indices[-1])
        ]
        assert rows.target_row.tolist() == entry.target_row_indices
        assert rows.horizon.tolist() == [1, 2]
        assert rows.horizon_seconds.tolist() == [21600, 43200]
        assert rows.origin_time.tolist() == [raw.at[entry.row_indices[-1], "time"]] * 2
        assert rows.target_time.tolist() == raw.loc[entry.target_row_indices, "time"].tolist()
        np.testing.assert_array_equal(rows.truth, raw.loc[entry.target_row_indices, "y"])

    manifest = _read(output / "manifest.json")
    assert set(manifest["versions"]) == {"pypots", "ai4ts", "torch", "numpy", "python"}
    assert manifest["seed"] == 2024
    assert manifest["device"] == "cpu"
    assert manifest["plan_sha256"] == hashlib.sha256(plan_path.read_bytes()).hexdigest()
    assert manifest["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    files = {
        str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in output.rglob("*")
        if path.is_file() and path.name not in ("manifest.json", ".lock")
    }
    assert manifest["artifacts"] == files
    assert manifest["commands"][0][0:2] == ["backtest", "select"]


def test_select_has_no_test_truth_dependency(source_plan, tmp_path, monkeypatch):
    from pypots.forecasting.backtest import candidates, selection

    source, plan_path, plan = source_plan
    changed_source = tmp_path / "changed.csv"
    changed_path = tmp_path / "changed.json"
    frame = pd.read_csv(source)
    frame.loc[plan["split"]["rows"]["test"], "y"] += 10000
    frame.loc[plan["split"]["rows"]["test"][0], "y"] = np.nan
    frame.to_csv(changed_source, index=False)
    _plan(changed_source, changed_path)

    # Control elapsed-time measurements so the comparison includes every reported numeric field.
    for csv, spec, directory in ((source, plan_path, "original"), (changed_source, changed_path, "changed")):
        clock = iter(range(10000))
        monkeypatch.setattr(candidates, "perf_counter", lambda clock=clock: next(clock) / 1000)
        monkeypatch.setattr(selection, "monotonic", lambda clock=clock: next(clock) / 1000)
        _invoke(_args(csv, spec, tmp_path / directory, candidates="MixLinear"))
    original = tmp_path / "original"
    changed = tmp_path / "changed"
    assert all(row["status"] == "trained" for row in _read(original / "selection.json")["candidates"])
    assert (original / "selection.json").read_bytes() == (changed / "selection.json").read_bytes()
    assert (original / "val_forecasts.csv").read_bytes() == (changed / "val_forecasts.csv").read_bytes()
    assert _read(original / "manifest.json")["source_sha256"] != _read(changed / "manifest.json")["source_sha256"]


def test_select_budget_and_invalid_override(source_plan, tmp_path, monkeypatch):
    from pypots.forecasting.backtest import selection

    source, plan, _ = source_plan
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "FITS.yaml").write_text("model:\n  cut_freq: 99\n")
    monkeypatch.setattr(selection, "probe_candidate", lambda *args: {"seconds_per_epoch": 10.0, "n_parameters": 123})
    # The invalid FITS filter must fail its real probe; inject the high estimate only for MixLinear.
    probe = selection.probe_candidate
    from pypots.forecasting.backtest.candidates import probe_candidate

    monkeypatch.setattr(
        selection,
        "probe_candidate",
        lambda model, data: probe_candidate(model, data) if type(model).__name__ == "FITS" else probe(model, data),
    )
    output = tmp_path / "run"
    _invoke(
        _args(
            source,
            plan,
            output,
            "--configs",
            str(configs),
            "--budget_seconds",
            "10",
            "--targets_only",
            "off",
            candidates="FITS,MixLinear",
        )
    )
    fit, mix = _read(output / "selection.json")["candidates"]
    assert fit["status"] == "invalid_config"
    assert "cut frequency" in fit["message"]
    assert mix["status"] == "over_budget"
    assert mix["estimated_seconds"] == 10
    assert not (output / "candidates/MixLinear/full/model.pypots").exists()


def test_resume_keeps_completed_work_and_retries_interrupted(source_plan, tmp_path, monkeypatch):
    from pypots.forecasting.mixlinear.model import MixLinear

    source, plan, _ = source_plan
    output = tmp_path / "run"
    args = _args(source, plan, output)
    original_fit = MixLinear.fit
    widths = []

    def interrupted(model, train_set, val_set):
        widths.append(train_set["X"].shape[-1])
        if train_set["X"].shape[-1] == 1:
            raise KeyboardInterrupt
        return original_fit(model, train_set, val_set)

    monkeypatch.setattr(MixLinear, "fit", interrupted)
    result = CliRunner().invoke(cli, args)
    assert result.exit_code != 0
    assert widths == [2, 1]
    completed = output / "candidates/MixLinear/full/result.json"
    receipt = completed.read_bytes()
    modified = completed.stat().st_mtime_ns

    def resumed(model, train_set, val_set):
        widths.append(train_set["X"].shape[-1])
        return original_fit(model, train_set, val_set)

    monkeypatch.setattr(MixLinear, "fit", resumed)
    _invoke([*args, "--resume"])
    assert widths == [2, 1, 1]
    assert completed.read_bytes() == receipt
    assert completed.stat().st_mtime_ns == modified
    progress = [json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines()]
    assert sum(row["event"] == "completed" and row["method"] == "MixLinear/full" for row in progress) == 1
    assert sum(row["event"] == "started" and row["method"] == "MixLinear/targets_only" for row in progress) == 2

    changed = CliRunner().invoke(cli, [*args, "--resume", "--seed", "5"])
    assert changed.exit_code != 0
    assert "new --output_dir" in changed.output


def test_tuning_is_explicitly_out_of_scope(source_plan, tmp_path):
    source, plan, _ = source_plan
    result = CliRunner().invoke(cli, _args(source, plan, tmp_path / "run", "--tune_trials", "1"))
    assert result.exit_code != 0
    assert "not implemented yet" in result.output


def test_baselines_use_last_finite_entity_history_and_count_fallbacks():
    from ai4ts.data_protocols.registry import WindowEntry, WindowRegistry

    from pypots.forecasting.backtest.data import validation_baselines, validation_metrics

    raw = pd.DataFrame(
        {
            "station": ["a"] * 6 + ["b"] * 6,
            "y": [8, np.nan, np.nan, 11, 13, 18, np.nan, np.nan, np.nan, 22, 24, 30],
        }
    )
    entries = [
        WindowEntry(0, "a", 1, 3, row_indices=[1, 2], target_row_indices=[3, 4], forecast_origin=2),
        WindowEntry(1, "b", 1, 3, row_indices=[7, 8], target_row_indices=[9, 10], forecast_origin=2),
    ]
    registry = WindowRegistry(
        entries=entries,
        column_roles={"sample_id_col": "station", "timestamp_col": None},
        target_features=["y"],
        n_pred_steps=2,
    )
    targets = np.array([[[11], [13]], [[22], [24]]], dtype=float)
    validity = np.array([[[True], [True]], [[True], [False]]])
    prepared = {"registry": registry, "X_pred": targets, "X_pred_valid_mask": validity}
    # These unit-test row sets exercise the entity-mean fallback independently of the chronological planner.
    _, truth, mask, forecasts, fallbacks = validation_baselines(raw, prepared, [0, 11], 2)
    np.testing.assert_array_equal(forecasts["persistence"][..., 0], [[8, 8], [30, 30]])
    np.testing.assert_array_equal(forecasts["seasonal_naive"][..., 0], [[8, 8], [30, 30]])
    assert fallbacks["persistence"].sum() == 2
    assert fallbacks["seasonal_naive"].sum() == 4
    assert (fallbacks["persistence"] & mask).sum() == 1
    metric = validation_metrics(forecasts["persistence"], truth, mask, registry)
    assert metric["macro_mae"] == 6
    assert metric["micro_mae"] == 16 / 3
    assert metric["per_horizon"]["2"] == {"mae": 5.0, "scored_positions": 1}


def test_candidate_fit_failure_is_recorded_and_the_run_continues(source_plan, tmp_path, monkeypatch):
    from pypots.forecasting.mixlinear import MixLinear

    original_fit = MixLinear.fit

    def fail_full(model, train_set, val_set):
        if train_set["X"].shape[-1] == 2:
            raise RuntimeError("test fit failure")
        return original_fit(model, train_set, val_set)

    monkeypatch.setattr(MixLinear, "fit", fail_full)
    source, plan, _ = source_plan
    output = tmp_path / "run"
    _invoke(_args(source, plan, output, candidates="MixLinear"))
    failed, trained = _read(output / "selection.json")["candidates"]
    assert (failed["status"], failed["error_type"], failed["message"]) == ("failed", "RuntimeError", "test fit failure")
    assert trained["status"] == "trained"
    assert not (output / "candidates/MixLinear/full/model.pypots").exists()


def test_resume_can_add_models_but_rejects_changed_overrides(source_plan, tmp_path):
    source, plan, _ = source_plan
    output = tmp_path / "run"
    configs = tmp_path / "configs"
    configs.mkdir()
    override = configs / "MixLinear.yaml"
    override.write_text("training:\n  epochs: 1\n")
    options = ["--targets_only", "off", "--configs", str(configs)]
    _invoke(_args(source, plan, output, *options, candidates="MixLinear"))
    first = (output / "candidates/MixLinear/full/result.json").read_bytes()
    _invoke(_args(source, plan, output, *options, "--resume", candidates="TEFN"))
    assert (output / "candidates/MixLinear/full/result.json").read_bytes() == first
    assert [(r["model"], r["status"]) for r in _read(output / "selection.json")["candidates"]] == [
        ("MixLinear", "trained"),
        ("TEFN", "trained"),
    ]
    override.write_text("training:\n  epochs: 2\n")
    result = CliRunner().invoke(cli, _args(source, plan, output, *options, "--resume", candidates="TEFN"))
    assert result.exit_code != 0
    assert "configuration changed" in result.output


def test_resume_refuses_to_reseal_a_modified_candidate(source_plan, tmp_path):
    source, plan, _ = source_plan
    output = tmp_path / "run"
    args = _args(source, plan, output, "--targets_only", "off", candidates="MixLinear")
    _invoke(args)
    (output / "candidates/MixLinear/full/model.pypots").unlink()
    manifest = (output / "manifest.json").read_bytes()
    result = CliRunner().invoke(cli, [*args, "--resume"])
    assert result.exit_code != 0
    assert "artifact" in result.output
    assert (output / "manifest.json").read_bytes() == manifest


def test_malformed_overrides_are_isolated(source_plan, tmp_path):
    source, plan, _ = source_plan
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "FITS.yaml").write_text("training:\n  epochs: .nan\n")
    (configs / "TEFN.yaml").write_text("training:\n  epoch: 1\n")
    output = tmp_path / "run"
    _invoke(
        _args(
            source, plan, output, "--targets_only", "off", "--configs", str(configs), candidates="FITS,TEFN,MixLinear"
        )
    )
    fits, tefn, mix = _read(output / "selection.json")["candidates"]
    assert fits["status"] == tefn["status"] == "invalid_config"
    assert fits["config"] is None
    assert "Unknown TEFN constructor options: epoch" in tefn["message"]
    assert mix["status"] == "trained"


def test_target_only_uses_names_and_keeps_natural_window_values():
    from ai4ts.data_protocols.registry import WindowRegistry

    from pypots.forecasting.backtest.data import model_data

    natural = np.array([[[10, 30, 20], [11, np.nan, 21]]])
    prepared = {
        "registry": WindowRegistry(feature_columns=["aux", "second", "first"], target_features=["first", "second"]),
        "X": np.full_like(natural, np.nan),
        "X_ori": natural,
        "X_pred": np.array([[[23, 33]]]),
        "X_pred_valid_mask": np.array([[[True, False]]]),
    }
    result = model_data(prepared, "targets_only")
    np.testing.assert_array_equal(result["X"], [[[20, 30], [21, np.nan]]])
    np.testing.assert_array_equal(result["X_pred"], [[[23, np.nan]]])


def test_candidate_epochs_count_early_stopping(source_plan, tmp_path):
    source, plan, _ = source_plan
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "MixLinear.yaml").write_text("training:\n  epochs: 4\n  patience: 1\n  optimizer: {lr: 0}\n")
    output = tmp_path / "run"
    _invoke(
        _args(
            source,
            plan,
            output,
            "--targets_only",
            "off",
            "--configs",
            str(configs),
            candidates="MixLinear",
            max_epochs=4,
        )
    )
    record = _read(output / "selection.json")["candidates"][0]
    assert record["status"] == "trained", record
    assert (record["best_epoch"], record["epochs"], record["max_epochs"]) == (1, 2, 4)


def test_entity_holdout_with_no_history_or_entity_training_mean_stops(source_plan, tmp_path):
    source, plan_path, _ = source_plan
    frame = pd.read_csv(source)
    third = frame.loc[frame.station == "a"].assign(station="c")
    frame = pd.concat([frame, third], ignore_index=True)
    frame.to_csv(source, index=False)
    plan = _plan(source, plan_path, split_policy="entity")
    validation = plan["split"]["rows"]["val"]
    frame.loc[validation[:6], "y"] = np.nan
    frame.to_csv(source, index=False)
    _plan(source, plan_path, split_policy="entity")
    result = CliRunner().invoke(cli, _args(source, plan_path, tmp_path / "run"))
    assert result.exit_code != 0
    assert "no observed history or finite entity training mean" in result.output
