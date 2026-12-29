"""Forecasting backtest protocol coverage."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.utils.tsa_cli_core import load_child


def _plan(source, path, split_policy="entity_chronological"):
    plan = create_ingestion_plan(
        source,
        task="forecasting",
        roles={
            "sample_id_col": "sensor",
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
        timezone="UTC",  # the fixtures write naive UTC clocks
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
            pd.DataFrame({"sensor": name, "time": times, "aux": -100 - np.arange(100), "y": base + np.arange(100) % 4})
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
        *(["--candidates", candidates] if candidates is not None else []),
        "--output_dir",
        str(output),
        "--max_epochs",
        str(max_epochs),
        "--device",
        "cpu",
        "--json",
        *args,
    ]


def _invoke(args, *, response=False):
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, (result.output, result.exception)
    document = load_child(result.stdout)
    return document if response else document["data"]


def _read(path):
    return json.loads(path.read_text())


def test_select_artifacts_and_registry_alignment(source_plan, tmp_path):
    from ai4ts.data_protocols.preparation.pipeline import prepare_for_pypots

    source, plan_path, plan = source_plan
    output = tmp_path / "run"
    summary = _invoke(_args(source, plan_path, output))
    selection = _read(output / "selection.json")
    records = {row["method"]: row for row in selection["candidates"]}
    for method in ("DLinear/full", "DLinear/targets_only", "MixLinear/full", "MixLinear/targets_only"):
        assert records[method]["status"] == "trained", records[method]
        assert records[method]["epochs"] == 1
        assert records[method]["elapsed_seconds"] > 0
        assert records[method]["stop_reason"] == "max_epochs"
        assert records[method]["still_improving"] is False
        assert records[method]["probe_batches"] == 3
        assert records[method]["validation_seconds_per_epoch"] > 0
        assert records[method]["seconds_per_epoch"] == (
            records[method]["train_seconds_per_epoch"] + records[method]["validation_seconds_per_epoch"]
        )
        assert records[method]["estimate_ratio"] == pytest.approx(
            records[method]["actual_seconds_per_epoch"] / records[method]["seconds_per_epoch"]
        )
        directory = output / "candidates" / method
        assert (directory / "model.pypots").is_file()
        assert (directory / "predictions.npy").is_file()
    assert all(
        "per_entity" in row["validation"] and "per_horizon" in row["validation"] for row in selection["baselines"]
    )
    assert summary["stage"] == "selected"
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
        path.relative_to(output).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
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
        lambda model, train, val: (
            probe_candidate(model, train, val) if type(model).__name__ == "FITS" else probe(model, train, val)
        ),
    )
    output = tmp_path / "run"
    args = _args(
        source,
        plan,
        output,
        "--configs",
        str(configs),
        "--budget_seconds",
        "10",
        "--input_variants",
        "full",
        candidates="FITS,MixLinear",
    )
    estimate = _invoke([*args, "--estimate_only"])
    fit, mix = estimate["candidates"]
    assert fit["status"] == "invalid_config" and fit["predicted_outcome"] is None
    assert mix["predicted_outcome"] == "over_budget"
    _invoke(args)
    fit, mix = _read(output / "selection.json")["candidates"]
    assert fit["status"] == "invalid_config"
    assert fit["stop_reason"] == "failed"
    assert "cut frequency" in fit["message"]
    assert mix["status"] == "over_budget"
    assert mix["stop_reason"] == "over_budget"
    assert mix["estimate_ratio"] is None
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


def test_baselines_use_last_finite_entity_history_and_count_fallbacks():
    from ai4ts.data_protocols.preparation.registry import WindowEntry, WindowRegistry
    from ai4ts.evaluation.positions import build_registry_positions

    from pypots.forecasting.backtest import SCORED_BASELINES, baseline_predictions

    raw = pd.DataFrame(
        {
            "sensor": ["a"] * 6 + ["b"] * 6,
            "y": [8, np.nan, np.nan, 11, 13, 18, np.nan, np.nan, np.nan, 22, np.nan, 30],
        }
    )
    entries = [
        WindowEntry(0, "a", 1, 3, row_indices=[1, 2], target_row_indices=[3, 4], forecast_origin=2),
        WindowEntry(1, "b", 1, 3, row_indices=[7, 8], target_row_indices=[9, 10], forecast_origin=2),
    ]
    registry = WindowRegistry(
        entries=entries,
        column_roles={"sample_id_col": "sensor", "timestamp_col": None},
        target_features=["y"],
        n_pred_steps=2,
    )
    # These unit-test row sets exercise the entity-mean fallback independently of the chronological planner.
    positions = build_registry_positions(raw, registry)
    forecasts = baseline_predictions(raw, positions, [0, 11], 2)
    assert tuple(name for name, _ in SCORED_BASELINES) == tuple(forecasts) == ("persistence", "seasonal_naive")
    np.testing.assert_array_equal(forecasts["persistence"].values[..., 0], [[8, 8], [30, 30]])
    np.testing.assert_array_equal(forecasts["seasonal_naive"].values[..., 0], [[8, 8], [30, 30]])
    assert np.count_nonzero(forecasts["persistence"].fallback) == 2
    assert np.count_nonzero(forecasts["seasonal_naive"].fallback) == 4
    assert (forecasts["persistence"].fallback.astype(bool) & positions.mask).sum() == 1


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
    assert failed["stop_reason"] == "failed"
    assert failed["training_seconds"] >= 0
    assert not (output / "candidates/MixLinear/full/model.pypots").exists()


def test_resume_can_add_models_but_rejects_changed_overrides(source_plan, tmp_path):
    source, plan, _ = source_plan
    output = tmp_path / "run"
    configs = tmp_path / "configs"
    configs.mkdir()
    override = configs / "MixLinear.yaml"
    override.write_text("training:\n  epochs: 1\n")
    options = ["--input_variants", "full", "--configs", str(configs)]
    _invoke(_args(source, plan, output, *options, candidates="MixLinear"))
    first = (output / "candidates/MixLinear/full/result.json").read_bytes()
    _invoke(_args(source, plan, output, *options, "--resume", candidates="TEFN"))
    assert (output / "candidates/MixLinear/full/result.json").read_bytes() == first
    assert [(r["model"], r["status"]) for r in _read(output / "selection.json")["candidates"]] == [
        ("MixLinear", "trained"),
        ("TEFN", "trained"),
    ]
    override.write_text("training:\n  epochs: 2\n")
    args = _args(source, plan, output, *options, "--resume", candidates="TEFN")
    result = CliRunner().invoke(cli, [arg for arg in args if arg != "--json"])
    assert result.exit_code == 1
    assert "configuration changed" in result.output
    machine = CliRunner().invoke(cli, args)
    assert machine.exit_code == 1
    from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced

    assert_produced(
        json.loads(machine.stdout),
        REGISTRY,
        "RUN_RESUME_MISMATCH",
        "bound_config_changed",
        details={"field": "candidate_config"},
    )
    assert (output / "candidates/MixLinear/full/result.json").read_bytes() == first


def test_resume_refuses_to_reseal_a_modified_candidate(source_plan, tmp_path):
    source, plan, _ = source_plan
    output = tmp_path / "run"
    args = _args(source, plan, output, "--input_variants", "full", candidates="MixLinear")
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
            source,
            plan,
            output,
            "--input_variants",
            "full",
            "--configs",
            str(configs),
            candidates="FITS,TEFN,MixLinear",
        )
    )
    fits, tefn, mix = _read(output / "selection.json")["candidates"]
    assert fits["status"] == tefn["status"] == "invalid_config"
    assert fits["config"] is None
    assert "Unknown TEFN constructor options: epoch" in tefn["message"]
    assert mix["status"] == "trained"


def test_target_only_uses_names_and_keeps_natural_window_values():
    from ai4ts.data_protocols.preparation.registry import WindowRegistry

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
            "--input_variants",
            "full",
            "--configs",
            str(configs),
            candidates="MixLinear",
            max_epochs=4,
        )
    )
    record = _read(output / "selection.json")["candidates"][0]
    assert record["status"] == "trained", record
    assert (record["best_epoch"], record["epochs"], record["max_epochs"]) == (1, 2, 4)
    assert record["stop_reason"] == "patience"
    assert record["still_improving"] is False


def test_entity_holdout_uses_global_training_mean_for_cold_start(source_plan, tmp_path):
    source, plan_path, _ = source_plan
    frame = pd.read_csv(source)
    third = frame.loc[frame.sensor == "a"].assign(sensor="c")
    frame = pd.concat([frame, third], ignore_index=True)
    frame.to_csv(source, index=False)
    plan = _plan(source, plan_path, split_policy="entity")
    validation = plan["split"]["rows"]["val"]
    frame.loc[validation[:6], "y"] = np.nan
    frame.to_csv(source, index=False)
    _plan(source, plan_path, split_policy="entity")
    output = tmp_path / "run"
    _invoke(_args(source, plan_path, output))
    persistence = _read(output / "selection.json")["baselines"][0]
    assert persistence["cold_start_count"] == 2
    assert persistence["entity_mean_count"] == 0
    frame_result = pd.read_csv(output / "val_forecasts.csv")
    assert frame_result.persistence.iloc[:2].tolist() == [frame.loc[plan["split"]["rows"]["train"], "y"].mean()] * 2


def _test_args(output, *extra):
    return ["backtest", "test", "--run", str(output), "--bootstrap", "30", "--block", "2", "--json", *extra]


@pytest.mark.parametrize(
    "candidates,flags,message",
    [
        (None, [], "--candidates"),
        ("DLinear", ["--baselines_only"], "mutually exclusive"),
        (None, ["--baselines_only", "--estimate_only"], "--estimate_only"),
    ],
)
def test_baselines_only_usage(source_plan, tmp_path, candidates, flags, message):
    source, plan, _ = source_plan
    run = tmp_path / "run"
    result = CliRunner().invoke(cli, _args(source, plan, run, *flags, candidates=candidates))
    assert result.exit_code == 2 and message in result.output
    assert not run.exists()


def test_baselines_only_lifecycle(source_plan, tmp_path, monkeypatch):
    from pypots.forecasting.backtest import selection

    def unexpected(*args, **kwargs):
        pytest.fail("Baselines-only selection prepared or probed a model")

    monkeypatch.setattr(selection, "_candidate_inputs", unexpected)
    monkeypatch.setattr(selection, "build_candidate", unexpected)
    source, plan, _ = source_plan
    run = tmp_path / "baseline run"
    args = _args(source, plan, run, "--baselines_only", candidates=None)
    document = _invoke(args, response=True)
    summary = document["data"]
    receipt = _read(run / "selection.json")
    assert summary["stage"] == "selected" and summary["baselines_only"] is True
    assert receipt["baselines_only"] is True and receipt["candidates"] == []
    assert {row["method"] for row in summary["validation"]} == {"persistence", "seasonal_naive"}
    assert summary["training_seconds_used"] == 0
    # Only inspection is offered. Adding a model is a separate choice, even before test use.
    assert any("No trained model took part" in note["text"] for note in summary["notes"])
    add_candidates = shlex.split(receipt["next_steps"]["add_candidates"])
    assert "--resume" in add_candidates
    (step,) = document["next_steps"]
    assert step["requires_approval"] is False and step["why"]
    assert step["argv"] == ["pypots-cli", "backtest", "show", "--run", str(run), "--section", "summary", "--json"]
    assert not _read(run / "manifest.json")["test_access"]

    resumed = CliRunner().invoke(cli, [arg for arg in args if arg != "--json"] + ["--resume"])
    assert resumed.exit_code == 0 and "No trained model took part" in resumed.stdout
    assert _read(run / "selection.json")["baselines"] == receipt["baselines"]
    show = ["backtest", "show", "--run", str(run), "--section"]
    shown = _invoke([*show, "summary", "--json"], response=True)
    assert shown["data"]["baselines_only"] is True
    assert not shown["next_steps"] and not shown["questions"]
    assert len(_invoke([*show, "validation", "--json"])["rows"]) == 2
    assert _invoke([*show, "cost", "--json"])["rows"] == []
    for section in ("test", "entities"):
        shown_section = _invoke([*show, section, "--json"], response=True)
        # A read-only view of an untested run is ok; the run's position is the stage.
        assert shown_section["status"] == "ok" and shown_section["data"]["stage"] == "selected"
        assert not shown_section["next_steps"] and not shown_section["questions"]
        human = CliRunner().invoke(cli, [*show, section])
        assert (
            human.exit_code == 0 and shlex.join(["pypots-cli", "backtest", "test", "--run", str(run)]) in human.stdout
        )

    tested = _invoke(_test_args(run))
    assert tested["selected_method"] == summary["selected_method"]
    assert _invoke([*show, "test", "--json"])["stage"] == "tested"
    assert _invoke([*show, "entities", "--json"])["rows"]
    assert _invoke(["backtest", "verify", "--run", str(run), "--json"])["test_used"]
    assert _invoke(["backtest", "status", "--run", str(run), "--json"])["process"]["state"] == "finished"
    report = ["backtest", "report", "--run", str(run), "--output", str(tmp_path / "report.md")]
    assert CliRunner().invoke(cli, report).exit_code == 0
    assert CliRunner().invoke(cli, [*report, "--check"]).exit_code == 0
    opening = (tmp_path / "report.md").read_text().split("\n\n")[1]
    assert opening.startswith("In the test period, the forecasts of `") and "`persistence`, which repeats" in opening

    assert not _invoke([*show, "summary", "--json"], response=True)["next_steps"]
    denied = CliRunner().invoke(cli, add_candidates[1:])
    assert denied.exit_code != 0 and "new run directory" in denied.output
    assert len(_read(run / "manifest.json")["test_access"]) == 1


@pytest.mark.parametrize(
    ("metric", "margin"),
    [("MAE", 0), ("macro_mae", -1), ("macro_mae", float("inf"))],
)
def test_select_reports_invalid_metric_and_margin_separately(tmp_path, metric, margin):
    from pypots.forecasting.backtest.selection import (
        FORECAST_SELECTION_METRICS,
        SelectionUsageError,
        select,
    )

    with pytest.raises(SelectionUsageError) as caught:
        select(
            source=tmp_path / "unused.csv",
            plan_path=tmp_path / "unused.json",
            output=tmp_path / "run",
            baselines_only=True,
            configs=None,
            period="4",
            input_variants="full",
            budget_seconds=60,
            max_epochs=1,
            device="cpu",
            seed=42,
            resume=False,
            command=["test-selection-validation"],
            selection_metric=metric,
            tie_margin=margin,
        )
    if metric == "MAE":
        assert (
            str(caught.value)
            == f"Invalid forecast selection metric 'MAE'. Choose from: {', '.join(FORECAST_SELECTION_METRICS)}."
        )
    else:
        assert str(caught.value) == f"Invalid forecast tie margin {margin!r}. Give a finite nonnegative value."


def test_baselines_only_resume_can_add_candidates(source_plan, tmp_path):
    from pypots.forecasting.backtest.selection import select

    source, plan, _ = source_plan
    run = tmp_path / "baseline run"
    summary = select(
        source=source,
        plan_path=plan,
        output=run,
        baselines_only=True,
        configs=None,
        period="4",
        input_variants="full",
        budget_seconds=60,
        max_epochs=1,
        device="cpu",
        seed=42,
        resume=False,
        command=["test-baselines-only"],
    )
    assert summary["costs"] == []
    original = _read(run / "selection.json")
    registry = (run / "val_registry.json").read_bytes()
    add_candidates = shlex.split(summary["next_steps"]["add_candidates"])[1:]
    assert "--resume" in add_candidates
    _invoke([*add_candidates, "--json"])
    updated = _read(run / "selection.json")
    assert updated["baselines"] == original["baselines"]
    assert (run / "val_registry.json").read_bytes() == registry
    assert updated.get("baselines_only", False) is False
    assert [row["status"] for row in updated["candidates"]] == ["trained"]
    candidate_option = add_candidates.index("--candidates")
    add_candidates[candidate_option : candidate_option + 2] = ["--baselines_only"]
    denied = CliRunner().invoke(cli, add_candidates)
    assert denied.exit_code != 0 and "new --output_dir" in denied.output
    assert _read(run / "selection.json") == updated


def test_test_once_and_bootstrap_reproducibility(source_plan, tmp_path):
    source, plan, _ = source_plan
    output = tmp_path / "run"
    select_args = _args(source, plan, output)
    _invoke(select_args)
    first = _invoke(_test_args(output))
    assert first["stage"] == "tested"
    report = _read(output / "test.json")
    assert set(report["baselines"]) == {"persistence", "seasonal_naive"}
    assert report["bootstrap"]["scheme"] is None and report["bootstrap"]["declared"] == "shared_time_blocks"
    assert report["bootstrap"]["block_length"] == 2 and report["bootstrap"]["block_count"] == 3
    assert report["selected"]["metrics"]["macro_rmse"] >= 0
    assert report["non_selected_candidates"]
    assert set(report["comparison"]) == {"persistence", "seasonal_naive"}
    assert report["selected"]["negative_forecast_share"] is not None
    for args, flag in ((_test_args(output), "--exploratory"), ([*select_args, "--resume"], "new run directory")):
        denied = CliRunner().invoke(cli, args)
        assert denied.exit_code != 0
        assert flag in denied.output
    _invoke(_test_args(output, "--exploratory", "--reason", "Verify the same frozen selection"))
    assert _read(output / "test.json") == report
    assert [row["status"] for row in _read(output / "manifest.json")["test_access"]] == ["completed", "completed"]
    assert len(_read(output / "manifest.json")["test_access"]) == 2
    assert _read(output / "test.json") == report
    assert _read(output / ".test-attempts/2/test.json") == report
    _invoke(["backtest", "verify", "--run", str(output), "--json"])


def test_test_without_a_block_records_the_default_rule(source_plan, tmp_path):
    source, plan, _ = source_plan
    short = tmp_path / "short"
    _invoke(_args(source, plan, short, "--baselines_only", candidates=None))
    # Seven test origins cannot hold 20 blocks of any length: the methods are compared without an interval.
    tested = _invoke(["backtest", "test", "--run", str(short), "--bootstrap", "30", "--json"])
    settings = _read(short / "test.json")["bootstrap"]
    assert settings["scheme"] is None and settings["reason"].endswith("An interval needs at least 20.")
    for row in tested["comparisons"]:
        assert row["interval_95"] is None and 0 <= row["blocks_won"] <= row["blocks"] == settings["block_count"]
    _invoke(["backtest", "verify", "--run", str(short), "--json"])
    _invoke(["backtest", "report", "--run", str(short), "--output", str(tmp_path / "report.md"), "--json"])
    report = (tmp_path / "report.md").read_text()
    won = tested["comparisons"][0]
    assert f"none; better in {won['blocks_won']} of {won['blocks']} blocks" in report and settings["reason"] in report

    source = tmp_path / "long.csv"
    times = pd.date_range("2024-01-01", periods=1500, freq="h", tz="UTC")
    pd.concat(
        [
            pd.DataFrame({"sensor": name, "time": times, "aux": -np.arange(1500.0), "y": base + np.arange(1500) % 24})
            for name, base in (("b", 20), ("a", 2))
        ],
        ignore_index=True,
    ).to_csv(source, index=False)
    plan = tmp_path / "long-plan.json"
    _plan(source, plan)
    output = tmp_path / "run"
    _invoke(_args(source, plan, output, "--baselines_only", candidates=None))
    _invoke(["backtest", "test", "--run", str(output), "--bootstrap", "30", "--json"])
    bootstrap = _read(output / "test.json")["bootstrap"]
    rule = bootstrap["block_rule"]
    # The rule records what decided the length, in steps: the horizon, and origins two steps apart.
    assert bootstrap["block"] is None and (rule["origin"], rule["floor"], rule["stride"]) == ("default", 2, 2)
    assert bootstrap["block_length"] == bootstrap["block_origins"] >= 1
    assert bootstrap["block_count"] == rule["span"] // rule["stride"] // bootstrap["block_length"] >= 20
    _invoke(["backtest", "verify", "--run", str(output), "--json"])

    from pypots.utils.interval_report import bootstrap_summary

    # The summary says whether whole seasons applied: only when the length is a whole number of them.
    summary = bootstrap_summary({"bootstrap": bootstrap})
    assert f"default length, {bootstrap['block_length']} origins each, with one origin every 2 steps:" in summary
    single = bootstrap_summary({"bootstrap": {**bootstrap, "block_length": 1}})
    assert "default length, 1 origin each, with one origin every 2 steps:" in single
    declared = {**bootstrap, "block": "4h", "block_length": 2}  # Counted in origins, not in steps.
    assert "complete blocks of length `4h` (2 origins)" in bootstrap_summary({"bootstrap": declared})
    unrounded = {**bootstrap, "block_length": 6, "block_rule": {**rule, "span": 390, "floor": 12, "season": 24}}
    assert "whole seasons of 24 would leave fewer than 20 blocks" in bootstrap_summary({"bootstrap": unrounded})
    rounded = {**unrounded, "block_length": 12}
    assert "in whole seasons of 24" in bootstrap_summary({"bootstrap": rounded})

    # A declared block carries no default rule: an edited copy, resealed consistently, is refused.
    edited = tmp_path / "edited"
    shutil.copytree(output, edited)
    manifest = _read(edited / "manifest.json")
    access = manifest["test_access"][manifest["active_test"]]
    access["bootstrap"]["block"] = str(bootstrap["block_length"])
    report = _read(edited / "test.json")
    report["bootstrap"]["block"] = access["bootstrap"]["block"]
    (edited / "test.json").write_text(json.dumps(report))
    digest = hashlib.sha256((edited / "test.json").read_bytes()).hexdigest()
    manifest["artifacts"]["test.json"] = access["artifacts"]["test.json"] = digest
    (edited / "manifest.json").write_text(json.dumps(manifest))
    refused = CliRunner().invoke(cli, ["backtest", "verify", "--run", str(edited), "--json"])
    cause = json.loads(refused.stdout)["diagnostics"][0]["cause"]
    assert (cause["reason"], cause["details"]["field"]) == ("ANALYSIS_BINDING_MISMATCH", "test.bootstrap.block_rule")


@pytest.mark.tsa_cli_nonconforming("backtest test")
def test_test_intent_survives_process_death(source_plan, tmp_path):
    source, plan, _ = source_plan
    output = tmp_path / "run"
    _invoke(_args(source, plan, output))
    script = """
import os
import sys

from pypots.cli.pypots_cli import cli
from pypots.utils.tsa_cli_core import load_child
from pypots.forecasting.backtest import heldout

heldout.prepare_test = lambda *args: os._exit(77)
cli.main(args=sys.argv[1:])
"""
    interrupted = subprocess.run([sys.executable, "-c", script, *_test_args(output)], check=False)
    assert interrupted.returncode == 77
    assert _read(output / "manifest.json")["test_access"][-1]["status"] == "started"
    assert not (output / "test.json").exists()
    assert "--retry" in CliRunner().invoke(cli, _test_args(output)).output
    assert not _invoke(["backtest", "verify", "--run", str(output), "--json"])["test_used"]
    _invoke(_test_args(output, "--retry"))
    assert [row["status"] for row in _read(output / "manifest.json")["test_access"]] == ["failed", "completed"]


def test_legacy_lost_test_allows_only_exploratory_scoring(source_plan, tmp_path):
    source, plan, _ = source_plan
    output = tmp_path / "run"
    _invoke(_args(source, plan, output, "--baselines_only", candidates=None))
    _invoke(_test_args(output))
    path = output / "manifest.json"
    manifest = _read(path)
    manifest.pop("test_attempt_version")
    for field in ("number", "mode"):
        del manifest["test_access"][0][field]
    for name in manifest["test_access"][0]["artifacts"]:
        (output / name).unlink()
        del manifest["artifacts"][name]
    del manifest["forecast_protocol"]["test"]
    manifest["active_test"] = None
    path.write_text(json.dumps(manifest))

    verified = CliRunner().invoke(cli, ["backtest", "verify", "--run", str(output)])
    assert verified.exit_code != 0 and "new run directory" in verified.output
    retry = CliRunner().invoke(cli, _test_args(output, "--retry"))
    assert retry.exit_code != 0 and "--exploratory" in retry.output
    response = _invoke(_test_args(output, "--exploratory", "--reason", "Explore this frozen choice."), response=True)
    explored = response["data"]
    assert response["status"] == "ok" and "stage" not in explored
    assert response["diagnostics"][0]["severity"] == "warning"
    assert (
        explored["test_used"]
        and explored["exploratory"]
        and not explored["retry_allowed"]
        and explored["test_accesses"] == 2
    )
    assert explored["artifacts"][0]["path"]["path"] == str((output / ".test-attempts/2/test.json").resolve())
    assert not (output / "test.json").exists()
    assert _read(path)["active_test"] is None


def test_verify_reports_hash_and_metric_tampering(source_plan, tmp_path):
    source, plan, _ = source_plan
    output = tmp_path / "run"
    _invoke(_args(source, plan, output))
    _invoke(_test_args(output))
    args = ["backtest", "verify", "--run", str(output), "--json"]
    assert _invoke(args)["checks"][0]["state"] == "passed"
    forecasts = output / "val_forecasts.csv"
    clean = forecasts.read_bytes()
    table = pd.read_csv(forecasts)
    table.loc[0, "persistence"] += 100
    table.to_csv(forecasts, index=False)
    mismatch = CliRunner().invoke(cli, args)
    assert mismatch.exit_code == 1
    cause = json.loads(mismatch.stdout)["diagnostics"][0]["cause"]
    assert cause["reason"] == "ARTIFACT_DIGEST_MISMATCH"
    assert cause["details"]["path"] == "val_forecasts.csv"
    assert "val_forecasts.csv" in CliRunner().invoke(cli, args[:-1]).output
    manifest_path = output / "manifest.json"
    manifest = _read(manifest_path)
    original_manifest = manifest_path.read_bytes()
    manifest["artifacts"][forecasts.name] = hashlib.sha256(forecasts.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    mismatch = CliRunner().invoke(cli, args)
    assert mismatch.exit_code != 0
    cause = json.loads(mismatch.stdout)["diagnostics"][0]["cause"]
    assert cause["reason"] == "ANALYSIS_BINDING_MISMATCH"
    assert cause["details"] == {"check": "baseline_forecast", "path": "val_forecasts.csv", "column": "persistence"}
    assert (
        "Baseline forecast mismatch in val_forecasts.csv column persistence"
        in CliRunner().invoke(cli, args[:-1]).output
    )
    forecasts.write_bytes(clean)
    manifest_path.write_bytes(original_manifest)
    path = output / "test.json"
    report = _read(path)
    report["selected"]["metrics"]["macro_mae"] += 1
    path.write_text(json.dumps(report))
    manifest_path = output / "manifest.json"
    manifest = _read(manifest_path)
    manifest["artifacts"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest["test_access"][manifest["active_test"]]["artifacts"][path.name] = manifest["artifacts"][path.name]
    manifest_path.write_text(json.dumps(manifest))
    result = CliRunner().invoke(cli, args)
    assert result.exit_code != 0
    cause = json.loads(result.stdout)["diagnostics"][0]["cause"]
    assert cause["reason"] == "ANALYSIS_BINDING_MISMATCH"
    assert cause["details"]["field"] == "test.selected.metrics.macro_mae"
    assert "selected.metrics.macro_mae" in CliRunner().invoke(cli, args[:-1]).output


def test_hpo_trials_use_validation_and_are_verified(source_plan, tmp_path, monkeypatch):
    from pypots.forecasting.backtest import data

    real_prepare = data.prepare_for_pypots

    def observe(**kwargs):
        assert kwargs["set_type"] != "test"
        return real_prepare(**kwargs)

    monkeypatch.setattr(data, "prepare_for_pypots", observe)
    source, plan, _ = source_plan
    output = tmp_path / "run"
    search = tmp_path / "search.yaml"
    search.write_text("lr: {type: categorical, choices: [0.001, 0.005]}\n")
    _invoke(
        _args(
            source,
            plan,
            output,
            "--input_variants",
            "full",
            "--hpo_trials",
            "2",
            "--search_space",
            str(search),
            candidates="MixLinear",
        )
    )
    candidate = _read(output / "selection.json")["candidates"][0]
    trials = candidate["trials"]
    assert len(trials) == 2
    assert all(trial["status"] == "trained" and trial["params"]["lr"] in (0.001, 0.005) for trial in trials)
    assert candidate["validation"]["macro_mae"] == min(t["validation"]["macro_mae"] for t in trials)
    for key in ("train_seconds_per_epoch", "validation_seconds_per_epoch", "probe_seconds"):
        assert candidate[key] == trials[candidate["best_trial"]][key] > 0
    _invoke(["backtest", "verify", "--run", str(output), "--json"])


def test_soft_budget_settles_after_epoch_and_limits_trials(source_plan, tmp_path, monkeypatch):
    from pypots.forecasting.backtest import selection

    source, plan, _ = source_plan
    output = tmp_path / "run"
    now = [0.0]
    monkeypatch.setattr(selection, "monotonic", lambda: now[0])
    original = selection.progress

    def advance(path, event, method, **details):
        original(path, event, method, **details)
        if event == "epoch":
            now[0] = 11.0

    monkeypatch.setattr(selection, "progress", advance)
    monkeypatch.setattr(selection, "probe_candidate", lambda *args: {"seconds_per_epoch": 0.1, "n_parameters": 1})
    _invoke(
        _args(
            source,
            plan,
            output,
            "--input_variants",
            "full",
            "--budget_seconds",
            "10",
            "--hpo_trials",
            "3",
            candidates="MixLinear",
            max_epochs=3,
        )
    )
    selection_result = _read(output / "selection.json")
    assert selection_result["budget"]["policy"] == "finish_current_epoch"
    assert selection_result["budget"]["overrun_seconds"] == 1.0
    row = selection_result["candidates"][0]
    assert row["status"] == "trained"
    assert row["budget_stopped"] and row["epochs"] == 1
    assert [trial["status"] for trial in row["trials"]] == ["trained", "over_budget", "over_budget"]
    assert (output / "candidates/MixLinear/full/model.pypots").is_file()


def test_losing_candidate_failure_keeps_heldout_report_verifiable(source_plan, tmp_path, monkeypatch):
    from pypots.forecasting.mixlinear import MixLinear

    source, plan, _ = source_plan
    output = tmp_path / "run"
    selection = _invoke(_args(source, plan, output, "--input_variants", "full", candidates="MixLinear"))
    assert selection["stage"] == "selected"
    original = MixLinear.predict

    def nonfinite(model, *args, **kwargs):
        results = original(model, *args, **kwargs)
        results["forecasting"][:] = np.nan
        return results

    monkeypatch.setattr(MixLinear, "predict", nonfinite)
    _invoke(_test_args(output))
    report = _read(output / "test.json")
    assert report["non_selected_candidates"]["MixLinear/full"]["status"] == "failed"
    _invoke(["backtest", "verify", "--run", str(output), "--json"])


def test_tuning_resume_reuses_completed_trials(source_plan, tmp_path, monkeypatch):
    from pypots.forecasting.mixlinear import MixLinear

    source, plan, _ = source_plan
    output = tmp_path / "run"
    args = _args(source, plan, output, "--input_variants", "full", "--hpo_trials", "2", candidates="MixLinear")
    first_fit = MixLinear.fit
    fits = []

    def interrupt(model, *args, **kwargs):
        fits.append(True)
        if len(fits) == 2:
            raise KeyboardInterrupt
        return first_fit(model, *args, **kwargs)

    monkeypatch.setattr(MixLinear, "fit", interrupt)
    assert CliRunner().invoke(cli, args).exit_code != 0
    receipt = output / "candidates/MixLinear/.full.pending/trials/0/result.json"
    original = receipt.read_bytes()
    _invoke([*args, "--resume"])
    assert len(fits) == 3
    assert (output / "candidates/MixLinear/full/trials/0/result.json").read_bytes() == original
    assert len(_read(output / "selection.json")["candidates"][0]["trials"]) == 2


def test_probe_marks_models_that_forecast_every_input_feature_as_ineligible():
    from pypots.forecasting.backtest.candidates import IneligibleCandidate, _check_probe_shape

    _check_probe_shape(np.zeros((2, 3, 1)), (2, 3, 1), 4)
    with pytest.raises(IneligibleCandidate, match="every input feature"):
        _check_probe_shape(np.zeros((2, 3, 4)), (2, 3, 1), 4)
    with pytest.raises(ValueError, match="does not match target shape"):
        _check_probe_shape(np.zeros((2, 5, 1)), (2, 3, 1), 4)


@pytest.mark.parametrize("invalid", [None, "train", "val"])
def test_probe_ignores_cold_pass_and_preserves_model(monkeypatch, invalid):
    import random

    import torch

    from pypots.forecasting.backtest import candidates
    from pypots.forecasting.base import BaseNNForecaster
    from pypots.optim import Adam

    calls = []

    class Core(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))
            self.register_buffer("count", torch.zeros(()), persistent=False)

        def forward(self, inputs, calc_criterion):
            assert calc_criterion and torch.is_grad_enabled() == self.training
            calls.append((self.training, self.weight.item(), inputs["X"].max().item()))
            self.count.add_(1)
            self.cache = torch.rand(()) + random.random() + np.random.random()
            score = self.weight * self.cache
            if invalid == ("train" if self.training else "val"):
                score = score * float("nan")
            return {"loss" if self.training else "metric": score, "forecasting": inputs["X_pred"]}

    clock = iter([0, 0, 99, 99, 101, 101, 105, 105, 108, 108, 158, 158, 159, 159, 164, 164, 166, 167])
    monkeypatch.setattr(candidates, "perf_counter", lambda: next(clock))
    core = Core().eval()
    core.weight.grad = torch.tensor(7.0)
    original_grad = core.weight.grad
    optimizer = Adam()
    optimizer.init_optimizer(core.parameters())
    optimizer.step()
    weight = core.weight.item()
    original_state = {key: value.clone() for key, value in optimizer.torch_optimizer.state[core.weight].items()}

    def assemble(batch):
        return {"X": batch[1], "X_pred": batch[-2]}

    model = SimpleNamespace(
        model=core,
        optimizer=optimizer,
        batch_size=2,
        num_workers=0,
        device=torch.device("cpu"),
        amp_enabled=False,
        _autocast_device_type="cpu",
        _assemble_input_for_training=assemble,
        _assemble_input_for_validating=assemble,
    )
    model._forecast_dataloader = lambda *args, **kwargs: BaseNNForecaster._forecast_dataloader(model, *args, **kwargs)
    train = {"X": np.zeros((5, 4, 1)), "X_pred": np.zeros((5, 2, 1))}
    val = {"X": np.ones((7, 4, 1)), "X_pred": np.ones((7, 2, 1))}
    original_rng = torch.get_rng_state()
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    if invalid:
        with pytest.raises(ValueError, match="non-finite"):
            candidates.probe_candidate(model, train, val)
    else:
        cost = candidates.probe_candidate(model, train, val)
        assert cost == {
            "train_seconds_per_epoch": 9,
            "validation_seconds_per_epoch": 8,
            "seconds_per_epoch": 17,
            "n_parameters": 1,
            "probe_batches": 3,
            "probe_seconds": 167,
        }
        assert [call[0] for call in calls] == [True] * 4 + [False] * 4
        assert calls[0][1] == weight and calls[1][1] != weight
        assert {call[1] for call in calls[4:]} == {calls[4][1]}
        assert [call[2] for call in calls] == [0] * 4 + [1] * 4
    assert not core.training and core.count.item() == 0 and core.weight.item() == weight
    assert core.weight.grad is original_grad and original_grad.item() == 7
    assert not hasattr(core, "cache")
    assert optimizer.torch_optimizer.param_groups[0]["params"][0] is core.weight
    assert all(
        torch.equal(value, optimizer.torch_optimizer.state[core.weight][key]) for key, value in original_state.items()
    )
    assert torch.equal(torch.get_rng_state(), original_rng)
    assert random.getstate() == python_rng
    restored = np.random.get_state()
    assert restored[0] == numpy_rng[0] and restored[2:] == numpy_rng[2:]
    np.testing.assert_array_equal(restored[1], numpy_rng[1])


def test_estimate_only_uses_selection_inputs_and_budget(source_plan, tmp_path, monkeypatch):
    from pypots.forecasting.backtest import data, selection
    from pypots.forecasting.dlinear import DLinear
    from pypots.forecasting.mixlinear import MixLinear

    def check_preparation(source, plan, role, state=None):
        assert role in ("train", "val")
        return prepare(source, plan, role, state)

    def probe(model, train, val):
        width = train["X"].shape[-1]
        assert val["X"].shape[-1] == width
        cost = {(DLinear, 2): 9, (DLinear, 1): 20, (MixLinear, 2): 40, (MixLinear, 1): 10}
        seconds = cost[type(model), width]
        return {
            "train_seconds_per_epoch": seconds - 1,
            "validation_seconds_per_epoch": 1,
            "seconds_per_epoch": seconds,
            "n_parameters": 1,
            "probe_batches": 3,
        }

    def no_fit(*args, **kwargs):
        pytest.fail("estimate-only attempted training")

    source, plan, _ = source_plan
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "MixLinear.yaml").write_text("model: {n_features: 2}\ntraining: {epochs: 2}\n")
    output = tmp_path / "run"
    args = _args(source, plan, output, "--configs", str(configs), "--budget_seconds", "120", max_epochs=3)
    prepare = data._prepare
    monkeypatch.setattr(data, "_prepare", check_preparation)
    monkeypatch.setattr(selection, "monotonic", lambda: 0.0)
    monkeypatch.setattr(selection, "probe_candidate", probe)
    with monkeypatch.context() as estimate_only:
        estimate_only.setattr(DLinear, "fit", no_fit)
        estimate_only.setattr(MixLinear, "fit", no_fit)
        table = CliRunner().invoke(cli, [arg for arg in args if arg != "--json"] + ["--estimate_only"])
        assert table.exit_code == 0, (table.output, table.exception)
        assert "likely_budget_stopped" in table.output and "DLinear" in table.output
        tuned = _invoke([*args, "--estimate_only", "--hpo_trials", "2"])
        assert tuned["estimate_scope"] == "anchor_configurations"
        estimate = _invoke([*args, "--estimate_only"])
    artifact = _read(output / "estimate.json")
    assert estimate["stage"] == artifact["status"]
    assert all(row.items() <= raw.items() for row, raw in zip(estimate["candidates"], artifact["candidates"]))
    assert estimate["pages"][0]["total"] == len(artifact["candidates"])
    assert {path.name for path in output.iterdir()} == (
        {"estimate.json"} if os.name == "nt" else {".lock", "estimate.json"}
    )
    assert estimate["budget_seconds"] == 120
    assert estimate["estimate_scope"] == "candidate_configurations"
    assert estimate["estimated_seconds"] == 187
    entries = estimate["candidates"]
    assert [
        (row["max_epochs"], row["epochs_allowed"], row["predicted_outcome"], row["time_share_seconds"])
        for row in entries
    ] == [(3, 3, "fits", 30), (3, 1, "likely_budget_stopped", 31), (2, 0, "over_budget", 26.5), (2, 2, "fits", 53)]
    _invoke(args)
    report = _read(output / "selection.json")
    keys = (
        "method",
        "seconds_per_epoch",
        "train_seconds_per_epoch",
        "validation_seconds_per_epoch",
        "probe_batches",
        "max_epochs",
    )
    assert [[row[key] for key in keys] for row in report["candidates"]] == [
        [row[key] for key in keys] for row in artifact["candidates"]
    ]
    assert report["candidates"][0]["time_share_seconds"] == entries[0]["time_share_seconds"]
    assert report["budget"]["stop_reasons"] == {
        "patience": 0,
        "max_epochs": 4,
        "budget": 0,
        "over_budget": 0,
        "failed": 0,
    }
    _invoke(["backtest", "verify", "--run", str(output), "--json"])


def test_budget_stop_metadata_and_exact_variant_retry(source_plan, tmp_path, monkeypatch):
    from pypots.base import BaseNNModel
    from pypots.forecasting.mixlinear import MixLinear

    def predict_trend(model, dataset):
        x = dataset["X"][..., :1]
        last = x[:, -1:, :]
        return {"forecasting": last + (last - x[:, -2:-1, :]) * np.arange(1, 3)[None, :, None]}

    source, plan, _ = source_plan
    frame = pd.read_csv(source)
    frame["y"] = frame.groupby("sensor").cumcount().astype(float)
    frame.to_csv(source, index=False)
    _plan(source, plan)
    monkeypatch.setattr(BaseNNModel, "_training_time_is_up", lambda self, started: True)
    monkeypatch.setattr(MixLinear, "predict", predict_trend)
    output = tmp_path / "original run"
    args = _args(
        source,
        plan,
        output,
        "--input_variants",
        "targets",
        "--budget_seconds",
        "20",
        candidates="MixLinear",
        max_epochs=4,
    )
    table = CliRunner().invoke(cli, [arg for arg in args if arg != "--json"])
    assert table.exit_code == 0, (table.output, table.exception)
    assert "Still improving" in table.output and "targets_only" in table.output
    report = _read(output / "selection.json")
    row = report["candidates"][0]
    assert report["selected_method"] == row["method"] == "MixLinear/targets_only"
    assert row["budget_stopped"] and row["epochs"] == row["best_epoch"] == 1
    assert row["stop_reason"] == "budget" and row["still_improving"] is True
    assert report["budget"]["training_seconds_used"] == row["training_seconds"]
    assert report["budget"]["remaining_seconds"] < 20
    assert report["budget"]["stop_reasons"]["budget"] == 1
    suggestion = report["next_steps"]["inconclusive_candidates"][0]
    assert "inconclusive" in suggestion["message"]
    shown = _invoke(["backtest", "show", "--run", str(output), "--section", "inconclusive", "--json"], response=True)
    assert not shown["next_steps"] and not shown["questions"]
    assert shown["data"]["inconclusive_candidates"] == [{"method": row["method"], "message": suggestion["message"]}]
    retry = shlex.split(suggestion["command"])
    assert retry[0] == "pypots-cli"
    retry_dir = output.parent / "original run-MixLinear-targets_only-retry"
    assert retry[retry.index("--output_dir") + 1] == str(retry_dir)
    _invoke([*retry[1:], "--json"])
    second = _read(retry_dir / "selection.json")
    assert [row["method"] for row in second["candidates"]] == ["MixLinear/targets_only"]
    assert second["protocol"]["budget_seconds"] == 40
    _invoke(_test_args(output))
    selected = _read(output / "test.json")["selected"]
    assert selected["stop_reason"] == "budget" and selected["still_improving"] is True
    _invoke(["backtest", "verify", "--run", str(output), "--json"])
    markdown = tmp_path / "report.md"
    result = CliRunner().invoke(cli, ["backtest", "report", "--run", str(output), "--output", str(markdown)])
    assert result.exit_code == 0, result.output
    assert "Inconclusive comparisons (budget stopped while still improving) — MixLinear/targets_only." in (
        markdown.read_text(encoding="utf-8")
    )


@pytest.mark.parametrize(
    "epochs,improving,reason", [(4, True, "budget"), (5, False, "budget"), (6, False, "max_epochs")]
)
def test_legacy_cost_report_uses_completed_epoch_and_best_epoch(epochs, improving, reason):
    from pypots.forecasting.backtest.selection import _record_cost

    record = {"status": "trained", "epochs": epochs, "best_epoch": 2, "max_epochs": 6, "budget_stopped": True}
    _record_cost(record)
    assert record["stop_reason"] == reason
    assert record["still_improving"] is improving
    assert record["actual_seconds_per_epoch"] is record["estimate_ratio"] is None


@pytest.mark.parametrize("losing_epochs, inconclusive", [(2, True), (5, False)])
def test_a_losing_trial_that_the_budget_cut_short_leaves_the_comparison_open(
    tmp_path, monkeypatch, losing_epochs, inconclusive
):
    from pypots.cli.workflows.backtest_presentation import render_report
    from pypots.forecasting.backtest.budget import _record_cost
    from pypots.forecasting.backtest.recommendations import _inconclusive_candidates

    def trial(epochs):
        row = {
            "status": "trained",
            "epochs": epochs,
            "best_epoch": epochs,
            "max_epochs": 5,
            "budget_stopped": epochs < 5,
        }
        _record_cost(row)
        return row

    trials = [trial(5), trial(losing_epochs)]
    record = {"method": "DLinear/full", "model": "DLinear", "variant": "full", "validation": {"macro_mae": 2}}
    record.update(trials[0], trials=trials, best_trial=0)
    _record_cost(record)
    assert record["stop_reason"] == "max_epochs" and record["still_improving"] is inconclusive
    assert len(_inconclusive_candidates([record], ["pypots-cli"], tmp_path / "run")) == inconclusive
    baseline = {"method": "persistence", "status": "evaluated", "validation": {"macro_mae": 1.5}}
    selection = {"candidates": [record], "baselines": [baseline], "selected_method": "persistence"}
    receipts = (selection, None, {"selection.json": "digest"})
    monkeypatch.setattr("ai4ts.evaluation.receipts.read_receipts", lambda run, **options: receipts)
    named = "DLinear/full (a tuning trial other than its best)" if inconclusive else "none"
    assert f"while still improving) — {named}." in render_report(tmp_path, validation_only=True)


def test_the_report_names_scores_that_a_simpler_rule_helped_to_make(tmp_path, monkeypatch):
    from pypots.cli.workflows.backtest_presentation import render_report

    def row(method, fallbacks):
        entities = {name: {"mae": 1.0, "rmse": 1.0, "scored_positions": 20} for name in "ab"}
        return {
            "method": method,
            "status": "evaluated",
            "validation": {"macro_mae": 1.0, "macro_rmse": 1.0, "per_entity": entities},
            "scored_fallback_count": fallbacks,
        }

    selection = {"selected_method": "theta", "baselines": [row("persistence", 0)]}
    monkeypatch.setattr(
        "ai4ts.evaluation.receipts.read_receipts",
        lambda run, **options: (selection, None, {"selection.json": "digest"}),
    )
    selection["candidates"] = [row("ets", 0), row("theta", 16)]
    assert "such as repeating the last season: `theta` (16 of 40)." in render_report(tmp_path, validation_only=True)
    selection["candidates"] = [row("theta", 0)]
    assert "simpler rule" not in render_report(tmp_path, validation_only=True)


def test_candidates_default_to_100_epochs_with_patience_10_unless_overridden(tmp_path):
    from pypots.forecasting.backtest.selection import _candidate_config

    properties = {"full": {"n_steps": 8, "n_features": 2, "n_pred_steps": 2, "n_pred_features": 1, "n_samples": 32}}
    config = _candidate_config("DLinear", "full", properties, [], "cpu")
    assert (config["training"]["epochs"], config["training"]["patience"]) == (100, 10)
    override = tmp_path / "DLinear.yaml"
    override.write_text("training:\n  epochs: 5\n")
    config = _candidate_config("DLinear", "full", properties, [override], "cpu")
    assert (config["training"]["epochs"], config["training"]["patience"]) == (5, 5)


def test_each_candidate_gets_a_fair_time_share(source_plan, tmp_path):
    source, plan_path, _ = source_plan
    output = tmp_path / "run"
    _invoke(_args(source, plan_path, output, "--budget_seconds", "600"))
    records = _read(output / "selection.json")["candidates"]
    # two candidates x two variants share the budget; the first gets a quarter of it
    assert records[0]["time_share_seconds"] == pytest.approx(150, rel=0.05)
    assert all(0 < row["time_share_seconds"] <= 600 for row in records)


def test_only_a_candidate_that_cannot_finish_one_epoch_is_over_budget():
    from pypots.forecasting.backtest.selection import _fit_candidate

    record = {"seconds_per_epoch": 5.0, "estimated_seconds": 500.0}
    _fit_candidate(
        record,
        "DLinear",
        {},
        (None, None),
        (None, None, None),
        None,
        "cpu",
        0,
        None,
        lambda: 4.0,
        None,
        "DLinear/full",
        None,
    )
    assert record["status"] == "over_budget"


def test_show_and_report_use_only_receipts(source_plan, tmp_path):
    import csv

    source, plan, _ = source_plan
    run = tmp_path / "run"
    _invoke(_args(source, plan, run))
    show = ["backtest", "show", "--run", str(run), "--section"]
    report = ["backtest", "report", "--run", str(run), "--output", str(tmp_path / "report.md")]
    manifest = (run / "manifest.json").read_bytes()
    inside = CliRunner().invoke(cli, [*report[:-1], str(run / "report.md")])
    assert inside.exit_code == 1 and "Set --output to a Markdown path outside --run" in inside.output
    selected = run / "selection.json"
    receipt = selected.read_bytes()
    selected.write_bytes(receipt + b" ")
    altered = CliRunner().invoke(cli, [*show, "validation"])
    assert altered.exit_code == 1 and "Restore the original selection.json listed in manifest.json" in altered.output
    selected.write_bytes(receipt)

    # The views work without the underlying data, even if an unreceipted test file is present.
    unavailable = source.with_suffix(".hidden")
    source.rename(unavailable)
    (run / "test.json").write_text("Unreceipted data must never be read")
    assert _invoke([*show, "summary", "--json"])["budget_used_seconds"] > 0
    validation = _invoke([*show, "validation", "--json"])["rows"]
    assert {row["method"] for row in validation[:2]} == {"persistence", "seasonal_naive"}
    assert [row["status"] for row in validation] == ["evaluated"] * 2 + ["trained"] * 4
    assert all(row["macro_rmse"] >= 0 for row in validation)
    costs = _invoke([*show, "cost", "--json"])["rows"]
    assert all(row["epochs"] == 1 and row["best_epoch"] == 1 for row in costs)
    for section in ("test", "entities"):
        assert _invoke([*show, section, "--json"])["stage"] == "selected"
    assert CliRunner().invoke(cli, report).exit_code == 0
    before_test = (tmp_path / "report.md").read_bytes()
    assert (run / "manifest.json").read_bytes() == manifest
    (run / "test.json").unlink()
    unavailable.rename(source)

    _invoke(_test_args(run))
    manifest = (run / "manifest.json").read_bytes()
    tested = _read(run / "test.json")
    source.rename(unavailable)
    view = _invoke([*show, "test", "--json"])
    assert view["rows"][0]["macro_rmse"] == tested["selected"]["metrics"]["macro_rmse"]
    assert {row["baseline"]: row["interval_95"] for row in view["comparisons"]} == {
        name: row["bootstrap"]["interval_95"] for name, row in tested["comparison"].items()
    }
    document = _invoke([*show, "entities", "--json"], response=True)
    entities = document["data"]
    (step,) = document["next_steps"]
    assert step["requires_approval"] is False and step["why"]
    assert step["argv"] == ["pypots-cli", *show, "entities", "--offset", "10", "--json"]
    completed = _invoke(step["argv"][1:], response=True)
    assert not completed["next_steps"]
    last = completed["data"]
    assert last["pages"][0]["next_offset"] is None
    assert 0 < len(entities["rows"]) < entities["pages"][0]["total"]
    with open(entities["artifacts"][-1]["path"]["path"], newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == entities["pages"][0]["total"]
    assert {r["entity"] for r in records} == {"a", "b"}
    pairs = [(r["method"], r["entity"]) for r in entities["rows"] + last["rows"]]
    assert len(set(pairs)) == len(records)
    assert pairs == [(r["method"], r["entity"]) for r in records]
    for section in ("summary", "validation", "cost", "test", "entities"):
        text = CliRunner().invoke(cli, [*show, section])
        assert text.exit_code == 0 and text.stdout.strip()
    assert CliRunner().invoke(cli, report).exit_code == 0
    generated = tmp_path / "report.md"
    original = generated.read_text()
    validation_only = [*report[:-1], str(tmp_path / "validation.md"), "--validation-only"]
    validation_output = CliRunner().invoke(cli, validation_only)
    assert validation_output.exit_code == 0, validation_output.output
    validation_report = tmp_path / "validation.md"
    assert validation_report.read_bytes() == before_test
    assert CliRunner().invoke(cli, [*validation_only, "--check"]).exit_code == 0
    validation_report.write_bytes(before_test + b"Edited.\n")
    mismatch_validation = CliRunner().invoke(cli, [*validation_only, "--check"])
    assert mismatch_validation.exit_code != 0 and "--validation-only" in mismatch_validation.output
    assert all(
        f"{name}` (SHA-256 `{digest}`)" in original
        for name, digest in _read(run / "manifest.json")["artifacts"].items()
        if name in {"selection.json", "test.json"}
    )
    assert "Inconclusive comparisons" in original
    assert CliRunner().invoke(cli, [*report, "--check"]).exit_code == 0
    generated.write_text(original.replace(str(view["rows"][0]["macro_rmse"]), "99999"))
    mismatch = CliRunner().invoke(cli, [*report, "--check"])
    assert mismatch.exit_code != 0 and "differs" in mismatch.output
    # The recovery command quotes paths for a shell, so a path with spaces stays one argument.
    rerun = f"pypots-cli backtest report --run {shlex.quote(str(run))} --output {shlex.quote(str(generated))}"
    assert rerun in mismatch.output
    assert (run / "manifest.json").read_bytes() == manifest
    assert _invoke(["backtest", "status", "--run", str(run), "--json"])["process"]["state"] == "finished"


def test_status_from_progress_and_run_lock(tmp_path, source_plan):
    from pypots.forecasting.backtest.artifacts import progress, run_lock, write_json

    source, plan, _ = source_plan
    tmp_path = tmp_path / "live"
    _invoke(_args(source, plan, tmp_path, "--baselines_only", candidates=None))
    (tmp_path / "manifest.json").unlink()
    state = _read(tmp_path / "run.json")
    state["identity"].update(budget_seconds=100, variants=["full"])
    state["candidates"] = {"DLinear": {}, "TEFN": {}}
    write_json(tmp_path / "run.json", state)
    with run_lock(tmp_path):
        progress(
            tmp_path,
            "completed",
            "DLinear/full",
            budget_seconds=100,
            budget_used_seconds=4,
            status="failed",
            message="bad shape",
        )
        progress(tmp_path, "epoch", "TEFN/full", budget_seconds=100, budget_used_seconds=7, epoch=3)
        args = ["backtest", "status", "--run", str(tmp_path), "--json"]
        running = _invoke(args)
        assert (running["process"]["state"], running["done"], running["remaining"]) == ("running", 1, 1)
        assert (running["current_candidate"], running["epoch"]) == ("TEFN/full", 3)
        assert running["budget_seconds"] == 100 and running["elapsed_seconds"] >= 7
        assert running["last_error"]["message"] == "bad shape"
        denied = CliRunner().invoke(cli, ["backtest", "test", "--run", str(tmp_path)])
        check = f"Check pypots-cli backtest status --run {shlex.quote(str(tmp_path))}"
        assert denied.exit_code == 1 and check in denied.output
    interrupted = _invoke(args)
    assert interrupted["process"]["state"] == "interrupted"
    assert interrupted["elapsed_seconds"] == 7
    assert interrupted["current_candidate"] == "TEFN/full"


def test_select_json_is_bounded_and_quiet(source_plan, tmp_path, monkeypatch):
    from pypots.forecasting.backtest import selection

    source, plan, _ = source_plan
    original = selection.select

    def noisy(**kwargs):
        print("training chatter")
        return original(**kwargs)

    monkeypatch.setattr(selection, "select", noisy)
    result = CliRunner().invoke(cli, _args(source, plan, tmp_path / "run", "--baselines_only", candidates=None))
    assert result.exit_code == 0 and "training chatter" in result.stderr
    assert len(result.stdout.encode()) <= 8192
    summary = load_child(result.stdout)["data"]
    assert summary["previews"][0]["total"] == 2
    assert summary["artifacts"][0]["path"]["path"].endswith("selection.json")


def test_test_and_verify_json_are_quiet(source_plan, tmp_path, monkeypatch):
    from pypots.forecasting.backtest import heldout, verification

    source, plan, _ = source_plan
    run = tmp_path / "run"
    _invoke(_args(source, plan, run, "--baselines_only", candidates=None))
    for command, module, name, args in (
        ("test", heldout, "test_run", _test_args(run)),
        ("verify", verification, "verify_run", ["backtest", "verify", "--run", str(run), "--json"]),
    ):
        original = getattr(module, name)

        def noisy(*args, original=original, label=command, **kwargs):
            print(f"{label} diagnostic")
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, noisy)
        result = CliRunner().invoke(cli, args)
        assert result.exit_code == 0, result.output
        assert f"{command} diagnostic" in result.stderr
        assert load_child(result.stdout)["data"]["stage"] == "tested"


def test_text_select_logs_epochs_and_names_next_command(source_plan, tmp_path):
    source, plan, _ = source_plan
    run = tmp_path / "run with spaces"
    args = _args(source, plan, run, max_epochs=4)
    args.remove("--json")
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert len(result.output.splitlines()) <= 30
    assert result.stdout.count("Evaluating DLinear/full") == 1
    assert "Epoch 001" not in result.output
    log = run / ".training.log"
    assert str(log) in result.stdout
    assert "Epoch 001" in log.read_text(encoding="utf-8")
    assert log.name not in _read(run / "manifest.json")["artifacts"]
    assert _invoke(["backtest", "verify", "--run", str(run), "--json"])["checks"][0]["state"] == "passed"
    scored = CliRunner().invoke(cli, ["backtest", "test", "--run", str(run), "--bootstrap", "3", "--block", "2"])
    assert scored.exit_code == 0, scored.output
    assert len(scored.output.splitlines()) <= 30
    assert f"pypots-cli backtest show --run '{run}' --section test" in scored.stdout


def test_failed_backtest_remedies(source_plan, tmp_path):
    source, plan, _ = source_plan
    run = tmp_path / "empty run"
    run.mkdir()
    runner = CliRunner()
    space = tmp_path / "space.json"
    space.write_text("{}")
    for args, remedy in (
        (["backtest", "show", "--run", str(run)], f"pypots-cli backtest status --run '{run}'"),
        (["backtest", "test", "--run", str(run)], f"pypots-cli backtest status --run '{run}'"),
        (_args(source, plan, run, "--estimate_only", "--resume"), "Drop --resume"),
        (_args(source, plan, run, "--search_space", str(space)), "Add --hpo_trials 10 or drop --search_space"),
    ):
        result = runner.invoke(cli, args)
        assert result.exit_code == (2 if "--estimate_only" in args and "--resume" in args else 1)
        assert remedy in result.output
        if "--estimate_only" in args and "--resume" in args:
            assert json.loads(result.stdout)["diagnostics"][0]["category"] == "USAGE"
            human = runner.invoke(cli, [arg for arg in args if arg != "--json"])
            assert human.exit_code == 2 and remedy in human.output


def test_a_plan_that_is_not_ready_is_reported_as_its_wrapper(source_plan, tmp_path):
    """AI4TS refuses a plan that is not ready; PyPOTS wraps that refusal instead of flattening it to INPUT."""
    source, _, plan = source_plan
    pending = tmp_path / "pending.json"
    pending.write_text(json.dumps({**plan, "status": "needs_clarification", "unresolved": ["Declare the horizon"]}))
    result = CliRunner().invoke(cli, _args(source, pending, tmp_path / "run"))
    refusal = json.loads(result.stdout)["diagnostics"][0]
    assert result.exit_code == 1 and (refusal["origin"], refusal["category"]) == ("pypots-cli", "STATE")
    assert "reason" not in refusal and refusal["cause"]["origin"] == "ai4ts-cli"
    assert refusal["cause"]["reason"] == "PLAN_NOT_READY"
    assert refusal["cause"]["details"]["texts"] == ["Declare the horizon"]
    from pathlib import Path

    import ai4ts

    from tests.cli.test_tsa_cli_reasons import assert_produced

    registry = json.loads((Path(ai4ts.__file__).parent / "reasons.json").read_text())
    assert_produced(json.loads(result.stdout), registry, "PLAN_NOT_READY", "bound_or_unknown", wrapped=True)

    unsupported = tmp_path / "unsupported.json"
    unsupported.write_text(json.dumps({**plan, "version": 99}))
    result = CliRunner().invoke(cli, _args(source, unsupported, tmp_path / "other"))
    refusal = json.loads(result.stdout)["diagnostics"][0]
    assert result.exit_code == 1 and refusal["category"] == "INPUT"
    assert refusal["cause"]["reason"] == "PLAN_KIND_MISMATCH"  # AI4TS states why the plan is not supported
    assert_produced(json.loads(result.stdout), registry, "PLAN_KIND_MISMATCH", "matching", wrapped=True)


def test_invalid_candidate_config_section_keeps_input_category(source_plan, tmp_path):
    from pypots.forecasting.backtest.configuration import validate_candidates
    from pypots.utils.tsa_cli_core import from_error

    source, plan, doc = source_plan
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "MixLinear.json").write_text('{"model": []}')
    with pytest.raises(TypeError) as raised:
        validate_candidates(source, doc, ["MixLinear"], configs=configs)
    assert from_error(raised.value, "pypots-cli")["category"] == "INPUT"
    for mode in ([], ["--json"]):
        args = _args(
            source,
            plan,
            tmp_path / ("machine" if mode else "human"),
            "--configs",
            str(configs),
            "--estimate_only",
            candidates="MixLinear",
        )
        reply = CliRunner().invoke(cli, [*[arg for arg in args if arg != "--json"], *mode])
        assert reply.exit_code == 0, reply.output
        assert "Set the model section of MixLinear.json to a mapping" in reply.output
        if mode:
            assert json.loads(reply.stdout)["data"]["candidates"][0]["status"] == "invalid_config"


@pytest.mark.parametrize("typed", [False, True])
def test_selected_candidate_failure_category(source_plan, tmp_path, monkeypatch, typed):
    from pypots.base import BaseNNModel
    from pypots.forecasting.backtest import heldout
    from pypots.forecasting.mixlinear import MixLinear
    from pypots.utils.refusals import classified

    def predict_trend(model, dataset):
        x = dataset["X"][..., :1]
        last = x[:, -1:, :]
        return {"forecasting": last + (last - x[:, -2:-1, :]) * np.arange(1, 3)[None, :, None]}

    source, plan, _ = source_plan
    frame = pd.read_csv(source)
    frame["y"] = frame.groupby("sensor").cumcount().astype(float)
    frame.to_csv(source, index=False)
    _plan(source, plan)
    monkeypatch.setattr(BaseNNModel, "_training_time_is_up", lambda self, started: True)
    monkeypatch.setattr(MixLinear, "predict", predict_trend)

    def fail(*args, **kwargs):
        if typed:
            raise classified(ValueError("Actual candidate input failure"), "INPUT")
        raise RuntimeError("Actual candidate internal failure")

    for mode in ([], ["--json"]):
        output = tmp_path / ("machine" if mode else "human")
        _invoke(_args(source, plan, output, "--input_variants", "targets", candidates="MixLinear"))
        assert _read(output / "selection.json")["selected_method"] == "MixLinear/targets_only"
        with monkeypatch.context() as patch:
            patch.setattr(heldout, "_candidate_forecast", fail)
            result = CliRunner().invoke(cli, ["backtest", "test", "--run", str(output), "--block", "2", *mode])
        assert result.exit_code == 1 and "Actual candidate" in result.output
        assert not (output / "test.json").exists()
        if mode:
            item = json.loads(result.stdout)["diagnostics"][0]
            assert item["category"] == ("INPUT" if typed else "INTERNAL")
            assert "fix" not in item and "reason" not in item


def test_verify_resealed_registry_keeps_recorded_state(source_plan, tmp_path):
    from pathlib import Path

    import ai4ts.refusals
    from ai4ts.evaluation.verification import verify_run
    from ai4ts.tsa_cli_core import from_error, load_registry

    from tests.cli.test_tsa_cli_reasons import assert_produced

    source, plan, _ = source_plan
    run = tmp_path / "recorded"
    _invoke(_args(source, plan, run, "--baselines_only", candidates=None))
    path = run / "val_registry.json"
    manifest = run / "manifest.json"
    document = _read(path)
    document["format_version"] = 999
    path.write_text(json.dumps(document))
    saved = _read(manifest)
    saved["artifacts"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(saved))
    before = path.read_bytes(), manifest.read_bytes()
    registry = load_registry(Path(ai4ts.refusals.__file__).with_name("reasons.json"))
    details = {"path": path.name, "field": "registry", "check": "format_version"}
    with pytest.raises(ValueError, match="Unsupported registry format: 999") as caught:
        verify_run(run)
    assert_produced(
        from_error(caught.value, "ai4ts-cli"), registry, "ANALYSIS_RECORD_INVALID", "restore", details=details
    )
    args = ["backtest", "verify", "--run", str(run)]
    for mode in ([], ["--json"]):
        reply = CliRunner().invoke(cli, [*args, *mode])
        assert reply.exit_code == 1, (reply.output, reply.exception)
        if mode:
            assert_produced(
                json.loads(reply.stdout), registry, "ANALYSIS_RECORD_INVALID", "restore", details=details, wrapped=True
            )
    assert before == (path.read_bytes(), manifest.read_bytes())


def test_test_rejects_resealed_invalid_task_state_before_access(source_plan, tmp_path):
    """A recorded task state is checked as a run record before test access is recorded."""
    from pathlib import Path

    import ai4ts.refusals
    from ai4ts.tsa_cli_core import load_registry

    from tests.cli.test_tsa_cli_reasons import assert_produced

    source, plan, _ = source_plan
    registry = load_registry(Path(ai4ts.refusals.__file__).with_name("reasons.json"))
    for mode, sealed in (([], True), (["--json"], True), (["--json"], False)):
        run = tmp_path / f"run-{bool(mode)}-{sealed}"
        _invoke(_args(source, plan, run, "--baselines_only", candidates=None))
        path, manifest = run / "task_state.json", run / "manifest.json"
        state = _read(path)
        state["categorical_encoding"] = {"invalid": {}}
        path.write_text(json.dumps(state))
        if sealed:
            saved = _read(manifest)
            saved["artifacts"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(saved))
        reply = CliRunner().invoke(
            cli, ["backtest", "test", "--run", str(run), "--bootstrap", "30", "--block", "2", *mode]
        )
        assert reply.exit_code == 1, (reply.output, reply.exception)
        assert not _read(manifest)["test_access"]
        if mode and sealed:
            details = {"path": path.name, "field": "task_state", "check": "encoding_targets"}
            assert_produced(
                json.loads(reply.stdout), registry, "ANALYSIS_RECORD_INVALID", "restore", details=details, wrapped=True
            )
        elif mode:
            details = {"check": "run_artifact", "path": path.name}
            assert_produced(
                json.loads(reply.stdout), registry, "ARTIFACT_DIGEST_MISMATCH", "recover", details=details, wrapped=True
            )


def test_select_keeps_the_confirmed_units_of_a_derived_source(tmp_path):
    """Units confirmed upstream reach training, validation and the saved task state of a selection."""
    from ai4ts.cli import cli as ai4ts_cli

    times = pd.date_range("2024-01-01", periods=100, freq="6h")
    frame = pd.concat(
        [
            pd.DataFrame({"sensor": name, "time": times, "y": base + np.arange(100) % 4})
            for name, base in (("a", 2), ("b", 20))
        ],
        ignore_index=True,
    )
    frame.to_csv(tmp_path / "source.csv", index=False)
    (tmp_path / "units.json").write_text(json.dumps({"y": "degC"}))
    roles = ["--sample-id", "sensor", "--timestamp", "time", "--features", "y"]
    for args in (
        ["data", "temporal", "plan", "--input", tmp_path / "source.csv", "--mode", "normalize", *roles, "--timezone",
         "UTC", "--units", tmp_path / "units.json", "--output", tmp_path / "tp"],
        ["data", "temporal", "run", "--input", tmp_path / "source.csv", "--plan", tmp_path / "tp" / "plan.json",
         "--output", tmp_path / "result"],
        ["data", "plan", "--result", tmp_path / "result", "--task", "forecasting", "--sample-id", "sensor",
         "--timestamp", "time", "--features", "y", "--target-features", "y", "--split-policy",
         "entity_chronological", "--window-size", "6", "--n-pred-steps", "2", "--output", tmp_path / "fp"],
    ):  # fmt: skip
        reply = CliRunner().invoke(ai4ts_cli, [*map(str, args), "--json"])
        assert reply.exit_code == 0, reply.output
    output = tmp_path / "run"
    _invoke(_args(tmp_path / "result" / "data.csv", tmp_path / "fp" / "plan.json", output, candidates="DLinear"))
    assert _read(output / "task_state.json")["feature_semantics"]["units"] == {"y": "degC"}
