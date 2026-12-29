"""Config-aware model inputs and planned selection arms."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json

import numpy as np
import pandas as pd
import pytest
from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan

from pypots.forecasting import backtest


@pytest.mark.parametrize(
    "name,options,mode,conditioning",
    [
        ("Transformer", {}, "joint", True),
        ("MICN", {}, "joint", True),
        ("DLinear", {}, "joint", False),
        ("ModernTCN", {}, "ignored", True),
        ("ModernTCN", {"apply_nonstationary_norm": True}, "normalization_only", True),
        ("TimesNet", {}, "ignored", True),
        ("TimesNet", {"apply_nonstationary_norm": True}, "normalization_only", True),
        ("TimeMixer", {"channel_independence": False}, "ignored", True),
        ("TimeMixer", {"use_norm": None, "apply_nonstationary_norm": True}, "normalization_only", False),
        ("TimeMixer", {"use_norm": True, "apply_nonstationary_norm": False}, "normalization_only", False),
        ("TimeMixerPP", {"channel_mixing": False}, "ignored", False),
        (
            "TimeMixerPP",
            {"channel_independence": False, "channel_mixing": False, "use_norm": True},
            "normalization_only",
            True,
        ),
    ],
)
def test_resolved_input_modes(name, options, mode, conditioning):
    config = {"model": {"name": name, **options}}
    resolved = backtest.resolve_forecast_inputs(name, config)
    assert resolved["eligible"] and resolved["reason"] and resolved["branch"]
    assert resolved["input_missingness"] == mode
    assert resolved["conditions_targets"] is conditioning
    assert not backtest.resolve_forecast_inputs(name, config, "targets_only")["conditions_targets"]


@pytest.mark.parametrize("name", ["CSDI", "LIFTS", "TSICL", "BTTF", "GPT4TS", "TimeLLM", "absent"])
def test_fail_closed(name):
    result = backtest.resolve_forecast_inputs(name, {"model": {}})
    assert result["input_missingness"] == "unqualified"
    assert not result["eligible"]


def test_input_variants():
    from pypots.forecasting.backtest.configuration import candidate_variants

    plan = {"preview": {"train": {"X_shape": [2, 4, 2]}}, "parameters": {"targets": ["y"]}}
    assert candidate_variants(plan, "targets") == ["targets_only"]
    assert candidate_variants(plan, "full") == ["full"]
    assert candidate_variants(plan, "both") == ["full", "targets_only"]


def test_effective_config_not_truthiness():
    for params in ({"apply_nonstationary_norm": "true"}, {"n_features": 2, "n_pred_features": 3}):
        assert not backtest.resolve_forecast_inputs("ModernTCN", {"model": params})["eligible"]
    for params in ({"use_norm": "true"}, {"use_norm": False, "apply_nonstationary_norm": True}):
        assert not backtest.resolve_forecast_inputs("TimeMixer", {"model": params})["eligible"]
    assert not backtest.resolve_forecast_inputs("ModernTCN", {"model": {"num_blocks": [0]}})["conditions_targets"]
    assert (
        backtest.resolve_forecast_inputs(
            "ModernTCN", {"model": {"apply_nonstationary_norm": True}, "training": {"apply_nonstationary_norm": False}}
        )["input_missingness"]
        == "ignored"
    )


@pytest.fixture
def known(tmp_path):
    source = tmp_path / "history.csv"
    frame = pd.DataFrame(
        {"time": pd.date_range("2024-01-01", periods=200, freq="h"), "y": np.arange(200), "k": np.arange(200) + 1}
    )
    frame.loc[::5, "k"] = np.nan
    frame.to_csv(source, index=False)
    path = tmp_path / "plan.json"
    plan = create_ingestion_plan(
        source,
        task="forecasting",
        roles={"sample_id_col": None, "timestamp_col": "time", "label_col": None, "feature_cols": ["y", "k"]},
        split_policy="chronological",
        window_size=8,
        horizon=2,
        targets=["y"],
        missing_rate=0.4,
        timezone="UTC",
        covariates={
            "k": {
                "role": "known",
                "kind": "numeric",
                "evidence": {"origin": "user-confirmed", "reference": "Scheduled input"},
            }
        },
    )
    assert plan["status"] == "ready", plan
    path.write_text(json.dumps(plan))
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "ModernTCN.full.json").write_text(json.dumps({"model": {"apply_nonstationary_norm": True}}))
    return {
        "source": source,
        "plan_path": path,
        "configs": configs,
        "candidates": "DLinear,ModernTCN",
        "period": None,
        "input_variants": "scheduled",
        "budget_seconds": 1800,
        "max_epochs": 1,
        "device": "cpu",
        "seed": 2024,
        "resume": False,
        "command": ["backtest", "select"],
    }


def _read(path):
    return json.loads(path.read_text())


def _check_modern_tcn_path(config, monkeypatch):
    from pypots.forecasting.backtest.candidates import build_candidate
    from pypots.forecasting.moderntcn import core

    # Three samples have the same target history. In the last two, an aligned
    # lead is either an observed zero or missing (zero storage, different mask).
    history = np.tile(np.arange(16, dtype=np.float32).reshape(1, 8, 2), (3, 1, 1))
    history[1, -2, 1] = 0
    history[2, -2, 1] = np.nan
    model = build_candidate("ModernTCN", config, {"X": history, "X_pred": np.zeros((3, 2, 1))}, "cpu", 2024, 1)
    seen = []
    normalize = core.nonstationary_norm

    def capture(values, mask):
        seen.append((values[:, -2, 1].tolist(), mask[:, -2, 1].tolist()))
        return normalize(values, mask)

    with monkeypatch.context() as patch:
        patch.setattr(core, "nonstationary_norm", capture)
        predictions = model.predict({"X": history})["forecasting"]
    assert seen == [([13, 0, 0], [1, 1, 0])]
    assert np.isfinite(predictions).all()
    assert not np.allclose(predictions[0], predictions[1])
    assert not np.allclose(predictions[1], predictions[2])


def test_schedule_leaves_out_inputs_that_cannot_act():
    schedule = backtest.forecast_variant_schedule(["MixLinear", "FiLM", "TimesNet"])
    assert schedule == {"MixLinear": ["targets_only"], "FiLM": ["targets_only"], "TimesNet": ["full", "targets_only"]}


def test_schedule_across_apis(known, tmp_path, monkeypatch):
    from pypots.forecasting.backtest.inputs import check_estimate_schedule
    from pypots.forecasting.backtest.status import run_status

    names = known["candidates"].split(",")
    schedule = backtest.forecast_variant_schedule(names)
    assert schedule == {"DLinear": ["targets_only"], "ModernTCN": ["full"]}
    plan = _read(known["plan_path"])
    backtest.validate_candidates(known["source"], plan, names, configs=known["configs"], variant_schedule=schedule)
    output = tmp_path / "run"
    estimate = backtest.select(**known, output=output, estimate_only=True)
    assert estimate["variant_schedule"] == schedule
    check_estimate_schedule(estimate)
    with pytest.raises(ValueError):
        check_estimate_schedule({**estimate, "candidates": estimate["candidates"][::-1]})
    assert [row["method"] for row in estimate["candidates"]] == ["DLinear/targets_only", "ModernTCN/full"]
    assert all(row["seconds_per_epoch"] > 0 for row in estimate["candidates"])
    backtest.select(**known, output=output, variant_schedule=schedule)
    identity = _read(output / "run.json")["identity"]
    selection = _read(output / "selection.json")
    for value in (identity, selection["protocol"], estimate):
        assert value["variant_schedule_version"] == 1 and value["variant_schedule"] == schedule
    assert all(r["stop_reason"] == "max_epochs" for r in selection["candidates"]), selection["candidates"]
    _check_modern_tcn_path(selection["candidates"][1]["config"], monkeypatch)
    assert run_status(output)["remaining"] == 0
    assert backtest.verify_run(str(output))["test"] is False
    backtest.select(**{**known, "resume": True}, output=output)
    assert run_status(output)["done"] == 2
    with pytest.raises(ValueError):
        backtest.select(**{**known, "resume": True, "input_variants": "both"}, output=output)
    with pytest.raises(ValueError):
        backtest.select(**known, output=tmp_path / "bad", variant_schedule={**schedule, "DLinear": ["full"]})
    (known["configs"] / "ModernTCN.full.json").write_text('{"model": {"apply_nonstationary_norm": false}}')
    with pytest.raises(ValueError, match="apply_nonstationary_norm"):
        backtest.select(**known, output=tmp_path / "invalid")
    registry = _read(output / "val_registry.json")
    state = _read(output / "task_state.json")
    coverage = backtest.validation_lead_coverage(known["source"], plan, state, registry)
    rows = [i for entry in registry["entries"] for i in entry["target_row_indices"]]
    assert coverage == {
        "windows": len(rows) // 2,
        "columns": {"k": {"missing": sum(i % 5 == 0 for i in rows), "total": len(rows)}},
    }
    registry["entries"].reverse()
    with pytest.raises(ValueError):
        backtest.validation_lead_coverage(known["source"], plan, state, registry)


@pytest.mark.parametrize("transport", ["in-process", "subprocess", "compact"])
def test_cli_trace_and_configuration_failures(known, tmp_path, monkeypatch, transport):
    import hashlib
    import subprocess
    import sys
    from functools import partial

    from click.testing import CliRunner
    from tsa_cli_matrix import witness

    from pypots.cli.pypots_cli import cli
    from pypots.utils import tsa_cli_core as core

    monkeypatch.chdir(tmp_path)
    if transport == "compact":
        monkeypatch.setattr(core, "render", partial(core.render, bound=128))
    output = tmp_path / "trace"
    args = [
        "backtest",
        "select",
        "--input",
        str(known["source"]),
        "--plan",
        str(known["plan_path"]),
        "--candidates",
        known["candidates"],
        "--input_variants",
        "scheduled",
        "--max_epochs",
        "1",
        "--output_dir",
        str(output),
        "--json",
    ]

    def invoke(label, *options, error=False):
        with witness(label, transport):
            if transport == "subprocess":
                result = subprocess.run(
                    [sys.executable, "-c", "from pypots.cli.pypots_cli import main; main()", *args, *options],
                    check=False,
                    capture_output=True,
                    timeout=600,
                )
                raw, status = result.stdout, result.returncode
            else:
                result = CliRunner().invoke(cli, [*args, *options])
                raw, status = result.stdout_bytes, result.exit_code
        document = core.load_child(raw)
        assert document["command"] == "backtest select" and document["payloads"] == 1
        assert status == int(error) and document["status"] == ("error" if error else "ok"), document
        if transport == "compact":
            assert not json.loads(raw)["complete"] and not json.loads(raw)["data"]
        return document

    off = tmp_path / "off"
    off.mkdir()
    (off / "ModernTCN.full.json").write_text('{"model": {"apply_nonstationary_norm": false}}')
    refused = invoke("E1-scheduled-config", "--configs", str(off), error=True)
    assert refused["diagnostics"][0]["reason"] == "CONFIGURATION_INVALID"
    assert not (output / "run.json").exists()
    configs = ["--configs", str(known["configs"])]
    estimate = invoke("scheduled-estimated", *configs, "--estimate_only")["data"]
    methods = ["DLinear/targets_only", "ModernTCN/full"]
    assert estimate["stage"] == "estimated" and [r["method"] for r in estimate["candidates"]] == methods
    selected = invoke("scheduled-selected", *configs)["data"]
    assert selected["stage"] == "selected"
    assert [r["method"] for r in selected["validation"] if "/" in r["method"]] == methods
    receipt = _read(output / "selection.json")
    assert all(r["status"] == "trained" for r in receipt["candidates"])
    assert receipt["selected_method"] == selected["selected_method"]
    assert (
        _read(output / "manifest.json")["artifacts"]["selection.json"]
        == hashlib.sha256((output / "selection.json").read_bytes()).hexdigest()
    )


def test_schedule_rejects_resealed_inconsistency(known, tmp_path):
    import hashlib

    from pypots.forecasting.backtest.inputs import check_schedule

    output = tmp_path / "receipt"
    plan = _read(known["plan_path"])
    backtest.select(**{**known, "budget_seconds": 1e-8}, output=output)
    state = _read(output / "run.json")
    receipt = _read(output / "selection.json")
    for value in (["DLinear", []], ["DLinear", "DLinear", "ModernTCN"], ["DLinear"]):
        broken = {**state, "identity": {**state["identity"], "candidate_order": value}}
        with pytest.raises(ValueError, match="schedule|variant"):
            check_schedule(broken, plan, receipt)
    for key, value in (
        ("variant_schedule_version", True),
        ("variant_schedule", {"DLinear": ["full"], "ModernTCN": ["full"]}),
        ("candidate_order", ["ModernTCN", "DLinear"]),
    ):
        broken = {**receipt, "protocol": {**receipt["protocol"], key: value}}
        with pytest.raises(ValueError):
            check_schedule(state, plan, broken)
    manifest = _read(output / "manifest.json")
    for change in ("option", "slot", "record"):
        modified = _read(output / "selection.json") if change == "option" else json.loads(json.dumps(receipt))
        if change == "option":
            modified["candidates"][1]["config"]["model"]["apply_nonstationary_norm"] = False
        elif change == "slot":
            modified["candidates"][0]["variant"] = "full"
        else:
            modified["candidates"][1]["time_share_seconds"] += 1
        selection = output / "selection.json"
        selection.write_text(json.dumps(modified))
        manifest["artifacts"]["selection.json"] = hashlib.sha256(selection.read_bytes()).hexdigest()
        (output / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(ValueError):
            backtest.verify_run(output)
    assert not _read(output / "manifest.json")["test_access"]
