"""Verify source-bound artifacts and independently recompute reported forecast scores."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import numpy as np
import pandas as pd
from ai4ts.data_protocols.ingestion import registry_mapping_sha256
from ai4ts.data_protocols.registry import WindowRegistry

from .artifacts import check_artifacts, read_json, read_run, run_lock
from .data import fallback_counts, read_forecast_source, validation_baselines, validation_metrics
from .metrics import block_steps, test_report


def _compare(actual, expected, path):
    if isinstance(expected, dict) and isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Metric fields mismatch at {path}.")
        for key, value in expected.items():
            _compare(actual[key], value, f"{path}.{key}")
    elif actual != expected:
        raise ValueError(f"Metric mismatch at {path}: recorded {actual!r}, recomputed {expected!r}.")


def _forecasts(output, plan, role, raw, period, methods):
    registry = WindowRegistry.from_dict(read_json(output / f"{role}_registry.json"))
    if (
        registry.split_info.get("role") != role
        or registry.target_features != plan["parameters"]["targets"]
        or registry_mapping_sha256(registry) != plan["preview"][role]["mapping_sha256"]
    ):
        raise ValueError(f"{role}_registry.json does not match the plan's forecast window mapping.")
    expected, truth, mask, baselines, fallbacks = validation_baselines(
        raw, {"registry": registry}, plan["split"]["rows"]["train"], period
    )
    text_fields = ("entity", "origin_time", "target_time", "target")
    path = output / f"{role}_forecasts.csv"
    table = pd.read_csv(
        path,
        dtype=dict.fromkeys(text_fields, str),
        keep_default_na=False,
        na_values={column: [""] for column in ["truth", *methods]},
        float_precision="round_trip",
    )
    if set(table) != set(expected) | set(methods) or len(table) != len(expected):
        raise ValueError(f"Forecast columns or row count mismatch in {path.name}.")
    for column in expected:
        if column in text_fields:
            valid = np.array_equal(table[column], expected[column].fillna("").astype(str))
        else:
            valid = np.array_equal(
                table[column].to_numpy(dtype=float), expected[column].to_numpy(dtype=float), equal_nan=True
            )
        if not valid:
            raise ValueError(f"Source alignment or truth mismatch in {path.name} column {column}.")
    predictions = {name: table[name].to_numpy(dtype=float).reshape(truth.shape) for name in methods}
    for name, values in baselines.items():
        if not np.array_equal(predictions[name], values, equal_nan=True):
            raise ValueError(f"Baseline forecast mismatch in {path.name} column {name}.")
    return predictions, baselines, truth, mask, registry, fallbacks


def verify_run(output):
    """Verify saved raw forecasts without loading the training scaler or model checkpoints."""
    with run_lock(output):
        manifest, source, plan = read_run(output)
        active = manifest["active_test"]
        attempt = manifest["test_access"][active] if active is not None else None
        if attempt is not None and attempt["status"] != "completed":
            raise ValueError("Test access is incomplete. Use backtest test --force_reevaluate to record a new attempt.")
        check_artifacts(output, manifest)
        selection = read_json(output / "selection.json")
        period = selection["protocol"]["seasonal_period"]["steps"]
        baselines = selection["baselines"]
        trained = [row for row in selection["candidates"] if row["status"] == "trained"]
        rows = [*baselines, *trained]
        trials = [
            (row, trial)
            for row in selection["candidates"]
            for trial in row.get("trials", [])
            if trial["status"] == "trained"
        ]
        methods = [row["method"] for row in rows] + [trial["forecast_column"] for _, trial in trials]
        raw = read_forecast_source(source, plan, "test" if attempt else "val")
        predictions, references, truth, mask, registry, fallbacks = _forecasts(
            output, plan, "val", raw, period, methods
        )
        for row in rows:
            name = row["method"]
            _compare(
                row["validation"],
                validation_metrics(predictions[name], truth, mask, registry, rmse="macro_rmse" in row["validation"]),
                f"{name}.validation",
            )
            if name in references:
                for key, value in fallback_counts(name, fallbacks, mask).items():
                    _compare(row.get(key), value, f"{name}.{key}")
        for row, trial in trials:
            name = trial["forecast_column"]
            _compare(
                trial["validation"],
                validation_metrics(predictions[name], truth, mask, registry, rmse="macro_rmse" in trial["validation"]),
                f"{row['method']}.trial[{trial['number']}].validation",
            )
        for row in trained:
            if "trials" not in row:
                continue
            best = min(
                (trial for trial in row["trials"] if trial["status"] == "trained"),
                key=lambda trial: trial["validation"]["macro_mae"],
            )
            _compare(row["best_trial"], best["number"], f"{row['method']}.best_trial")
            if not np.array_equal(predictions[row["method"]], predictions[best["forecast_column"]], equal_nan=True):
                raise ValueError(f"Best trial forecasts differ from selected candidate {row['method']}.")
        winner = min(rows, key=lambda row: (row["validation"]["macro_mae"], row["n_parameters"]))
        _compare(selection["selected_method"], winner["method"], "selection.selected_method")
        _compare(
            selection["status"], "baseline_selected" if winner in baselines else "model_selected", "selection.status"
        )

        if attempt is not None:
            if attempt["selection_sha256"] != manifest["artifacts"]["selection.json"]:
                raise ValueError("The test receipt references a different frozen selection.")
            report = read_json(output / "test.json")
            failures = {
                name: row for name, row in report["non_selected_candidates"].items() if row.get("status") == "failed"
            }
            non_selected = {row["method"] for row in trained} - {winner["method"]}
            if not failures.keys() <= non_selected or any(
                set(row) != {"status", "error_type", "message"}
                or not all(isinstance(row[key], str) for key in ("error_type", "message"))
                for row in failures.values()
            ):
                raise ValueError("Unexpected test failure record for a non-selected candidate.")
            methods = [row["method"] for row in rows if row["method"] not in failures]
            values, references, truth, mask, registry, fallbacks = _forecasts(
                output, plan, "test", raw, period, methods
            )
            bootstrap = attempt["bootstrap"]
            _compare(bootstrap["block_origins"], block_steps(plan, bootstrap["block"]), "test.bootstrap.block_origins")
            _compare(bootstrap["seed"], manifest["seed"], "test.bootstrap.seed")
            _compare(
                report,
                test_report(
                    values,
                    winner["method"],
                    list(references),
                    raw,
                    plan["split"]["rows"]["train"],
                    truth,
                    mask,
                    registry,
                    fallbacks,
                    bootstrap,
                    failures,
                    winner,
                ),
                "test",
            )
            for name, digest in attempt["artifacts"].items():
                if digest != manifest["artifacts"].get(name):
                    raise ValueError(f"Test receipt hash mismatch for {name}.")
        return {"status": "verified", "artifacts": len(manifest["artifacts"]), "test": attempt is not None}
