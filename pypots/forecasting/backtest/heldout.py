"""Evaluate a frozen backtest selection on the held-out split."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from datetime import datetime, timezone

import numpy as np

from .artifacts import (
    TEST_ARTIFACTS,
    artifact_hashes,
    check_artifacts,
    read_json,
    read_run,
    run_lock,
    write_json,
    write_text,
)
from .candidates import build_candidate
from .data import model_data, prepare_test, raw_forecasts, validation_baselines
from .metrics import block_steps, test_report


def test_run(output, replicates, block, force, command):
    """Record access before preparing or predicting on the test split."""
    with run_lock(output):
        manifest, source, plan = read_run(output)
        access = manifest["test_access"]
        if access and not force:
            raise ValueError("Test was already accessed. Use --force_reevaluate to record a new attempt.")
        active = manifest["active_test"]
        recovering = active is not None and access[active]["status"] == "incomplete"
        check_artifacts(output, manifest, ignore=TEST_ARTIFACTS if recovering else ())
        selection = read_json(output / "selection.json")
        state = read_json(output / "task_state.json")
        bootstrap = {
            "replicates": replicates,
            "block": block,
            "block_origins": block_steps(plan, block),
            "seed": manifest["seed"],
        }
        attempt = {
            "status": "incomplete",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "force_reevaluate": force,
            "command": list(command),
            "selection_sha256": manifest["artifacts"]["selection.json"],
            "bootstrap": bootstrap,
        }
        manifest["active_test"] = len(access)
        access.append(attempt)
        manifest["commands"].append(list(command))
        write_json(output / "manifest.json", manifest)

        selected = selection["selected_method"]
        train_rows = plan["split"]["rows"]["train"]
        prepared, raw = prepare_test(source, plan, state)
        registry = prepared["registry"]
        frame, truth, mask, predictions, fallbacks = validation_baselines(
            raw, prepared, train_rows, selection["protocol"]["seasonal_period"]["steps"]
        )
        baselines = list(predictions)
        failures = {}
        selected_candidate = None
        for candidate in selection["candidates"]:
            if candidate["status"] != "trained":
                continue
            method = candidate["method"]
            if method == selected:
                selected_candidate = candidate
            try:
                prediction = _candidate_forecast(output, manifest["device"], candidate, prepared)
                if prediction.shape != truth.shape or not np.isfinite(prediction[mask]).all():
                    raise ValueError("Test forecasts must match target shape and be finite at every scorable position.")
            except Exception as error:
                if method == selected:
                    raise RuntimeError(f"Selected model {method} failed on test: {error}") from error
                failures[method] = {"status": "failed", "error_type": type(error).__name__, "message": str(error)}
            else:
                predictions[method] = prediction

        report = test_report(
            predictions,
            selected,
            baselines,
            raw,
            train_rows,
            truth,
            mask,
            registry,
            fallbacks,
            bootstrap,
            failures,
            selected_candidate,
        )
        for method, prediction in predictions.items():
            frame[method] = prediction.ravel()
        write_json(output / "test_registry.json", registry.to_dict())
        write_text(output / "test_forecasts.csv", frame.to_csv(index=False))
        write_json(output / "test.json", report)
        attempt.update(status="completed", completed_at=datetime.now(timezone.utc).isoformat())
        manifest["artifacts"] = artifact_hashes(output, ("manifest.json",))
        attempt["artifacts"] = {name: manifest["artifacts"][name] for name in TEST_ARTIFACTS}
        write_json(output / "manifest.json", manifest)
        return {
            "status": report["status"],
            "selected_method": selected,
            "metrics": {k: v for k, v in report["selected"]["metrics"].items() if isinstance(v, float)},
            "comparison": report["comparison"],
        }


def _candidate_forecast(output, device, candidate, prepared):
    dataset = model_data(prepared, candidate["variant"])
    model = build_candidate(
        candidate["model"],
        candidate["config"],
        dataset,
        device,
        candidate["seed"],
        candidate["max_epochs"],
    )
    checkpoint = output / "candidates" / candidate["method"] / "model.pypots"
    model.load(str(checkpoint))
    return raw_forecasts(model.predict({"X": dataset["X"]})["forecasting"], prepared)
