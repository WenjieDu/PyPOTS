"""Evaluate a frozen backtest selection on the held-out split."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from numbers import Integral
from pathlib import Path

from ai4ts.evaluation.bootstrap import bootstrap_settings
from ai4ts.evaluation.positions import forecast_bootstrap_grid, positions_from_registry, seasonal_period
from ai4ts.evaluation.receipts import (
    check_artifacts,
    complete_test,
    read_json,
    read_receipts,
    read_recorded_task_state,
    read_run,
    write_json,
)
from ai4ts.evaluation.scoring import block_steps, forecast_block, raw_forecasts, test_report
from ai4ts.evaluation.tables import prediction_table, write_tables

from pypots.utils.refusals import classified, refusal
from pypots.utils.tsa_cli_core import carries_contract, from_error

from .artifacts import run_lock
from .attempts import scoring_attempt
from .baselines import baseline_predictions
from .candidates import build_candidate
from .data import model_data, prepare_test
from .inputs import check_schedule


def validate_bootstrap(plan, *, replicates, block):
    """Check declared settings against an ingestion plan and return the moving block length in planned origins.

    A block is a positive origin count string or, for regular timestamps, a duration such as `"7d"`. Without one, the
    result is None, because the default rule needs the test span: see `plan_bootstrap`.
    """
    if isinstance(replicates, bool) or not isinstance(replicates, Integral) or replicates < 1:
        raise refusal(
            ValueError("Use --bootstrap with a positive number of replicates."),
            "BOOTSTRAP_DECLARATION_INVALID",
            variant="correct",
            details={"field": "replicates", "check": "positive_integer", "task": "forecasting"},
        )
    return None if block is None else block_steps(plan, block)


def plan_bootstrap(source, plan, *, replicates, block, period=None):
    """Return the settings the test will use, from the plan and the source's clock, without opening the held-out split.

    PERIOD is the seasonal period that `select` gets, by default the plan's. A test too short for an interval has
    `scheme` None and a `reason`.
    """
    validate_bootstrap(plan, replicates=replicates, block=block)
    _, span = forecast_bootstrap_grid(source, plan)
    length, rule = forecast_block(plan, block, span, seasonal_period(plan, period)["steps"])
    return bootstrap_settings(span, length, replicates, plan["parameters"]["seed"], rule=rule)


def test_run(
    output, replicates, block, command=(), *, predict_external=None, mode="first", reason=None, shared_blocks=True
):
    """Record access before preparing or predicting on the test split."""
    output = Path(output)
    with run_lock(output):
        manifest, source, plan = read_run(output)
        selection, _, _ = read_receipts(output, selection=True)
        candidates = [row for row in selection["candidates"] if row["status"] in ("trained", "evaluated")]
        if predict_external is None and any(row["status"] == "evaluated" for row in candidates):
            raise ValueError("This run has external candidates. Use its originating workflow to evaluate test.")
        # The frozen state is a digest-checked run record: check it before test access is recorded.
        check_artifacts(output, manifest)
        check_schedule(read_json(output / "run.json"), plan, selection, output=output)
        state = read_recorded_task_state(output / "task_state.json", "forecasting")
        if block is None and not shared_blocks:
            block = "7d"  # the legacy entity-specific draw keeps its earlier default
        bootstrap = {
            "replicates": replicates,
            "block": block,
            "block_origins": validate_bootstrap(plan, replicates=replicates, block=block),
            "seed": manifest["seed"],
        }
        grid = None
        if shared_blocks:
            grid = forecast_bootstrap_grid(source, plan)
            # Decided before test access, from the plan, the test span and the frozen seasonal period.
            length, rule = forecast_block(plan, block, grid[1], selection["protocol"]["seasonal_period"]["steps"])
            bootstrap["block_origins"] = length
            bootstrap.update(bootstrap_settings(grid[1], length, replicates, manifest["seed"], rule=rule))
        with scoring_attempt(output, bootstrap, command, mode=mode, reason=reason) as (attempt, artifacts):
            selected = selection["selected_method"]
            train_rows = plan["split"]["rows"]["train"]
            prepared, raw = prepare_test(source, plan, state)
            registry = prepared["registry"]
            positions = positions_from_registry(raw, plan, "test", registry)
            tables = baseline_predictions(raw, positions, train_rows, selection["protocol"]["seasonal_period"]["steps"])
            baselines = list(tables)
            failures = {}
            selected_candidate = None
            for candidate in candidates:
                method = candidate["method"]
                if method == selected:
                    selected_candidate = candidate
                try:
                    if candidate["status"] == "trained":
                        table = _candidate_forecast(output, manifest["device"], candidate, prepared, positions)
                    else:
                        table = predict_external(candidate, raw, train_rows, positions)
                except Exception as error:
                    if method == selected:
                        failure = classified(
                            RuntimeError(f"Selected model {method} failed on test: {error}"), "INTERNAL"
                        )
                        if carries_contract(error):
                            cause = from_error(error, "pypots-cli")
                            if cause["category"] != "USAGE":
                                failure.diagnostic = cause
                                failure.category = cause["category"]
                        raise failure from error
                    failures[method] = {"status": "failed", "error_type": type(error).__name__, "message": str(error)}
                else:
                    tables[method] = table

            report = test_report(
                tables,
                selected,
                baselines,
                raw,
                train_rows,
                positions,
                bootstrap,
                failures,
                selected_candidate,
                grid=grid,
            )
            write_json(artifacts / "test_registry.json", registry.to_dict())
            protocol_receipt = write_tables(artifacts / "test_forecasts.csv", positions, tables)
            write_json(artifacts / "test.json", report)
            complete_test(output, attempt, protocol_receipt)
            return {
                "status": report["status"],
                "test_path": str((artifacts / "test.json").resolve()),
                "selected_method": selected,
                "metrics": {k: v for k, v in report["selected"]["metrics"].items() if isinstance(v, float)},
                "comparison": report["comparison"],
            }


def _candidate_forecast(output, device, candidate, prepared, positions):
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
    forecast = model.predict({"X": dataset["X"]})["forecasting"]
    return prediction_table(positions, raw_forecasts(forecast, prepared))
