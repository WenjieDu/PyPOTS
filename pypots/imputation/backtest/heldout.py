"""Score the frozen imputation candidates on a held-out mask."""

# License: BSD-3-Clause

from pathlib import Path

from ai4ts.data_protocols.preparation.scaling import state_sha256, transform_values
from ai4ts.evaluation.imputation import prepare_training
from ai4ts.evaluation.imputation_bootstrap import paired_intervals, plan_bootstrap
from ai4ts.evaluation.receipts import (
    complete_test,
    read_json,
    read_receipts,
    read_run,
    write_json,
)
from ai4ts.evaluation.tables import write_tables

from pypots.utils.refusals import refusal

from ...forecasting.backtest.artifacts import run_lock
from ...forecasting.backtest.attempts import scoring_attempt
from .candidate_evaluation import _evaluated, _measure_external
from .candidates import BASELINES, build_model, model_class, window_table
from .holdout import evaluation_inputs


def score_heldout(output, *, external, command, mode, reason, baseline_tables):
    """Score the frozen validation candidates on their held-out mask."""
    output = Path(output)
    external = external or {}
    with run_lock(output):
        _, source, plan = read_run(output)
        selection, _, _ = read_receipts(output, selection=True)
        state = read_json(output / "run.json")
        identity = state["identity"]
        for setting, default in (("context", "retrospective"), ("delay", 0)):
            if state["holdout"].get(setting, default) != selection["holdout"].get(setting, default):
                raise refusal(
                    ValueError("Test requires the context and delay recorded during selection."),
                    "TEST_SETTINGS_MISMATCH",
                    variant="recover",
                    details={"field": setting},
                )
        if identity["external"] != {name: adapter.metadata for name, adapter in external.items()}:
            raise refusal(
                ValueError("Test requires the same fitted candidates and versions used in selection."),
                "TEST_SETTINGS_MISMATCH",
                variant="recover",
                details={"field": "external"},
            )
        bootstrap, grid = state.get("bootstrap"), None
        if bootstrap != selection.get("bootstrap"):
            raise refusal(
                ValueError("Test requires the bootstrap settings recorded during selection."),
                "TEST_SETTINGS_MISMATCH",
                variant="recover",
                details={"field": "bootstrap"},
            )
        if bootstrap is not None:
            expected, grid = plan_bootstrap(
                source, plan, replicates=bootstrap["replicates"], block=bootstrap["block"], seed=identity["seed"]
            )
            if expected != bootstrap:
                raise refusal(
                    ValueError("Imputation bootstrap settings differ from the bound plan."),
                    "TEST_SETTINGS_MISMATCH",
                    variant="recover",
                    details={"field": "bootstrap_plan"},
                )
        with scoring_attempt(output, bootstrap, command, mode=mode, reason=reason) as (attempt, artifacts):
            train, scaler = prepare_training(source, plan)
            if state_sha256(scaler) != selection["scaler_sha256"]:
                raise refusal(
                    ValueError("Training scaler differs from the selected run."),
                    "PREDICTION_BINDING_MISMATCH",
                    variant="recover",
                    details={"field": "scaler"},
                )
            positions, masked, causal_check = evaluation_inputs(source, plan, "test", train, state["holdout"])
            inputs = transform_values(masked.values, scaler)
            tables = baseline_tables(inputs, positions, scaler)
            rows = []
            selected = selection["selected_method"]
            for record in selection["candidates"]:
                if record["status"] != "evaluated":
                    continue
                name, kind = record["method"], record["kind"]
                entry = {
                    key: value for key, value in record.items() if key not in ("score", "config", "elapsed_seconds")
                }
                try:
                    if kind == "trained":
                        model = build_model(model_class(name), record["config"], identity["device"], identity["seed"])
                        model.load(str(output / "candidates" / name / "model.pypots"))
                        tables[name] = window_table(model, inputs, positions, scaler)
                    if kind == "fitted":
                        row, tables[name] = _measure_external(name, external[name], train, masked, positions, scaler)
                    else:
                        row = _evaluated(entry, tables[name], positions, scaler)
                    rows.append(row)
                except Exception as error:
                    if name == selected or name in BASELINES:
                        raise
                    tables.pop(name, None)
                    rows.append({**entry, "status": "failed", "message": f"{type(error).__name__}: {error}"})
            result = {
                "status": "tested",
                "selected_method": selected,
                "holdout": positions.settings,
                "counts": positions.counts,
                "candidates": rows,
            }
            if bootstrap is not None:
                result["bootstrap"] = bootstrap
                result["comparison"] = paired_intervals(tables, selected, positions, scaler, bootstrap, grid)
            receipt = write_tables(artifacts / "test_imputations.csv", positions, tables)
            if positions.settings["pattern"] == "natural":
                receipt["holdout"] = positions.settings
            if causal_check is not None:
                receipt["causal_check"] = causal_check
            write_json(artifacts / "test.json", result)
            complete_test(output, attempt, receipt)
            return {**result, "test_path": str((artifacts / "test.json").resolve())}
