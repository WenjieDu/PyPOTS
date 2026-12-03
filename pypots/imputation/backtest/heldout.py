"""Score the frozen imputation candidates on a held-out mask."""

# License: BSD-3-Clause

from pathlib import Path

from ai4ts.data_protocols.preparation.scaling import state_sha256, transform_values
from ai4ts.evaluation.imputation import prepare_training
from ai4ts.evaluation.receipts import (
    IMPUTATION_TEST_ARTIFACTS,
    complete_test,
    read_json,
    read_receipts,
    read_run,
    write_json,
)
from ai4ts.evaluation.tables import write_tables

from ...forecasting.backtest.artifacts import run_lock
from ...forecasting.backtest.attempts import scoring_attempt
from .candidate_evaluation import _evaluated, _measure_external
from .candidates import BASELINES, build_model, model_class, window_table
from .holdout import build_positions


def score_heldout(output, *, external, force, command, rescore, reason, baseline_tables):
    """Score the frozen validation candidates on their held-out mask."""
    output = Path(output)
    external = external or {}
    with run_lock(output):
        manifest, source, plan = read_run(output)
        selection, _, _ = read_receipts(output, selection=True)
        state = read_json(output / "run.json")
        identity = state["identity"]
        if identity["external"] != {name: adapter.metadata for name, adapter in external.items()}:
            raise ValueError("Test requires the same fitted candidates and versions used in selection.")
        with scoring_attempt(
            output,
            manifest,
            None,
            command,
            rescore=rescore or force,
            reason=reason,
            test_artifacts=IMPUTATION_TEST_ARTIFACTS,
        ) as manifest:
            train, scaler = prepare_training(source, plan)
            if state_sha256(scaler) != selection["scaler_sha256"]:
                raise ValueError("Training scaler differs from the selected run.")
            positions, masked = build_positions(source, plan, "test", train=train, **state["holdout"])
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
            receipt = write_tables(output / "test_imputations.csv", positions, tables)
            if positions.settings["pattern"] == "natural":
                receipt["holdout"] = positions.settings
            write_json(output / "test.json", result)
            complete_test(output, manifest, receipt, protocol="imputation", test_artifacts=IMPUTATION_TEST_ARTIFACTS)
            return result
