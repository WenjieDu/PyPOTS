"""Score frozen point detectors on held-out observations."""

# License: BSD-3-Clause

from pathlib import Path

from ai4ts.evaluation.anomaly import build_positions
from ai4ts.evaluation.anomaly_bootstrap import interval_evidence
from ai4ts.evaluation.receipts import complete_test, read_json, read_receipts, read_run, write_json
from ai4ts.evaluation.tables import write_tables

from pypots.utils.refusals import refusal

from ...forecasting.backtest.artifacts import run_lock, versions
from ...forecasting.backtest.attempts import scoring_attempt
from .candidates import _identity, _run_one


def test_run(output, *, external=None, command=(), mode="first", reason=None):
    """Open the held-out role once and score the frozen validation candidates."""
    output = Path(output)
    external = external or {}
    with run_lock(output):
        _, source, plan = read_run(output)
        selection, _, _ = read_receipts(output, selection=True)
        state = read_json(output / "run.json")
        identity = state["identity"]
        if state["mode"] == "unlabelled":
            raise refusal(
                ValueError("There is no test access or accuracy without labels."),
                "TEST_LABELS_MISSING",
                variant="choice",
                details={"mode": "unlabelled"},
            )
        if identity["external"] != _identity(external):
            raise refusal(
                ValueError("Test requires the same candidate versions and settings as validation."),
                "TEST_SETTINGS_MISMATCH",
                variant="recover",
                details={"field": "external"},
            )
        if identity["versions"] != versions():
            raise refusal(
                ValueError("Test requires the same candidate versions and settings as validation."),
                "TEST_RUNTIME_MISMATCH",
                variant="matching",
                details={"dependency": "runtime"},
            )
        bootstrap = state.get("bootstrap")
        if bootstrap != selection.get("bootstrap"):
            raise refusal(
                ValueError("Test requires the bootstrap settings recorded during selection."),
                "TEST_SETTINGS_MISMATCH",
                variant="recover",
                details={"field": "bootstrap"},
            )
        with scoring_attempt(output, bootstrap, command, mode=mode, reason=reason) as (attempt, artifacts):
            positions, inputs = build_positions(source, plan, "test")
            rows, tables = [], {}
            validated = [row for row in selection["candidates"] if row["status"] == "evaluated"]
            remaining = identity["budget_seconds"]
            trainers = sum(row["kind"] == "trained" for row in validated)
            for row in validated:
                name = row["method"]
                trained = row["kind"] == "trained"
                result, table = _run_one(
                    name,
                    output / "candidates" / name,
                    inputs,
                    positions,
                    state,
                    external,
                    remaining / trainers if trained else None,
                    testing=True,
                    threshold=row["metrics"].get("threshold"),
                )
                if trained:
                    remaining -= result["elapsed_seconds"]
                    trainers -= 1
                if table is None and name == selection["selected_method"]:
                    raise ValueError(f"The selected candidate {name} failed on test: {result['message']}")
                if table is not None:
                    tables[name] = table
                rows.append(result)
            result = {
                "status": "tested",
                "selected_method": selection["selected_method"],
                "plan": plan,
                "candidates": rows,
            }
            if bootstrap is not None:
                result["bootstrap"] = bootstrap
                if bootstrap["scheme"] is not None:
                    result.update(
                        interval_evidence(
                            source, plan, positions, tables, rows, selection["selected_method"], bootstrap
                        )
                    )
            receipt = write_tables(artifacts / "test_anomaly_scores.csv", positions, tables)
            write_json(artifacts / "test.json", result)
            complete_test(output, attempt, receipt)
            return {**result, "test_path": str((artifacts / "test.json").resolve())}
