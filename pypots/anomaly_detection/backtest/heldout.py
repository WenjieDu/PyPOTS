"""Score frozen point detectors on held-out observations."""

# License: BSD-3-Clause

from pathlib import Path

from ai4ts.evaluation.anomaly import ANOMALY_TEST_ARTIFACTS, build_positions
from ai4ts.evaluation.receipts import complete_test, read_json, read_receipts, read_run, write_json
from ai4ts.evaluation.tables import write_tables

from ...forecasting.backtest.artifacts import run_lock, versions
from ...forecasting.backtest.attempts import scoring_attempt
from .candidates import _identity, _run_one


def test_run(output, *, external=None, force=False, command=(), rescore=False, reason=None):
    """Open the held-out role once and score the frozen validation candidates."""
    output = Path(output)
    external = external or {}
    with run_lock(output):
        manifest, source, plan = read_run(output)
        selection, _, _ = read_receipts(output, selection=True)
        state = read_json(output / "run.json")
        identity = state["identity"]
        if state["mode"] == "unlabelled":
            raise ValueError("There is no test access or accuracy without labels.")
        if identity["external"] != _identity(external) or identity["versions"] != versions():
            raise ValueError("Test requires the same candidate versions and settings as validation.")
        with scoring_attempt(
            output,
            manifest,
            None,
            command,
            rescore=rescore or force,
            reason=reason,
            test_artifacts=ANOMALY_TEST_ARTIFACTS,
        ) as manifest:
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
            receipt = write_tables(output / "test_anomaly_scores.csv", positions, tables)
            write_json(output / "test.json", result)
            complete_test(output, manifest, receipt, protocol="anomaly", test_artifacts=ANOMALY_TEST_ARTIFACTS)
            return result
