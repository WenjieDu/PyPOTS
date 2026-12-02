"""Score frozen candidates on held-out classification or clustering samples."""

# License: BSD-3-Clause

from importlib.metadata import version
from pathlib import Path
from time import monotonic

from ai4ts.evaluation.receipts import complete_test, read_json, read_receipts, read_run, write_json
from ai4ts.evaluation.samples import SAMPLE_TEST_ARTIFACTS, build_positions, load_split, validate_source, write_tables

from ..forecasting.backtest.artifacts import run_lock, versions
from ..forecasting.backtest.attempts import scoring_attempt
from .candidate_evaluation import _description, _evaluate
from .candidates import predict_neural


def test_run(output, *, task, external=None, force=False, command=(), rescore=False, reason=None):
    """Score the frozen candidate set within one recorded access to test samples."""
    output, external = Path(output), external or {}
    with run_lock(output):
        manifest, source, plan = read_run(output)
        if plan["protocol"] != task:
            raise ValueError(f"Expected a {task} run, received {plan['protocol']}.")
        selection, _, _ = read_receipts(output, selection=True)
        identity = read_json(output / "run.json")["identity"]
        if identity["external"] != _description(external):
            raise ValueError("Test requires the same external adapters and versions used in selection.")
        if identity["versions"] != {**versions(), "scikit-learn": version("scikit-learn")}:
            raise ValueError("Test requires the same PyPOTS, AI4TS, Python, Torch, NumPy and scikit-learn versions.")
        validate_source(source, plan)
        with scoring_attempt(
            output,
            manifest,
            None,
            command,
            rescore=rescore or force,
            reason=reason,
            test_artifacts=SAMPLE_TEST_ARTIFACTS,
        ) as manifest:
            train = load_split(source, plan, "train")
            heldout = load_split(source, plan, "test")
            positions = build_positions(source, plan, "test")
            rows, tables = [], {}
            for row in selection["candidates"]:
                if row["status"] != "evaluated":
                    continue
                started = monotonic()
                name = row["method"]
                if name in external:
                    result = external[name].predict(train, heldout.values)
                else:
                    result = predict_neural(row, train, heldout.values, plan, identity, output / "candidates" / name)
                tables[name], metrics = _evaluate(result, positions)
                rows.append({**row, "score": metrics, "elapsed_seconds": monotonic() - started})
            result = {
                "status": "tested",
                "selected_method": selection["selected_method"],
                "sample_count": len(positions.ids),
                "candidates": rows,
            }
            receipt = write_tables(output / "test_predictions.csv", positions, tables)
            write_json(output / "test.json", result)
            complete_test(output, manifest, receipt, protocol=task, test_artifacts=SAMPLE_TEST_ARTIFACTS)
            return result
