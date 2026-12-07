"""Score frozen candidates on held-out classification or clustering samples."""

# License: BSD-3-Clause

from importlib.metadata import version
from pathlib import Path
from time import monotonic

from ai4ts.evaluation.classification_bootstrap import paired_intervals, plan_bootstrap
from ai4ts.evaluation.receipts import complete_test, read_json, read_receipts, read_run, write_json
from ai4ts.evaluation.samples import build_positions, load_split, validate_source, write_tables

from pypots.utils.refusals import refusal

from ..forecasting.backtest.artifacts import run_lock, versions
from ..forecasting.backtest.attempts import scoring_attempt
from .candidate_evaluation import _description, _evaluate
from .candidates import predict_neural


def test_run(output, *, task, external=None, command=(), mode="first", reason=None):
    """Score the frozen candidate set within one recorded access to test samples."""
    output, external = Path(output), external or {}
    with run_lock(output):
        _, source, plan = read_run(output)
        if plan["protocol"] != task:
            raise ValueError(f"Expected a {task} run, received {plan['protocol']}.")
        selection, _, _ = read_receipts(output, selection=True)
        state = read_json(output / "run.json")
        identity = state["identity"]
        if identity["external"] != _description(external):
            raise refusal(
                ValueError("Test requires the same external adapters and versions used in selection."),
                "TEST_RUNTIME_MISMATCH",
                variant="matching",
                message="The installed external differs from the recorded selection.",
                details={"dependency": "external"},
            )
        if identity["versions"] != {**versions(), "scikit-learn": version("scikit-learn")}:
            raise refusal(
                ValueError("Test requires the same PyPOTS, AI4TS, Python, Torch, NumPy and scikit-learn versions."),
                "TEST_RUNTIME_MISMATCH",
                variant="matching",
                message="The installed runtime differs from the recorded selection.",
                details={"dependency": "runtime"},
            )
        validate_source(source, plan)
        bootstrap, groups = state.get("bootstrap"), None
        if bootstrap != selection.get("bootstrap"):
            raise refusal(
                ValueError("Test requires the bootstrap settings recorded during selection."),
                "TEST_SETTINGS_MISMATCH",
                variant="recover",
                details={"field": "bootstrap"},
            )
        if bootstrap is not None:
            expected, groups = plan_bootstrap(
                source,
                plan,
                independent_samples=bootstrap.get("independent_samples", False),
                replicates=bootstrap.get("replicates"),
                block=bootstrap.get("block"),
            )
            if expected != bootstrap:
                raise refusal(
                    ValueError("Classification bootstrap settings differ from the bound plan."),
                    "TEST_SETTINGS_MISMATCH",
                    variant="recover",
                    details={"field": "bootstrap_plan"},
                )
        with scoring_attempt(output, bootstrap, command, mode=mode, reason=reason) as (attempt, artifacts):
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
            if bootstrap is not None:
                result["bootstrap"] = bootstrap
                if groups is not None:
                    result["comparison"] = paired_intervals(
                        positions, tables, rows, selection["selected_method"], bootstrap, groups
                    )
            receipt = write_tables(artifacts / "test_predictions.csv", positions, tables)
            write_json(artifacts / "test.json", result)
            complete_test(output, attempt, receipt)
            return {**result, "test_path": str((artifacts / "test.json").resolve())}
