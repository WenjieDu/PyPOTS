"""Verify natural-mask imputation runs against the sealed source and training pattern."""

from pathlib import Path

from ai4ts.data_protocols.preparation.scaling import state_sha256
from ai4ts.evaluation.imputation import prepare_training, score, verify_causal_receipt
from ai4ts.evaluation.imputation import verify_run as verify_fixed_run
from ai4ts.evaluation.imputation_bootstrap import verify_intervals
from ai4ts.evaluation.receipts import check_artifacts, confirmatory_evidence, read_json, read_receipts, read_run
from ai4ts.evaluation.tables import read_tables
from ai4ts.evaluation.verification import compare_values

from ...forecasting.backtest.artifacts import run_lock
from ...forecasting.backtest.attempts import settle_test
from .holdout import build_positions


def verify_run(output):
    """Check hashes, replay deterministic positions and recompute the stored scores."""
    output = Path(output)
    with run_lock(output):
        settle_test(output)
        return _verify(output)


def _verify(output):
    state = read_json(output / "run.json")
    settings = state["holdout"]
    if settings.get("pattern") != "natural":
        return verify_fixed_run(output)
    manifest, source, plan = read_run(output)
    check_artifacts(output, manifest)
    selection, tested, _ = read_receipts(output, selection=True, test=True)
    train, scaler = prepare_training(source, plan)
    compare_values(selection["scaler_sha256"], state_sha256(scaler), "scaler_sha256")
    access = manifest["test_access"]
    causal_checks = {}
    for role, result in (("val", selection), ("test", tested)):
        if result is None:
            continue
        positions, _ = build_positions(source, plan, role, train=train, **settings)
        compare_values(result["holdout"], positions.settings, f"{role}.holdout")
        compare_values(result["counts"], positions.counts, f"{role}.counts")
        directory, stored = (
            confirmatory_evidence(output, manifest)
            if role == "test"
            else (output, manifest["imputation_protocol"][role])
        )
        receipt = dict(stored) if stored is not None else None
        if receipt is not None:
            compare_values(receipt.pop("holdout"), positions.settings, f"{role}.manifest.holdout")
        if positions.settings["context"] == "causal":
            receipt, causal_checks[role] = verify_causal_receipt(source, plan, role, positions, receipt)
        methods = {row["method"]: row["score"] for row in result["candidates"] if row["status"] == "evaluated"}
        tables = read_tables(directory / f"{role}_imputations.csv", positions, methods, receipt=receipt)
        for name, table in tables.items():
            compare_values(methods[name], score(table, positions, scaler), f"{role}.{name}")
        if role == "test":
            verify_intervals(
                source, plan, state, selection, result, access[manifest["active_test"]], tables, positions, scaler
            )
    return {
        "status": "verified",
        "artifacts_checked": len(manifest["artifacts"]),
        "test_accesses": len(access),
        **({"causal_check": causal_checks} if causal_checks else {}),
    }
