"""Evaluate candidate predictions and publish validation artifacts."""

# License: BSD-3-Clause

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from ai4ts.evaluation.receipts import artifact_hashes, write_json
from ai4ts.evaluation.samples import prediction_table, read_tables, score, write_tables

from ..forecasting.backtest.artifacts import read_candidate
from .candidates import IneligibleSampleCandidate


def _description(external):
    return {name: {"kind": adapter.kind, **adapter.metadata} for name, adapter in external.items()}


def _evaluate(result, positions):
    table = prediction_table(
        positions, result.predictions, probabilities=result.probabilities, features=result.features
    )
    return table, score(table, positions)


def _validation_candidate(name, root, positions, *, evaluate, metadata, seconds):
    folder = root / name
    if folder.is_dir():
        record = read_candidate(folder)
        receipt = record.pop("validation_receipt", None)
        table = read_tables(folder / "validation.csv", positions, [name], receipt)[name] if receipt else None
        return record, table
    started = monotonic()
    row = {"method": name, **metadata}
    table, receipt = None, None
    with TemporaryDirectory(dir=root, prefix=f".{name}-") as temporary:
        staging = Path(temporary) / "candidate"
        staging.mkdir()
        try:
            if row["kind"] != "fit_free" and not row.get("baseline") and seconds <= 0:
                row["status"] = "over_budget"
            else:
                result, details = evaluate(staging)
                table, metrics = _evaluate(result, positions)
                receipt = write_tables(staging / "validation.csv", positions, {name: table})
                row.update(details, status="evaluated", score=metrics)
        except IneligibleSampleCandidate as error:
            row.update(status="ineligible", message=str(error))
        except Exception as error:  # noqa: BLE001 - isolate candidate failures
            row.update(status="failed", message=f"{type(error).__name__}: {error}")
        if row["status"] != "evaluated":
            table, receipt = None, None
            for item in staging.iterdir():
                item.unlink()
        row["elapsed_seconds"] = monotonic() - started
        write_json(
            staging / "result.json",
            {**row, "validation_receipt": receipt, "artifact_hashes": artifact_hashes(staging)},
        )
        staging.rename(folder)
    return row, table


def _ranking(rows, plan):
    metric = "macro_f1" if plan["protocol"] == "classification" else "ari"
    evaluated = [row for row in rows if row["status"] == "evaluated"]
    if plan["has_labels"]:
        evaluated.sort(key=lambda row: (-row["score"][metric], row["method"]))
    return [*evaluated, *(row for row in rows if row["status"] != "evaluated")]
