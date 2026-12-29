"""Verify a forecasting run through the AI4TS protocol."""

# License: BSD-3-Clause

from pathlib import Path

from ai4ts.evaluation.receipts import read_json
from ai4ts.evaluation.verification import verify_run as verify_protocol_run

from .artifacts import run_lock
from .attempts import settle_test
from .baselines import baseline_predictions
from .inputs import check_schedule


def verify_run(output):
    """Verify protocol receipts and independently check the PyPOTS baseline forecasts."""
    output = Path(output)
    with run_lock(output):
        settle_test(output)
        result = verify_protocol_run(output, reference_tables=baseline_predictions)
        check_schedule(
            read_json(output / "run.json"),
            read_json(output / "plan.json"),
            read_json(output / "selection.json"),
            output=output,
        )
        return result
