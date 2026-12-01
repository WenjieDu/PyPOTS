"""Verify a forecasting run through the AI4TS protocol."""

# License: BSD-3-Clause

from ai4ts.evaluation.verification import verify_run as verify_protocol_run

from .artifacts import run_lock
from .baselines import baseline_predictions


def verify_run(output):
    """Verify protocol receipts and independently check the PyPOTS baseline forecasts."""
    with run_lock(output):
        return verify_protocol_run(output, reference_tables=baseline_predictions)
