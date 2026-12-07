"""Route held-out backtest attempts through the evaluation receipts."""

from contextlib import contextmanager

from ai4ts.evaluation import receipts

from pypots.utils.refusals import refusal

from .artifacts import run_lock


def test_state(output):
    """Read the run's confirmatory attempt and test history."""
    return receipts.test_state(output)


def recover_test(output):
    """Seal an interrupted attempt under the backtest run lock."""
    with run_lock(output):
        return receipts.recover_test(output)


def test_result(output):
    """Read the saved confirmatory result without opening the test split."""
    return receipts.read_receipts(output, test=True)[1]


def require_selection_open(output):
    """Refuse selection changes once held-out metrics have been produced."""
    if (output / "manifest.json").is_file() and test_state(output)["used"]:
        raise refusal(
            ValueError("Selection is frozen after test use. Start a new run directory."),
            "TEST_ALREADY_USED",
            variant="choice",
            details={"path": "manifest.json", "test_access": "used"},
        )


@contextmanager
def scoring_attempt(output, bootstrap, command, *, mode, reason):
    """Begin and seal attempts through AI4TS while the caller holds the run lock."""
    attempt = receipts.begin_test(output, mode=mode, reason=reason, bootstrap=bootstrap, command=command)
    try:
        yield attempt, output / attempt.get("directory", ".")
    except Exception as error:
        receipts.fail_test(output, attempt, error)
        raise
