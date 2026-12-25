"""Route held-out backtest attempts through the evaluation receipts."""

from contextlib import contextmanager

from ai4ts.evaluation import receipts

from pypots.utils.refusals import refusal

from .artifacts import run_lock

# Every test renames its files into place one by one: the last of these names first, and the report last.
_FILES = {
    "forecasting": receipts.TEST_ARTIFACTS,
    "imputation": receipts.IMPUTATION_TEST_ARTIFACTS,
    "anomaly_detection": receipts.ANOMALY_TEST_ARTIFACTS,
    "classification": receipts.SAMPLE_TEST_ARTIFACTS,
    "clustering": receipts.SAMPLE_TEST_ARTIFACTS,
}
INTERRUPTED = "Interrupted before the test result was saved."


def _stopped(output, manifest):
    """MANIFEST with a started attempt that saved no report recorded as failed, and the files that attempt left; else None.

    Only what a killed process can leave counts: any other set of files keeps its attempt as it is.
    """
    access = manifest.get("test_access")
    if manifest.get("test_attempt_version") != 1 or not access or access[-1]["status"] != "started":
        return manifest, None
    names = _FILES[manifest["task"]]
    left = tuple(name for name in names if (output / access[-1].get("directory", ".") / name).is_file())
    if len(left) == len(names) or left != names[len(names) - len(left) :]:
        return manifest, None
    failed = {**access[-1], "status": "failed", "error": INTERRUPTED}
    directory = output / failed.get("directory", ".")
    return {**manifest, "test_access": [*access[:-1], failed]}, [directory / name for name in left]


def inspect_test_state(output, manifest):
    """Return the effective manifest and test state without writing; an attempt without a saved report has failed."""
    return receipts.inspect_test_state(output, _stopped(output, manifest)[0])


def test_state(output):
    """Read the run's confirmatory attempt and test history."""
    receipts.recover_pending(output)
    return inspect_test_state(output, receipts.read_json(output / "manifest.json"))[1]


def read_receipts(output, *, selection=False, test=False):
    """Read the authenticated receipts; an attempt that was stopped before its report leaves no test receipt."""
    selected, tested, hashes = receipts.read_receipts(output, selection=selection)
    if test and test_state(output)["used"]:
        _, tested, hashes = receipts.read_receipts(output, test=True)
    return selected, tested, hashes


def settle_test(output):
    """Seal a stopped attempt while the caller holds the run lock. A saved report is kept and never computed again."""
    receipts.recover_pending(output)
    path = output / "manifest.json"
    try:
        manifest = receipts.read_json(path)
    except (OSError, ValueError):
        return  # The caller's own reader names a missing or damaged record.
    if manifest.get("test_attempt_version") != 1:
        return
    manifest, files = _stopped(output, manifest)
    if files is not None:
        for file in files:
            file.unlink()
        receipts.write_json(path, manifest)
    state = receipts.recover_test(output)
    if (state["confirmatory"] or {}).get("sealed_late") and manifest["task"] in ("classification", "clustering"):
        _restore_sample_receipt(output)


def _restore_sample_receipt(output):
    """Bind the saved predictions of an attempt that stopped before it wrote their receipt, which verification needs."""
    from ai4ts.evaluation.samples import build_positions
    from ai4ts.evaluation.tables import table_receipt

    manifest, source, plan = receipts.read_run(output)
    protocol = manifest[f"{manifest['task']}_protocol"]
    if "test" not in protocol:
        directory, _ = receipts.confirmatory_evidence(output, manifest)
        protocol["test"] = table_receipt(directory / "test_predictions.csv", build_positions(source, plan, "test"))
        receipts.write_json(output / "manifest.json", manifest)


def recover_test(output):
    """Seal an interrupted attempt under the backtest run lock."""
    with run_lock(output):
        settle_test(output)
        return receipts.recover_test(output)


def test_result(output):
    """Read the saved confirmatory result without opening the test split."""
    return read_receipts(output, test=True)[1]


def require_selection_open(output):
    """Refuse selection changes once held-out metrics have been produced."""
    if (output / "manifest.json").is_file() and test_state(output)["used"]:
        raise refusal(
            ValueError("Selection is frozen after test use. Start a new run directory."),
            "TEST_ALREADY_USED",
            variant="choice",
            details={"path": "manifest.json", "test_access": "used"},
        )


def _require_same_settings(output, bootstrap, mode):
    """A test that was interrupted continues only with the selection and settings it was started with."""
    manifest = receipts.read_json(output / "manifest.json")
    settings = {"selection": manifest["artifacts"]["selection.json"], "bootstrap": bootstrap}
    for attempt in manifest["test_access"]:
        started = {"selection": attempt.get("selection_sha256"), "bootstrap": attempt.get("bootstrap")}
        if mode == "exploratory" or attempt.get("error") != INTERRUPTED or started == settings:
            continue
        raise refusal(
            ValueError("An interrupted test continues only with the selection and bootstrap settings it started with."),
            "TEST_SETTINGS_MISMATCH",
            variant="recover",
            details={"field": next(name for name in settings if started[name] != settings[name])},
        )


@contextmanager
def scoring_attempt(output, bootstrap, command, *, mode, reason):
    """Begin and seal attempts through AI4TS while the caller holds the run lock."""
    settle_test(output)
    _require_same_settings(output, bootstrap, mode)
    attempt = receipts.begin_test(output, mode=mode, reason=reason, bootstrap=bootstrap, command=command)
    try:
        yield attempt, output / attempt.get("directory", ".")
    except Exception as error:
        for file in _stopped(output, receipts.read_json(output / "manifest.json"))[1] or ():
            file.unlink()
        receipts.fail_test(output, attempt, error)
        raise
