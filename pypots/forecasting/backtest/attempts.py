"""Route held-out backtest attempts through the evaluation receipts."""

from contextlib import contextmanager
from datetime import datetime, timezone

from ai4ts.data_protocols.preparation.registry import file_sha256
from ai4ts.evaluation import receipts

from pypots.utils.refusals import refusal

from .artifacts import is_system_file, run_lock

_FILES = {
    "forecasting": receipts.TEST_ARTIFACTS,
    "imputation": receipts.IMPUTATION_TEST_ARTIFACTS,
    "anomaly_detection": receipts.ANOMALY_TEST_ARTIFACTS,
    "classification": receipts.SAMPLE_TEST_ARTIFACTS,
    "clustering": receipts.SAMPLE_TEST_ARTIFACTS,
}
INTERRUPTED = "Interrupted before the test result was saved."


def inspect_test_state(output, manifest):
    """Only a lock holder can tell whether a started writer has stopped."""
    access = manifest.get("test_access")
    if manifest.get("test_attempt_version") == 1 and access and access[-1]["status"] == "started":
        _, state = receipts.inspect_test_state(output, {**manifest, "test_access": access[:-1]})
        if state is not None:
            state.update(attempts=access, retry_allowed=False)
        return manifest, state
    return receipts.inspect_test_state(output, manifest)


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


def _require(valid):
    if not valid:
        raise refusal(
            ValueError("Restore the test attempt and its files before continuing."),
            "BACKTEST_RECORD_INVALID",
            variant="restore",
            details={"record": "manifest.json", "check": "test_ledger"},
        )


def _paths(output, mode, number):
    directory = output
    if mode == "exploratory":
        directory = output / ".test-attempts" / str(number)
        _require(not directory.parent.is_symlink() and not directory.is_symlink())
    return output / f".test-{mode}-{number}", directory


def _started(output, manifest):
    access = manifest["test_access"]
    entry = access[-1]
    number = entry.get("number")
    # An older record kept its failed attempts apart, so the number can exceed the entries here.
    _require(type(number) is int and number >= len(access))
    _require(all(a["status"] in ("completed", "failed") for a in access[:-1]))
    exploratory = any(a["status"] == "completed" for a in access[:-1])
    mode = "exploratory" if exploratory else "first" if number == 1 else "retry"
    stage, directory = _paths(output, mode, number)
    _require(manifest["selection_status"] == "completed" and (exploratory or manifest["active_test"] is None))
    fields = {"number", "status", "mode", "started_at", "command", "selection_sha256", "bootstrap"}
    if exploratory:
        fields.update(("exploratory", "reason", "directory"))
        _require(entry.get("exploratory") is True and entry.get("directory") == f".test-attempts/{number}")
    _require(
        set(entry) - {"pending"} == fields
        and entry["status"] == "started"
        and entry["mode"] == mode
        and entry["selection_sha256"] == manifest["artifacts"]["selection.json"]
        and manifest["task"] == receipts.read_json(output / "run.json")["task"]
        and not (output / "manifest.json").is_symlink()
        and not stage.is_symlink()
        and not (output / ".manifest.json.tmp").is_symlink()
    )
    names = _FILES[manifest["task"]]
    _require(not stage.exists() or stage.is_dir())
    _require(all(p == stage or p.name == ".test-attempts" for p in output.glob(".test-*")))
    receipts.check_artifacts(output, manifest, ignore=() if exploratory else names)
    files = [p for p in stage.iterdir() if not is_system_file(p)] if stage.exists() else []
    allowed = set(names) | {f".{name}.tmp" for name in names}
    _require(all(p.name in allowed and not p.is_symlink() and p.is_file() and p.stat().st_nlink == 1 for p in files))
    if exploratory:
        _require(all(p.name in names or is_system_file(p) for p in directory.iterdir()))
    for name in names:
        target = directory / name
        temp = directory / f".{name}.tmp"
        _require(not target.is_symlink() and not temp.is_symlink() and not temp.exists())
        if "pending" not in entry:
            _require(not target.exists())
    return stage, directory, files


def settle_test(output, *, error=None, saving=False):
    """Finish a committed publication or discard private writes under the run lock."""
    receipts.recover_pending(output)
    path = output / "manifest.json"
    try:
        manifest = receipts.read_json(path)
    except (OSError, ValueError):
        return  # The caller's own reader names a missing or damaged record.
    access = manifest.get("test_access")
    if not access:
        return
    if access[-1]["status"] != "started":
        _require("pending" not in access[-1] and not any(output.glob(".test-*-*")))
        return
    _require(type(manifest.get("test_attempt_version")) is int and manifest["test_attempt_version"] == 1)
    stage, directory, files = _started(output, manifest)
    entry = access[-1]
    if "pending" in entry:
        pending = entry["pending"]
        _require(isinstance(pending, dict) and set(pending) == {"hashes", "protocol"})
        hashes, protocol = pending["hashes"], pending["protocol"]
        names = _FILES[manifest["task"]]
        _require(isinstance(hashes, dict) and isinstance(protocol, dict))
        _require(protocol.get("table_sha256") == hashes.get(names[1]))
        _require(set(hashes) == set(names) and all(p.name in names for p in files))
        for name in names:
            source, target = stage / name, directory / name
            _require(source.exists() != target.exists())
            found = source if source.exists() else target
            _require(found.is_file() and found.stat().st_nlink == 1 and file_sha256(found) == hashes[name])
        for name in reversed(names):
            if (stage / name).exists():
                (stage / name).replace(directory / name)
        del entry["pending"]
        entry.update(status="completed", completed_at=datetime.now(timezone.utc).isoformat(), artifacts=hashes)
        if not saving:
            entry["sealed_late"] = True
        if entry.get("exploratory"):
            entry["protocol_receipt"] = protocol
        else:
            manifest["active_test"] = len(access) - 1
            manifest["artifacts"].update(hashes)
            key = next(k for k in manifest if k.endswith("_protocol"))
            manifest[key]["test"] = protocol
    else:
        for file in files:
            file.unlink()
        text = INTERRUPTED if error is None else f"{type(error).__name__}: {error}"
        entry.update(status="failed", error=text.encode()[:256].decode(errors="ignore"))
    if stage.exists():
        for path_in_stage in stage.iterdir():
            _require(is_system_file(path_in_stage))
            path_in_stage.unlink(missing_ok=True)
        stage.rmdir()
    receipts.write_json(path, manifest)


def recover_test(output):
    """Seal an interrupted attempt under the backtest run lock."""
    with run_lock(output):
        settle_test(output)
        return test_state(output)


def test_result(output):
    """Read the saved confirmatory result without opening the test split."""
    return read_receipts(output, test=True)[1]


def require_selection_open(output):
    """Refuse selection changes once an attempt has started."""
    if (output / "manifest.json").is_file():
        manifest = receipts.read_json(output / "manifest.json")
        frozen = manifest["test_access"] or manifest.get("failed_test_attempts")
    else:
        frozen = any(p.name.startswith((".test-", ".test.", ".test_", "test_", "test.")) for p in output.iterdir())
    if frozen:
        raise refusal(
            ValueError("Selection is frozen after test use. Start a new run directory."),
            "TEST_ALREADY_USED",
            variant="choice",
            details={"path": "manifest.json", "test_access": "used"},
        )


def _require_same_settings(manifest, bootstrap, mode):
    """Keep every confirmatory retry bound to the original scoring settings."""
    settings = {"selection": manifest["artifacts"]["selection.json"], "bootstrap": bootstrap}
    for attempt in manifest["test_access"] + manifest.get("failed_test_attempts", []):
        started = {"selection": attempt.get("selection_sha256"), "bootstrap": attempt.get("bootstrap")}
        if mode != "retry" or attempt.get("exploratory") or attempt["status"] != "failed" or started == settings:
            continue
        raise refusal(
            ValueError("A test retry continues only with the selection and bootstrap settings it started with."),
            "TEST_SETTINGS_MISMATCH",
            variant="recover",
            details={"field": next(name for name in settings if started[name] != settings[name])},
        )


@contextmanager
def scoring_attempt(output, bootstrap, command, *, mode, reason):
    """Begin and seal attempts through AI4TS while the caller holds the run lock."""
    settle_test(output)
    path = output / "manifest.json"
    manifest = receipts.read_json(path)
    _require_same_settings(manifest, bootstrap, mode)
    number = len(manifest["test_access"]) + len(manifest.get("failed_test_attempts", [])) + 1
    stage, directory = _paths(output, mode if mode in ("exploratory", "retry") else "first", number)
    _require(
        not path.is_symlink()
        and (directory == output or not directory.exists() or all(is_system_file(p) for p in directory.iterdir()))
    )
    _require(not stage.exists() and not stage.is_symlink() and not (output / ".manifest.json.tmp").is_symlink())
    attempt = receipts.begin_test(output, mode=mode, reason=reason, bootstrap=bootstrap, command=command)
    try:
        stage.mkdir(mode=0o700)
        protocol = {}
        yield protocol, stage, directory
        manifest = receipts.read_json(path)
        entry = manifest["test_access"][-1]
        _require(entry == attempt)
        _started(output, manifest)
        hashes = {name: file_sha256(stage / name) for name in _FILES[manifest["task"]]}
        entry["pending"] = {"hashes": hashes, "protocol": protocol}
        receipts.write_json(path, manifest)
    except Exception as error:
        settle_test(output, error=error)
        raise
    settle_test(output, saving=True)
