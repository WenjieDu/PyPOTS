"""Record and recover held-out scoring attempts for frozen backtests."""

from contextlib import contextmanager
from datetime import datetime, timezone
from shutil import copyfile

from ai4ts.data_protocols.preparation.registry import file_sha256
from ai4ts.evaluation.receipts import TEST_ARTIFACTS, check_artifacts, read_json, write_json


def test_attempts(manifest):
    """Return the chronological scoring history, including failures."""
    return sorted(
        [*manifest.get("test_access", ()), *manifest.get("failed_test_attempts", ())],
        key=lambda attempt: attempt["started_at"],
    )


def _snapshot(output, active, names):
    folder = output / ".test-attempts" / str(active)
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        copyfile(output / name, folder / name)


def _restore(output, active, names):
    for name in names:
        destination = output / name
        if active is None:
            destination.unlink(missing_ok=True)
        else:
            pending = output / f".{name}.restore"
            copyfile(output / ".test-attempts" / str(active) / name, pending)
            pending.replace(destination)


@contextmanager
def scoring_attempt(output, manifest, bootstrap, command, *, rescore=False, reason=None, test_artifacts=TEST_ARTIFACTS):
    """Bind scoring to the sealed selection and keep the last completed result on failure."""
    reason = reason.strip() if reason else None
    if bool(rescore) != bool(reason):
        raise ValueError("Use --rescore together with a nonempty --reason.")
    selection_sha = manifest["artifacts"]["selection.json"]
    if file_sha256(output / "selection.json") != selection_sha:
        raise ValueError("The selection digest differs from the sealed manifest. Restore the frozen selection.")
    history = test_attempts(manifest)
    if rescore and history and history[-1]["selection_sha256"] != selection_sha:
        raise ValueError(
            "The selection digest differs from the frozen scoring attempt. Rescore the original selection."
        )
    if history and history[-1]["selection_sha256"] == selection_sha and not rescore:
        raise ValueError("This selection was already scored or attempted. Use --rescore with --reason.")
    access = manifest["test_access"]
    previous = manifest["active_test"]
    if previous is not None and access[previous]["status"] == "incomplete":
        previous = next(
            (
                index
                for index in range(previous - 1, -1, -1)
                if access[index]["status"] == "completed" and access[index]["selection_sha256"] == selection_sha
            ),
            None,
        )
        check_artifacts(output, manifest, ignore=test_artifacts)
        _restore(output, previous, test_artifacts)
    else:
        check_artifacts(output, manifest)
        if previous is not None:
            _snapshot(output, previous, test_artifacts)
    attempt = {
        "status": "incomplete",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "force_reevaluate": rescore,
        "command": list(command),
        "selection_sha256": selection_sha,
        "bootstrap": bootstrap,
        **({"reason": reason} if reason else {}),
        **({"exploratory": True} if any(item["selection_sha256"] != selection_sha for item in history) else {}),
    }
    manifest["active_test"] = len(access)
    access.append(attempt)
    manifest["commands"].append(list(command))
    write_json(output / "manifest.json", manifest)
    try:
        yield manifest
    except Exception as error:
        recorded = read_json(output / "manifest.json")
        failed = recorded["test_access"].pop()
        failed.update(status="failed", error=f"{type(error).__name__}: {error}")
        _restore(output, previous, test_artifacts)
        recorded.setdefault("failed_test_attempts", []).append(failed)
        recorded["active_test"] = previous
        write_json(output / "manifest.json", recorded)
        raise
