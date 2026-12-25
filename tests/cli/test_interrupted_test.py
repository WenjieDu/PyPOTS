"""A held-out test that a killed process left behind continues with the same frozen settings, or is refused."""

import os
import shutil
from contextlib import contextmanager
from pathlib import Path

import pytest
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.forecasting.backtest.attempts import INTERRUPTED
from pypots.utils import tsa_cli_core as core
from tests.cli.test_backtest_payloads import PLAN, RUN, TASKS, _inputs, _read, _save
from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced

FILES = {
    "forecast": ("test_registry.json", "test_forecasts.csv", "test.json"),
    "imputation": ("test_imputations.csv", "test.json"),
    "anomaly": ("test_anomaly_scores.csv", "test.json"),
    "classification": ("test_predictions.csv", "test.json"),
    "clustering": ("test_predictions.csv", "test.json"),
}


class Killed(BaseException):
    """End the command where SIGKILL would: no handler of the command may write after it."""


def _command(task, *args):
    group = ["backtest"] if task == "forecast" else ["backtest", task]
    result = CliRunner().invoke(cli, [*group, *map(str, args), "--json"])
    if isinstance(result.exception, Killed):
        raise result.exception
    return core.load_child(result.stdout_bytes)


def _test(task, *args):
    options = ["--bootstrap", "3", "--block", "1"] if task == "forecast" else []
    return _command(task, "test", "--run", RUN, *(args or options))


def _kill(task, monkeypatch, count):
    """Stop the test before it renames the file that follows COUNT finished files, or before it completes the record."""
    follows = Path((*FILES[task], "manifest.json")[count])
    replace, started, dead = os.replace, [], []

    def stop(source, target, **options):
        if dead:
            raise Killed
        if Path(target).name == follows.name and (started or follows.name != "manifest.json"):
            dead.append(target)
            raise Killed
        started.append(target)
        return replace(source, target, **options)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", stop)
        with pytest.raises(Killed):
            _test(task)
    assert _read(RUN / "manifest.json")["test_access"][-1]["status"] == "started"
    assert [name for name in FILES[task] if (RUN / name).exists()] == list(FILES[task][:count])


@pytest.fixture(scope="module", params=TASKS)
def selected(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp(request.param)
    task = request.param
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(folder)
        source = _inputs(task)
        if task in ("classification", "clustering"):
            _command(
                task,
                "plan",
                "--input",
                source,
                "--output",
                PLAN,
                *(["--n_clusters", "2"] if task == "clustering" else []),
            )
        options = ["--input", source, "--plan", PLAN, "--output_dir", RUN, "--max_epochs", "1", *TASKS[task]]
        reply = _command(task, "select", *options)
        assert reply["status"] == "ok", reply
    return task, folder


@contextmanager
def _fresh(folder, tmp_path, name):
    target = tmp_path / name
    shutil.copytree(folder, target)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(target)
        yield


def _scores(value):
    """A report without the time it took."""
    if isinstance(value, dict):
        return {key: _scores(item) for key, item in value.items() if key != "elapsed_seconds"}
    return [_scores(item) for item in value] if isinstance(value, list) else value


def _refused(document, reason, variant):
    (diagnostic,) = document["diagnostics"]
    assert_produced(diagnostic, REGISTRY, reason, variant)
    return diagnostic


def test_a_killed_test_continues_once(selected, tmp_path, monkeypatch):
    task, folder = selected
    with _fresh(folder, tmp_path, "whole"):
        assert _test(task)["status"] == "ok"
        expected = _scores(_read(RUN / "test.json"))
    total = len(FILES[task])
    for count in range(total + 1):
        with _fresh(folder, tmp_path, f"killed-{count}"):
            _kill(task, monkeypatch, count)
            shown = _command(task, "show", "--run", RUN, "--section", "test")
            verified = _command(task, "verify", "--run", RUN)
            assert (shown["status"], verified["status"]) == ("ok", "ok"), (count, shown, verified)
            assert verified["data"]["test_used"] is (count == total)
            if count == total:  # The complete metrics were saved: they are the result, and nothing is computed again.
                saved = (RUN / "test.json").read_bytes()
                assert "already used" in _test(task, "--run", RUN, "--retry")["diagnostics"][0]["message"]
                assert (RUN / "test.json").read_bytes() == saved
                (attempt,) = _read(RUN / "manifest.json")["test_access"]
                assert attempt["status"] == "completed" and attempt["sealed_late"]
                continue
            assert not any((RUN / name).exists() for name in FILES[task])
            options = ["--bootstrap", "3", "--block", "1"] if task == "forecast" else []
            assert "--retry" in _test(task)["diagnostics"][0]["message"], _test(task)
            assert _test(task, "--run", RUN, "--retry", *options)["status"] == "ok"
            first, second = _read(RUN / "manifest.json")["test_access"]
            assert (first["status"], first["error"]) == ("failed", INTERRUPTED)
            assert (second["status"], second["mode"]) == ("completed", "retry")
            assert all(first[key] == second[key] for key in ("selection_sha256", "bootstrap"))
            assert _scores(_read(RUN / "test.json")) == expected
            assert _command(task, "verify", "--run", RUN)["data"]["test_used"]


def test_a_killed_test_refuses_other_settings_and_other_files(selected, tmp_path, monkeypatch):
    task, folder = selected
    names = FILES[task]
    with _fresh(folder, tmp_path, "selection"):
        _kill(task, monkeypatch, 1)
        assert _command(task, "verify", "--run", RUN)["status"] == "ok"
        manifest, selection = _read(RUN / "manifest.json"), _read(RUN / "selection.json")
        _save(RUN / "selection.json", {**selection, "note": "other"})
        from ai4ts.data_protocols.preparation.registry import file_sha256

        manifest["artifacts"]["selection.json"] = file_sha256(RUN / "selection.json")
        _save(RUN / "manifest.json", manifest)
        options = ["--bootstrap", "3", "--block", "1"] if task == "forecast" else []
        refused = _test(task, "--run", RUN, "--retry", *options)
        assert _refused(refused, "TEST_SETTINGS_MISMATCH", "recover")["details"]["field"] == "selection"
        assert not (RUN / "test.json").exists()
    if task == "forecast":
        with _fresh(folder, tmp_path, "settings"):
            _kill(task, monkeypatch, 2)
            refused = _test(task, "--run", RUN, "--retry", "--bootstrap", "4", "--block", "1")
            assert _refused(refused, "TEST_SETTINGS_MISMATCH", "recover")["details"]["field"] == "bootstrap"
        with _fresh(folder, tmp_path, "gap"):  # No kill leaves the second file without the first.
            _kill(task, monkeypatch, 2)
            (RUN / names[0]).unlink()
            assert _test(task, "--run", RUN, "--retry")["status"] == "error"
            assert (RUN / names[1]).exists()
    with _fresh(folder, tmp_path, "completed"):  # A completed record that lost its report stays used.
        assert _test(task)["status"] == "ok"
        (RUN / "test.json").unlink()
        assert _test(task, "--run", RUN, "--retry")["status"] == "error"
        assert len(_read(RUN / "manifest.json")["test_access"]) == 1
    with _fresh(folder, tmp_path, "edited"):  # Saved metrics that were changed after the kill do not verify.
        _kill(task, monkeypatch, len(names))
        text = (RUN / names[-2]).read_text().splitlines()
        (RUN / names[-2]).write_text("\n".join(text[:-1]) + "\n")
        assert _command(task, "verify", "--run", RUN)["status"] == "error"


def test_a_failed_write_leaves_no_partial_result(selected, tmp_path, monkeypatch):
    task, folder = selected
    replace = os.replace

    def full(source, target, **options):
        if Path(target).name == "test.json":
            raise OSError(28, "No space left on device")
        return replace(source, target, **options)

    with _fresh(folder, tmp_path, "full"):
        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", full)
            assert _test(task)["status"] == "error"
        (attempt,) = _read(RUN / "manifest.json")["test_access"]
        assert attempt["status"] == "failed" and "No space left" in attempt["error"]
        assert not any((RUN / name).exists() for name in FILES[task])
