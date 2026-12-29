"""A held-out test that a killed process left behind continues with the same frozen settings, or is refused."""

import json
import os
import shlex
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


@pytest.fixture(autouse=True)
def _replace_through_os(monkeypatch):
    """Python 3.10 binds os.replace when it imports pathlib, so Path.replace would miss the patched one."""
    monkeypatch.setattr(Path, "replace", lambda self, target: Path(os.replace(self, target) or target))


def _kill(task, monkeypatch, count, *, committed=False, exploratory=False):
    """Stop before the next private write, digest replacement, publication move or close."""
    replace = os.replace
    remaining = 1 + count + (len(FILES[task]) + 1 if committed else 0)

    def stop(source, target, **options):
        nonlocal remaining
        if Path(target).name in (*FILES[task], "manifest.json"):
            if remaining == 0:
                raise Killed
            remaining -= 1
        return replace(source, target, **options)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", stop)
        with pytest.raises(Killed):
            if exploratory:
                _test(task, "--exploratory", "--reason", "Compare")
            else:
                _test(task)
    entry = _read(RUN / "manifest.json")["test_access"][-1]
    assert entry["status"] == "started"
    directory = RUN / entry.get("directory", ".")
    assert ("pending" in entry) == committed
    assert sum((directory / name).exists() for name in FILES[task]) == (count if committed else 0)


@pytest.fixture(scope="module", params=TASKS)
def selected(request, tmp_path_factory):
    return _select(request.param, tmp_path_factory)


def _select(task, tmp_path_factory):
    folder = tmp_path_factory.mktemp(task)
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


@pytest.mark.parametrize("committed", [False, True])
def test_a_killed_test_continues_once(selected, tmp_path, monkeypatch, committed):
    task, folder = selected
    with _fresh(folder, tmp_path, "whole"):
        assert _test(task)["status"] == "ok"
        expected = _scores(_read(RUN / "test.json"))
    total = len(FILES[task])
    for count in range(total + 1):
        with _fresh(folder, tmp_path, f"killed-{count}"):
            _kill(task, monkeypatch, count, committed=committed)
            shown = _command(task, "show", "--run", RUN, "--section", "test")
            verified = _command(task, "verify", "--run", RUN)
            assert (shown["status"], verified["status"]) == ("ok", "ok"), (count, shown, verified)
            assert not (RUN / ".test-first-1").exists()
            assert verified["data"]["test_used"] is committed
            if committed:  # The complete metrics were saved: they are the result, and nothing is computed again.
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
            _kill(task, monkeypatch, 2, committed=True)
            next(RUN / name for name in names if (RUN / name).exists()).unlink()
            assert _test(task, "--run", RUN, "--retry")["status"] == "error"
            assert any((RUN / name).exists() for name in names)
    with _fresh(folder, tmp_path, "completed"):  # A completed record that lost its report stays used.
        assert _test(task)["status"] == "ok"
        (RUN / "test.json").unlink()
        assert _test(task, "--run", RUN, "--retry")["status"] == "error"
        assert len(_read(RUN / "manifest.json")["test_access"]) == 1
    with _fresh(folder, tmp_path, "edited"):  # Saved metrics that were changed after the kill do not verify.
        _kill(task, monkeypatch, len(names), committed=True)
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

        if task == "forecast":
            changed = _test(task, "--retry", "--bootstrap", "4", "--block", "1")
            _refused(changed, "TEST_SETTINGS_MISMATCH", "recover")


@pytest.fixture(scope="module")
def forecast(tmp_path_factory):
    return _select("forecast", tmp_path_factory)[1]


def _resume():
    return _command(
        "forecast",
        "select",
        "--input",
        "input.csv",
        "--plan",
        PLAN,
        "--output_dir",
        RUN,
        "--max_epochs",
        "1",
        "--baselines_only",
        "--resume",
    )


def test_missing_manifest(forecast, tmp_path):
    for kind in ("clean", "tested", ".test-attempts", ".test-first-1", ".test.json.tmp"):
        with _fresh(forecast, tmp_path, kind):
            if kind == "tested":
                assert _test("forecast")["status"] == "ok"
            elif kind.endswith(".tmp"):
                (RUN / kind).touch()
            elif kind != "clean":
                (RUN / kind).mkdir()
            (RUN / "manifest.json").unlink()
            reply = _resume()
            assert reply["status"] == ("ok" if kind == "clean" else "error"), reply
            assert (RUN / "manifest.json").exists() == (kind == "clean")


def test_committed_damage_never_retries(forecast, tmp_path, monkeypatch):
    from pypots.forecasting.backtest import test_result

    for count in (0, 3):
        with _fresh(forecast, tmp_path, str(count)):
            _kill("forecast", monkeypatch, count, committed=True)
            report = (RUN if count else RUN / ".test-first-1") / "test.json"
            report.write_text('{"edited":123}')
            assert test_result(RUN) is None
            for remove in (False, True):
                if remove:
                    report.unlink()
                assert _test("forecast", "--retry", "--bootstrap", "3", "--block", "1")["status"] == "error"
                assert _command("forecast", "verify", "--run", RUN)["status"] == "error"
                assert len(_read(RUN / "manifest.json")["test_access"]) == 1


def test_validate_before_cleanup(forecast, tmp_path, monkeypatch):
    from pypots.forecasting.backtest import recover_test

    with _fresh(forecast, tmp_path, "invalid"):
        _kill("forecast", monkeypatch, 1)
        path = RUN / "manifest.json"
        private = RUN / ".test-first-1"
        saved = private / "test_registry.json"
        manifest = _read(path)
        entry = manifest["test_access"][0]
        for change in (
            {"number": True},
            {"mode": "retry"},
            {"status": "failed"},
            {"completed_at": "bad"},
            {"directory": ".test-attempts/1"},
        ):
            _save(path, {**manifest, "test_access": [{**entry, **change}]})
            before = path.read_bytes()
            with pytest.raises(ValueError):
                recover_test(RUN)
            assert_produced(
                _command("forecast", "verify", "--run", RUN),
                REGISTRY,
                "BACKTEST_RECORD_INVALID",
                "restore",
                details={"record": "manifest.json", "check": "test_ledger"},
            )
            assert path.read_bytes() == before and saved.exists()
        _save(path, manifest)
        link = private / "test.json"
        link.symlink_to(path.resolve())
        with pytest.raises(ValueError):
            recover_test(RUN)
        assert saved.exists() and link.is_symlink()
        link.unlink()
        saved.replace(RUN / saved.name)
        with pytest.raises(ValueError):
            recover_test(RUN)
        assert (RUN / saved.name).exists()


def test_frozen_after_start(forecast, tmp_path, monkeypatch):
    from pypots.forecasting.backtest import commit_selection, recover_test

    with _fresh(forecast, tmp_path, "frozen"):
        _kill("forecast", monkeypatch, 1)
        recover_test(RUN)
        path = RUN / "manifest.json"
        manifest = _read(path)
        manifest["test_access"][0]["error"] = "failed"
        _save(path, manifest)
        before = path.read_bytes()
        selection = _read(RUN / "selection.json")
        assert commit_selection(RUN, selection, {}) == manifest["artifacts"]["selection.json"]
        with pytest.raises(ValueError):
            commit_selection(RUN, {**selection, "note": "changed"}, {})
        assert _resume()["status"] == "error"
        assert path.read_bytes() == before
        _refused(_test("forecast", "--retry", "--bootstrap", "4", "--block", "1"), "TEST_SETTINGS_MISMATCH", "recover")


def test_failed_attempt_of_an_older_record(forecast, tmp_path, monkeypatch):
    from pypots.forecasting.backtest import commit_selection, recover_test

    with _fresh(forecast, tmp_path, "older"):
        _kill("forecast", monkeypatch, 1)
        recover_test(RUN)
        path = RUN / "manifest.json"
        manifest = _read(path)
        manifest["failed_test_attempts"], manifest["test_access"] = manifest["test_access"], []
        del manifest["test_attempt_version"]
        _save(path, manifest)
        with pytest.raises(ValueError):
            commit_selection(RUN, {**_read(RUN / "selection.json"), "note": "changed"}, {})
        assert _test("forecast", "--retry", "--bootstrap", "3", "--block", "1")["status"] == "ok"
        assert _command("forecast", "verify", "--run", RUN)["status"] == "ok"


def test_live_writer(forecast, tmp_path, monkeypatch):
    from pypots.forecasting.backtest import test_state

    with _fresh(forecast, tmp_path, "live"):
        replace = os.replace
        observed = []

        def inspect_writer(source, target, **options):
            result = replace(source, target, **options)
            if Path(target).name == "test_forecasts.csv":
                observed.append(test_state(RUN))
            return result

        monkeypatch.setattr(os, "replace", inspect_writer)
        assert _test("forecast")["status"] == "ok"
        assert observed and all(s["attempts"][-1]["status"] == "started" and not s["retry_allowed"] for s in observed)


def test_python_imputation_verify(tmp_path_factory, tmp_path, monkeypatch):
    from pypots.imputation.backtest import verify_run

    task, folder = _select("imputation", tmp_path_factory)
    with _fresh(folder, tmp_path, "python"):
        _kill(task, monkeypatch, 1)
        verify_run(RUN)
        assert _read(RUN / "manifest.json")["test_access"][0]["status"] == "failed"
        assert _command(task, "verify", "--run", RUN)["status"] == "ok"


@pytest.mark.parametrize("boundary", ["started", "completed"])
def test_kill_after_record(selected, tmp_path, monkeypatch, boundary):
    task, folder = selected
    with _fresh(folder, tmp_path, boundary):
        replace = os.replace

        def stop(source, target, **options):
            result = replace(source, target, **options)
            if Path(target).name == "manifest.json" and _read(Path(target))["test_access"][-1]["status"] == boundary:
                raise Killed
            return result

        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", stop)
            with pytest.raises(Killed):
                _test(task)
        assert not (RUN / ".test-first-1").exists()
        verified = _command(task, "verify", "--run", RUN)
        assert verified["data"]["test_used"] == (boundary == "completed")


@pytest.mark.parametrize("committed", [False, True])
def test_exploratory_interruption(forecast, tmp_path, monkeypatch, committed):
    with _fresh(forecast, tmp_path, "exploratory"):
        assert _test("forecast")["status"] == "ok"
        original = (RUN / "test.json").read_bytes()
        _kill("forecast", monkeypatch, 1, committed=committed, exploratory=True)
        assert _command("forecast", "verify", "--run", RUN)["status"] == "ok"
        assert (RUN / "test.json").read_bytes() == original
        assert (RUN / ".test-attempts/2/test.json").exists() is committed
        assert _read(RUN / "manifest.json")["test_access"][-1]["status"] == ("completed" if committed else "failed")


@pytest.mark.parametrize("case", ["whole", "retry", "recover", "explore"])
def test_system_files(forecast, tmp_path, monkeypatch, case):
    replace = os.replace

    def with_metadata(source, target, **options):
        for path in (Path(source), Path(target)):
            path.with_name("._" + path.name).touch()
            (path.parent / ".DS_Store").touch()
        return replace(source, target, **options)

    with _fresh(forecast, tmp_path, case):
        monkeypatch.setattr(os, "replace", with_metadata)
        if case in ("whole", "explore"):
            assert _test("forecast")["status"] == "ok"
        if case == "explore":
            directory = RUN / ".test-attempts/2"
            directory.mkdir(parents=True)
            (directory / ".DS_Store").touch()
        if case != "whole":
            _kill("forecast", monkeypatch, 1, committed=case != "retry", exploratory=case == "explore")
        if case == "retry":
            assert _test("forecast", "--retry", "--bootstrap", "3", "--block", "1")["status"] == "ok"
        assert _command("forecast", "verify", "--run", RUN)["data"]["test_used"]
        assert not list(RUN.glob(".test-*-*"))
        assert (RUN / ".DS_Store").exists()
        if case == "explore":
            assert (directory / "test.json").exists() and (directory / ".DS_Store").exists()


def test_metadata_cannot_hide_links_or_results(forecast, tmp_path, monkeypatch):
    from pypots.forecasting.backtest import recover_test

    with _fresh(forecast, tmp_path, "unexpected"):
        _kill("forecast", monkeypatch, 1)
        stage = RUN / ".test-first-1"
        for name in ("._test.json", ".DS_Store", "test.json"):
            link = stage / name
            link.symlink_to((RUN / "manifest.json").resolve())
            with pytest.raises(ValueError):
                recover_test(RUN)
            assert link.is_symlink()
            link.unlink()
        (stage / "test_predictions.csv").touch()
        with pytest.raises(ValueError):
            recover_test(RUN)
        assert (stage / "test_registry.json").exists()


def test_show_started(selected, tmp_path, monkeypatch):
    task, folder = selected
    group = ["backtest"] if task == "forecast" else ["backtest", task]
    with _fresh(folder, tmp_path, "started"):
        _kill(task, monkeypatch, 1)
        run = RUN.rename("-a run's name")
        verify = ["pypots-cli", *group, "verify", f"--run={run}"]

        def snapshot():
            return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in run.rglob("*") if p.is_file()}

        before = snapshot()
        for section in ("summary", "test"):
            args = ["show", f"--run={run}", "--section", section]
            shown = _command(task, *args)
            (step,) = shown["next_steps"]
            assert step["argv"] == [*verify, "--json"] and step["requires_approval"] is True
            assert "started" in step["why"] and "if no test is running" in step["why"]
            text = CliRunner().invoke(cli, [*group, *args])
            assert text.exit_code == 0, text.output
            message = json.loads(text.output)["notes"][0] if task in ("classification", "clustering") else text.output
            assert "if no test is running" in message and shlex.join(verify) in message
            assert "backtest test --run" not in text.output
        assert snapshot() == before
        assert _command(task, "verify", f"--run={run}")["status"] == "ok"
        assert not _command(task, "show", f"--run={run}", "--section", "test")["next_steps"]


def test_selection_with_system_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = _inputs("forecast")
    RUN.mkdir()
    for name in (".DS_Store", "._.lock", "._test.json"):
        (RUN / name).touch()
    reply = _command(
        "forecast",
        "select",
        "--input",
        source,
        "--plan",
        PLAN,
        "--output_dir",
        RUN,
        "--max_epochs",
        "1",
        "--baselines_only",
    )
    assert reply["status"] == "ok", reply
    (RUN / "manifest.json").unlink()
    assert _resume()["status"] == "ok"


@pytest.mark.parametrize("block", [None, "3h", "1"])
def test_show_failed_forecast(tmp_path, block, monkeypatch):
    from unittest.mock import Mock

    from pypots.forecasting.backtest import attempts

    observed = Mock(wraps=attempts.test_state)
    monkeypatch.setattr(attempts, "test_state", observed)
    run = tmp_path / "run directory"
    run.mkdir()
    bootstrap = {"replicates": 3, "block": block}
    attempt = {"status": "failed", "bootstrap": bootstrap}
    _save(
        run / "manifest.json",
        {
            "version": 2,
            "task": "forecasting",
            "selection_status": "completed",
            "test_attempt_version": 1,
            "test_access": [attempt],
            "artifacts": {},
        },
    )
    shown = CliRunner().invoke(cli, ["backtest", "show", "--run", str(run), "--section", "test"])
    assert shown.exit_code == 0, shown.output
    observed.assert_called_once_with(run)
    expected = ["pypots-cli", "backtest", "test", "--run", str(run), "--retry", "--bootstrap", "3"]
    assert shlex.split(shown.output.splitlines()[-1]) == expected + (["--block", block] if block else [])
