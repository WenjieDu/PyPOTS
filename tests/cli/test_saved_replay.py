"""Reopen immutable synthetic outputs from historical writers, never regenerate them as expectations."""

import hashlib
import json
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pytest
from ai4ts.evaluation import receipts

from pypots.cli.workflows.benchmarking import compute_metrics
from pypots.forecasting.backtest.verification import verify_run
from pypots.utils.tsa_cli_core import load_child


def hashes(root):
    return {
        file.relative_to(root).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in root.rglob("*")
        if file.is_file()
    }


def read(path):
    return json.loads(path.read_bytes())


def unpack(tmp_path, stem="historical"):
    fixtures = Path(__file__).resolve().parent / "fixtures" / "saved"
    manifest = read(fixtures / f"{stem}.json")
    archive = fixtures / f"{stem}.zip"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest["archive_sha256"]
    root = tmp_path / "saved"
    with zipfile.ZipFile(archive) as bundle:
        assert sorted(bundle.namelist()) == sorted(manifest["files"])
        for name in bundle.namelist():
            dest = root / name
            assert dest.resolve().is_relative_to(root.resolve())
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(bundle.read(name))
    assert hashes(root) == manifest["files"]
    return root, manifest["files"]


def test_legacy_test_ledger(tmp_path, monkeypatch):
    root, before = unpack(tmp_path)
    run = root / "backtest"
    # The writer stored an absolute source. Mount its exact archived bytes at the file-reader
    # boundary; do not consult the original filesystem, edit run.json or bypass digest checking.
    recorded = read(run / "run.json")["source"]

    def relocate(name, *parts):
        return root / "x.csv" if str(name) == recorded and not parts else Path(name, *parts)

    monkeypatch.setattr(receipts, "Path", relocate)
    assert verify_run(run) == read(root / "api.json") == {"status": "verified", "artifacts": 11, "test": True}
    ledger = read(run / "manifest.json")
    assert ledger["active_test"] == 0 and len(ledger["test_access"]) == 1
    attempt = ledger["test_access"][0]
    assert attempt["status"] == "completed"
    assert attempt["artifacts"]["test.json"] == hashlib.sha256((run / "test.json").read_bytes()).hexdigest()
    assert read(run / "selection.json")["selected_method"] == read(run / "test.json")["selected_method"]
    for verb in ("status", "verify", "show", "test"):
        legacy = load_child((root / f"legacy-{verb}.json").read_bytes())
        assert "payloads" not in legacy and legacy["command"] == f"backtest {verb}"
        assert legacy["status"] == ("error" if verb == "test" else "ok")
    lock = "backtest/.lock"  # Windows removes the lock file when it is released
    assert {**hashes(root), lock: before[lock]} == before
    source = root / "x.csv"
    source.write_bytes(b"X" + source.read_bytes()[1:])
    with pytest.raises(ValueError, match="source|Source"):
        verify_run(run)


def test_saved_partial_benchmark(tmp_path):
    root, before = unpack(tmp_path)
    bench = root / "bench"
    task, expected, metrics, _ = read(bench / "bench.json")
    assert list(read(bench / "run/failures.json")) == ["SAITS"]
    truth = bench / "test.h5"
    with h5py.File(bench / "run/Mean/predictions.h5") as result:
        assert result.attrs["input_sha256"] == hashlib.sha256(truth.read_bytes()).hexdigest()
        prediction = result["imputation"][:]
    assert np.isfinite(prediction).all()
    scores = compute_metrics(task, {"imputation": prediction}, str(truth), metrics)
    assert scores == expected["Mean"] == read(bench / "run/Mean/metrics.json")
    assert read(bench / "run/results.json") == {"task": task, "results": expected}
    assert hashes(root) == before
