"""Regression tests for H5 splitting and benchmark discovery."""

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.data import data


@pytest.mark.parametrize(
    "attribute", ["pypots_binding", "ingestion_plan_sha256", "ingestion_execution_sha256", "input_sha256"]
)
def test_split_rejects_source_bound_h5_before_writing(tmp_path, attribute):
    source = tmp_path / "source.h5"
    with h5py.File(source, "w") as handle:
        handle["X"] = np.arange(12).reshape(6, 2, 1)
        handle.attrs[attribute] = "bound"
    output = tmp_path / "splits"
    result = CliRunner().invoke(data, ["split", "--input", str(source), "--output_dir", str(output)])
    assert result.exit_code == 1 and "source-bound H5" in result.stderr
    assert "ai4ts-cli data plan" in result.stderr
    assert not output.exists()


def test_split_keeps_plain_h5_samples_and_labels_aligned(tmp_path):
    source = tmp_path / "source.h5"
    values = np.arange(10)
    with h5py.File(source, "w") as handle:
        handle["X"] = values.reshape(10, 1, 1)
        handle["y"] = values * 10
    output = tmp_path / "splits"
    result = CliRunner().invoke(data, ["split", "--input", str(source), "--output_dir", str(output)])
    assert result.exit_code == 0, result.output
    samples = []
    for role, size in (("train", 7), ("val", 1), ("test", 2)):
        with h5py.File(output / f"{role}.h5", "r") as handle:
            X = handle["X"][:, 0, 0]
            assert len(X) == size
            np.testing.assert_array_equal(handle["y"], X * 10)
            samples.extend(X)
    assert sorted(samples) == list(values)


def test_catalog_and_load_use_the_same_supported_datasets(tmp_path, monkeypatch):
    import tsdb
    from benchpots import datasets

    monkeypatch.setattr(tsdb, "list", lambda: ["physionet_2012", "ucr_uea_ItalyPowerDemand", "tsqa"])
    calls = []

    def prepare_ett(subset):
        calls.append(subset)
        return {f"{role}_X": np.zeros((1, 2, 1)) for role in ("train", "val", "test")}

    monkeypatch.setattr(datasets, "preprocess_ett", prepare_ett)
    runner = CliRunner()
    catalog = runner.invoke(data, ["list"])
    assert catalog.exit_code == 0, catalog.output
    assert "physionet_2012 [H5 loader]" in catalog.stdout
    assert "ett_h1 [H5 loader]" in catalog.stdout
    assert "ucr_uea_ItalyPowerDemand [H5 loader]" in catalog.stdout
    assert "tsqa [catalog only]" in catalog.stdout

    removed = runner.invoke(data, ["list", "--task", "imputation"])
    assert removed.exit_code == 2
    assert "No such option" in removed.stderr and "--task" in removed.stderr

    output = tmp_path / "out"
    args = ["load", "--output_dir", str(output), "--dataset"]
    unsupported = runner.invoke(data, [*args, "tsqa"])
    assert unsupported.exit_code == 2 and "No BenchPOTS H5 loader" in unsupported.stderr
    assert not output.exists()
    assert not calls

    supported = runner.invoke(data, [*args, "ett_h1"])
    assert supported.exit_code == 0, supported.output
    assert calls == ["ett-h1"]
    for role in ("train", "val", "test"):
        with h5py.File(output / f"{role}.h5", "r") as handle:
            assert handle["X"].shape == (1, 2, 1)
