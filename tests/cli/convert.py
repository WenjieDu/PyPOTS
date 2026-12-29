"""PyPOTS model H5 packaging and PKL conversion regression tests."""

import pickle

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.data import data


def test_h5_packing_keeps_array_dimensions_and_archive_keys(tmp_path):
    X = np.arange(12, dtype=float).reshape(2, 3, 2)
    X[1, 0, 1] = np.nan
    y = np.array([1, 0])
    shape = tmp_path / "samples.npy"
    archive = tmp_path / "samples.npz"
    csv = tmp_path / "table.csv"
    np.save(shape, X)
    np.savez(archive, X=X, y=y)
    csv.write_text("z,a\n2,90\n1,\n")
    examples = [
        (shape, {"X": X}),
        (archive, {"X": X, "y": y}),
        (csv, {"X": np.array([[2, 90], [1, np.nan]])}),
    ]
    for i, (source, expected) in enumerate(examples):
        target = tmp_path / f"data-{i}.h5"
        result = CliRunner().invoke(data, ["convert", "--input", str(source), "--output", str(target)])
        assert result.exit_code == 0, result.output
        with h5py.File(target) as handle:
            assert set(handle) == set(expected)
            for name, array in expected.items():
                np.testing.assert_array_equal(handle[name][()], array)


def test_legacy_pkl_round_trip(tmp_path):
    X = np.array([[[1.0], [np.nan]]])
    old = tmp_path / "legacy.pkl"
    restored = tmp_path / "restored.npy"
    with old.open("wb") as stream:
        pickle.dump({"X": X}, stream)
    runner = CliRunner()
    result = runner.invoke(data, ["convert", "--input", str(old), "--output", str(restored)])
    assert result.exit_code == 0, result.output
    np.testing.assert_array_equal(np.load(restored), X)
    saved = tmp_path / "new.pkl"
    result = runner.invoke(data, ["convert", "--input", str(restored), "--output", str(saved)])
    assert result.exit_code == 0, result.output
    with saved.open("rb") as stream:
        np.testing.assert_array_equal(pickle.load(stream)["X"], X)


@pytest.mark.parametrize("suffix, instruction", [(".csv", "--mode table"), (".npz", "--key KEY")])
def test_generic_npy_export_is_directed_to_ai4ts(tmp_path, suffix, instruction):
    source = tmp_path / f"source{suffix}"
    source.touch()
    output = tmp_path / "output.npy"
    result = CliRunner().invoke(data, ["convert", "--input", str(source), "--output", str(output)])
    assert result.exit_code == 2
    assert "ai4ts-cli data convert" in result.stderr and instruction in result.stderr
    assert not output.exists()
