"""PyPOTS dataset description is scoped to model H5 files."""

import json

import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.data import data
from pypots.cli.pypots_cli import cli
from pypots.data.saving.h5 import save_dict_into_h5


@pytest.mark.parametrize("extension", [".h5", ".hdf5"])
def test_describe_h5_preserves_text_and_json(tmp_path, extension):
    path = tmp_path / f"data{extension}"
    X = np.array([[[1.0], [np.nan]], [[2.0], [3.0]]])
    save_dict_into_h5({"X": X, "y": np.array([0, 1])}, str(path))
    before = path.read_bytes()

    runner = CliRunner()
    args = ["describe", "--input", str(path)]
    human = runner.invoke(data, args)
    assert human.exit_code == 0, human.output
    assert "Total samples: 2" in human.stdout
    assert "Sequence length: 2" in human.stdout

    machine = runner.invoke(cli, ["data", *args, "--json"])
    assert machine.exit_code == 0, machine.output
    value = json.loads(machine.stdout)["data"]
    assert value["format"] == "h5"
    assert (value["n_samples"], value["n_steps"], value["n_features"]) == (2, 2, 1)
    assert [item["key"] for item in value["keys"]] == ["X", "y"]
    x = next(item for item in value["keys"] if item["key"] == "X")
    assert x["shape"] == [2, 2, 1]
    assert x["missing_rate"] == 0.25
    assert path.read_bytes() == before


def test_describe_csv_points_to_ai4ts_profile(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("x\n1\n")
    result = CliRunner().invoke(data, ["describe", "--input", str(path)])
    assert result.exit_code == 2
    assert "ai4ts-cli data profile" in result.stderr
