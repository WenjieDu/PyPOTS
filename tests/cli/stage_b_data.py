"""Stage B shares the public CSV batch/state preparation path."""

import json

import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.data import data
from pypots.cli.evaluate import load_imputation_ground_truth


@pytest.mark.parametrize("task", ["clustering", "anomaly_detection"])
def test_stage_b_batch_cli_reuses_state_without_label_encoding(tmp_path, task):
    train, val = tmp_path / "train.csv", tmp_path / "val.csv"
    roles = tmp_path / "roles.json"
    roles.write_text(json.dumps({"sample_id_col": "id", "label_col": "truth", "feature_cols": ["a"]}))
    if task == "clustering":
        train.write_text("id,truth,a\n001,calm,1\n001,calm,2\n002,falling,3\n002,falling,4\n")
        val.write_text("id,truth,a\n003,unseen-reference,5\n")
    else:
        train.write_text("id,truth,a\n001,0,1\n001,1,2\n001,0,3\n001,1,4\n001,0,5\n")
        val.write_text("id,truth,a\n002,1,6\n002,0,NaN\n002,1,8\n")
    output = tmp_path / "data"
    command = [
        "prepare",
        "--train",
        str(train),
        "--val",
        str(val),
        "--output_dir",
        str(output),
        "--task",
        task,
        "--schema_mapping",
        str(roles),
        "--preprocessing",
        "standard-v1",
        "--missing_rate",
        "0",
    ]
    if task == "anomaly_detection":
        command += ["--window_size", "2"]
    result = CliRunner().invoke(data, command, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    prepared = load_imputation_ground_truth(output / "val.h5")
    state = prepared["task_state"]
    assert state["task"] == task and "classes" not in state
    if task == "clustering":
        assert prepared["X"].shape == (1, 2, 1)
        assert prepared["y"].tolist() == [b"unseen-reference"]
        assert state["scaler_state"]["mean"] == [2.5]
    else:
        assert prepared["X"].shape == (2, 2, 1) and "y" not in prepared
        np.testing.assert_equal(prepared["anomaly_y"], [[1, 0], [1, np.nan]])
        assert np.isnan(prepared["X"][0, 1, 0]) and prepared["anomaly_y"][0, 1] == 0
        assert not prepared["valid_mask"][1, 1].any()
        assert state["scaler_state"]["mean"] == [3.0]
