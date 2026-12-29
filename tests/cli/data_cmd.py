"""
Test cases for the CLI command `pypots.cli.data`.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os
import shutil
import tempfile
import unittest

import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.data import data
from pypots.data.saving.h5 import save_dict_into_h5
from tests.cli.config import PROJECT_ROOT_DIR


class TestPyPOTSCLIData(unittest.TestCase):
    os.chdir(PROJECT_ROOT_DIR)

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(dir=PROJECT_ROOT_DIR)

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    @pytest.mark.xdist_group(name="cli-data")
    def test_1_split(self):
        n_samples, n_steps, n_features = 100, 6, 5
        np.random.seed(2023)
        input_data = {"X": np.random.randn(n_samples, n_steps, n_features)}
        input_path = os.path.join(self.temp_dir, "data_to_split.h5")
        save_dict_into_h5(input_data, input_path)

        split_output_dir = os.path.join(self.temp_dir, "split_output")
        runner = CliRunner()
        result = runner.invoke(
            data,
            [
                "split",
                "--input",
                input_path,
                "--output_dir",
                split_output_dir,
                "--train_ratio",
                "0.7",
                "--val_ratio",
                "0.1",
                "--test_ratio",
                "0.2",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output

    @pytest.mark.xdist_group(name="cli-data")
    def test_3_list(self):
        runner = CliRunner()
        result = runner.invoke(data, ["list"], catch_exceptions=False)
        assert result.exit_code == 0, result.output

    @pytest.mark.xdist_group(name="cli-data")
    def test_4_load(self):
        output_dir = os.path.join(self.temp_dir, "benchmark_data")
        runner = CliRunner()
        result = runner.invoke(
            data,
            ["load", "--dataset", "physionet_2012", "--output_dir", output_dir, "--subset", "set-a", "--rate", "0.1"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output
        assert os.path.exists(os.path.join(output_dir, "train.h5")), "train.h5 should exist"
        assert os.path.exists(os.path.join(output_dir, "val.h5")), "val.h5 should exist"
        assert os.path.exists(os.path.join(output_dir, "test.h5")), "test.h5 should exist"

    @pytest.mark.xdist_group(name="cli-data")
    def test_7_prepare_single_file(self):
        """Test data prepare in single-file mode."""
        import pandas as pd

        csv_path = os.path.join(self.temp_dir, "rw_train.csv")
        np.random.seed(42)
        rows = []
        for sid in range(20):
            for step in range(10):
                row = {"SAMPLE_ID": sid}
                for f in range(4):
                    val = np.random.randn()
                    row[f"feat_{f}"] = val if np.random.rand() > 0.1 else np.nan
                row["CLAF_TARGET"] = sid % 3
                rows.append(row)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        h5_path = os.path.join(self.temp_dir, "train.h5")
        runner = CliRunner()
        result = runner.invoke(
            data,
            ["prepare", "--input", csv_path, "--output", h5_path, "--task", "imputation", "--set_type", "train"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output
        assert os.path.exists(h5_path)

        from pypots.data.saving.h5 import load_dict_from_h5

        loaded = load_dict_from_h5(h5_path)
        assert "X" in loaded
        assert "X_ori" in loaded
        assert "y" in loaded
        assert loaded["X"].shape == (20, 10, 4)
        assert loaded["y"].shape == (20,)
        # for train set, X and X_ori should be identical
        np.testing.assert_array_equal(loaded["X"], loaded["X_ori"])

    @pytest.mark.xdist_group(name="cli-data")
    def test_8_prepare_batch_mode(self):
        """Test data prepare in batch mode with train/val/test."""
        import pandas as pd

        def make_csv(path, n_samples, seed=42):
            np.random.seed(seed)
            rows = []
            for sid in range(n_samples):
                for step in range(8):
                    row = {"SAMPLE_ID": sid}
                    for f in range(3):
                        val = np.random.randn()
                        row[f"feat_{f}"] = val if np.random.rand() > 0.1 else np.nan
                    row["CLAF_TARGET"] = sid % 2
                    rows.append(row)
            pd.DataFrame(rows).to_csv(path, index=False)

        train_csv = os.path.join(self.temp_dir, "train.csv")
        val_csv = os.path.join(self.temp_dir, "val.csv")
        test_csv = os.path.join(self.temp_dir, "test.csv")
        make_csv(train_csv, 30, seed=1)
        make_csv(val_csv, 10, seed=2)
        make_csv(test_csv, 10, seed=3)

        h5_dir = os.path.join(self.temp_dir, "h5_output")
        runner = CliRunner()
        result = runner.invoke(
            data,
            [
                "prepare",
                "--train",
                train_csv,
                "--val",
                val_csv,
                "--test",
                test_csv,
                "--output_dir",
                h5_dir,
                "--task",
                "imputation",
                "--missing_rate",
                "0.1",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output
        assert os.path.exists(os.path.join(h5_dir, "train.h5"))
        assert os.path.exists(os.path.join(h5_dir, "val.h5"))
        assert os.path.exists(os.path.join(h5_dir, "test.h5"))

        from pypots.data.saving.h5 import load_dict_from_h5

        # val set should have more missing than X_ori
        val_data = load_dict_from_h5(os.path.join(h5_dir, "val.h5"))
        assert "X" in val_data
        assert "X_ori" in val_data
        x_missing = np.isnan(val_data["X"]).sum()
        x_ori_missing = np.isnan(val_data["X_ori"]).sum()
        assert x_missing >= x_ori_missing, "val X should have more missing than X_ori"

    @pytest.mark.xdist_group(name="cli-data")
    def test_9_prepare_classification(self):
        """Test data prepare extracts classification labels."""
        import pandas as pd

        csv_path = os.path.join(self.temp_dir, "claf_data.csv")
        rows = []
        for sid in range(10):
            for step in range(5):
                rows.append(
                    {
                        "SAMPLE_ID": sid,
                        "feat_0": np.random.randn(),
                        "feat_1": np.random.randn(),
                        "CLAF_TARGET": sid % 3,
                    }
                )
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        h5_path = os.path.join(self.temp_dir, "claf.h5")
        runner = CliRunner()
        result = runner.invoke(
            data,
            ["prepare", "--input", csv_path, "--output", h5_path, "--task", "classification", "--set_type", "train"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output

        from pypots.data.saving.h5 import load_dict_from_h5

        loaded = load_dict_from_h5(h5_path)
        assert "y" in loaded
        assert loaded["y"].shape == (10,)
        assert len(np.unique(loaded["y"])) == 3

    @pytest.mark.xdist_group(name="cli-data")
    @pytest.mark.xfail(reason="Allow test to fail if ai4ts not installed")
    def test_12_prepare_with_registry(self):
        """Test data prepare creates registry file when pipeline available."""
        import pandas as pd

        csv_path = os.path.join(self.temp_dir, "registry_test.csv")
        np.random.seed(42)
        rows = []
        for sid in range(8):
            for step in range(10):
                row = {"SAMPLE_ID": sid}
                for f in range(3):
                    row[f"feat_{f}"] = np.random.randn()
                rows.append(row)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        h5_path = os.path.join(self.temp_dir, "reg_train.h5")
        runner = CliRunner()
        result = runner.invoke(
            data,
            ["prepare", "--input", csv_path, "--output", h5_path, "--task", "imputation", "--set_type", "train"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output
        assert os.path.exists(h5_path)
        # A registry JSON should be created alongside
        expected_reg = os.path.splitext(h5_path)[0] + "_registry.json"
        assert os.path.exists(expected_reg), f"Registry not found at {expected_reg}"

    @pytest.mark.xdist_group(name="cli-data")
    @pytest.mark.xfail(reason="Allow test to fail if ai4ts not installed")
    def test_13_reconstruct(self):
        """Test data reconstruct command end-to-end."""
        import h5py
        import pandas as pd

        from pypots.data.saving.h5 import load_dict_from_h5

        # Create test CSV
        csv_path = os.path.join(self.temp_dir, "recon_input.csv")
        np.random.seed(42)
        rows = []
        for sid in range(5):
            for step in range(12):
                rows.append({"SAMPLE_ID": sid, "feat_0": np.random.randn(), "feat_1": np.random.randn()})
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        # Prepare
        h5_path = os.path.join(self.temp_dir, "recon_train.h5")
        runner = CliRunner()
        result = runner.invoke(
            data,
            ["prepare", "--input", csv_path, "--output", h5_path, "--task", "imputation", "--set_type", "train"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output
        reg_path = os.path.splitext(h5_path)[0] + "_registry.json"

        # Create "predictions" by copying X
        loaded = load_dict_from_h5(h5_path)
        pred_path = os.path.join(self.temp_dir, "predictions.h5")
        with h5py.File(pred_path, "w") as f:
            f.create_dataset("X", data=loaded["X"])

        # Reconstruct
        out_csv = os.path.join(self.temp_dir, "reconstructed.csv")
        result = runner.invoke(
            data,
            ["reconstruct", "--predictions", pred_path, "--registry", reg_path, "--output", out_csv],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output
        assert os.path.exists(out_csv)
        recon_df = pd.read_csv(out_csv)
        assert "SAMPLE_ID" in recon_df.columns
        assert len(recon_df) == 60  # 5 samples × 12 steps


def test_source_bridge_batch_and_capability_check(tmp_path, monkeypatch):
    import json

    import h5py
    import pandas as pd

    from pypots.data.saving.h5 import load_dict_from_h5

    train, val = tmp_path / "train.csv", tmp_path / "val.csv"
    pd.DataFrame({"a": range(12), "b": range(12)}).to_csv(train, index=False)
    pd.DataFrame({"b": range(5), "a": [1, np.nan, 3, 4, 5]}).to_csv(val, index=False)
    output = tmp_path / "prepared"
    args = [
        "prepare",
        "--train",
        str(train),
        "--val",
        str(val),
        "--output_dir",
        str(output),
        "--task",
        "imputation",
        "--window_size",
        "8",
    ]
    result = CliRunner().invoke(data, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    prepared = load_dict_from_h5(str(output / "val.h5"))
    assert prepared["X"].shape == (1, 8, 2)
    np.testing.assert_equal(prepared["X_ori"][0, :5, 0], [1, np.nan, 3, 4, 5])
    assert not prepared["valid_mask"][0, 5:].any()
    with h5py.File(output / "val.h5") as handle:
        assert json.loads(handle.attrs["pypots_binding"])["feature_columns"] == ["a", "b"]
    from ai4ts.data_protocols.preparation import pipeline

    monkeypatch.setattr(pipeline, "prepare_for_pypots", lambda csv_path: {})
    failed = CliRunner().invoke(data, [*args, "--require_pipeline"])
    assert failed.exit_code != 0 and "source bridge" in failed.output


def test_legacy_pipeline_signature_remains_usable(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from ai4ts.data_protocols.preparation import pipeline

    current_prepare = pipeline.prepare_for_pypots
    calls = []

    def legacy_prepare(csv_path, task, window_size, missing_rate, set_type, seed):
        calls.append(set_type)
        legacy_role = "train" if set_type == "train" else "val"
        result = current_prepare(csv_path, task, window_size, missing_rate, legacy_role, seed)
        registry = result["registry"]
        payload = {
            key: registry.to_dict()[key] for key in ("window_size", "n_features", "task_type", "strategy", "entries")
        }
        result["registry"] = SimpleNamespace(
            strategy=registry.strategy,
            original_sample_ids=registry.original_sample_ids,
            to_json=lambda path: Path(path).write_text(json.dumps(payload)),
        )
        return result

    monkeypatch.setattr(pipeline, "prepare_for_pypots", legacy_prepare)
    train, val = tmp_path / "train.csv", tmp_path / "val.csv"
    train.write_text("x\n1\n2\n3\n4\n")
    val.write_text("x\n5\n6\n")
    args = [
        "prepare",
        "--train",
        str(train),
        "--val",
        str(val),
        "--output_dir",
        str(tmp_path / "legacy"),
        "--task",
        "imputation",
    ]
    result = CliRunner().invoke(data, args, catch_exceptions=False)
    assert result.exit_code == 0 and calls == ["train", "val"]
    assert (tmp_path / "legacy/val.h5").is_file()
    rejected = CliRunner().invoke(data, args + ["--require_pipeline"])
    assert rejected.exit_code != 0 and "source bridge" in rejected.output
    assert calls == ["train", "val"]
    full = tmp_path / "full.h5"
    completed = CliRunner().invoke(
        data,
        [
            "prepare",
            "--input",
            str(train),
            "--output",
            str(full),
            "--task",
            "imputation",
            "--set_type",
            "full",
            "--missing_rate",
            "1",
        ],
        catch_exceptions=False,
    )
    from pypots.data.saving.h5 import load_dict_from_h5

    assert completed.exit_code == 0 and "[FULL]" in completed.output
    prepared = load_dict_from_h5(str(full))
    np.testing.assert_equal(prepared["X"], prepared["X_ori"])


def test_prepared_split_statistics_exclude_padding_and_other_entities(tmp_path):
    from pypots.cli.data import prepare_with_pipeline
    from pypots.utils.logging import logger

    source = tmp_path / "source.csv"
    source.write_text("id,x\n001,1\n001,\n002,3\n002,4\n003,5\n003,6\n")
    summary = prepare_with_pipeline(
        str(source),
        str(tmp_path / "train.h5"),
        "imputation",
        "train",
        0.25,
        8,
        2024,
        logger,
        schema_mapping={"sample_id_col": "id", "feature_cols": ["x"]},
        row_indices=[0, 1],
    )
    assert summary["n_samples"] == 1
    assert summary["natural_missing_rate"] == summary["actual_missing_rate"] == 0.5


def test_full_input_without_plan_uses_ai4ts_and_has_no_artificial_mask(tmp_path):
    import pandas as pd

    from pypots.data.saving.h5 import load_dict_from_h5

    source, output = tmp_path / "source.csv", tmp_path / "full.h5"
    pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0]}).to_csv(source, index=False)
    result = CliRunner().invoke(
        data,
        [
            "prepare",
            "--input",
            str(source),
            "--output",
            str(output),
            "--task",
            "imputation",
            "--set_type",
            "full",
            "--missing_rate",
            "1",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    prepared = load_dict_from_h5(str(output))
    assert (tmp_path / "full_registry.json").is_file()
    assert prepared["valid_mask"].all()
    np.testing.assert_equal(prepared["X"], prepared["X_ori"])
    np.testing.assert_equal(prepared["X"][0, :, 0], [1, np.nan, 3, 4])


def test_missing_ai4ts_pipeline_rejects_prepare_without_writing_h5(tmp_path, monkeypatch):
    import builtins

    original_import = builtins.__import__

    def missing_pipeline(name, *args, **kwargs):
        if name == "ai4ts.data_protocols.preparation.pipeline":
            raise ImportError("simulated unavailable pipeline")
        return original_import(name, *args, **kwargs)

    source = tmp_path / "source.csv"
    source.write_text("x\n1\n2\n3\n")
    output = tmp_path / "output.h5"
    monkeypatch.setattr(builtins, "__import__", missing_pipeline)
    result = CliRunner().invoke(
        data, ["prepare", "--input", str(source), "--output", str(output), "--task", "imputation"]
    )
    assert result.exit_code == 1
    assert "The AI4TS pipeline is required for data prepare" in result.stderr
    assert "python -m pip install ai4ts" in result.stderr
    assert not output.exists()


def test_semantic_export_and_legacy_keys(tmp_path):
    import json

    import pandas as pd

    from pypots.cli.data import save_bound_predictions
    from pypots.data.saving.h5 import load_dict_from_h5

    source = tmp_path / "source.csv"
    source.write_text("id,time,x,note\n001,2024-01-02,,NA\n001,2024-01-01,1.00,first\n")
    roles = tmp_path / "roles.json"
    roles.write_text(json.dumps({"sample_id_col": "id", "timestamp_col": "time", "feature_cols": ["x"]}))
    inputs, predictions = tmp_path / "full.h5", tmp_path / "predictions.h5"
    runner = CliRunner()
    prepared = runner.invoke(
        data,
        [
            "prepare",
            "--input",
            str(source),
            "--output",
            str(inputs),
            "--task",
            "imputation",
            "--set_type",
            "full",
            "--schema_mapping",
            str(roles),
            "--window_size",
            "8",
        ],
        catch_exceptions=False,
    )
    assert prepared.exit_code == 0
    reg = tmp_path / "full_registry.json"
    shape = load_dict_from_h5(str(inputs))["X"].shape
    save_bound_predictions({"imputation": np.full(shape, 999.0)}, str(predictions), str(inputs))
    output = tmp_path / "output.csv"
    args = ["reconstruct", "--predictions", str(predictions), "--registry", str(reg), "--output", str(output)]
    result = runner.invoke(data, args + ["--source_csv", str(source)], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    exported = pd.read_csv(output, dtype=str, keep_default_na=False)
    assert list(exported.columns) == ["id", "time", "x", "note"]
    assert exported["id"].tolist() == ["001", "001"]
    assert exported["x"].tolist() == ["999.0", "1.00"]
    assert exported["note"].tolist() == ["NA", "first"]
    assert output.stat().st_mode == source.stat().st_mode  # Not private to the owner.
    original = source.read_bytes()
    failed = runner.invoke(data, args[:-1] + [str(source), "--source_csv", str(source)])
    assert failed.exit_code != 0 and source.read_bytes() == original
    assert "Set --output to a new file" in failed.output
    wrong_key = runner.invoke(data, [*args[:-1], str(tmp_path / "other.csv"), "--key", "bogus"])
    assert wrong_key.exit_code != 0 and "Set --key to one of ['imputation']" in wrong_key.output
    bad = json.loads(reg.read_text())
    bad["ordering"] = "unrelated"
    other = tmp_path / "other.json"
    other.write_text(json.dumps(bad))
    rejected = runner.invoke(
        data,
        [
            "reconstruct",
            "--predictions",
            str(predictions),
            "--registry",
            str(other),
            "--output",
            str(tmp_path / "bad.csv"),
            "--source_csv",
            str(source),
        ],
    )
    assert rejected.exit_code != 0 and "binding mismatch" in rejected.output
    assert not (tmp_path / "bad.csv").exists()
    # Old registries and explicit keys keep array reconstruction.
    legacy = {k: bad[k] for k in ("window_size", "n_features", "entries")}
    legacy_reg = tmp_path / "legacy.json"
    legacy_reg.write_text(json.dumps(legacy))
    legacy_preds = tmp_path / "legacy.h5"
    save_dict_into_h5({"X": np.ones(shape), "custom": np.full(shape, 2.0)}, str(legacy_preds))
    for key_args, filename in [([], "legacy.csv"), (["--key", "custom"], "custom.csv")]:
        result = runner.invoke(
            data,
            [
                "reconstruct",
                "--predictions",
                str(legacy_preds),
                "--registry",
                str(legacy_reg),
                "--output",
                str(tmp_path / filename),
            ]
            + key_args,
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert len(pd.read_csv(tmp_path / filename)) == 2


if __name__ == "__main__":
    unittest.main()


def test_standard_bridge_scaler_bindings_and_inverse_csv(tmp_path):
    import json

    import h5py

    from pypots.cli.data import data_reconstruct, prepare_with_pipeline, save_bound_predictions
    from pypots.utils.logging import logger

    source = tmp_path / "source.csv"
    source.write_text("id,x,note\n001,1.00,a\n001,,NA\n001,3.00,b\n")
    path = tmp_path / "full.h5"
    roles = {"sample_id_col": "id", "feature_cols": ["x"]}
    train = prepare_with_pipeline(
        str(source),
        str(tmp_path / "train.h5"),
        "imputation",
        "train",
        0.25,
        4,
        2024,
        logger,
        schema_mapping=roles,
        preprocessing="standard-v1",
    )
    prepare_with_pipeline(
        str(source),
        str(path),
        "imputation",
        "full",
        0.25,
        4,
        2024,
        logger,
        schema_mapping=roles,
        preprocessing="standard-v1",
        scaler_state=train["scaler_state"],
    )
    predicted = tmp_path / "pred.h5"
    save_bound_predictions({"imputation": np.zeros((1, 4, 1))}, predicted, path)
    data_reconstruct.callback(
        str(predicted), str(tmp_path / "full_registry.json"), str(tmp_path / "out.csv"), None, str(source)
    )
    assert (tmp_path / "out.csv").read_text() == "id,x,note\n001,1.00,a\n001,2.0,NA\n001,3.00,b\n"
    with h5py.File(predicted, "a") as handle:
        state = json.loads(handle.attrs["scaler_state"])
        state["mean"][0] = 999
        handle.attrs["scaler_state"] = json.dumps(state)
    with pytest.raises(Exception, match="binding"):
        data_reconstruct.callback(
            str(predicted), str(tmp_path / "full_registry.json"), str(tmp_path / "bad.csv"), None, str(source)
        )
    assert not (tmp_path / "bad.csv").exists()


def test_standard_beijing_load_equivalent_to_reference(tmp_path, monkeypatch):
    import json

    import benchpots.datasets as bpd
    import h5py
    import pandas as pd
    import tsdb

    from pypots.cli.data import data_load
    from pypots.data.saving.h5 import load_dict_from_h5

    # Reference preparation is real; only dataset transport uses a small deterministic fixture.
    frames = []
    for station in ["A", "B"]:
        dates = pd.date_range("2013-03-01", periods=48, freq="MS")
        frames.append(
            pd.DataFrame(
                {
                    "station": station,
                    "year": dates.year,
                    "month": dates.month,
                    "day": 1,
                    "hour": 0,
                    "wd": "N",
                    "No": range(48),
                    "PM2.5": np.arange(48, dtype=float),
                    "TEMP": np.arange(48, dtype=float) * 100,
                }
            )
        )
    frame = pd.concat(frames)
    monkeypatch.setattr(tsdb, "load", lambda name: {"X": frame.copy()})
    rng = np.random.get_state()
    try:
        np.random.seed(2024)
        direct = bpd.preprocess_beijing_air_quality(rate=0.25, n_steps=2, pattern="point")
    finally:
        np.random.set_state(rng)
    for folder in ("one", "repeat"):
        data_load.callback("beijing_air_quality", str(tmp_path / folder), None, 0.25, 2, "point", "standard-v1", 2024)
        state = json.loads((tmp_path / folder / "scaler.json").read_text())
        np.testing.assert_equal(state["mean"], direct["scaler"].mean_)
        for role in ("train", "val", "test"):
            saved = load_dict_from_h5(str(tmp_path / folder / (role + ".h5")))
            np.testing.assert_equal(saved["X"], direct[role + "_X"])
            np.testing.assert_equal(saved["X_ori"], direct[role + "_X_ori"])
            np.testing.assert_equal(saved["indicating_mask"], np.isfinite(saved["X_ori"]) & np.isnan(saved["X"]))
            with h5py.File(tmp_path / folder / (role + ".h5")) as handle:
                assert json.loads(handle.attrs["scaler_state"]) == state
    assert not (tmp_path / "one/imputed.csv").exists()


def test_standard_capability_missing_is_explicit(tmp_path, monkeypatch):
    from ai4ts.data_protocols.preparation import pipeline

    from pypots.cli.data import prepare_with_pipeline
    from pypots.utils.logging import logger

    def old(csv_path, task, window_size, missing_rate, set_type, seed):
        pytest.fail("Unsupported standard preprocessing must stop before preparation")

    monkeypatch.setattr(pipeline, "prepare_for_pypots", old)
    with pytest.raises(Exception, match="lacks standard-v1"):
        prepare_with_pipeline(
            "unread.csv",
            str(tmp_path / "bad.h5"),
            "imputation",
            "train",
            0.1,
            8,
            2024,
            logger,
            preprocessing="standard-v1",
        )
    assert not (tmp_path / "bad.h5").exists()
