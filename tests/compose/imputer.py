"""Tests for imputers composed from catalog blocks."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.predict import predict
from pypots.cli.train import train
from pypots.compose import ComposedForecaster, ComposedImputer, derive_profile, load_composed, validate_spec
from pypots.data.saving.h5 import save_dict_into_h5

DIMS = {"T": 10, "F": 3}
MIXING = [
    {"block": "saits_embedding", "dims": {"D": 8}},
    {"block": "transformer_encoder", "params": {"n_layers": 1, "n_heads": 2, "d_ffn": 16}},
    {"block": "feature_linear", "params": {"d_out": "F"}},
]
PER_FEATURE = [{"block": "time_linear", "params": {"out_len": "T"}}]


def _spec(stages):
    return {"spec_version": 1, "task": "imputation", "dims": dict(DIMS), "stages": stages}


def _data(n=12, seed=0):
    rng = np.random.default_rng(seed)
    X_ori = rng.normal(size=(n, DIMS["T"], DIMS["F"]))
    X = X_ori.copy()
    X[rng.random(X.shape) < 0.2] = np.nan
    return X, X_ori


def test_validates_and_reports_shapes():
    report = validate_spec(_spec(MIXING))
    assert report["task"] == "imputation" and report["stages"][-1]["output_shape"] == ["B", 10, 3]


@pytest.mark.parametrize(
    "change,message",
    [
        ({"dims": {"T": 10, "F": 3, "H": 2}}, "unknown field 'H'"),
        ({"stages": [{"block": "feature_linear", "params": {"d_out": 2}}]}, "output"),
    ],
)
def test_rejects_invalid_imputation_specs(change, message):
    with pytest.raises(ValueError, match=message):
        validate_spec({**_spec(MIXING), **change})


def test_task_specific_classes_reject_the_other_task():
    with pytest.raises(ValueError, match="ComposedImputer"):
        ComposedForecaster(_spec(MIXING), device="cpu")
    forecasting = {"spec_version": 1, "task": "forecasting", "dims": {"T": 10, "F": 3, "H": 2, "K": 1}, "stages": []}
    forecasting["stages"] = [
        {"block": "time_linear", "params": {"out_len": "H"}},
        {"block": "feature_linear", "params": {"d_out": "K"}},
    ]
    with pytest.raises(ValueError, match="ComposedForecaster"):
        ComposedImputer(forecasting, device="cpu")


def test_fit_predict_keeps_observed_values_and_reloads(tmp_path):
    X, X_ori = _data()
    model = ComposedImputer(_spec(MIXING), epochs=2, device="cpu", verbose=False)
    model.fit({"X": X}, {"X": X, "X_ori": X_ori})
    imputed = model.predict({"X": X})["imputation"]
    observed = ~np.isnan(X)
    assert imputed.shape == X.shape and np.isfinite(imputed).all()
    np.testing.assert_allclose(imputed[observed], X[observed], rtol=0, atol=1e-6)
    model.save(str(tmp_path / "imputer.pypots"))
    restored = load_composed(str(tmp_path / "imputer.pypots"), device="cpu")
    assert isinstance(restored, ComposedImputer)
    np.testing.assert_array_equal(restored.predict({"X": X})["imputation"], imputed)


def test_validation_requires_ground_truth():
    X, _ = _data()
    with pytest.raises(ValueError, match="X_ori"):
        ComposedImputer(_spec(MIXING), epochs=1, device="cpu", verbose=False).fit({"X": X}, {"X": X})


@pytest.mark.parametrize("stages,status", [(MIXING, "supported"), (PER_FEATURE, "unsupported")])
def test_cross_feature_claim_matches_behaviour(stages, status):
    profile = derive_profile(_spec(stages))
    assert profile["task"] == "imputation" and profile["model"] == "ComposedImputer"
    assert ("Other features can affect imputation" in profile["capabilities"]["nan_input"]["note"]) == (
        status == "supported"
    )
    assert "covariate_use" not in profile["capabilities"]
    X, _ = _data()
    model = ComposedImputer(_spec(stages), epochs=1, device="cpu", verbose=False)
    perturbed = X.copy()
    perturbed[:, :, 1:] += 1.0
    before, after = model.predict({"X": X})["imputation"], model.predict({"X": perturbed})["imputation"]
    missing = np.isnan(X[:, :, 0])
    changed = not np.allclose(before[:, :, 0][missing], after[:, :, 0][missing])
    assert changed == (status == "supported")


def test_cli_train_and_predict_imputation_spec(tmp_path):
    X, X_ori = _data()
    save_dict_into_h5({"X": X}, str(tmp_path), "train.h5")
    save_dict_into_h5({"X": X, "X_ori": X_ori}, str(tmp_path), "val.h5")
    save_dict_into_h5({"X": X}, str(tmp_path), "test.h5")
    spec_path = tmp_path / "imputer.json"
    spec_path.write_text(json.dumps(_spec(MIXING)), encoding="utf-8")
    runner = CliRunner()
    result = runner.invoke(
        train,
        [
            "--model-spec",
            str(spec_path),
            "--train_set",
            str(tmp_path / "train.h5"),
            "--val_set",
            str(tmp_path / "val.h5"),
            "--epochs",
            "1",
            "--saving_path",
            str(tmp_path / "runs"),
            "--device",
            "cpu",
        ],
    )
    assert result.exit_code == 0, result.output
    (checkpoint,) = Path(tmp_path / "runs").rglob("ComposedImputer.pypots")
    result = runner.invoke(
        predict,
        [
            "--model-spec",
            str(spec_path),
            "--model_path",
            str(checkpoint),
            "--test_set",
            str(tmp_path / "test.h5"),
            "--output",
            str(tmp_path / "pred.h5"),
            "--device",
            "cpu",
        ],
    )
    assert result.exit_code == 0, result.output
    with h5py.File(tmp_path / "pred.h5", "r") as handle:
        assert handle["imputation"].shape == X.shape
    result = runner.invoke(train, ["--model-spec", str(spec_path), "--task", "forecasting"])
    assert result.exit_code != 0 and "imputation model" in result.output
