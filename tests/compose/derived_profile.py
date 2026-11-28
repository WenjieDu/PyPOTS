"""Tests for profiles derived from composed forecaster specs."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from click.testing import CliRunner

import pypots
from pypots.cli.compose import compose
from pypots.compose import ComposedForecaster, derive_profile, load_composed

DIMS = {"T": 12, "F": 3, "H": 4, "K": 1}
MASK_AWARE = [
    {"block": "saits_embedding", "dims": {"D": 8}},
    {"block": "time_linear", "params": {"out_len": "H"}},
    {"block": "feature_linear", "params": {"d_out": "K"}},
]
VALUES_ONLY = [
    {"block": "feature_linear", "params": {"d_out": 8}},
    {"block": "time_linear", "params": {"out_len": "H"}},
    {"block": "feature_linear", "params": {"d_out": "K"}},
]
LATE_FUSION = [
    {"block": "time_linear", "params": {"out_len": "H"}},
    {"block": "feature_linear", "params": {"d_out": "K"}},
]


def _spec(stages, **dims):
    return {"spec_version": 1, "task": "forecasting", "dims": {**DIMS, **dims}, "stages": stages}


def _model(spec):
    torch.manual_seed(0)
    return ComposedForecaster(spec, epochs=1, device="cpu", verbose=False)


def _history(seed=0):
    X = np.random.default_rng(seed).normal(size=(5, DIMS["T"], DIMS["F"]))
    X[:, 3:6, 0] = np.nan
    return X


@pytest.mark.parametrize(
    "stages,mask_aware,where",
    [
        (MASK_AWARE, "supported", "from stage 0"),
        (VALUES_ONLY, "unsupported", "from stage 0"),
        (LATE_FUSION, "unsupported", "only through the final stage"),
    ],
)
def test_claims_follow_the_spec(stages, mask_aware, where):
    profile = derive_profile(_spec(stages))
    assert profile["status"] == "derived" and profile["model"] == "ComposedForecaster"
    assert profile["claims"]["mask_aware"]["status"] == mask_aware
    covariate = profile["claims"]["covariate_use"]
    assert covariate["status"] == "supported" and where in covariate["note"]
    assert profile["claims"]["physical_time_input"]["status"] == "unsupported"
    assert profile["claims"]["quality"]["status"] == "unknown"


def test_no_covariates_when_every_column_is_forecast():
    spec = _spec([{"block": "time_linear", "params": {"out_len": "H"}}], K=3)
    assert derive_profile(spec)["claims"]["covariate_use"]["status"] == "unsupported"


@pytest.mark.parametrize("stages", [MASK_AWARE, VALUES_ONLY])
def test_mask_claim_matches_model_behaviour(stages):
    # Without the mask, NaN arrives as 0, so a values-only model cannot tell the two apart.
    model, X = _model(_spec(stages)), _history()
    with_nan = model.predict({"X": X})["forecasting"]
    with_zero = model.predict({"X": np.nan_to_num(X)})["forecasting"]
    identical = np.array_equal(with_nan, with_zero)
    assert identical == (derive_profile(model.spec)["claims"]["mask_aware"]["status"] == "unsupported")


@pytest.mark.parametrize("stages", [MASK_AWARE, VALUES_ONLY, LATE_FUSION])
def test_covariate_claim_matches_model_behaviour(stages):
    model, X = _model(_spec(stages)), _history()
    perturbed = X.copy()
    perturbed[:, :, 2] += 1.0  # a column that is not forecast
    changed = not np.allclose(model.predict({"X": X})["forecasting"], model.predict({"X": perturbed})["forecasting"])
    assert changed == (derive_profile(model.spec)["claims"]["covariate_use"]["status"] == "supported")


def test_identity_and_evidence():
    spec = _spec(MASK_AWARE)
    profile = derive_profile(spec)
    root = Path(pypots.__file__).resolve().parent
    for evidence in profile["evidence"].values():
        assert hashlib.sha256((root / evidence["path"]).read_bytes()).hexdigest() == evidence["sha256"]
    changed = json.loads(json.dumps(spec))
    changed["stages"][0]["dims"]["D"] = 16
    assert derive_profile(changed)["spec_sha256"] != profile["spec_sha256"]
    assert derive_profile(spec)["profile_sha256"] == profile["profile_sha256"]


def test_derivation_builds_no_modules(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("derive_profile must not build modules")

    monkeypatch.setattr("pypots.nn.blocks.build_block", fail)
    monkeypatch.setattr("pypots.compose.spec.build_block", fail)
    derive_profile(_spec(MASK_AWARE))


def test_invalid_spec_is_rejected():
    with pytest.raises(ValueError, match="stage 0"):
        derive_profile(_spec([{"block": "tcn_temporal_block", "params": {"n_outputs": 2}}]))


def test_saved_model_reports_its_profile(tmp_path):
    model = _model(_spec(MASK_AWARE))
    model.save(str(tmp_path / "model.pypots"))
    restored = load_composed(str(tmp_path / "model.pypots"), device="cpu")
    assert restored.profile()["profile_sha256"] == derive_profile(model.spec)["profile_sha256"]


def test_cli_profile(tmp_path):
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(_spec(MASK_AWARE)), encoding="utf-8")
    bad.write_text(json.dumps(_spec([{"block": "nope"}])), encoding="utf-8")
    runner = CliRunner()
    result = runner.invoke(compose, ["profile", str(good), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["claims"]["mask_aware"]["status"] == "supported"
    result = runner.invoke(compose, ["profile", str(bad), "--json"])
    assert result.exit_code == 1 and json.loads(result.output)["status"] == "invalid"
