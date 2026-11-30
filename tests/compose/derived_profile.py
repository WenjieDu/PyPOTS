"""Tests for profiles derived from composed forecaster specs."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json

import numpy as np
import pytest
import torch
from click.testing import CliRunner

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
    assert profile["model"] == "ComposedForecaster"
    assert ("read the mask" in profile["capabilities"]["nan_input"]["note"]) == (mask_aware == "supported")
    covariate = profile["capabilities"]["covariate_use"]
    assert covariate["value"] == "supported" and where in covariate["note"]
    assert profile["capabilities"]["time_basis"]["value"] == "observation_index"
    assert profile["capabilities"]["training"]["value"] == "from_scratch"


def test_no_covariates_when_every_column_is_forecast():
    spec = _spec([{"block": "time_linear", "params": {"out_len": "H"}}], K=3)
    assert derive_profile(spec)["capabilities"]["covariate_use"]["value"] == "unsupported"


@pytest.mark.parametrize("stages", [MASK_AWARE, VALUES_ONLY])
def test_mask_claim_matches_model_behaviour(stages):
    # Without the mask, NaN arrives as 0, so a values-only model cannot tell the two apart.
    model, X = _model(_spec(stages)), _history()
    with_nan = model.predict({"X": X})["forecasting"]
    with_zero = model.predict({"X": np.nan_to_num(X)})["forecasting"]
    identical = np.array_equal(with_nan, with_zero)
    assert identical == (
        "no stage reads missing_mask" in derive_profile(model.spec)["capabilities"]["nan_input"]["note"]
    )


@pytest.mark.parametrize("stages", [MASK_AWARE, VALUES_ONLY, LATE_FUSION])
def test_covariate_claim_matches_model_behaviour(stages):
    model, X = _model(_spec(stages)), _history()
    perturbed = X.copy()
    perturbed[:, :, 2] += 1.0  # a column that is not forecast
    changed = not np.allclose(model.predict({"X": X})["forecasting"], model.predict({"X": perturbed})["forecasting"])
    assert changed == (derive_profile(model.spec)["capabilities"]["covariate_use"]["value"] == "supported")


def test_spec_identity_and_determinism():
    spec = _spec(MASK_AWARE)
    profile = derive_profile(spec)
    changed = json.loads(json.dumps(spec))
    changed["stages"][0]["dims"]["D"] = 16
    assert derive_profile(changed)["spec_sha256"] != profile["spec_sha256"]
    assert len(profile["spec_sha256"]) == 64
    assert derive_profile(spec) == profile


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
    assert restored.profile() == derive_profile(model.spec)


def test_cli_profile(tmp_path):
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(_spec(MASK_AWARE)), encoding="utf-8")
    bad.write_text(json.dumps(_spec([{"block": "nope"}])), encoding="utf-8")
    runner = CliRunner()
    result = runner.invoke(compose, ["profile", str(good), "--json"])
    assert result.exit_code == 0, result.output
    assert "read the mask" in json.loads(result.output)["capabilities"]["nan_input"]["note"]
    result = runner.invoke(compose, ["profile", str(bad), "--json"])
    assert result.exit_code == 1 and json.loads(result.output)["status"] == "invalid"


@pytest.mark.parametrize("individual", [False, True])
def test_cli_profile_channelwise_embedding(tmp_path, individual):
    stages = [
        {"block": "channelwise_saits_embedding", "params": {"individual": individual}},
        {"block": "time_linear", "params": {"out_len": "H"}},
    ]
    path = tmp_path / "channelwise.json"
    path.write_text(json.dumps(_spec(stages, K=DIMS["F"])), encoding="utf-8")
    result = CliRunner().invoke(compose, ["profile", str(path), "--json"])
    assert result.exit_code == 0, result.output
    capabilities = json.loads(result.output)["capabilities"]
    assert capabilities["channel_mixing"]["value"] == "unsupported"
    assert capabilities["nan_input"]["value"] == "supported"
    assert "read the mask" in capabilities["nan_input"]["note"]
