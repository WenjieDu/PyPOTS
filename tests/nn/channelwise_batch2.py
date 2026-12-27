"""Channel isolation of the second batch of channel-wise SAITS models."""

# License: BSD-3-Clause

import pytest
import torch

from pypots.anomaly_detection import PatchTST as AnomalyPatchTST
from pypots.classification import PatchTST as ClassificationPatchTST
from pypots.forecasting import MOMENT as ForecastingMOMENT
from pypots.imputation import MOMENT as ImputationMOMENT
from pypots.imputation import FreTS, PatchTST, TiDE
from tests.tiny_llms import TINY_T5_WIDTH, tiny_t5

BATCH_SIZE, N_STEPS, N_FEATURES, HORIZON = 2, 8, 3, 4
SHARED = {"n_steps": N_STEPS, "n_features": N_FEATURES, "device": "cpu"}
PATCHTST = {
    "patch_size": 4,
    "patch_stride": 2,
    "n_layers": 1,
    "d_model": 8,
    "n_heads": 2,
    "d_k": 4,
    "d_v": 4,
    "d_ffn": 16,
    "dropout": 0.0,
    "attn_dropout": 0.0,
}
TIDE = {"n_layers": 1, "d_model": 8, "d_hidden": 8, "d_feature_encode": 4, "d_temporal_decoder_hidden": 8}
FRETS = {"embed_size": 8, "hidden_size": 16}
MOMENT = {
    "patch_size": 2,
    "patch_stride": 2,
    "transformer_backbone": "t5-small",
    "transformer_type": "encoder_only",
    "n_layers": 1,
    "d_ffn": 16,
    "d_model": TINY_T5_WIDTH,
    "dropout": 0.0,
    "head_dropout": 0.0,
    "finetuning_mode": "zero-shot",
    "revin_affine": False,
    "add_positional_embedding": False,
    "value_embedding_bias": False,
    "orth_gain": 1.41,
    "mask_ratio": 0.25,
}
CASES = [
    (PatchTST, PATCHTST, "reconstruction"),
    (AnomalyPatchTST, dict(PATCHTST, anomaly_rate=0.05), "reconstruction"),
    (ClassificationPatchTST, dict(PATCHTST, n_classes=2), "logits"),
    (TiDE, TIDE, "reconstruction"),
    (FreTS, dict(FRETS, channel_independence=True), "reconstruction"),
    (FreTS, dict(FRETS, channel_independence=False), "reconstruction"),
    (ImputationMOMENT, MOMENT, "reconstruction"),
    (ForecastingMOMENT, dict(MOMENT, term="long", n_pred_steps=HORIZON, n_pred_features=2), "forecasting"),
    (ForecastingMOMENT, dict(MOMENT, term="short", n_pred_steps=HORIZON, n_pred_features=2), "forecasting"),
]


@pytest.mark.parametrize(
    ("model_class", "params", "result_key"),
    CASES,
    ids=[
        "patchtst-impute",
        "patchtst-anomaly",
        "patchtst-classify",
        "tide",
        "frets-ci",
        "frets-mix",
        "moment-impute",
        "moment-long",
        "moment-short",
    ],
)
def test_channel_isolation(model_class, params, result_key):
    with torch.random.fork_rng(devices=[]), torch.inference_mode(), tiny_t5():
        torch.manual_seed(2024)
        model = model_class(**SHARED, **params).model.eval()
        X = torch.randn(BATCH_SIZE, N_STEPS, N_FEATURES)
        mask = torch.ones_like(X)
        changed_X, changed_mask = X.clone(), mask.clone()
        changed_X[:, ::2, 0] += 4
        changed_X[:, 1::2, 0] = 0
        changed_mask[:, 1::2, 0] = 0

        if model_class is FreTS:
            embedded = model.saits_embedding(X, mask)
            assert embedded.shape == X.shape
            torch.testing.assert_close(
                embedded[..., 1:], model.saits_embedding(changed_X, changed_mask)[..., 1:], rtol=0, atol=0
            )

        before_projection = []
        if result_key == "logits":
            model.projection.register_forward_pre_hook(lambda _module, inputs: before_projection.append(inputs[0]))

        def predict(values, observed):
            torch.manual_seed(7)  # Reuse the same random patches in legacy MOMENT imputation.
            return model({"X": values, "missing_mask": observed})[result_key]

        original, changed = predict(X, mask), predict(changed_X, changed_mask)
        if result_key == "logits":
            assert original.shape == changed.shape == (BATCH_SIZE, params["n_classes"])
            original, changed = (x.reshape(BATCH_SIZE, N_STEPS, -1) for x in before_projection)
        expected_shape = (BATCH_SIZE, HORIZON, 2) if result_key == "forecasting" else (BATCH_SIZE, N_STEPS, N_FEATURES)
        assert original.shape == changed.shape == expected_shape
        assert not torch.allclose(original[..., 0], changed[..., 0])
        if model_class is FreTS and not params["channel_independence"]:
            assert not torch.allclose(original[..., 1:], changed[..., 1:])
        else:
            torch.testing.assert_close(original[..., 1:], changed[..., 1:], rtol=0, atol=0)
        if result_key == "forecasting":
            # Additional input channels must leave the leading target channels alone.
            extra_X, extra_mask = X.clone(), mask.clone()
            extra_X[..., -1] = 0
            extra_mask[..., -1] = 0
            torch.testing.assert_close(original, predict(extra_X, extra_mask), rtol=0, atol=0)


def test_tide_d_model_is_deprecated():
    with pytest.warns(DeprecationWarning, match="d_model is deprecated and unused by TiDE"):
        TiDE(**SHARED, **TIDE)


def test_tide_imputation_uses_observed_history_at_missing_steps():
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(2024)
        model = TiDE(**SHARED, **dict(TIDE, d_model=None)).model.eval()
        X = torch.randn(BATCH_SIZE, N_STEPS, N_FEATURES)
        mask = torch.ones_like(X)
        mask[:, -1, 0] = 0
        X[:, -1, 0] = 0
        changed_X = X.clone()
        changed_X[:, :-1, 0] += 2

        original = model({"X": X, "missing_mask": mask})["imputation"]
        changed = model({"X": changed_X, "missing_mask": mask})["imputation"]

        assert not torch.allclose(original[:, -1, 0], changed[:, -1, 0])
