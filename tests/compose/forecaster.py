"""Validate, train, and restore declarative forecasters."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import numpy as np
import pytest
import torch
from torch import nn

import pypots
from pypots.compose import ComposedForecaster, load_composed, spec_json_schema, validate_spec
from pypots.compose import spec as compiler


@pytest.fixture
def spec():
    return {
        "spec_version": 1,
        "task": "forecasting",
        "dims": {"T": 7, "F": 3, "H": 2, "K": 1},
        "stages": [
            {"block": "saits_embedding", "dims": {"D": 8}},
            {
                "block": "transformer_encoder",
                "params": {"n_layers": 1, "n_heads": 2, "d_ffn": 16, "dropout": 0, "attn_dropout": 0},
            },
            {"block": "time_linear", "params": {"out_len": "H"}},
            {"block": "feature_linear", "params": {"d_out": "K"}},
        ],
    }


def test_static_report_and_schema(spec, monkeypatch):
    def unexpected_build(*args, **kwargs):
        pytest.fail("static validation instantiated a module")

    monkeypatch.setattr(compiler, "build_block", unexpected_build)
    report = validate_spec(spec)
    assert report["valid"] and report["parameter_count"] is None
    assert report["stages"][0]["input_shapes"] == [["B", 7, 3], ["B", 7, 3]]
    assert [stage["output_shape"] for stage in report["stages"]] == [
        ["B", 7, 8],
        ["B", 7, 8],
        ["B", 2, 8],
        ["B", 2, 1],
    ]
    assert report["stages"][0]["resolved_params"]["d_in"] == 6
    assert report["stages"][1]["resolved_params"]["d_k"] == 4
    schema = spec_json_schema()
    assert schema["properties"]["spec_version"]["const"] == 1
    assert schema["properties"]["dims"]["additionalProperties"] is False


@pytest.mark.parametrize(
    ("stage", "updates", "message"),
    [
        (0, {"block": "typo"}, r"stage 0.*typo.*block"),
        (0, {"params": {"extra": 1}}, r"stage 0.*params.*extra"),
        (0, {"params": {"d_out": 8}}, r"stage 0.*params.*d_out.*derived"),
        (0, {"dims": {"other": 8}}, r"stage 0.*dims.*other"),
        (0, {"dims": {}}, r"stage 0.*dims.D"),
        (1, {"params": {"n_heads": "F"}}, r"stage 1.*constraint.*n_heads"),
        (1, {"params": {"n_heads": "unknown"}}, r"stage 1.*params.n_heads.*unknown"),
        (1, {"block": "saits_embedding", "params": {}}, r"stage 1.*inputs must be listed.*X.*missing_mask"),
        (1, {"block": "tcn_temporal_block", "params": {"n_outputs": 4}}, r"stage 1.*expected.*actual.*swap_axes"),
        (2, {"params": {"out_len": False}}, r"stage 2.*out_len.*int"),
        (3, {"params": {"d_out": 2}}, r"stage 3.*output.*expected.*actual"),
    ],
)
def test_bad_stage_rejected_even_with_counting(spec, stage, updates, message, monkeypatch):
    def unexpected_build(*args, **kwargs):
        pytest.fail("invalid spec reached instantiation")

    monkeypatch.setattr(compiler, "build_block", unexpected_build)
    spec["stages"][stage].update(updates)
    with pytest.raises(ValueError, match=message):
        validate_spec(spec, count_params=True)


@pytest.mark.parametrize(
    ("changes", "detail"),
    [
        ({"dims": {"T": 7, "F": 3, "H": 2, "K": 4}}, r"dims.K.*F"),
        ({"dims": {"T": 7, "F": 3, "H": 2, "K": 1, "B": 4}}, r"dims.*B"),
        ({"spec_version": True}, "spec_version"),
        ({"task": "representation"}, "task"),
        ({"extra": 1}, "extra"),
    ],
)
def test_invalid_top_level_fields(spec, changes, detail):
    with pytest.raises(ValueError, match=detail):
        validate_spec({**spec, **changes})


def test_swaps_bridge_tcn_and_reject_wrong_final_layout(spec):
    spec["stages"][1:2] = [
        {"block": "swap_axes"},
        {"block": "tcn_temporal_block", "params": {"n_outputs": "2 * F"}},
        {"block": "swap_axes"},
    ]
    report = validate_spec(spec)
    assert [stage["output_shape"] for stage in report["stages"][1:4]] == [
        ["B", 8, 7],
        ["B", 6, 7],
        ["B", 7, 6],
    ]
    spec["dims"] = {"T": 2, "F": 2, "H": 2, "K": 2}
    spec["stages"] = [{"block": "feature_linear", "params": {"d_out": "K"}}, {"block": "swap_axes"}]
    with pytest.raises(ValueError, match=r"stage 1.*output.*expected.*actual.*swap_axes"):
        validate_spec(spec)


def test_compiler_reads_layout_from_catalog(spec, monkeypatch):
    entry = compiler.get_block("tcn_temporal_block")
    monkeypatch.setattr(compiler, "get_block", lambda name: {**entry, "name": name})
    spec["stages"] = [{"block": "another_convolution", "params": {"n_outputs": 3}}]
    with pytest.raises(ValueError, match="another_convolution.*expected channel-first.*actual time-first"):
        validate_spec(spec)


def test_patch_encoder_requires_channel_count_to_match_width(spec):
    spec["stages"] = [
        {"block": "swap_axes"},
        {"block": "patchtst_embedding", "dims": {"D": 8}, "params": {"patch_size": 3, "patch_stride": 2}},
        {"block": "patchtst_encoder"},
    ]
    with pytest.raises(ValueError, match=r"stage 2.*patchtst_encoder.*expected.*actual.*D channels"):
        validate_spec(spec)

    spec["dims"]["F"] = 8
    with pytest.raises(ValueError, match=r"stage 2.*output.*expected.*actual"):
        validate_spec(spec)


def test_parameter_count_matches_handwritten_probe(spec):
    from pypots.nn.modules.saits import SaitsEmbedding
    from pypots.nn.modules.transformer import TransformerEncoder

    reference = nn.ModuleList(
        [
            SaitsEmbedding(6, 8, with_pos=True, n_max_steps=7),
            TransformerEncoder(1, 8, 2, 4, 4, 16, 0, 0),
            nn.Linear(7, 2),
            nn.Linear(8, 1),
        ]
    )
    assert validate_spec(spec, count_params=True)["parameter_count"] == sum(p.numel() for p in reference.parameters())


def _data():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(6, 7, 3)).astype(np.float32)
    y = rng.normal(size=(6, 2, 1)).astype(np.float32)
    x[0, 2, 0] = np.nan
    y[0, 1, 0] = np.nan
    return {"X": x, "X_pred": y}


def test_fit_predict_and_safe_artifact_roundtrip(spec, tmp_path, monkeypatch):
    model = ComposedForecaster(spec, batch_size=3, epochs=2, device="cpu", verbose=False)
    train, validation = _data(), _data()
    model.fit(train, validation)
    test = {"X": validation["X"]}
    expected = model.predict(test)["forecasting"]
    assert expected.shape == (6, 2, 1) and np.isfinite(expected).all()
    path = tmp_path / "forecast.pypots"
    model.save(str(path))
    assert pypots.inspect_model(path)["model"]["hyperparameters"]["spec"] == spec

    # Composed artifacts load through the safe format; nothing may reach pickle.
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("torch.load must not be called"))
    restored = load_composed(path, device="cpu", verbose=False, batch_size=3)
    np.testing.assert_array_equal(pypots.load_model(path, device="cpu").predict(test)["forecasting"], expected)
    assert restored.spec == spec and not restored.model.training
    np.testing.assert_array_equal(restored.predict(test)["forecasting"], expected)


@pytest.mark.parametrize(
    ("key", "dims", "detail"), [("X", (6, 8, 3), "n_steps"), ("X_pred", (6, 2, 2), "n_pred_features")]
)
def test_fit_checks_dataset_dimensions(spec, key, dims, detail):
    model = ComposedForecaster(spec, device="cpu", verbose=False)
    data = _data()
    data[key] = np.ones(dims, dtype=np.float32)
    with pytest.raises(ValueError, match=rf"train_set.*{detail}"):
        model.fit(data)


def test_load_checkpoint_without_spec_fails(tmp_path):
    from pypots.forecasting import DLinear

    path = tmp_path / "ordinary.pypots"
    DLinear(4, 1, 2, 1, moving_avg_window_size=3, device="cpu", verbose=False).save(str(path))
    with pytest.raises(ValueError, match="spec"):
        load_composed(path, device="cpu")


def test_legacy_pickle_checkpoint_is_refused(tmp_path):
    path = tmp_path / "legacy.pypots"
    torch.save({"model_state_dict": {}, "hyperparameters": {}}, path)
    with pytest.raises(ValueError, match="Legacy PyTorch checkpoint refused"):
        load_composed(path, device="cpu")


def test_patchtst_chain_forecasts():
    # The PatchTST imputer's wiring: SAITS embedding to D channels, patches over time, encoder, prediction head.
    spec = {
        "spec_version": 1,
        "task": "forecasting",
        "dims": {"T": 12, "F": 3, "H": 4, "K": 1},
        "stages": [
            {"block": "saits_embedding", "dims": {"D": 8}},
            {"block": "swap_axes"},
            {"block": "patchtst_embedding", "dims": {"D": 8}, "params": {"patch_size": 4, "patch_stride": 2}},
            {"block": "patchtst_encoder", "params": {"n_layers": 1, "n_heads": 2, "d_ffn": 16}},
            {"block": "patchtst_prediction_head", "params": {"n_steps_forecast": "H"}},
            {"block": "feature_linear", "params": {"d_out": "K"}},
        ],
    }
    report = validate_spec(spec)
    assert [stage["output_shape"] for stage in report["stages"]][-3:] == [["B", 8, 8, 5], ["B", 4, 8], ["B", 4, 1]]
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 12, 3))
    X[rng.random(X.shape) < 0.1] = np.nan
    model = ComposedForecaster(spec, epochs=1, device="cpu", verbose=False)
    model.fit({"X": X, "X_pred": rng.normal(size=(8, 4, 1))})
    forecast = model.predict({"X": X})["forecasting"]
    assert forecast.shape == (8, 4, 1) and np.isfinite(forecast).all()
