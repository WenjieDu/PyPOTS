"""Tests for graph wiring in composition specs: ids, named inputs, merge ops and the output stage."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json

import numpy as np
import pytest

from pypots.compose import ComposedForecaster, derive_profile, load_composed, validate_spec

DIMS = {"T": 12, "F": 3, "H": 4, "K": 1}


def _spec(stages, **extra):
    return {"spec_version": 1, "task": "forecasting", "dims": dict(DIMS), "stages": stages, **extra}


RESIDUAL = [
    {"id": "emb", "block": "saits_embedding", "dims": {"D": 8}},
    {"id": "enc", "block": "transformer_encoder", "params": {"n_layers": 1, "n_heads": 2, "d_ffn": 16}},
    {"id": "res", "block": "add", "inputs": ["emb", "enc"]},
    {"block": "time_linear", "params": {"out_len": "H"}},
    {"block": "feature_linear", "params": {"d_out": "K"}},
]
# Two branches: a per-channel linear forecast of X, and a mask-aware encoder; joined by feature concatenation.
TWO_BRANCH = [
    {"id": "linear", "block": "time_linear", "inputs": ["X"], "params": {"out_len": "H"}},
    {"id": "emb", "block": "saits_embedding", "inputs": ["X", "missing_mask"], "dims": {"D": 4}},
    {"id": "emb_h", "block": "time_linear", "inputs": ["emb"], "params": {"out_len": "H"}},
    {"id": "joined", "block": "concat_axis2", "inputs": ["linear", "emb_h"]},
    {"id": "head", "block": "feature_linear", "inputs": ["joined"], "params": {"d_out": "K"}},
]


def _history(seed=0):
    X = np.random.default_rng(seed).normal(size=(8, DIMS["T"], DIMS["F"]))
    X[:, 2:4, 0] = np.nan
    return X


@pytest.mark.parametrize("stages", [RESIDUAL, TWO_BRANCH], ids=["residual", "two_branch"])
def test_graph_specs_validate_train_and_reload(stages, tmp_path):
    report = validate_spec(_spec(stages))
    assert report["stages"][-1]["output_shape"] == ["B", 4, 1]
    if stages is TWO_BRANCH:
        assert report["stages"][3]["input_names"] == ["linear", "emb_h"]
        assert report["stages"][3]["output_shape"] == ["B", 4, 7]
    X = _history()
    model = ComposedForecaster(_spec(stages), epochs=1, device="cpu", verbose=False)
    model.fit({"X": X, "X_pred": np.random.default_rng(1).normal(size=(8, 4, 1))})
    forecast = model.predict({"X": X})["forecasting"]
    assert forecast.shape == (8, 4, 1) and np.isfinite(forecast).all()
    model.save(str(tmp_path / "graph.pypots"))
    restored = load_composed(str(tmp_path / "graph.pypots"), device="cpu")
    np.testing.assert_array_equal(restored.predict({"X": X})["forecasting"], forecast)


def test_output_field_selects_a_stage():
    stages = [*RESIDUAL[:3], {"id": "late", "block": "time_linear", "inputs": ["res"], "params": {"out_len": "H"}}]
    stages.append({"id": "head", "block": "feature_linear", "inputs": ["late"], "params": {"d_out": "K"}})
    assert validate_spec(_spec(stages, output="head"))["output"] == "head"


@pytest.mark.parametrize(
    "stages,extra,message",
    [
        ([{"block": "time_linear", "inputs": ["nope"], "params": {"out_len": "H"}}], {}, r"inputs\[0\] 'nope'"),
        (
            [
                {"id": "a", "block": "time_linear", "inputs": ["b"], "params": {"out_len": "H"}},
                {"id": "b", "block": "feature_linear", "inputs": ["X"], "params": {"d_out": "K"}},
            ],
            {},
            r"inputs\[0\] 'b' is not X, missing_mask or the id of an earlier stage",
        ),
        ([{"id": "X", "block": "time_linear", "params": {"out_len": "H"}}], {}, "id must be a new identifier"),
        (
            [
                {"id": "a", "block": "time_linear", "params": {"out_len": "H"}},
                {"id": "a", "block": "feature_linear", "params": {"d_out": "K"}},
            ],
            {},
            "id must be a new identifier",
        ),
        (
            [
                {"id": "dead", "block": "feature_linear", "inputs": ["X"], "params": {"d_out": 5}},
                {"id": "a", "block": "time_linear", "inputs": ["X"], "params": {"out_len": "H"}},
                {"id": "b", "block": "feature_linear", "inputs": ["a"], "params": {"d_out": "K"}},
            ],
            {},
            r"stage 0 \(dead\) do not reach the output",
        ),
        (RESIDUAL, {"output": "nope"}, "output must be the id of a stage"),
        ([*RESIDUAL[:2], {"block": "add"}], {}, r"inputs must be listed: the block reads \['x', 'y'\]"),
        ([*RESIDUAL[:2], {"block": "add", "inputs": ["emb"]}], {}, "inputs lists 1 names"),
        (
            [
                {"id": "a", "block": "time_linear", "inputs": ["X"], "params": {"out_len": "H"}},
                {"id": "sum", "block": "add", "inputs": ["a", "X"]},
            ],
            {},
            r"sum: add\)\. inputs expected",
        ),
        (
            [
                {"id": "flip", "block": "swap_axes", "inputs": ["X"]},
                {"id": "sum", "block": "add", "inputs": ["flip", "X"]},
            ],
            {},
            "one layout",
        ),
    ],
)
def test_wiring_errors_name_the_stage(stages, extra, message):
    with pytest.raises(ValueError, match=message):
        validate_spec(_spec(stages, **extra))


def test_profile_follows_graph_paths():
    profile = derive_profile(_spec(TWO_BRANCH))
    assert "read the mask" in profile["capabilities"]["nan_input"]["note"]
    assert "stage 1 (emb: saits_embedding)" in profile["capabilities"]["nan_input"]["note"]
    covariate = profile["capabilities"]["covariate_use"]
    assert covariate["value"] == "supported" and "from stage 1 (emb: saits_embedding)" in covariate["note"]

    late = [TWO_BRANCH[0], {"id": "head", "block": "feature_linear", "inputs": ["linear"], "params": {"d_out": "K"}}]
    late_profile = derive_profile(_spec(late))
    assert "no stage reads missing_mask" in late_profile["capabilities"]["nan_input"]["note"]
    assert (
        "only through the final stage (head: feature_linear)" in late_profile["capabilities"]["covariate_use"]["note"]
    )


def test_linear_specs_are_unchanged_graphs():
    linear = _spec(
        [{"block": "time_linear", "params": {"out_len": "H"}}, {"block": "feature_linear", "params": {"d_out": "K"}}]
    )
    wired = json.loads(json.dumps(linear))
    wired["stages"][0].update(id="a", inputs=["X"])
    wired["stages"][1].update(id="b", inputs=["a"])
    assert [s["output_shape"] for s in validate_spec(linear)["stages"]] == [
        s["output_shape"] for s in validate_spec(wired)["stages"]
    ]


# Autoformer-style: decompose, encode/decode the seasonal part, project the trend, and add the two forecasts.
DECOMPOSED = [
    {"id": "decomp", "block": "series_decomposition", "inputs": ["X"], "params": {"kernel_size": 3}},
    {"id": "emb", "block": "saits_embedding", "inputs": ["decomp.seasonal", "missing_mask"], "dims": {"D": 8}},
    {"id": "enc", "block": "transformer_encoder", "params": {"n_layers": 1, "n_heads": 2, "d_ffn": 16}},
    {"id": "query", "block": "time_linear", "inputs": ["enc"], "params": {"out_len": "H"}},
    {"id": "dec", "block": "transformer_decoder", "inputs": ["query", "enc"], "params": {"n_layers": 1, "n_heads": 2}},
    {"id": "season", "block": "feature_linear", "inputs": ["dec"], "params": {"d_out": "K"}},
    {"id": "trend_h", "block": "time_linear", "inputs": ["decomp.trend"], "params": {"out_len": "H"}},
    {"id": "trend", "block": "feature_linear", "inputs": ["trend_h"], "params": {"d_out": "K"}},
    {"id": "sum", "block": "add", "inputs": ["season", "trend"]},
]


def test_ports_decoder_and_merge_train():
    report = validate_spec(_spec(DECOMPOSED))
    assert report["stages"][0]["output_shape"] == {"seasonal": ["B", 12, 3], "trend": ["B", 12, 3]}
    assert report["stages"][4]["input_shapes"] == [["B", 4, 8], ["B", 12, 8]]
    X = _history()
    model = ComposedForecaster(_spec(DECOMPOSED), epochs=1, device="cpu", verbose=False)
    model.fit({"X": X, "X_pred": np.random.default_rng(2).normal(size=(8, 4, 1))})
    assert model.predict({"X": X})["forecasting"].shape == (8, 4, 1)
    assert "read the mask" in derive_profile(_spec(DECOMPOSED))["capabilities"]["nan_input"]["note"]


def test_dlinear_block_keeps_the_history_length_by_default():
    spec = _spec(
        [
            {"id": "decomp", "block": "series_decomposition", "params": {"kernel_size": 3}},
            {"id": "linear", "block": "dlinear_backbone", "inputs": ["decomp.seasonal", "decomp.trend"]},
            {"id": "sum", "block": "add", "inputs": ["linear.seasonal", "linear.trend"]},
            {"block": "time_linear", "params": {"out_len": "H"}},
        ],
        dims={**DIMS, "K": DIMS["F"]},
    )
    stage = validate_spec(spec)["stages"][1]
    assert stage["resolved_params"] == {"individual": False, "n_steps": 12, "n_features": 3}
    assert stage["output_shape"] == {"seasonal": ["B", 12, 3], "trend": ["B", 12, 3]}
    assert derive_profile(spec)["capabilities"]["channel_mixing"]["value"] == "unsupported"
    model = ComposedForecaster(spec, device="cpu", verbose=False)
    assert model.predict({"X": _history()})["forecasting"].shape == (8, 4, 3)


@pytest.mark.parametrize(
    "stages,message",
    [
        (
            [
                {"id": "decomp", "block": "series_decomposition", "inputs": ["X"], "params": {"kernel_size": 3}},
                {"block": "time_linear", "inputs": ["decomp"], "params": {"out_len": "H"}},
            ],
            r"named outputs, reference one of \['decomp.seasonal', 'decomp.trend'\]",
        ),
        (
            [
                {"id": "a", "block": "time_linear", "inputs": ["X"], "params": {"out_len": "H"}},
                {"id": "b", "block": "feature_linear", "inputs": ["a"], "params": {"d_out": "K"}},
                {"id": "decomp", "block": "series_decomposition", "inputs": ["b"], "params": {"kernel_size": 3}},
            ],
            "has named outputs; finish with a stage that has a single output",
        ),
    ],
)
def test_port_errors(stages, message):
    with pytest.raises(ValueError, match=message):
        validate_spec(_spec(stages))


def test_revin_round_trip_and_mask_role():
    from pypots.compose import ComposedImputer

    stages = [
        {"id": "norm", "block": "revin_norm"},
        {"id": "out", "block": "revin_denorm", "inputs": ["norm.x", "norm.stats"]},
    ]
    spec = {"spec_version": 1, "task": "imputation", "dims": {"T": 12, "F": 3}, "stages": stages}
    X = _history()
    model = ComposedImputer(spec, device="cpu", verbose=False)
    reconstruction = model.predict({"X": X})["imputation"]
    observed = ~np.isnan(X)
    np.testing.assert_allclose(reconstruction[observed], X[observed], rtol=1e-4, atol=1e-4)
    # The mask feeds only RevIN's statistics, so the model cannot tell missing values from zeros.
    assert "no stage reads missing_mask" in derive_profile(spec)["capabilities"]["nan_input"]["note"]


def test_revin_wraps_a_forecaster():
    stages = [
        {"id": "norm", "block": "revin_norm"},
        {"id": "h", "block": "time_linear", "inputs": ["norm.x"], "params": {"out_len": "H"}},
        {"id": "k", "block": "feature_linear", "params": {"d_out": "K"}},
        {"id": "out", "block": "revin_denorm", "inputs": ["k", "norm.stats"]},
    ]
    report = validate_spec(_spec(stages))
    assert report["stages"][-1]["input_shapes"] == [["B", 4, 1], ["B", 4, 3]]
    X = _history()
    model = ComposedForecaster(_spec(stages), epochs=1, device="cpu", verbose=False)
    model.fit({"X": X, "X_pred": np.random.default_rng(3).normal(size=(8, 4, 1))})
    assert np.isfinite(model.predict({"X": X})["forecasting"]).all()
