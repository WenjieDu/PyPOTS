"""Behaviour that these models take from their papers or official code, and once lacked."""

import inspect

import numpy as np
import pytest
import torch

from pypots import anomaly_detection, classification, forecasting, imputation
from pypots.anomaly_detection import SAITS as SAITSDetector
from pypots.anomaly_detection import TEFN as TEFNDetector
from pypots.anomaly_detection import TimeMixer as TimeMixerDetector
from pypots.classification import CSAI as CSAIClassifier
from pypots.classification import GRUD as GRUDClassifier
from pypots.classification import SAITS as SAITSClassifier
from pypots.classification import TEFN as TEFNClassifier
from pypots.classification import TS2Vec as TS2VecClassifier
from pypots.classification.grud.data import DatasetForGRUD as GRUDClassifierData
from pypots.cli.workflows.model_registry import get_model_class
from pypots.clustering import CRLI, VaDER
from pypots.data.saving import save_dict_into_h5
from pypots.forecasting import GPT4TS
from pypots.forecasting.backtest.candidates import build_candidate, forecast_config, forecast_properties
from pypots.imputation import (
    CSAI,
    GPVAE,
    GRUD,
    MOMENT,
    SAITS,
    TEFN,
    TOTEM,
    TRMF,
    USGAN,
    Crossformer,
    ETSformer,
    Koopa,
    ModernTCN,
    NonstationaryTransformer,
    Reformer,
    TimeMixer,
    TimeMixerPP,
    TimesNet,
    TSLANet,
    iTransformer,
)
from pypots.imputation.backtest.candidates import build_model, candidate_config
from pypots.imputation.csai.data import DatasetForCSAI as CSAIData
from pypots.imputation.grud.data import DatasetForGRUD
from pypots.nn.modules.autoformer import AutoformerEncoder
from pypots.nn.modules.autoformer.layers import AutoCorrelation
from pypots.nn.modules.crli.layers import MultiRNNCell
from pypots.nn.modules.csai import BackboneBCSAI
from pypots.nn.modules.fedformer import FEDformerEncoder
from pypots.nn.modules.fedformer.layers import FourierBlock, FourierCrossAttention, MultiWaveletTransform
from pypots.nn.modules.informer.layers import ProbAttention
from pypots.nn.modules.nonstationary_transformer.layers import DeStationaryAttention
from pypots.nn.modules.pyraformer import PyraformerEncoder
from pypots.nn.modules.pyraformer.layers import get_mask
from pypots.nn.modules.stemgnn.layers import StockBlockLayer
from pypots.nn.modules.tide.autoencoder import TiDE as TiDENetwork
from pypots.nn.modules.transformer.attention import AttentionOperator, MultiHeadAttention, ScaledDotProductAttention
from pypots.nn.modules.trmf.backbone import BackboneTRMF
from pypots.nn.modules.tsicl import make_grid, prepare_context_tensors
from pypots.nn.modules.vader.layers import ImplicitImputation, PeepholeLSTMCell
from pypots.utils.checkpoint import save_checkpoint
from tests.tiny_llms import GPT4TS_WIDTH, TINY_T5_WIDTH, tiny_gpt2, tiny_t5

N_STEPS, N_FEATURES = 16, 3
QUIET = {"epochs": 1, "batch_size": 16, "device": "cpu", "verbose": False}
SCALES = {
    "n_layers": 1,
    "top_k": 1,
    "d_model": 4,
    "d_ffn": 4,
    "downsampling_layers": 1,
    "downsampling_window": 2,
}


@pytest.mark.parametrize(
    "model,order",
    [
        (
            anomaly_detection.FiLM,
            "n_steps n_features anomaly_rate window_size multiscale modes1 dropout mode_type d_model ORT_weight MIT_weight batch_size epochs patience",
        ),
        (
            anomaly_detection.PatchTST,
            "n_steps n_features anomaly_rate patch_size patch_stride n_layers d_model n_heads d_k d_v d_ffn dropout attn_dropout ORT_weight MIT_weight batch_size epochs patience",
        ),
        (
            classification.SeFT,
            "n_steps n_features n_classes n_layers n_heads d_model d_ffn dropout max_timescale batch_size epochs patience",
        ),
        (
            forecasting.FiLM,
            "n_steps n_features n_pred_steps n_pred_features window_size multiscale modes1 dropout mode_type d_model batch_size epochs patience",
        ),
        (
            imputation.FiLM,
            "n_steps n_features window_size multiscale modes1 dropout mode_type d_model ORT_weight MIT_weight batch_size epochs patience",
        ),
        (
            imputation.Koopa,
            "n_steps n_features n_seg_steps d_dynamic d_hidden n_hidden_layers n_blocks multistep alpha ORT_weight MIT_weight batch_size epochs patience",
        ),
        (
            imputation.PatchTST,
            "n_steps n_features patch_size patch_stride n_layers d_model n_heads d_k d_v d_ffn dropout attn_dropout ORT_weight MIT_weight batch_size epochs patience",
        ),
        (
            imputation.TiDE,
            "n_steps n_features n_layers d_model d_hidden d_feature_encode d_temporal_decoder_hidden dropout ORT_weight MIT_weight batch_size epochs patience",
        ),
        (
            imputation.TSLANet,
            "n_steps n_features n_layers patch_size d_embedding mask_ratio dropout batch_size epochs patience",
        ),
    ],
)
def test_positional_arguments_through_patience(model, order):
    names = list(inspect.signature(model).parameters)
    assert names[: names.index("patience") + 1] == order.split()


@pytest.fixture
def sets():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    full = np.sin(np.arange(N_STEPS) / 2 + rng.uniform(0, 6, (32, 1)))[:, :, None] * np.array([1.0, 2.0, 3.0])
    full = full.astype("float32")
    part = full.copy()
    part[rng.random(full.shape) < 0.2] = np.nan
    return {"X": part, "X_ori": full}


IMPUTERS = {
    "timesnet": lambda: TimesNet(N_STEPS, N_FEATURES, 1, 1, 4, 4, 1, **QUIET),
    "timemixer": lambda: TimeMixer(N_STEPS, N_FEATURES, **SCALES, **QUIET),
    "timemixerpp": lambda: TimeMixerPP(N_STEPS, N_FEATURES, **SCALES, n_heads=2, n_kernels=1, **QUIET),
    "moderntcn": lambda: ModernTCN(
        N_STEPS, N_FEATURES, 3, 2, 2, 1, [1], [5], [3], [4], small_kernel_merged=False, **QUIET
    ),
}


def _loss(model, shift):
    """The training loss after the hidden values moved by ``shift``."""
    X = torch.ones(2, model.n_steps, N_FEATURES)
    missing_mask = torch.ones_like(X)
    missing_mask[:, ::4] = 0
    inputs = {
        "X": X * missing_mask,
        "missing_mask": missing_mask,
        "X_ori": X + shift * (1 - missing_mask),
        "indicating_mask": 1 - missing_mask,
    }
    torch.manual_seed(0)
    model.model.train()
    return model.model(inputs, calc_criterion=True)["loss"].item()


@pytest.mark.parametrize("name", IMPUTERS)
def test_imputers_learn_from_the_hidden_values(name):
    model = IMPUTERS[name]()
    assert _loss(model, 0) != _loss(model, 5)


def test_a_detector_with_a_shared_core_still_reconstructs_its_input():
    model = TimeMixerDetector(N_STEPS, N_FEATURES, 0.1, **SCALES, **QUIET)
    assert _loss(model, 0) == _loss(model, 5)


def test_timemixer_keeps_time_and_channels_apart():
    backbone = TimeMixer(N_STEPS, N_FEATURES, **SCALES, channel_independence=False, **QUIET).model.model.eval()
    seen = {}
    backbone.projection_layer.register_forward_hook(lambda module, args, output: seen.update(out=output))
    out = backbone.imputation(torch.randn(2, N_STEPS, N_FEATURES), None)
    assert torch.equal(out, seen["out"])


@pytest.mark.parametrize("cell_type", ["GRU", "LSTM"])
def test_crli_estimates_a_step_before_reading_it(cell_type):
    torch.manual_seed(0)
    rnn = MultiRNNCell(cell_type, 2, N_FEATURES, 4)
    X, start = torch.randn(2, N_STEPS, N_FEATURES), torch.randn(2, N_FEATURES)
    estimate, final = rnn(X, torch.ones_like(X), start)
    assert final.shape == (2, 8)
    X[:, 5] += 1
    changed, _ = rnn(X, torch.ones_like(X), start)
    assert torch.equal(changed[:, :6], estimate[:, :6])
    assert not torch.equal(changed[:, 6], estimate[:, 6])


def test_crli_reads_both_directions():
    torch.manual_seed(0)
    generator = CRLI(N_STEPS, N_FEATURES, 2, 2, 4, "LSTM", [4], **QUIET).model.backbone.generator
    X = torch.randn(2, N_STEPS, N_FEATURES)
    before = generator(X, torch.ones_like(X))[0]
    X[:, 5] += 1
    moved = (generator(X, torch.ones_like(X))[0] != before).any(dim=0).any(dim=-1)
    assert moved.tolist() == [step != 5 for step in range(N_STEPS)]


def test_tslanet_trains_the_layer_that_imputes(sets):
    model = TSLANet(N_STEPS, N_FEATURES, 1, 4, 8, pretrain_epochs=1, **QUIET)
    before = model.model.backbone.out_layer.weight.detach().clone()
    model.fit(sets, sets)
    assert not torch.equal(model.model.backbone.out_layer.weight, before)


def test_koopa_uses_and_saves_its_spectrum(sets, tmp_path):
    def make():
        return Koopa(N_STEPS, N_FEATURES, 8, 4, 4, 1, 1, 0.5, **QUIET)

    model, loaded = make(), make()
    model.fit(sets, sets)
    with torch.no_grad():
        time_variant, time_invariant = model.model.backbone.disentanglement(torch.randn(2, N_STEPS, N_FEATURES))
    assert time_variant.abs().max() > 1e-3
    assert time_invariant.abs().max() > 1e-3
    model.save(str(tmp_path / "koopa.pypots"))
    loaded.load(str(tmp_path / "koopa.pypots"))
    np.testing.assert_array_equal(loaded.predict(sets)["imputation"], model.predict(sets)["imputation"])


def test_csai_puts_the_backward_estimates_in_the_order_of_time():
    network, seen = BackboneBCSAI(N_STEPS, N_FEATURES, 4, 8).eval(), {}
    network.model_b.register_forward_hook(lambda module, args, output: seen.update(backward=output[1]))
    X = torch.randn(2, N_STEPS, N_FEATURES)
    side = {"X": X, "missing_mask": torch.ones_like(X), "deltas": torch.ones_like(X), "last_obs": X}
    assert torch.equal(network({"forward": side, "backward": side})[2], seen["backward"].flip(dims=[1]))


@pytest.mark.parametrize("task", ["imputation", "classification"])
def test_csai_keeps_observed_values_and_its_fitted_intervals(task, sets, tmp_path):
    def make():
        if task == "imputation":
            return CSAI(N_STEPS, N_FEATURES, 4, 1.0, 1.0, 0.1, 0.1, 8, **QUIET)
        return CSAIClassifier(N_STEPS, N_FEATURES, 4, 1.0, 1.0, 1.0, 2, 0.1, 0.1, 8, **QUIET)

    sets["y"] = np.arange(32) % 2
    sets["X"][:, :, 1] = np.nan  # a variable without any observation has no interval
    model, loaded = make(), make()
    model.fit(sets, sets)
    test_set = {"X": sets["X"]}
    result = model.predict(test_set)
    assert all(np.isfinite(value).all() for value in result.values() if isinstance(value, np.ndarray))
    if task == "imputation":
        observed = ~np.isnan(sets["X"])
        np.testing.assert_array_equal(result["imputation"][observed], sets["X"][observed])
    model.save(str(tmp_path / "csai.pypots"))
    loaded.load(str(tmp_path / "csai.pypots"))
    key = "imputation" if task == "imputation" else "classification_proba"
    np.testing.assert_array_equal(loaded.predict(test_set)[key], result[key])


@pytest.mark.parametrize("task", ["imputation", "classification"])
def test_tefn_relates_the_steps_to_each_other(task):
    if task == "imputation":
        model = TEFN(N_STEPS, N_FEATURES, 1, apply_nonstationary_norm=False, **QUIET).model.eval()
    else:
        model = TEFNClassifier(N_STEPS, N_FEATURES, 2, 1, **QUIET).model.eval()
    X = torch.randn(2, N_STEPS, N_FEATURES)
    seen = []
    model.model.register_forward_hook(lambda module, args, output: seen.append(output))
    for _ in range(2):
        model({"X": X.clone(), "missing_mask": torch.ones_like(X)})
        X[:, 0] += 1
    assert not torch.equal(seen[0][:, -1], seen[1][:, -1])


def test_tsicl_fills_the_context_of_every_series_of_a_batch():
    series = torch.arange(1.0, 7.0).repeat(2, 1)
    series[0, 0], series[1, 1:4] = torch.nan, torch.nan
    context = prepare_context_tensors(make_grid(6, num_samples=2), series[:, :, None])
    assert set(context["series_c"][1].flatten().tolist()) == {1.0, 5.0, 6.0}
    torch.testing.assert_close(context["series_c"], context["coords_c"] * 5 + 1)  # each value keeps its own time


@pytest.mark.parametrize("cls", [SAITS, SAITSClassifier])
def test_saits_without_the_diagonal_mask_also_predicts_without_it(cls):
    classes = () if cls is SAITS else (2,)
    network = cls(N_STEPS, N_FEATURES, *classes, 1, 8, 2, 4, 4, 8, diagonal_attention_mask=False, **QUIET).model.eval()
    X = torch.randn(2, N_STEPS, N_FEATURES)
    inputs = {"X": X, "missing_mask": torch.ones_like(X)}
    weights = network(inputs)["first_DMSA_attn_weights"]
    assert weights.diagonal(dim1=-2, dim2=-1).min() > 0
    masked = network(inputs, diagonal_attention_mask=True)["first_DMSA_attn_weights"]
    assert masked.diagonal(dim1=-2, dim2=-1).max() == 0


@pytest.mark.parametrize("cls,args", [(SAITS, ()), (SAITSDetector, (0.1,)), (SAITSClassifier, (2,))])
def test_singleton_saits_mask(cls, args):
    model = cls(1, 1, *args, 1, 8, 1, 8, 8, 8, diagonal_attention_mask=False, **QUIET)
    X = torch.ones(2, 1, 1)
    inputs = {"X": X, "missing_mask": torch.ones_like(X)}
    network = model.model.eval()
    assert torch.isfinite(network(inputs)["first_DMSA_attn_weights"]).all()
    with pytest.raises(ValueError, match="n_steps must be at least 2"):
        if cls is SAITS:
            model.predict({"X": X}, diagonal_attention_mask=True)
        else:
            network(inputs, diagonal_attention_mask=True)


def test_totem_ignores_points_without_a_truth():
    network = TOTEM(N_STEPS, N_FEATURES, 8, 1, 8, 8, 8, **QUIET).model.eval()
    X = torch.randn(2, N_STEPS, N_FEATURES)
    missing_mask, indicating_mask = torch.ones_like(X), torch.zeros_like(X)
    missing_mask[:, 3] = 0
    inputs = {"X": X * missing_mask, "missing_mask": missing_mask, "indicating_mask": indicating_mask, "X_ori": X}
    before = network(inputs, calc_criterion=True)["metric"]
    inputs["X_ori"] = X + 5 * (1 - missing_mask)
    assert torch.equal(network(inputs, calc_criterion=True)["metric"], before)


@pytest.mark.parametrize("kernel", ["cauchy", "diffusion"])
def test_gpvae_draws_from_its_posterior(kernel):
    network = GPVAE(N_STEPS, N_FEATURES, 4, kernel=kernel, length_scale=0.4, **QUIET).model.eval()
    X = torch.randn(2, N_STEPS, N_FEATURES)
    inputs = {"X": X, "missing_mask": torch.zeros_like(X)}
    draws = network(inputs, n_sampling_times=2)["imputation"]
    assert not torch.equal(draws[:, 0], draws[:, 1])
    assert torch.equal(network(inputs)["imputation"], network(inputs)["imputation"])
    network.train()
    assert torch.isfinite(network(inputs, calc_criterion=True)["loss"])


class ReturnValues(AttentionOperator):
    def forward(self, q, k, v, attn_mask=None, **kwargs):
        return v, None


def test_multi_head_attention_keeps_each_step_in_its_place():
    attention = MultiHeadAttention(ReturnValues(), 8, 2, 4, 4)
    for layer in (attention.w_vs, attention.fc):
        torch.nn.init.eye_(layer.weight)
    x = torch.randn(3, 6, 8)
    assert torch.equal(attention(x, x, x, None)[0], x)


@pytest.mark.parametrize(
    "operator",
    [
        ScaledDotProductAttention(2.0),
        AutoCorrelation(),
        ProbAttention(),
        DeStationaryAttention(),
        FourierBlock(8, 8, 12, n_heads=2, modes=3),
        MultiWaveletTransform(ich=8),
        FourierCrossAttention(8, 8, 12, 12, num_heads=2),
    ],
    ids=lambda operator: type(operator).__name__,
)
def test_attention_operators_return_the_layout_of_their_inputs(operator):
    x = torch.randn(3, 12, 2, 4)  # [batch, step, head, d_k]
    output, _ = operator(x, x, x, tau=None, delta=None)
    assert output.shape == x.shape
    # a level that only one head has must stay in that head
    x[:, :, 0] += 100
    moved = operator(x, x, x, tau=None, delta=None)[0]
    if not isinstance(operator, MultiWaveletTransform):  # it mixes the heads
        assert (moved[:, :, 0] - output[:, :, 0]).abs().mean() > (moved[:, :, 1] - output[:, :, 1]).abs().mean()


@pytest.mark.parametrize("model", ["Autoformer", "FEDformer"])
def test_decomposition_encoders_return_the_trend_that_they_remove(model):
    outputs = {}
    for with_trend in (True, False):
        torch.manual_seed(0)
        if model == "Autoformer":
            encoder = AutoformerEncoder(2, 8, 2, 16, 1, 3, 0.0, with_trend=with_trend)
        else:
            encoder = FEDformerEncoder(12, 2, 8, 2, 16, 3, 0.0, modes=3, mode_select="low", with_trend=with_trend)
        x = torch.randn(4, 12, 8) + 5 * torch.randn(4, 1, 8)  # every sample has its own level
        outputs[with_trend] = encoder.eval()(x)[0].mean(dim=1)
    torch.testing.assert_close(outputs[False], torch.zeros(4, 8), atol=1e-5, rtol=0)  # what a decoder expects
    assert outputs[True].std(dim=0).min() > 1


@pytest.mark.parametrize("n_steps,windows", [(16, [2, 2]), (24, [24])])
def test_pyraformer_attends_along_its_pyramid(n_steps, windows):
    encoder = PyraformerEncoder(n_steps, 1, 8, 2, 8, 0, 0, windows, 3)
    output, (weights,) = encoder(torch.randn(2, n_steps, 8))
    outside = get_mask(n_steps, windows, 3)[0].expand_as(weights)
    assert torch.isfinite(output).all()
    assert (weights[outside] == 0).all() and (weights[~outside] > 0).all()
    assert not outside.diagonal(dim1=-2, dim2=-1).any()


def test_fedformer_saves_the_modes_that_it_chose():
    blocks = [FourierBlock(8, 8, 40, n_heads=2, modes=4) for _ in range(5)]
    assert len({tuple(block.index.tolist()) for block in blocks}) > 1
    blocks[1].load_state_dict(blocks[0].state_dict())
    x = torch.randn(2, 40, 2, 4)
    assert torch.equal(blocks[0](x, x, x)[0], blocks[1](x, x, x)[0])
    assert "index" not in FourierBlock(8, 8, 8, n_heads=2, modes=4).state_dict()  # no choice, so old files still load


def test_nonstationary_transformer_attends_to_all_steps_of_the_stationarized_series():
    network = NonstationaryTransformer(N_STEPS, N_FEATURES, 1, 8, 2, 8, [8], 1, **QUIET).model.eval()
    for learner in (network.tau_learner, network.delta_learner):  # tau = 1 and delta = 0: plain attention remains
        for weight in learner.parameters():
            torch.nn.init.zeros_(weight)
    q, k, v = torch.randn(3, 2, N_STEPS, 2, 4)  # [batch, step, head, d_k]
    output, _ = network.encoder.enc_layer_stack[0].slf_attn.attention_operator(q, k, v, tau=None, delta=None)
    expected = torch.nn.functional.scaled_dot_product_attention(*(x.transpose(1, 2) for x in (q, v, k)))
    torch.testing.assert_close(output, expected.transpose(1, 2))

    X, mask = torch.randn(2, N_STEPS, N_FEATURES), torch.ones(2, N_STEPS, N_FEATURES)
    base = network({"X": X, "missing_mask": mask})["reconstruction"]
    moved = network({"X": 3 * X + 5, "missing_mask": mask})["reconstruction"]
    torch.testing.assert_close(moved, 3 * base + 5, atol=1e-4, rtol=1e-4)
    first = network.encoder(torch.eye(8)[None], tau=None, delta=None)[1][0][0, :, 0]
    assert (first > 0).all()  # step 0 attends to the later steps too


def test_moment_hides_patches_in_training_only():
    with tiny_t5():
        model = MOMENT(
            n_steps=12,
            n_features=N_FEATURES,
            patch_size=4,
            patch_stride=4,
            mask_ratio=0.5,
            n_layers=1,
            d_ffn=16,
            dropout=0,
            d_model=TINY_T5_WIDTH,
            transformer_backbone="t5-small",
            transformer_type="encoder_only",
            head_dropout=0,
            finetuning_mode="end-to-end",
            revin_affine=False,
            add_positional_embedding=False,
            value_embedding_bias=False,
            orth_gain=1.41,
            **QUIET,
        )
    X = torch.randn(2, 12, N_FEATURES)
    masks = model.model.backbone.mask_generator.generate_mask(X.permute(0, 2, 1), torch.ones(2, 12))
    assert masks.shape == (2, 12)
    patches = masks.reshape(2, 3, 4)
    assert (patches == patches[:, :, :1]).all()
    assert _loss(model, 0) != _loss(model, 5)
    inputs, network = {"X": X, "missing_mask": torch.ones_like(X)}, model.model.eval()
    assert torch.equal(network(inputs)["reconstruction"], network(inputs)["reconstruction"])


@pytest.mark.parametrize("term, patch_size, mixes", [("long", 2, False), ("long", 4, False), ("short", 4, True)])
def test_gpt4ts_reads_patches_of_single_channels_in_the_long_term(term, patch_size, mixes):
    with tiny_gpt2(GPT4TS_WIDTH):
        model = GPT4TS(N_STEPS, N_FEATURES, 4, 2, term, patch_size, 2, 1, True, 8, 0, **QUIET).model.eval()
    lengths = []
    model.backbone.gpt2.register_forward_pre_hook(
        lambda module, args, kwargs: lengths.append(kwargs["inputs_embeds"].shape[1]), with_kwargs=True
    )
    X = torch.randn(2, N_STEPS, N_FEATURES)
    changed = X.clone()
    changed[..., 2] = torch.randn(2, N_STEPS)
    with torch.no_grad():
        before, after = model({"X": X})["forecasting"], model({"X": changed})["forecasting"]
    assert before.shape == (2, 4, 2)
    assert torch.equal(before, after) is not mixes
    assert lengths[0] == (N_STEPS + 4 if mixes else (N_STEPS - patch_size) // 2 + 2)


def test_gpt4ts_forecasts_a_single_variable():
    with tiny_gpt2(GPT4TS_WIDTH):
        model = GPT4TS(N_STEPS, 1, 4, 1, "short", 4, 2, 1, True, 8, 0, **QUIET)
    X = torch.randn(2, N_STEPS, 1)
    result = model.model.eval()({"X": X, "missing_mask": torch.ones_like(X)})
    assert result["forecasting"].shape == (2, 4, 1)


def test_grud_reads_the_last_observation_from_arrays_and_files(tmp_path):
    X = np.array([[np.nan, 5, np.nan, np.nan, 8, np.nan], [1, 2, 3, 4, np.nan, 1]], dtype="float32")[:, :, None]
    save_dict_into_h5({"X": X}, str(tmp_path), "grud.h5")
    for data in ({"X": X}, str(tmp_path / "grud.h5")):
        for samples in (DatasetForGRUD(data, return_X_ori=False), GRUDClassifierData(data, return_y=False)):
            # before the first observation comes the mean of all observations, 24 / 7
            np.testing.assert_allclose(samples[0][2].flatten(), [24 / 7, 5, 5, 5, 8, 8], rtol=1e-6)
            np.testing.assert_allclose(samples[0][5], [24 / 7], rtol=1e-6)


@pytest.mark.parametrize("lags", [(1,), (1, 5), (1, 2, 8)])
def test_trmf_gradients_follow_the_regularizer_of_all_lags(lags):
    rng = np.random.default_rng(0)
    model = BackboneTRMF(lags, 3, 0.5, 2.0, 0.3, 0.0, 0.4, 0)
    model.F, model.X, model.W = rng.normal(size=(4, 3)), rng.normal(size=(3, 30)), rng.normal(size=(3, len(lags)))
    model.Y, model.mask, model.L = rng.normal(size=(4, 30)), rng.integers(0, 2, (4, 30)), len(lags)

    X, W = (torch.tensor(value, requires_grad=True) for value in (model.X, model.W))
    start = max(lags)
    residual = X[:, start:] - sum(W[:, [i]] * X[:, start - lag : 30 - lag] for i, lag in enumerate(lags))
    regularizer = residual.square().sum() / 2
    error = torch.from_numpy(model.mask) * (torch.from_numpy(model.Y) - torch.from_numpy(model.F) @ X)
    (error.square().sum() + 2.0 * regularizer + 0.4 / 2 * X.square().sum()).backward()
    np.testing.assert_allclose(model._grad_X(), X.grad.numpy())
    (expected,) = torch.autograd.grad(
        (X.detach()[:, start:] - sum(W[:, [i]] * X.detach()[:, start - lag : 30 - lag] for i, lag in enumerate(lags)))
        .square()
        .sum()
        / 2
        + 0.3 / 2.0 * W.square().sum(),
        W,
    )
    np.testing.assert_allclose(model._grad_W(), expected.numpy())


def test_trmf_keeps_the_fitted_factors_when_it_predicts():
    X = np.random.default_rng(0).normal(size=(10, 6, 3))
    X[0, 1, 0] = np.nan
    model = TRMF((1, 5), 2, 0.1, 1, 0.1, 0.1, 0.1, max_iter=20, verbose=False)
    model.fit({"X": X})
    F, W = model.model.backbone.F.copy(), model.model.backbone.W.copy()
    assert model.predict({"X": X[:4]})["imputation"].shape == (4, 6, 3)  # a period of another length
    assert np.array_equal(model.predict({"X": X[:4]})["imputation"], model.predict({"X": X[:4]})["imputation"])
    assert np.array_equal(F, model.model.backbone.F) and np.array_equal(W, model.model.backbone.W)


def test_trmf_predicts_a_single_sample():
    X = np.array([[[1, 2], [np.nan, 3], [2, 1]]] * 2)
    model = TRMF([1], 2, 1, 1, 1, 1, 1, max_iter=2)
    model.fit({"X": X})
    np.testing.assert_allclose(model.predict({"X": X[:1]})["imputation"][0, [0, 2]], X[0, [0, 2]])


def test_csai_validates_on_the_values_that_were_held_out():
    X_ori = np.random.default_rng(0).normal(size=(4, 6, 2)).astype("float32")
    X = X_ori.copy()
    X[:, 2] = np.nan
    data = CSAIData({"X": X, "X_ori": X_ori}, True, False, removal_percent=50)
    *_, truth, held_out = data[0]["sample"]
    np.testing.assert_array_equal(truth, X_ori[0])
    np.testing.assert_array_equal(held_out, np.isnan(X[0]))
    np.testing.assert_array_equal(data[0]["sample"][2], ~np.isnan(X[0]))


def test_vader_keeps_observed_values_and_starts_the_others_from_the_training_means():
    layer = ImplicitImputation(4, 2)
    torch.nn.init.normal_(layer.expected_values)
    X, mask = torch.randn(3, 4, 2), (torch.rand(3, 4, 2) > 0.5).float()
    assert torch.equal(layer(X * mask, mask), torch.where(mask == 1, X, layer.expected_values))


def test_vader_trains_the_mixture_with_the_latent_loss_of_the_paper():
    X = np.random.default_rng(0).normal(size=(16, 5, 2)) + 3
    X[0, 0, 0] = np.nan
    model = VaDER(5, 2, 3, 8, 4, batch_size=8, epochs=2, pretrain_epochs=1, verbose=False)
    started = {}
    layer = model.model.backbone.gmm_layer
    set_values = layer.set_values

    def remember(mu, var, phi):
        set_values(mu, var, phi)
        started["mu"] = layer.mu_c_unscaled.detach().clone()

    layer.set_values = remember
    model.fit({"X": X})
    assert not torch.equal(started["mu"], layer.mu_c_unscaled)
    assert model.model.backbone.implicit_imputation_layer.expected_values.mean() > 2

    network = model.model.eval()
    torch.manual_seed(0)
    inputs = {"X": torch.randn(6, 5, 2), "missing_mask": torch.ones(6, 5, 2)}
    results = network(inputs)
    mu, log_var, z = results["mu_tilde"], results["stddev_tilde"], results["z"]
    mixture = torch.distributions.Normal(results["mu"], results["var"].sqrt())
    joint = mixture.log_prob(z[:, None]).sum(-1) + results["phi"].log()
    gamma = joint.softmax(1)
    kl = torch.distributions.kl_divergence(
        torch.distributions.Normal(mu[:, None], (log_var[:, None] / 2).exp()), mixture
    )
    latent = (gamma * (kl.sum(-1) + gamma.log() - results["phi"].log())).sum(1).mean()
    reconstruction = (results["imputation_latent"] - inputs["X"]).square().sum((1, 2)).mean()
    torch.testing.assert_close(results["loss"], reconstruction + latent, rtol=1e-4, atol=1e-4)


def test_vader_cell_is_an_lstm_cell_when_its_peepholes_are_closed():
    cell, reference = PeepholeLSTMCell(3, 4), torch.nn.LSTMCell(3, 4)
    reference.load_state_dict({name: value for name, value in cell.state_dict().items() if name != "peepholes"})
    x, state = torch.randn(2, 3), (torch.randn(2, 4), torch.randn(2, 4))
    torch.nn.init.zeros_(cell.peepholes)
    for ours, expected in zip(cell(x, state), reference(x, state), strict=True):
        torch.testing.assert_close(ours, expected)
    torch.nn.init.zeros_(cell.peepholes)
    with torch.no_grad():
        cell.peepholes[2] = 1  # the output gate reads the new cell state
    h, c = cell(x, state)
    gate = (x @ cell.weight_ih.T + state[0] @ cell.weight_hh.T + cell.bias_ih + cell.bias_hh)[:, 12:]
    torch.testing.assert_close(h, torch.sigmoid(gate + c) * torch.tanh(c))


def test_stemgnn_transforms_along_time():
    block = StockBlockLayer(6, 3, 1)
    seen = []
    block.GLUs[0].register_forward_pre_hook(lambda module, args: seen.append(args[0].detach()))
    x = torch.randn(2, 4, 1, 3, 6)  # [batch, order, 1, node, time]
    output = block.spe_seq_cell(x)
    spectrum = torch.fft.fft(x[:, :, 0], dim=-1).real.permute(0, 2, 1, 3).reshape(2, 3, -1)
    torch.testing.assert_close(seen[0], spectrum)
    assert output.shape[:3] == (2, 4, 3)


@pytest.mark.parametrize(
    "repr_shape,label_shape",
    [(None, (3,)), ((3, 4), None), ((3, 4), (1,)), ((3,), (3,)), ((3, 4), (3, 1)), ((3, 5), (3,))],
)
def test_ts2vec_checkpoint_pair(tmp_path, repr_shape, label_shape):
    source = TS2VecClassifier(4, 2, 2, 4, 4, 1, **QUIET)
    target = TS2VecClassifier(4, 2, 2, 4, 4, 1, **QUIET)
    target.train_reprs, target.train_labels = np.ones((2, 4)), np.array([0, 1])
    before = {k: v.clone() for k, v in target.model.state_dict().items()}
    extra = {}
    if repr_shape:
        extra["train_reprs"] = torch.ones(repr_shape)
    if label_shape:
        extra["train_labels"] = torch.zeros(label_shape)
    path = tmp_path / "pair.pypots"
    save_checkpoint(path, {"model_state_dict": source.model.state_dict(), "extra_tensors": extra})
    with pytest.raises(ValueError, match="train_reprs"):
        target.load(str(path))
    torch.testing.assert_close(target.model.state_dict(), before)
    np.testing.assert_array_equal(target.train_reprs, np.ones((2, 4)))
    np.testing.assert_array_equal(target.train_labels, [0, 1])


def test_ts2vec_checkpoint_save(tmp_path):
    model = TS2VecClassifier(4, 2, 2, 4, 4, 1, **QUIET)
    path = str(tmp_path / "pair.pypots")
    model.save(path)
    model.train_reprs, model.train_labels = np.ones((3, 4)), np.array([0])
    with pytest.raises(RuntimeError, match="train_reprs"):
        model.save(path, overwrite=True)
    model.load(path)
    assert model.train_reprs is model.train_labels is None
    model.train_reprs, model.train_labels = np.ones((3, 4)), np.array([0, 1, 1])
    model.save(path, overwrite=True)
    model.load(path)
    np.testing.assert_array_equal(model.train_labels, [0, 1, 1])


def test_ts2vec_trains_its_classifier_on_complete_representations():
    rng = np.random.default_rng(0)
    data = {"X": rng.normal(size=(8, 6, 2)), "y": np.arange(8) % 2}
    model = TS2VecClassifier(6, 2, 2, 4, 4, 1, epochs=1, batch_size=8, verbose=False)
    model.fit(data)
    assert not model.model.training


def test_usgan_steps_count_the_updates_of_each_batch():
    X_ori = np.random.default_rng(0).normal(size=(8, 5, 2))
    X = X_ori.copy()
    X[:, 0, 0] = np.nan
    model = USGAN(5, 2, 4, D_steps=3, G_steps=2, epochs=1, batch_size=4, verbose=False)
    counts = {"G": 0, "D": 0}
    for name, optimizer in (("G", model.G_optimizer), ("D", model.D_optimizer)):
        optimizer.torch_optimizer.register_step_post_hook(
            lambda *_, name=name: counts.__setitem__(name, counts[name] + 1)
        )
    model.fit({"X": X})
    assert counts == {"G": 4, "D": 6}


def test_tide_passes_the_level_of_a_series_and_a_linear_model_across_time():
    network = TiDENetwork(12, 1, 3, 16, 4, 8, 0.0).eval()
    layers = [*network.encoder.encoder_layers, *network.decoder.decoder_layers]
    assert len({id(layer) for layer in layers}) == 6
    assert all(parameter.requires_grad for parameter in network.parameters())
    x, mask = torch.randn(2, 12, 1), torch.ones(2, 12, 1)
    network(x, mask).sum().backward()
    assert all(parameter.grad is not None for parameter in network.parameters())  # no layer is left out
    with torch.no_grad():
        changed = x.clone()
        changed[:, 3] += 1
        network.temporal_decoder.ln.weight.zero_()
        # the residual connection alone carries step 3 to the other steps
        assert ((network(changed, mask) - network(x, mask)).abs() > 0).all()


@pytest.mark.parametrize("detector", ["SAITS", "TEFN"])
def test_default_threshold_scores_observed_values_only(detector):
    rng = np.random.default_rng(0)
    X = rng.normal(5, 1, size=(12, 8, 3)).astype("float32")
    X[rng.random(X.shape) < 0.2] = np.nan
    X[0, 0] = np.nan
    if detector == "SAITS":
        model = SAITSDetector(8, 3, 0.1, 1, 8, 2, 4, 4, 8, epochs=1, verbose=False)
    else:
        model = TEFNDetector(8, 3, 0.1, 2, epochs=1, verbose=False)
    model.fit({"X": X[:8]})
    scores = [model.predict({"X": part}, return_scores=True)["anomaly_score"].ravel() for part in (X[:8], X[8:])]
    limit = np.nanpercentile(np.concatenate(scores), 90)
    assert np.array_equal(model.predict({"X": X[8:]})["anomaly_detection"], (scores[1] > limit).astype(int))
    assert model.predict({"X": X[:8]})["anomaly_detection"][0] == 0  # nothing was observed at this step

    model.train_set = None  # as after loading
    with pytest.raises(ValueError, match="does not contain"):
        model.predict({"X": X[8:]})


def test_etsformer_rebuilds_the_window_from_its_own_components():
    torch.manual_seed(0)
    network = ETSformer(16, 2, 2, 2, 16, 2, 16, 1, epochs=1, verbose=False).model.eval()
    X = torch.randn(3, 16, 2)
    mask = (torch.rand(3, 16, 2) > 0.3).float()
    seen = []
    network.encoder.layers[0].level_layer.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    reconstruction = network({"X": X * mask, "missing_mask": mask})["reconstruction"]
    mean = (X * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)
    torch.testing.assert_close(seen[0], torch.where(mask == 1, X, mean))
    # the level of every step reaches the output, not only the last one
    level = network.encoder(network.saits_embedding(X * mask, mask), seen[0])[0]
    assert (reconstruction - level).std() < (reconstruction - level[:, -1:]).std()
    assert all(name.split(".")[0] != "decoder" for name in network.state_dict())


def test_reformer_knows_the_order_of_the_steps():
    torch.manual_seed(0)
    network = Reformer(16, 2, 1, 15, 1, 4, 1, False, 16, epochs=1, verbose=False).model.eval()
    embedding = network.saits_embedding(torch.ones(1, 16, 2), torch.ones(1, 16, 2))
    assert not torch.allclose(embedding[:, 0], embedding[:, 1])  # equal values at two steps


@pytest.mark.parametrize(
    "task, name",
    [
        ("imputation", n)
        for n in [
            "FITS",
            "FiLM",
            "Koopa",
            "ModernTCN",
            "PatchTST",
            "TEFN",
            "TSLANet",
            "TimeMixer",
            "TimeMixerPP",
            "TimesNet",
        ]
    ]
    + [("forecasting", n) for n in ["FITS", "FiLM", "ModernTCN", "TEFN", "TimeMixer", "TimeMixerPP", "TimesNet"]],
)
def test_the_output_follows_the_level_and_scale_of_the_window(task, name):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4, 48, N_FEATURES)).astype("float32")
    X[rng.random(X.shape) < 0.2] = np.nan
    if task == "imputation":
        cls = get_model_class(task, name)
        model = build_model(cls, candidate_config(name, cls, X, {}, 1), "cpu", 1)
    else:  # fewer targets than features, which are the leading ones
        data = {"X": X, "X_pred": np.zeros((4, 12, N_FEATURES - 1), "float32")}
        config = forecast_config(name, forecast_properties(data))
        if name == "TimeMixerPP":  # the branch whose output holds the targets only
            config["model"]["channel_independence"] = False
        model = build_candidate(name, config, data, "cpu", 1, 1)
    if name == "Koopa":  # fit() sets the frequencies
        model.model.backbone.disentanglement.mask_spectrum.clamp_(min=1)
    mask = torch.from_numpy(~np.isnan(X)).float()

    def run(values):
        with torch.no_grad():
            output = model.model.eval()({"X": values * mask, "missing_mask": mask})
        return output["reconstruction" if task == "imputation" else "forecasting"]

    X = torch.from_numpy(np.nan_to_num(X))
    torch.testing.assert_close(run(X * 5 + 100), run(X) * 5 + 100, rtol=1e-4, atol=2e-2)


@pytest.mark.parametrize(
    "model_class, params, key",
    [
        (CSAI, (8, 1, 1, 0.1, 1, 8), "imputation"),
        (CSAIClassifier, (8, 1, 1, 1, 2, 0.1, 1, 8), "classification_proba"),
        (GRUD, (8,), "imputation"),
        (GRUDClassifier, (8, 2), "classification_proba"),
    ],
    ids=["CSAI", "CSAI-classification", "GRUD", "GRUD-classification"],
)
def test_a_prediction_does_not_depend_on_the_other_samples(model_class, params, key):
    rng = np.random.default_rng(0)
    X = rng.normal(3, 1, (32, N_STEPS, N_FEATURES)).astype("float32")
    X[rng.random(X.shape) < 0.3] = np.nan
    X[0, :4] = np.nan  # no last observation yet, so GRU-D needs the mean of the training data
    model = model_class(N_STEPS, N_FEATURES, *params, **QUIET)
    model.fit({"X": X, "y": np.arange(32) % 2})
    together, alone = (model.predict({"X": part})[key][0] for part in (X, X[:1]))
    np.testing.assert_allclose(alone, together, atol=1e-5)


def test_itransformer_links_a_mask_to_its_variable():
    model = iTransformer(N_STEPS, N_FEATURES, 1, 8, 2, 4, 4, 8, 0, 0, **QUIET).model.eval()
    X, missing_mask = torch.randn(2, N_STEPS, N_FEATURES), torch.ones(2, N_STEPS, N_FEATURES)
    missing_mask[:, 3, 0] = 0
    with torch.no_grad():
        own, other = (
            model({"X": X, "missing_mask": m})["reconstruction"] for m in (missing_mask, missing_mask.flip(2))
        )
    assert not torch.allclose(own, other)


def test_crossformer_keeps_the_variables_apart():
    torch.manual_seed(0)
    model = Crossformer(N_STEPS, N_FEATURES, 1, 8, 2, 8, 2, 4, 2, **QUIET).model.eval()
    X, order = torch.randn(2, N_STEPS, N_FEATURES), torch.tensor([2, 0, 1])
    with torch.no_grad():
        expected = model({"X": X, "missing_mask": torch.ones_like(X)})["reconstruction"][..., order]
        model.enc_pos_embedding.copy_(model.enc_pos_embedding[:, order].clone())
        moved = model({"X": X[..., order], "missing_mask": torch.ones_like(X)})["reconstruction"]
    torch.testing.assert_close(moved, expected)


def test_trmf_shortens_a_step_that_would_diverge():
    X = np.sin(np.arange(960) / 4 + np.arange(4)[:, None]).T
    model = BackboneTRMF([1, 24], 3, 0.5, 0.5, 0.5, 0.5, 0.5, 200, F_step=1.0, X_step=1.0, W_step=1.0)
    np.random.seed(0)
    model(X, np.ones_like(X))
    assert np.abs(model.F @ model.X - X.T).mean() < 0.1
