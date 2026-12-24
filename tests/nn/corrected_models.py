"""Behaviour that these models take from their papers or official code, and once lacked."""

import numpy as np
import pytest
import torch

from pypots.anomaly_detection import TimeMixer as TimeMixerDetector
from pypots.classification import CSAI as CSAIClassifier
from pypots.classification import SAITS as SAITSClassifier
from pypots.classification import TEFN as TEFNClassifier
from pypots.classification.grud.data import DatasetForGRUD as GRUDClassifierData
from pypots.clustering import CRLI
from pypots.data.saving import save_dict_into_h5
from pypots.forecasting import GPT4TS
from pypots.imputation import (
    CSAI,
    GPVAE,
    MOMENT,
    SAITS,
    TEFN,
    TOTEM,
    Koopa,
    ModernTCN,
    NonstationaryTransformer,
    TimeMixer,
    TimeMixerPP,
    TimesNet,
    TSLANet,
)
from pypots.imputation.grud.data import DatasetForGRUD
from pypots.nn.modules.crli.layers import MultiRNNCell
from pypots.nn.modules.csai import BackboneBCSAI
from pypots.nn.modules.tsicl import make_grid, prepare_context_tensors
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
    X = torch.ones(2, N_STEPS, N_FEATURES)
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


def test_nonstationary_transformer_attends_to_all_steps_of_the_stationarized_series():
    network = NonstationaryTransformer(N_STEPS, N_FEATURES, 1, 8, 2, 8, [8], 1, **QUIET).model.eval()
    for learner in (network.tau_learner, network.delta_learner):  # tau = 1 and delta = 0: plain attention remains
        for weight in learner.parameters():
            torch.nn.init.zeros_(weight)
    q, k, v = torch.randn(3, 2, N_STEPS, 2, 4)  # [batch, step, head, d_k]
    output, _ = network.encoder.enc_layer_stack[0].slf_attn.attention_operator(q, k, v, tau=None, delta=None)
    expected = torch.nn.functional.scaled_dot_product_attention(*(x.transpose(1, 2) for x in (q, v, k)))
    torch.testing.assert_close(output, expected)

    X, mask = torch.randn(2, N_STEPS, N_FEATURES), torch.ones(2, N_STEPS, N_FEATURES)
    base = network({"X": X, "missing_mask": mask})["reconstruction"]
    moved = network({"X": 3 * X + 5, "missing_mask": mask})["reconstruction"]
    torch.testing.assert_close(moved, 3 * base + 5, atol=1e-4, rtol=1e-4)
    first = network.encoder(torch.eye(8)[None], tau=None, delta=None)[1][0][0, :, 0]
    assert (first > 0).all()  # step 0 attends to the later steps too


def test_moment_hides_patches_in_training_only():
    with tiny_t5():
        model = MOMENT(
            n_steps=N_STEPS,
            n_features=N_FEATURES,
            patch_size=2,
            patch_stride=2,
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
    assert _loss(model, 0) != _loss(model, 5)
    X = torch.randn(2, N_STEPS, N_FEATURES)
    inputs, network = {"X": X, "missing_mask": torch.ones_like(X)}, model.model.eval()
    assert torch.equal(network(inputs)["reconstruction"], network(inputs)["reconstruction"])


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
