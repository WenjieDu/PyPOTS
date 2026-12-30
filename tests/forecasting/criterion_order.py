"""
Test cases for the argument order in which forecasting models call their training loss and validation metric.
"""

# Created by Abdullah Naeem
# License: BSD-3-Clause

from contextlib import nullcontext

import pytest
import torch

from pypots.compose import ComposedForecaster
from pypots.forecasting import (
    FITS,
    GPT4TS,
    MICN,
    MOMENT,
    TEFN,
    DLinear,
    FiLM,
    MixLinear,
    ModernTCN,
    SegRNN,
    TimeLLM,
    TimeMixer,
    TimeMixerPP,
    TimesNet,
    Transformer,
)
from pypots.nn.modules.loss import Criterion
from tests.tiny_llms import GPT4TS_WIDTH, TINY_LLM_WIDTH, TINY_T5_WIDTH, tiny_gpt2, tiny_t5

N_STEPS, N_FEATURES, N_PRED_STEPS = 24, 3, 6
SHARED = {"n_steps": N_STEPS, "n_features": N_FEATURES, "n_pred_steps": N_PRED_STEPS, "n_pred_features": N_FEATURES}
SMALL = {"n_layers": 1, "d_model": 16, "d_ffn": 16}
MIXER = {**SMALL, "term": "short", "top_k": 2, "downsampling_layers": 1, "downsampling_window": 2}
LLM = {"term": "short", "patch_size": 2, "patch_stride": 2, "n_layers": 1, "dropout": 0.0}

MODELS = {
    "DLinear": (DLinear, {"moving_avg_window_size": 5}),
    "FiLM": (FiLM, {"window_size": [8], "multiscale": [1, 2], "modes1": 3}),
    "FITS": (FITS, {"cut_freq": 6, "individual": False}),
    "GPT4TS": (GPT4TS, {**LLM, "train_gpt_mlp": True, "d_ffn": 32}),
    "MICN": (MICN, {"n_layers": 1, "d_model": 16, "conv_kernel": [2]}),
    "MixLinear": (MixLinear, {"period_len": 6, "lpf": 1}),
    "ModernTCN": (
        ModernTCN,
        {
            "patch_size": 4,
            "patch_stride": 4,
            "downsampling_ratio": 2,
            "ffn_ratio": 1,
            "num_blocks": [1],
            "large_size": [5],
            "small_size": [3],
            "dims": [16],
            "use_multi_scale": False,
        },
    ),
    "MOMENT": (
        MOMENT,
        {
            **LLM,
            "d_ffn": 16,
            "d_model": TINY_T5_WIDTH,
            "transformer_backbone": "t5-small",
            "transformer_type": "encoder_only",
            "head_dropout": 0.0,
            "finetuning_mode": "zero-shot",
            "revin_affine": False,
            "add_positional_embedding": False,
            "value_embedding_bias": False,
            "orth_gain": 1.41,
        },
    ),
    "SegRNN": (SegRNN, {"seg_len": 6, "d_model": 16}),
    "TEFN": (TEFN, {"n_fod": 2}),
    "TimeLLM": (
        TimeLLM,
        {
            **LLM,
            "d_model": 16,
            "d_ffn": TINY_LLM_WIDTH,
            "d_llm": TINY_LLM_WIDTH,
            "n_heads": 2,
            "llm_model_type": "GPT2",
            "domain_prompt_content": "random numbers",
        },
    ),
    "TimeMixer": (TimeMixer, MIXER),
    "TimeMixerPP": (TimeMixerPP, {**MIXER, "n_heads": 2, "n_kernels": 2}),
    "TimesNet": (TimesNet, {**SMALL, "top_k": 2, "n_kernels": 2}),
    "Transformer": (
        Transformer,
        {"n_encoder_layers": 1, "n_decoder_layers": 1, "d_model": 16, "n_heads": 2, "d_k": 8, "d_v": 8, "d_ffn": 16},
    ),
}
OFFLINE_BACKBONES = {
    "GPT4TS": lambda: tiny_gpt2(GPT4TS_WIDTH),
    "MOMENT": tiny_t5,
    "TimeLLM": lambda: tiny_gpt2(TINY_LLM_WIDTH, tokenizer=True),
}


class RecordingCriterion(Criterion):
    """Keep the arguments of the last call."""

    def forward(self, logits, targets, masks=None):
        self.logits, self.targets, self.masks = logits, targets, masks
        return ((logits - targets) ** 2 * masks).sum() / masks.sum()


def _build(name, **criteria):
    if name == "ComposedForecaster":
        spec = {
            "spec_version": 1,
            "task": "forecasting",
            "dims": {"T": N_STEPS, "F": N_FEATURES, "H": N_PRED_STEPS, "K": N_FEATURES},
            "stages": [
                {"block": "saits_embedding", "dims": {"D": 8}},
                {"block": "time_linear", "params": {"out_len": "H"}},
                {"block": "feature_linear", "params": {"d_out": "K"}},
            ],
        }
        return ComposedForecaster(spec, device="cpu", **criteria)
    model_class, params = MODELS[name]
    with OFFLINE_BACKBONES.get(name, nullcontext)():
        return model_class(**SHARED, **params, device="cpu", **criteria)


@pytest.mark.parametrize("training", [True, False], ids=["training_loss", "validation_metric"])
@pytest.mark.parametrize("name", [*sorted(MODELS), "ComposedForecaster"])
def test_criterion_takes_predictions_before_targets(name, training):
    training_loss, validation_metric = RecordingCriterion(), RecordingCriterion()
    core = _build(name, training_loss=training_loss, validation_metric=validation_metric).model
    core.train(training)

    torch.manual_seed(0)
    X = torch.randn(4, N_STEPS, N_FEATURES)
    X_pred = torch.randn(4, N_PRED_STEPS, N_FEATURES)
    X_pred_missing_mask = (torch.rand_like(X_pred) > 0.2).float()
    results = core(
        {
            "X": X,
            "missing_mask": torch.ones_like(X),
            "X_pred": X_pred,
            "X_pred_missing_mask": X_pred_missing_mask,
        },
        calc_criterion=True,
    )

    criterion = training_loss if training else validation_metric
    assert ("loss" if training else "metric") in results
    assert criterion.logits is results["forecasting"]
    assert criterion.targets is X_pred
    assert criterion.masks is X_pred_missing_mask
