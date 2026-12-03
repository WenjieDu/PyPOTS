"""Forecasters that project to their targets train and predict when the targets are a subset of the inputs."""

import numpy as np
import pytest

from pypots.forecasting import GPT4TS, TimeLLM, TimesNet
from tests.tiny_llms import GPT4TS_WIDTH, TINY_LLM_WIDTH, tiny_gpt2

N_FEATURES, N_STEPS, N_PRED_STEPS = 5, 24, 6


def _timesnet(n_pred_features):
    return TimesNet(
        n_steps=N_STEPS,
        n_features=N_FEATURES,
        n_pred_steps=N_PRED_STEPS,
        n_pred_features=n_pred_features,
        n_layers=1,
        top_k=1,
        d_model=8,
        d_ffn=8,
        n_kernels=2,
        dropout=0,
        apply_nonstationary_norm=True,
        epochs=1,
        device="cpu",
        verbose=False,
    )


def _gpt4ts(n_pred_features):
    with tiny_gpt2(GPT4TS_WIDTH):
        return GPT4TS(
            n_steps=N_STEPS,
            n_features=N_FEATURES,
            n_pred_steps=N_PRED_STEPS,
            n_pred_features=n_pred_features,
            term="short",
            patch_size=N_STEPS + N_PRED_STEPS,
            patch_stride=8,
            n_layers=1,
            train_gpt_mlp=True,
            d_ffn=16,
            dropout=0,
            epochs=1,
            device="cpu",
            verbose=False,
        )


def _timellm(n_pred_features):
    with tiny_gpt2(TINY_LLM_WIDTH, tokenizer=True):
        return TimeLLM(
            n_steps=N_STEPS,
            n_features=N_FEATURES,
            n_pred_steps=N_PRED_STEPS,
            n_pred_features=n_pred_features,
            term="short",
            n_layers=1,
            patch_size=2,
            patch_stride=2,
            d_model=32,
            d_ffn=TINY_LLM_WIDTH,
            d_llm=TINY_LLM_WIDTH,
            n_heads=8,
            llm_model_type="GPT2",
            dropout=0,
            domain_prompt_content="test",
            epochs=1,
            device="cpu",
            verbose=False,
        )


@pytest.mark.parametrize("build", [_timesnet, _gpt4ts, _timellm], ids=["TimesNet", "GPT4TS", "TimeLLM"])
@pytest.mark.parametrize("n_pred_features", [1, 2])
def test_forecasting_a_subset_of_the_inputs(build, n_pred_features):
    X = np.random.default_rng(0).normal(size=(16, N_STEPS + N_PRED_STEPS, N_FEATURES)).astype("float32")
    model = build(n_pred_features)
    model.fit({"X": X[:, :N_STEPS], "X_pred": X[:, N_STEPS:, :n_pred_features]})
    forecast = model.predict({"X": X[:, :N_STEPS]})["forecasting"]
    assert forecast.shape == (16, N_PRED_STEPS, n_pred_features)
    assert np.isfinite(forecast).all()
