"""
Test cases for MOMENT checkpoint loading, mostly with a tiny offline fixture.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from pypots.nn.modules.moment import CheckpointMOMENT

CONFIG = {
    "seq_len": 16,
    "patch_len": 4,
    "patch_stride_len": 4,
    "t5_config": {
        "vocab_size": 32,
        "d_model": 8,
        "d_ff": 16,
        "d_kv": 4,
        "num_layers": 1,
        "num_heads": 2,
        "dropout_rate": 0.0,
    },
}


@pytest.fixture
def snapshot(tmp_path):
    tmp_path = tmp_path / "snapshots" / ("a" * 40)
    tmp_path.mkdir(parents=True)
    model = CheckpointMOMENT(CONFIG)
    state = {key: value.contiguous() for key, value in model.state_dict().items()}
    state["patch_embedding.position_embedding.pe"] = state.pop("patch_embedding.position_embedding.pos_table")
    save_file(state, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    return tmp_path, model


def test_loads_the_reconstructor_and_replaces_only_the_forecast_head(snapshot, monkeypatch):
    path, original = snapshot
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *args, **kwargs: str(path))
    reconstruction = CheckpointMOMENT.from_pretrained()
    assert reconstruction._artifact_pretrained_sources == [
        {
            "source": "huggingface",
            "identifier": "AutonLab/MOMENT-1-small",
            "revision": "a" * 40,
            "files": [
                {
                    "filename": "model.safetensors",
                    "sha256": hashlib.sha256((path / "model.safetensors").read_bytes()).hexdigest(),
                }
            ],
        }
    ]
    forecast = CheckpointMOMENT.from_pretrained(forecast_horizon=3, finetuning_mode="linear-probing")
    for key, value in original.state_dict().items():
        torch.testing.assert_close(reconstruction.state_dict()[key], value)
        if not key.startswith("head."):
            torch.testing.assert_close(forecast.state_dict()[key], value)
    assert forecast.head.linear.in_features == 4 * 8
    assert forecast.head.linear.out_features == 3
    full = CheckpointMOMENT.from_pretrained(forecast_horizon=3, finetuning_mode="end-to-end")
    assert not full.encoder.embed_tokens.weight.requires_grad
    assert next(full.encoder.block.parameters()).requires_grad

    assert {name for name, parameter in forecast.named_parameters() if parameter.requires_grad} == {
        "head.linear.weight",
        "head.linear.bias",
    }


def test_context_padding_attention_and_channel_independence(snapshot, monkeypatch):
    path, _ = snapshot
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *args, **kwargs: str(path))
    model = CheckpointMOMENT.from_pretrained(forecast_horizon=3).eval()
    x = torch.arange(24, dtype=torch.float32).reshape(1, 8, 3)
    observed = torch.ones_like(x, dtype=torch.bool)
    observed[:, 4, 0] = False
    masks = []
    hook = model.encoder.register_forward_pre_hook(
        lambda _, args, kwargs: masks.append(kwargs["attention_mask"].clone()), with_kwargs=True
    )
    with torch.no_grad():
        forecast = model(x, observed)
        x[:, 4, 0] = 1e6  # hidden placeholder
        x[:, :, 1:] *= -2
        modified = model(x, observed)
    hook.remove()
    assert forecast.shape == (1, 3, 3)
    torch.testing.assert_close(forecast[:, :, 0], modified[:, :, 0])
    assert torch.equal(masks[0], torch.tensor([[0, 0, 1, 1]]).expand(3, 4))


def test_reconstruction_uses_observation_mask_and_handles_empty_channels():
    model = CheckpointMOMENT(CONFIG).eval()
    x = torch.randn(2, 8, 2)
    observed = torch.ones_like(x, dtype=torch.bool)
    observed[:, :, 1] = False
    observed[:, 1, 0] = False
    with torch.no_grad():
        original = model(x, observed)
        x[~observed] = 1000
        modified = model(x, observed)
    assert original.shape == x.shape
    assert torch.isfinite(original).all()
    torch.testing.assert_close(original, modified)


def test_rejects_overlong_context():
    model = CheckpointMOMENT(CONFIG)
    x = torch.ones(1, 17, 1)
    with pytest.raises(ValueError, match="16"):
        model(x, x.bool())


def test_random_patch_mask_hides_only_patch_aligned_observations():
    torch.manual_seed(2024)
    model = CheckpointMOMENT(CONFIG)
    observed = torch.ones(2, 8, 2, dtype=torch.bool)
    retained = model.mask_observations(observed, mask_ratio=0.5)
    assert (retained.sum(dim=1) == 4).all()
    assert ((retained.unfold(1, 4, 4).sum(dim=-1) % 4) == 0).all()


def test_public_forecaster_uses_real_target_channels(snapshot, monkeypatch, tmp_path):
    import numpy as np

    from pypots import inspect_model
    from pypots.forecasting import MOMENT

    path, _ = snapshot
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *args, **kwargs: str(path))
    settings = {
        "n_steps": 8,
        "n_features": 3,
        "n_pred_steps": 3,
        "n_pred_features": 1,
        "term": "long",
        "transformer_backbone": "AutonLab/MOMENT-1-small",
        "transformer_type": "encoder_only",
        "patch_size": 4,
        "patch_stride": 4,
        "n_layers": 1,
        "d_ffn": 16,
        "d_model": 8,
        "dropout": 0.0,
        "head_dropout": 0.0,
        "finetuning_mode": "linear-probing",
        "revin_affine": False,
        "add_positional_embedding": True,
        "value_embedding_bias": False,
        "orth_gain": 1.41,
        "batch_size": 2,
        "epochs": 1,
        "device": "cpu",
    }
    with pytest.raises(ValueError, match="term='long'"):
        MOMENT(**(settings | {"term": "short"}))
    model = MOMENT(**settings)
    rng = np.random.default_rng(2024)
    X = rng.normal(size=(4, 8, 3)).astype("float32")
    future = rng.normal(size=(4, 3, 1)).astype("float32")
    model.fit({"X": X, "X_pred": future})
    expected = model.predict({"X": X})["forecasting"]
    assert expected.shape == (4, 3, 1)
    X[:, :, 1:] = np.nan
    np.testing.assert_array_equal(model.predict({"X": X})["forecasting"], expected)
    checkpoint = str(tmp_path / "forecast.pypots")
    model.save(checkpoint)
    (source,) = inspect_model(checkpoint)["provenance"]["pretrained_backbones"]
    assert source["revision"] == "a" * 40
    assert source["files"][0]["sha256"] == hashlib.sha256((path / "model.safetensors").read_bytes()).hexdigest()
    restored = MOMENT(**settings)
    restored.load(checkpoint)
    np.testing.assert_array_equal(restored.predict({"X": X})["forecasting"], expected)


def test_public_imputer_preserves_observations_and_trains_reconstruction_head(snapshot, monkeypatch):
    import numpy as np

    from pypots.imputation import MOMENT

    path, _ = snapshot
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *args, **kwargs: str(path))
    settings = {
        "n_steps": 8,
        "n_features": 2,
        "transformer_backbone": "AutonLab/MOMENT-1-small",
        "transformer_type": "encoder_only",
        "patch_size": 4,
        "patch_stride": 4,
        "n_layers": 1,
        "d_ffn": 16,
        "d_model": 8,
        "dropout": 0.0,
        "head_dropout": 0.0,
        "finetuning_mode": "linear-probing",
        "revin_affine": False,
        "add_positional_embedding": True,
        "value_embedding_bias": False,
        "orth_gain": 1.41,
        "mask_ratio": 0.5,
        "batch_size": 2,
        "epochs": 1,
        "device": "cpu",
    }
    model = MOMENT(**settings)
    rng = np.random.default_rng(2024)
    X = rng.normal(size=(4, 8, 2)).astype("float32")
    with pytest.raises(ValueError, match="hides a complete patch"):
        MOMENT(**(settings | {"mask_ratio": 0.3})).fit({"X": X})
    weight = model.model.backbone.head.linear.weight.detach().clone()
    model.fit({"X": X})
    assert not torch.equal(weight, model.model.backbone.head.linear.weight)
    X[:, 2:5, 0] = np.nan
    imputed = model.predict({"X": X})["imputation"]
    assert np.isfinite(imputed).all()
    np.testing.assert_array_equal(imputed[np.isfinite(X)], X[np.isfinite(X)])


def test_rejects_unknown_checkpoints():
    with pytest.raises(ValueError, match="Unknown MOMENT checkpoint"):
        CheckpointMOMENT.from_pretrained("AutonLab/MOMENT-2-tiny")


def test_legacy_long_term_forecast_encodes_the_history_only(monkeypatch):
    import numpy as np
    from transformers import T5Config, T5EncoderModel

    from pypots.forecasting import MOMENT

    tiny = T5EncoderModel(T5Config.from_dict(CONFIG["t5_config"]))
    monkeypatch.setattr(
        "pypots.nn.modules.moment.backbone.load_pretrained_backbone", lambda *args, **kwargs: (tiny, None)
    )
    model = MOMENT(
        n_steps=8,
        n_features=2,
        n_pred_steps=3,
        n_pred_features=2,
        term="long",
        patch_size=4,
        patch_stride=4,
        n_layers=1,
        d_ffn=16,
        dropout=0.0,
        d_model=8,
        transformer_backbone="t5-small",
        transformer_type="encoder_only",
        head_dropout=0.0,
        finetuning_mode="linear-probing",
        revin_affine=False,
        add_positional_embedding=True,
        value_embedding_bias=False,
        orth_gain=1.41,
        mask_ratio=0,
        epochs=1,
        batch_size=2,
        device="cpu",
    )
    rng = np.random.default_rng(2024)
    X = rng.normal(size=(4, 8, 2)).astype("float32")
    model.fit({"X": X, "X_pred": rng.normal(size=(4, 3, 2)).astype("float32")})
    assert model.predict({"X": X})["forecasting"].shape == (4, 3, 2)


def test_matches_the_official_pipeline_when_available():
    momentfm = pytest.importorskip("momentfm")
    from huggingface_hub import snapshot_download
    from torch.nn import functional as F

    try:
        snapshot_download("AutonLab/MOMENT-1-small", local_files_only=True)
    except Exception:  # noqa: BLE001 - the weights are optional for this parity check
        pytest.skip("AutonLab/MOMENT-1-small is not in the local Hugging Face cache")
    reference = momentfm.MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-small", local_files_only=True).eval()
    model = CheckpointMOMENT.from_pretrained("AutonLab/MOMENT-1-small").eval()
    for key, value in model.state_dict().items():
        official = key.replace("position_embedding.pos_table", "position_embedding.pe")
        torch.testing.assert_close(value, reference.state_dict()[official], rtol=0, atol=0)

    torch.manual_seed(2024)
    X = torch.randn(2, 64, 3)
    observed = torch.rand(2, 64, 3) > 0.1
    n, t, c = X.shape
    values = X.masked_fill(~observed, torch.nan).transpose(1, 2).reshape(n * c, 1, t)
    pad = (512 - t, 0)
    presence = F.pad(torch.ones(n * c, t), pad)
    mask = F.pad(observed.transpose(1, 2).reshape(n * c, t).float(), pad)
    with torch.no_grad():
        expected = reference.reconstruct(x_enc=F.pad(values.nan_to_num(nan=0), pad), input_mask=presence, mask=mask)
        expected = expected.reconstruction[..., -t:].reshape(n, c, t).transpose(1, 2)
        torch.testing.assert_close(model(X.masked_fill(~observed, 0), observed), expected, rtol=1e-6, atol=1e-6)

    reference.config.forecast_horizon = 24
    reference.new_task_name = "forecasting"
    reference.init()
    reference.eval()
    forecaster = CheckpointMOMENT.from_pretrained("AutonLab/MOMENT-1-small", forecast_horizon=24).eval()
    forecaster.head.load_state_dict(reference.head.state_dict())
    with torch.no_grad():
        expected = reference.forecast(x_enc=F.pad(values, pad), input_mask=presence).forecast
        expected = expected.reshape(n, c, 24).transpose(1, 2)
        torch.testing.assert_close(forecaster(X.masked_fill(~observed, 0), observed), expected, rtol=1e-6, atol=1e-6)
