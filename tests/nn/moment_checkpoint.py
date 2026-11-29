"""Exercise the MOMENT checkpoint path with a tiny, offline fixture."""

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
    forecast = CheckpointMOMENT.from_pretrained(forecast_horizon=3, finetuning_mode="linear-probing")
    for key, value in original.state_dict().items():
        torch.testing.assert_close(reconstruction.state_dict()[key], value)
        if not key.startswith("head."):
            torch.testing.assert_close(forecast.state_dict()[key], value)
    assert forecast.head.linear.in_features == 4 * 8
    assert forecast.head.linear.out_features == 3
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
