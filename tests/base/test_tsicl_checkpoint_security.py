"""Security boundary tests for pretrained TS-ICL checkpoints."""

# License: BSD-3-Clause

import hashlib
from unittest.mock import patch

import pytest
import torch

from pypots.nn.modules.tsicl.inference_utils import _instantiate, build_tsicl_network, load_tsicl_checkpoint


def test_unrecognized_bytes_never_deserialized(tmp_path):
    path = tmp_path / "untrusted.ckpt"
    path.write_bytes(b"untrusted checkpoint")
    with patch("torch.load", side_effect=AssertionError("deserialization reached")) as load:
        with pytest.raises(ValueError, match="digest"):
            load_tsicl_checkpoint(str(path), "tsicl-v1.ckpt", False)
        load.assert_not_called()


def test_pinned_and_explicit_trust_load_same_bytes(tmp_path):
    path = tmp_path / "test.ckpt"
    torch.save({"config": {"max_context_len": 16}}, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with patch.dict("pypots.nn.modules.tsicl.inference_utils._OFFICIAL_CHECKPOINTS", {"test.ckpt": digest}):
        result = load_tsicl_checkpoint(str(path), "test.ckpt", False)
    assert result["config"]["max_context_len"] == 16
    (official,) = result["_pypots_source"]
    assert official["identifier"] == "taharnbl/TS-ICL"
    assert official["revision"] == "19c94031439fb31f36ce395088ee50a6762d3774"
    assert official["files"] == [{"filename": "test.ckpt", "sha256": digest}]
    result = load_tsicl_checkpoint(str(path), "test.ckpt", False, trusted_checkpoint=True)
    assert result["config"]["max_context_len"] == 16
    (local,) = result["_pypots_source"]
    assert local["source"] == "local" and local["revision"] is None
    assert local["files"] == official["files"]


@pytest.mark.parametrize(
    "torch_version, transformers_version, expected",
    [
        ("2.3.0", "4.57.6", {"use_safetensors": True}),
        ("2.9.0", "4.40.0", {"use_safetensors": True}),
        ("2.9.0+cpu", "4.57.6", {"weights_only": True}),
    ],
)
def test_hugging_face_binary_fallback_is_restricted(torch_version, transformers_version, expected):
    from pypots.utils.hf_offline import pretrained_weight_options

    with patch("torch.__version__", torch_version), patch("transformers.__version__", transformers_version):
        assert pretrained_weight_options() == expected


@pytest.mark.parametrize("target", ["builtins.str", "pathlib.Path", "pypots.nn.modules.tsicl.Unknown"])
def test_checkpoint_config_rejects_arbitrary_targets(target):
    with pytest.raises(ValueError, match="architecture target"):
        _instantiate({"_target_": target})


@pytest.mark.parametrize("filename", ["../test.ckpt", "subdir/test.ckpt", "subdir\\test.ckpt"])
def test_checkpoint_filename_cannot_escape_cache(filename):
    with pytest.raises(ValueError, match="filename"):
        load_tsicl_checkpoint(None, filename, trusted_checkpoint=True)


def test_allowed_nested_architecture_and_required_weights():
    config = {
        "_target_": "tsicl.model.network.TSICLNetwork",
        "encoder": {
            "_target_": "tsicl.model.encoder.PerceiverEncoder",
            "num_latents": 8,
            "hidden_dim": 8,
            "latent_dim": 8,
            "depth": 1,
            "latent_heads": 2,
            "latent_dim_head": 4,
            "cross_heads": 2,
            "cross_dim_head": 4,
        },
        "head": {
            "_target_": "tsicl.model.icl_learning.ICLearning",
            "d_model": 8,
            "num_blocks": 1,
            "nhead": 2,
            "dim_feedforward": 16,
        },
    }
    source = _instantiate(config)
    restored = build_tsicl_network({"config": config, "imputer": source.state_dict()}, "imputer")
    assert not restored.training
    for key, value in source.state_dict().items():
        assert torch.equal(restored.state_dict()[key], value)
    with pytest.raises(TypeError, match="Missing TS-ICL checkpoint weights"):
        build_tsicl_network({"config": config}, "imputer")
    config["head"]["_target_"] = "builtins.str"
    with pytest.raises(ValueError, match="architecture target"):
        _instantiate(config)
