"""Weight file provenance from local Hugging Face cache fixtures."""

# License: BSD-3-Clause

import hashlib

import pytest
import torch
from transformers import GPT2Config, GPT2Model

_REVISION = "a" * 40
_REPO = "openai-community/gpt2"


@pytest.fixture
def cached_gpt2(tmp_path, monkeypatch):
    from transformers.utils import hub

    monkeypatch.setattr(hub, "TRANSFORMERS_CACHE", str(tmp_path))
    monkeypatch.setattr(hub, "_is_offline_mode", True)
    repo = tmp_path / "models--openai-community--gpt2"
    snapshot = repo / "snapshots" / _REVISION
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(_REVISION)
    model = GPT2Model(GPT2Config(vocab_size=16, n_positions=16, n_embd=8, n_layer=1, n_head=2))
    return model, snapshot


@pytest.mark.parametrize("maximum_shard_size", ["1GB", 512])
def test_transformer_uses_and_records_resolved_weight_files(cached_gpt2, maximum_shard_size):
    from pypots.utils.hf_offline import load_pretrained_backbone

    original, snapshot = cached_gpt2
    original.save_pretrained(snapshot, max_shard_size=maximum_shard_size)
    loaded, source = load_pretrained_backbone(GPT2Model, _REPO)
    weights = sorted(snapshot.glob("*.safetensors"))
    assert (len(weights) == 1) == (maximum_shard_size == "1GB")
    assert source == {
        "source": "huggingface",
        "identifier": _REPO,
        "revision": _REVISION,
        "files": [{"filename": file.name, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()} for file in weights],
    }
    for name, expected in original.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], expected)


def test_gpt4ts_artifact_records_backbone_source(tmp_path, cached_gpt2):
    import pypots
    from pypots.imputation import GPT4TS

    original, snapshot = cached_gpt2
    original.save_pretrained(snapshot)
    model = GPT4TS(4, 2, 2, 2, 1, False, 4, 0.0, device="cpu")
    path = tmp_path / "gpt4ts.pypots"
    model.save(path)
    metadata = pypots.inspect_model(path)
    assert metadata["provenance"]["pretrained_backbones"] == metadata["state"]["external_dependencies"]
    (source,) = metadata["provenance"]["pretrained_backbones"]
    assert source["revision"] == _REVISION
    assert source["files"] == [
        {
            "filename": "model.safetensors",
            "sha256": hashlib.sha256((snapshot / "model.safetensors").read_bytes()).hexdigest(),
        }
    ]


def test_timellm_artifact_records_backbone_source(tmp_path, cached_gpt2, monkeypatch):
    from transformers import GPT2Tokenizer

    import pypots
    from pypots.imputation import TimeLLM
    from tests.tiny_llms import _WordTokenizer

    original, snapshot = cached_gpt2
    original.save_pretrained(snapshot)
    monkeypatch.setattr(GPT2Tokenizer, "from_pretrained", lambda *_args, **_kwargs: _WordTokenizer())
    model = TimeLLM(4, 2, 1, "GPT2", 2, 2, 8, 8, 4, 1, 0.0, "Test", device="cpu")
    path = tmp_path / "timellm.pypots"
    model.save(path)
    metadata = pypots.inspect_model(path)
    assert metadata["provenance"]["pretrained_backbones"] == metadata["state"]["external_dependencies"]
    (source,) = metadata["provenance"]["pretrained_backbones"]
    assert source["identifier"] == _REPO
    assert source["revision"] == _REVISION
    assert source["files"] == [
        {
            "filename": "model.safetensors",
            "sha256": hashlib.sha256((snapshot / "model.safetensors").read_bytes()).hexdigest(),
        }
    ]


def test_transformer_records_existing_binary_weights(cached_gpt2):
    from pypots.utils.hf_offline import load_pretrained_backbone, pretrained_weight_options

    if not pretrained_weight_options().get("weights_only"):
        pytest.skip("This PyTorch/Transformers combination requires safetensors.")
    original, snapshot = cached_gpt2
    original.save_pretrained(snapshot, safe_serialization=False)
    loaded, source = load_pretrained_backbone(GPT2Model, _REPO)
    assert source["files"] == [
        {
            "filename": "pytorch_model.bin",
            "sha256": hashlib.sha256((snapshot / "pytorch_model.bin").read_bytes()).hexdigest(),
        }
    ]
    for name, expected in original.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], expected)
