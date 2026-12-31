"""Artifact-only restoration and static compatibility regressions."""

# License: BSD-3-Clause

import json
from unittest.mock import patch

import numpy as np
import pytest
import torch
from click.testing import CliRunner

import pypots
from pypots.cli.model import model_inspect
from pypots.optim import Adam
from pypots.utils._model_registry import get_model_class
from pypots.utils.checkpoint import load_checkpoint, save_checkpoint
from tests.base.test_model_loading import DummyModel

_SAITS = {"n_layers": 1, "d_model": 4, "n_heads": 1, "d_k": 4, "d_v": 4, "d_ffn": 4}


@pytest.mark.parametrize(
    "task, name, config",
    [
        ("imputation", "SAITS", _SAITS),
        ("classification", "SAITS", dict(_SAITS, n_classes=2)),
        ("forecasting", "DLinear", {"n_pred_steps": 2, "n_pred_features": 2, "moving_avg_window_size": 3}),
        ("anomaly_detection", "SAITS", dict(_SAITS, anomaly_rate=0.1)),
        ("clustering", "CRLI", {"n_clusters": 2, "n_generator_layers": 1, "rnn_hidden_size": 4}),
        ("representation", "TS2Vec", {"n_output_dims": 4, "d_hidden": 4, "n_layers": 1}),
    ],
)
def test_task_family_roundtrip(tmp_path, task, name, config):
    model_type = get_model_class(task, name)
    kwargs = dict(config, n_steps=4, n_features=2, device="cpu")
    source, target = model_type(**kwargs), model_type(**kwargs)
    path = tmp_path / "model.pypots"
    source.save(path)
    with patch("torch.load", side_effect=AssertionError("artifact read used pickle")):
        target.load(path)
        restored = pypots.load_model(path, device="cpu")
    assert type(restored) is model_type
    assert not restored.model.training
    for key, tensor in source.model.state_dict().items():
        assert torch.equal(target.model.state_dict()[key], tensor)
        assert torch.equal(restored.model.state_dict()[key], tensor)
    assert pypots.inspect_model(path)["model"]["task"] == task


@pytest.mark.parametrize("kernel", ["cauchy", "diffusion", "rbf", "matern"])
def test_gpvae_roundtrip_keeps_the_kernel(tmp_path, kernel):
    model_type = get_model_class("imputation", "GPVAE")
    source = model_type(n_steps=4, n_features=2, latent_size=2, kernel=kernel, device="cpu")
    path = tmp_path / "model.pypots"
    source.save(path)
    restored = pypots.load_model(path, device="cpu")
    assert restored.kernel == kernel
    for key, tensor in source.model.state_dict().items():
        assert torch.equal(restored.model.state_dict()[key], tensor)


@pytest.mark.parametrize(
    "task, name, config, parameter, value",
    [
        ("classification", "SAITS", dict(_SAITS, n_classes=2), "n_classes", np.int64(2)),
        ("anomaly_detection", "SAITS", dict(_SAITS, anomaly_rate=0.1), "anomaly_rate", np.float64(0.1)),
        ("imputation", "SAITS", _SAITS, "n_features", np.int32(2)),
        ("imputation", "SAITS", _SAITS, "dropout", np.float32(0.5)),
    ],
)
def test_roundtrip_with_numpy_numbers(tmp_path, task, name, config, parameter, value):
    model_type = get_model_class(task, name)
    source = model_type(**{**config, "n_steps": 4, "n_features": 2, "device": "cpu", parameter: value})
    path = tmp_path / "model.pypots"
    source.save(path)
    restored = pypots.load_model(path, device="cpu")
    saved = pypots.inspect_model(path)["model"]["hyperparameters"][parameter]
    assert type(saved) is type(value.item()) and saved == value
    for key, tensor in source.model.state_dict().items():
        assert torch.equal(restored.model.state_dict()[key], tensor)


def test_numpy_numbers_in_training_optimizer_and_user_metadata(tmp_path):
    model_type = get_model_class("imputation", "SAITS")
    learning_rate = np.logspace(-3, -2, 2)[0]
    model = model_type(
        n_steps=4,
        n_features=2,
        device="cpu",
        epochs=np.int64(2),
        patience=np.int64(1),
        optimizer=Adam(lr=learning_rate),
        **_SAITS,
    )
    model.fit({"X": np.random.default_rng(0).normal(size=(4, 4, 2))})
    path = tmp_path / "model.pypots"
    model.save(path, metadata={"mae": np.float32(0.5), "folds": [np.int64(1)], "best": np.bool_(True)})
    metadata = pypots.inspect_model(path)
    assert metadata["user_metadata"] == {"mae": 0.5, "folds": [1], "best": True}
    assert metadata["training"]["config"]["max_epochs"] == 2
    assert pypots.load_model(path).optimizer.lr == learning_rate


@pytest.mark.parametrize("value", [np.float64("nan"), np.complex128(1), np.timedelta64(1, "ns"), np.arange(2)])
def test_numpy_values_without_a_json_number_are_refused(tmp_path, value):
    model = DummyModel()
    path = tmp_path / "model.pypots"
    with pytest.raises(RuntimeError, match="finite JSON"):
        model.save(str(path), metadata={"bad": value})
    assert not path.exists()


def test_static_diagnostics_report_unknown_model_and_parameter(tmp_path):
    path = tmp_path / "model.pypots"
    model_type = get_model_class("imputation", "SAITS")
    model_type(n_steps=4, n_features=2, device="cpu", **_SAITS).save(path)
    checkpoint = load_checkpoint(path)
    model = checkpoint["metadata"]["model"]
    model["hyperparameters"]["dropped_parameter"] = 7
    checkpoint["metadata"]["environment"]["software"]["pypots"] = "0.0.1"
    save_checkpoint(path, checkpoint, overwrite=True)
    with patch.object(model_type, "__init__", autospec=True, side_effect=AssertionError("model initialized")):
        result = CliRunner().invoke(model_inspect, ["--path", str(path), "--check-compatibility", "--json"])
    # An incompatible architecture is an error of the check.
    assert result.exit_code == 1, result.output
    compatibility = json.loads(result.output)["compatibility"]
    assert compatibility["checks"]["runtime"] == "not_checked"
    found = {item["reason"]: item for item in compatibility["diagnostics"]}
    unknown = found["MODEL_PARAMETER_UNKNOWN"]
    assert (unknown["severity"], unknown["category"], unknown["origin"]) == ("error", "ENVIRONMENT", "pypots-cli")
    assert unknown["details"]["parameter"] == "dropped_parameter" and unknown["details"]["check"] == "accepted"
    assert unknown["details"]["recorded_version"] == "0.0.1" and unknown["details"]["installed_version"]
    assert found["DEPENDENCY_VERSION_CHANGED"]["details"]["dependency"] == "pypots"
    assert found["DEPENDENCY_VERSION_CHANGED"]["severity"] == "warning"
    model["name"] = "__init__"
    save_checkpoint(path, checkpoint, overwrite=True)
    report = pypots.inspect_model(path, check_compatibility=True)["compatibility"]
    assert report["checks"]["architecture"] == "incompatible"
    assert any(item["reason"] == "MODEL_NOT_REGISTERED" for item in report["diagnostics"])
    with pytest.raises(ValueError, match="MODEL_NOT_REGISTERED") as refused:
        pypots.load_model(path)
    assert (refused.value.reason, refused.value.category) == ("MODEL_NOT_REGISTERED", "ENVIRONMENT")


def test_artifact_cannot_supply_runtime_options(tmp_path):
    path = tmp_path / "model.pypots"
    directory = tmp_path / "unsafe-output"
    model_type = get_model_class("imputation", "SAITS")
    model_type(n_steps=4, n_features=2, device="cpu", **_SAITS).save(path)
    checkpoint = load_checkpoint(path)
    checkpoint["metadata"]["model"]["hyperparameters"]["saving_path"] = str(directory)
    save_checkpoint(path, checkpoint, overwrite=True)
    with pytest.raises(ValueError, match="MODEL_PARAMETER_UNSAFE") as refused:
        pypots.load_model(path)
    assert refused.value.category == "INPUT" and refused.value.details["parameter"] == "saving_path"
    assert not directory.exists()


def test_partial_pretrained_restore_requires_matching_source(tmp_path, monkeypatch):
    from pypots.imputation import GPT4TS
    from pypots.imputation.gpt4ts import model as gpt4ts_model

    def lightweight_core(**kwargs):
        core = torch.nn.Module()
        core.backbone = torch.nn.Module()
        core.backbone.gpt2 = torch.nn.Linear(2, 2)
        core.backbone._artifact_pretrained_sources = [
            {
                "source": "huggingface",
                "identifier": "openai-community/gpt2",
                "revision": "a" * 40,
                "files": [{"filename": "model.safetensors", "sha256": "b" * 64}],
            }
        ]
        core.backbone.gpt2.weight.requires_grad_(False)
        return core

    monkeypatch.setattr(gpt4ts_model, "_GPT4TS", lightweight_core)
    kwargs = {
        "n_steps": 4,
        "n_features": 2,
        "patch_size": 2,
        "patch_stride": 2,
        "n_layers": 1,
        "train_gpt_mlp": False,
        "d_ffn": 4,
        "dropout": 0.0,
        "device": "cpu",
    }
    source, target = GPT4TS(**kwargs), GPT4TS(**kwargs)
    path = tmp_path / "partial.pypots"
    bias = source.model.backbone.gpt2.bias
    with torch.no_grad():
        bias.fill_(0.125)
    source.save(path)
    metadata = pypots.inspect_model(path)
    assert metadata["state"]["type"] == "partial"
    assert metadata["state"]["external_dependencies"][0]["revision"] == "a" * 40
    with pytest.raises(ValueError, match="MODEL_RESTORATION_UNSUPPORTED"):
        pypots.load_model(path)
    external = target.model.backbone.gpt2
    initial_bias = external.bias.clone()
    dependency = target.model.backbone._artifact_pretrained_sources[0]
    dependency["revision"] = "b" * 40
    with pytest.raises(ValueError, match="requires external weights"):
        target.load(path)
    assert torch.equal(initial_bias, external.bias)
    dependency["revision"] = "a" * 40
    dependency["files"][0]["sha256"] = "a" * 64
    with pytest.raises(ValueError, match="requires external weights"):
        target.load(path)
    dependency["files"][0]["sha256"] = "b" * 64
    frozen = external.weight.clone()
    target.load(path)
    assert torch.equal(external.weight, frozen)
    assert torch.equal(external.bias, bias)


def test_static_report_for_legacy_never_deserializes(tmp_path):
    path = tmp_path / "legacy.pypots"
    torch.save(DummyModel().model, path)
    with patch("torch.load", side_effect=AssertionError("inspection used pickle")):
        report = pypots.inspect_model(path, check_compatibility=True)
    assert report["metadata"] is None
    assert report["compatibility"]["diagnostics"][0]["reason"] == "ARTIFACT_FORMAT_LEGACY"


def test_registered_factory_and_renamed_class(tmp_path, monkeypatch):
    from pypots.utils import artifact_registry

    monkeypatch.setattr(artifact_registry, "_RESTORERS", {})
    monkeypatch.setattr(artifact_registry, "_ALIASES", {})

    class RegisteredModel(DummyModel):
        def __init__(self, width=2, device="cpu"):
            super().__init__()
            self.model = torch.nn.Linear(width, width, device=device)

    def restore(width, device):
        return RegisteredModel(width, device)

    pypots.register_model_restorer("imputation", RegisteredModel, factory=restore, aliases=("OldRegisteredModel",))
    path = tmp_path / "renamed.pypots"
    RegisteredModel(3).save(path)
    checkpoint = load_checkpoint(path)
    checkpoint["metadata"]["model"]["name"] = "OldRegisteredModel"
    save_checkpoint(path, checkpoint, overwrite=True)
    report = pypots.inspect_model(path, check_compatibility=True)["compatibility"]
    assert any(item["reason"] == "MODEL_NAME_CHANGED" for item in report["diagnostics"])
    assert pypots.load_model(path).model.weight.shape == (3, 3)
