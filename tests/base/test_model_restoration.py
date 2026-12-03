"""Artifact-only restoration and static compatibility regressions."""

# License: BSD-3-Clause

import json
from unittest.mock import patch

import pytest
import torch
from click.testing import CliRunner

import pypots
from pypots.cli.model import model_inspect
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
    assert result.exit_code == 0, result.output
    compatibility = json.loads(result.output)["compatibility"]
    assert compatibility["checks"]["runtime"] == "not_checked"
    assert {"UNKNOWN_MODEL_PARAMETER", "PYPOTS_VERSION_CHANGED"} <= {
        item["code"] for item in compatibility["diagnostics"]
    }
    model["name"] = "__init__"
    save_checkpoint(path, checkpoint, overwrite=True)
    report = pypots.inspect_model(path, check_compatibility=True)["compatibility"]
    assert report["checks"]["architecture"] == "incompatible"
    assert any(item["code"] == "MODEL_NOT_REGISTERED" for item in report["diagnostics"])
    with pytest.raises(ValueError, match="MODEL_NOT_REGISTERED"):
        pypots.load_model(path)


def test_artifact_cannot_supply_runtime_options(tmp_path):
    path = tmp_path / "model.pypots"
    directory = tmp_path / "unsafe-output"
    model_type = get_model_class("imputation", "SAITS")
    model_type(n_steps=4, n_features=2, device="cpu", **_SAITS).save(path)
    checkpoint = load_checkpoint(path)
    checkpoint["metadata"]["model"]["hyperparameters"]["saving_path"] = str(directory)
    save_checkpoint(path, checkpoint, overwrite=True)
    with pytest.raises(ValueError, match="UNSAFE_MODEL_PARAMETER"):
        pypots.load_model(path)
    assert not directory.exists()


def test_static_report_for_legacy_never_deserializes(tmp_path):
    path = tmp_path / "legacy.pypots"
    torch.save(DummyModel().model, path)
    with patch("torch.load", side_effect=AssertionError("inspection used pickle")):
        report = pypots.inspect_model(path, check_compatibility=True)
    assert report["metadata"] is None
    assert report["compatibility"]["diagnostics"][0]["code"] == "LEGACY_FORMAT_UNSAFE"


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
    assert any(item["code"] == "MODEL_RENAMED" for item in report["diagnostics"])
    assert pypots.load_model(path).model.weight.shape == (3, 3)
