"""Tests for declarative classifiers."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json

import h5py
import numpy as np
import pytest
import torch
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.compose import derive_profile, load_composed, validate_spec
from pypots.nn.blocks import build_block


def _spec(*stages):
    return {
        "spec_version": 1,
        "task": "classification",
        "dims": {"T": 5, "F": 3, "N_CLASSES": 2},
        "stages": [
            *stages,
            {"block": "temporal_pool"},
            {"block": "classification_head"},
        ],
    }


@pytest.mark.parametrize(("mode", "expected"), [("mean", 2.0), ("max", 3.0), ("last", 1.0)])
def test_masked_temporal_pool(mode, expected):
    block = build_block("masked_temporal_pool", {"B": 2, "L": 3, "D": 1, "F": 1}, mode=mode)
    x = torch.tensor([[[3.0], [1.0], [99.0]], [[8.0], [7.0], [6.0]]], requires_grad=True)
    mask = torch.tensor([[[1], [1], [0]], [[0], [0], [0]]])
    pooled = block(x, mask)
    torch.testing.assert_close(pooled, torch.tensor([[expected], [0.0]]))
    pooled.sum().backward()
    assert x.grad.isfinite().all()
    assert x.grad[0, -1].item() == 0 and x.grad[1].count_nonzero() == 0


def test_composed_classifier_cli(tmp_path):
    spec = _spec({"block": "feature_linear", "params": {"d_out": 4}})
    report = validate_spec(spec, count_params=True)
    assert report["stages"][-1]["output_shape"] == ["B", 2]
    assert report["parameter_count"] == 26
    assert derive_profile(spec)["model"] == "ComposedClassifier"
    with pytest.raises(ValueError, match="output"):
        validate_spec({**spec, "output": "stage1"})
    spec_path = tmp_path / "classifier.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    path = tmp_path / "data.h5"
    x = np.random.default_rng(34).normal(size=(8, 5, 3)).astype(np.float32)
    x[0, 0] = np.nan
    with h5py.File(path, "w") as file:
        file["X"] = x
        file["y"] = np.arange(8) % 2

    runner = CliRunner()
    for args in (
        ["schema", "--task", "classification"],
        ["validate", str(spec_path)],
        ["profile", str(spec_path)],
    ):
        result = runner.invoke(cli, ["compose", *args, "--json"])
        assert result.exit_code == 0, (result.output, result.exception)
    result = runner.invoke(
        cli,
        [
            "train",
            "--model-spec",
            str(spec_path),
            "--train_set",
            str(path),
            "--val_set",
            str(path),
            "--saving_path",
            str(tmp_path / "runs"),
            "--device",
            "cpu",
            "--epochs",
            "1",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    (checkpoint,) = (tmp_path / "runs").rglob("ComposedClassifier.pypots")
    model = load_composed(checkpoint, device="cpu")
    predictions = model.predict(str(path))
    np.testing.assert_array_equal(predictions["classification"], predictions["logits"].argmax(axis=1))
    np.testing.assert_allclose(predictions["classification_proba"].sum(axis=1), 1, atol=1e-6)
    with pytest.raises(ValueError, match="test_set.X"):
        model.predict({"X": x[:, :-1]})


def test_frozen_stage_excluded_from_training_and_profile():
    from pypots.compose import ComposedClassifier

    spec = _spec({"block": "transformer_encoder", "params": {"n_heads": 1, "dropout": 0.5}, "frozen": True})
    profile = derive_profile(spec)
    assert profile["frozen_stages"] == ["stage0"]
    assert profile["trainable_parameter_count"] == 8 < profile["parameter_count"]
    validation = validate_spec(spec, count_params=True)
    assert validation["stages"][0]["frozen"] and validation["trainable_parameter_count"] == 8

    model = ComposedClassifier(spec, epochs=1, batch_size=4, device="cpu", verbose=False)
    encoder, _, head = model.model.graph.stages
    model.model.train()
    assert head.training and not any(module.training for module in encoder.modules())
    before = {key: tensor.clone() for key, tensor in encoder.state_dict().items()}
    head_before = next(head.parameters()).detach().clone()
    optimized = [parameter for group in model.optimizer.torch_optimizer.param_groups for parameter in group["params"]]
    assert [id(parameter) for parameter in optimized] == [id(parameter) for parameter in head.parameters()]
    x = np.random.default_rng(7).normal(size=(8, 5, 3)).astype(np.float32)
    model.fit({"X": x, "y": np.arange(8) % 2})
    for key, value in encoder.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in encoder.parameters())
    assert not torch.equal(next(head.parameters()), head_before)

    spec["stages"][-1]["frozen"] = True
    with pytest.raises(ValueError, match="trainable stage"):
        validate_spec(spec)
    spec["stages"][-1]["frozen"] = 1
    with pytest.raises(ValueError, match="frozen must be a boolean"):
        validate_spec(spec)
