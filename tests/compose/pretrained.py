"""Check pretrained TS2Vec integration using a small locally fitted model."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json

import h5py
import numpy as np
import pytest
import torch
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.compose import ComposedClassifier, derive_profile, load_composed, validate_spec
from pypots.representation import TS2Vec


def _classifier_spec(path, *, frozen=True):
    return {
        "spec_version": 1,
        "task": "classification",
        "dims": {"T": 5, "F": 3, "N_CLASSES": 2},
        "stages": [
            {
                "block": "ts2vec_masked_encoder",
                "params": {"n_pred_features": 4, "d_hidden": 5, "n_layers": 1},
                "pretrained": str(path),
                "frozen": frozen,
            },
            {"block": "temporal_pool"},
            {"block": "classification_head"},
        ],
    }


def test_pretrained_encoder_and_portable_checkpoint(tmp_path):
    x = np.random.default_rng(16).normal(size=(8, 5, 3)).astype(np.float32)
    x[0, 0, 1] = np.nan
    y = np.arange(8) % 2
    source = TS2Vec(5, 3, 4, 5, 1, batch_size=8, epochs=1, device="cpu", verbose=False)
    source.fit({"X": x})
    source_path = tmp_path / "encoder.pypots"
    source.save(source_path)
    spec = _classifier_spec(source_path)
    assert validate_spec(spec)["stages"][0]["output_shape"] == ["B", 5, 4]
    assert derive_profile(spec)["capabilities"]["training"]["value"] == "pretrained_finetune"

    for frozen in (True, False):
        model = ComposedClassifier(_classifier_spec(source_path, frozen=frozen), epochs=1, device="cpu", verbose=False)
        block = model.model.graph.stages[0]
        with torch.no_grad():
            observed = block.eval()(torch.from_numpy(np.nan_to_num(x)), torch.from_numpy(~np.isnan(x))).numpy()
        np.testing.assert_allclose(observed, source.represent({"X": x}), atol=1e-6)
        assert all(parameter.requires_grad != frozen for parameter in block.parameters())

    model = ComposedClassifier(spec, epochs=1, device="cpu", verbose=False)
    model.fit({"X": x, "y": y})
    checkpoint = tmp_path / "classifier.pypots"
    model.save(checkpoint)
    source_path.unlink()
    restored = load_composed(checkpoint, device="cpu", verbose=False)
    expected = model.predict({"X": x})["logits"]
    np.testing.assert_array_equal(restored.predict({"X": x})["logits"], expected)
    assert restored.spec == spec and derive_profile(spec)["trainable_parameter_count"] == 10

    spec_path = tmp_path / "classifier.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    data_path = tmp_path / "data.h5"
    with h5py.File(data_path, "w") as file:
        file["X"] = x
    output = tmp_path / "out.h5"
    result = CliRunner().invoke(
        cli,
        [
            "predict",
            "--model-spec",
            str(spec_path),
            "--model_path",
            str(checkpoint),
            "--test_set",
            str(data_path),
            "--output",
            str(output),
            "--device",
            "cpu",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    with h5py.File(output, "r") as file:
        np.testing.assert_array_equal(file["logits"][:], expected)


def test_pretrained_encoder_rejects_unsupported_source(tmp_path):
    path = tmp_path / "unsupported.pypots"
    from pypots.imputation import SAITS

    SAITS(5, 3, 1, 4, 1, 4, 4, 8, device="cpu", verbose=False).save(str(path))
    spec = _classifier_spec(path)
    with pytest.raises(ValueError, match="Save a TS2Vec"):
        ComposedClassifier(spec, device="cpu", verbose=False)
    TS2Vec(5, 2, 4, 5, 1, device="cpu", verbose=False).save(str(path), overwrite=True)
    with pytest.raises(ValueError, match="n_features"):
        ComposedClassifier(spec, device="cpu", verbose=False)
    spec["stages"][-1]["pretrained"] = str(path)
    with pytest.raises(ValueError, match="only supported for ts2vec_masked_encoder"):
        validate_spec(spec)


def test_frozen_ts2vec_head_matches_linear_probe(tmp_path):
    from sklearn.metrics import balanced_accuracy_score

    from pypots.optim import Adam
    from pypots.utils.probe import fit_linear_probe
    from pypots.utils.random import set_random_seed

    set_random_seed(80)
    rng = np.random.default_rng(80)

    def samples(n):
        labels = rng.permutation(np.arange(n) % 2)
        x = rng.normal(0, 0.18, size=(n, 5, 3)).astype(np.float32)
        x[:, :, 0] += (2 * labels - 1)[:, None]
        x[::5, -1, 2] = np.nan
        return {"X": x, "y": labels}

    train, validation = samples(48), samples(24)
    encoder = TS2Vec(5, 3, 4, 5, 1, batch_size=16, epochs=2, device="cpu", verbose=False)
    encoder.fit({"X": train["X"]})
    checkpoint = tmp_path / "probe-encoder.pypots"
    encoder.save(checkpoint)
    model = ComposedClassifier(
        _classifier_spec(checkpoint), optimizer=Adam(lr=0.03), epochs=20, batch_size=16, device="cpu", verbose=False
    )
    model.fit(train, validation)
    train_embeddings = encoder.represent(train).mean(axis=1)
    val_embeddings = encoder.represent(validation).mean(axis=1)
    with pytest.warns(UserWarning, match="grid boundary"):
        _, probe = fit_linear_probe(
            train_embeddings,
            train["y"],
            val_embeddings,
            validation["y"],
            C_grid=[0.1],
            metric="balanced_accuracy",
        )
    score = balanced_accuracy_score(validation["y"], model.classify(validation))
    assert min(score, probe.holdout_score) >= 0.9
    # Adam on raw embeddings and L2 logistic regression on standardized ones can differ on border cases.
    assert abs(score - probe.holdout_score) <= 0.1, (score, probe.holdout_score)
