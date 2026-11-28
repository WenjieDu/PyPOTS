"""CRLI saved-center inference, including fresh model load without fitting."""

import numpy as np
import pytest
import torch
from sklearn.cluster import KMeans

from pypots.clustering import CRLI


def test_crli_saved_training_centers_and_legacy_default(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    params = {
        "n_steps": 8,
        "n_features": 2,
        "n_clusters": 3,
        "n_generator_layers": 1,
        "rnn_hidden_size": 8,
        "decoder_fcn_output_dims": [4],
        "epochs": 2,
        "batch_size": 8,
        "device": "cpu",
        "verbose": False,
    }
    model = CRLI(**params)
    data = {"X": np.random.RandomState(2024).normal(size=(12, 8, 2)).astype(np.float32)}
    legacy = model.predict(data, return_latent_vars=True)
    centers = model.model.kmeans.cluster_centers_.copy()
    fixed = model.predict(data, return_latent_vars=True, cluster_centers=centers)
    np.testing.assert_equal(fixed["clustering"], legacy["clustering"])
    checkpoint = str(tmp_path / "model.pypots")
    model.save(checkpoint)
    loaded = CRLI(**params)
    loaded.load(checkpoint)
    monkeypatch.setattr(KMeans, "fit", lambda *a, **k: pytest.fail("Saved-center inference called fit"))
    one = loaded.predict({"X": data["X"][:1]}, return_latent_vars=True, cluster_centers=centers.tolist())
    np.testing.assert_allclose(
        one["latent_vars"]["clustering_latent"], fixed["latent_vars"]["clustering_latent"][:1], rtol=1e-6, atol=1e-6
    )
    np.testing.assert_equal(one["clustering"], fixed["clustering"][:1])
    for invalid in (centers[:2], centers[:, :2], np.full_like(centers, np.nan)):
        with pytest.raises(ValueError, match="cluster_centers"):
            loaded.predict(data, cluster_centers=invalid)
