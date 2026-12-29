"""Native TS2Vec explicit inference survives a fresh weight load."""

import numpy as np
import torch

from pypots.representation import TS2Vec


def test_ts2vec_explicit_per_time_inference_save_load(tmp_path):
    torch.set_num_threads(1)
    params = {
        "n_steps": 16,
        "n_features": 2,
        "n_output_dims": 8,
        "d_hidden": 8,
        "n_layers": 1,
        "epochs": 2,
        "batch_size": 8,
        "device": "cpu",
        "verbose": False,
    }
    model = TS2Vec(**params)
    data = {"X": np.random.RandomState(2024).normal(size=(2, 16, 2)).astype(np.float32)}
    data["X"][0, -4:] = np.nan
    kwargs = {
        "mask": "all_true",
        "encoding_window": None,
        "causal": False,
        "sliding_length": None,
        "sliding_padding": 0,
    }
    expected = model.predict(data, **kwargs)["representation"]
    assert expected.shape == (2, 16, 8) and np.isfinite(expected).all()
    path = str(tmp_path / "model.pypots")
    model.save(path)
    loaded = TS2Vec(**params)
    loaded.load(path)
    np.testing.assert_allclose(loaded.predict(data, **kwargs)["representation"], expected, rtol=1e-6, atol=1e-6)
