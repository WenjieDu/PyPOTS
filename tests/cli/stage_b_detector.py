import numpy as np
import pytest
import torch

from pypots.anomaly_detection import TimeMixer


class ZeroReconstruction(torch.nn.Module):
    def forward(self, inputs, **kwargs):
        return {"reconstruction": torch.zeros_like(inputs["X"])}


def test_shared_detector_observed_scores_fixed_threshold_and_legacy_default(tmp_path):
    model = TimeMixer(
        n_steps=8,
        n_features=2,
        anomaly_rate=0.1,
        n_layers=1,
        d_model=8,
        d_ffn=16,
        top_k=2,
        downsampling_layers=1,
        epochs=2,
        batch_size=8,
        device="cpu",
        verbose=False,
    )
    checkpoint = str(tmp_path / "detector.pypots")
    model.save(checkpoint)
    loaded = TimeMixer(
        n_steps=8,
        n_features=2,
        anomaly_rate=0.1,
        n_layers=1,
        d_model=8,
        d_ffn=16,
        top_k=2,
        downsampling_layers=1,
        epochs=2,
        batch_size=8,
        device="cpu",
        verbose=False,
    )
    loaded.load(checkpoint)
    actual = loaded.predict({"X": np.ones((2, 8, 2))}, return_scores=True, threshold=2.0)
    assert loaded.train_set is None and np.isfinite(actual["anomaly_score"]).all()
    model.model = ZeroReconstruction()
    x = np.ones((2, 8, 2))
    x[0, 0] = [2, np.nan]
    x[0, 1] = np.nan
    valid = np.ones_like(x, dtype=bool)
    valid[0, 7] = False
    result = model.predict({"X": x, "valid_mask": valid}, return_scores=True, threshold=2.0)
    assert model.train_set is None
    assert result["anomaly_score"][0, 0] == 4 and np.isnan(result["anomaly_score"][0, 1])
    assert result["anomaly_detection"][0, 0] == 1 and result["anomaly_detection"][0, 7] == -1
    changed = model.predict({"X": x * 100, "valid_mask": valid}, return_scores=True, threshold=2.0)
    assert changed["threshold"] == result["threshold"] == 2.0
    scores = model.predict({"X": x}, return_scores=True)
    assert "anomaly_detection" not in scores
    with pytest.raises(ValueError, match="threshold"):
        model.predict({"X": x}, threshold=np.nan)
    model.train_set = {"X": np.ones((2, 8, 2))}
    legacy = model.predict({"X": x})
    assert set(legacy) == {"anomaly_detection"} and legacy["anomaly_detection"].shape == (16,)
