"""CSDI must build the same training samples from arrays and from HDF5 files."""

# License: BSD-3-Clause

import numpy as np
import pytest
import torch

from pypots.data.saving import save_dict_into_h5
from pypots.imputation.csdi.data import DatasetForCSDI


@pytest.mark.parametrize("given_pattern", [True, False])
@pytest.mark.parametrize("target_strategy", ["random", "hist", "mix"])
def test_training_samples_match(tmp_path, target_strategy, given_pattern):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(6, 8, 3)).astype(np.float32)
    X[rng.random(X.shape) < 0.2] = np.nan
    data = {"X": X}
    if given_pattern:
        data["for_pattern_mask"] = (rng.random(X.shape) < 0.5).astype(np.float32)
    path = str(tmp_path / "samples.h5")
    save_dict_into_h5(data, path)

    from_array = DatasetForCSDI(data, target_strategy, return_X_ori=False)
    from_file = DatasetForCSDI(path, target_strategy, return_X_ori=False)
    for idx in range(len(X)):
        samples = []
        for dataset in (from_array, from_file):
            np.random.seed(idx)
            torch.manual_seed(idx)
            samples.append(dataset[idx])
        for value, target in zip(*samples, strict=True):
            torch.testing.assert_close(value, target)
        if target_strategy == "hist" and given_pattern:
            expected = ~np.isnan(X[idx]) * data["for_pattern_mask"][idx]
            np.testing.assert_array_equal(samples[1][3].numpy(), expected)
