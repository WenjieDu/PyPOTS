"""Dataset readers must not keep themselves alive after their last use."""

import gc
import weakref

import h5py
import numpy as np
import pytest
import torch

from pypots.data.dataset.base import BaseDataset


@pytest.mark.parametrize("from_file", [True, False])
def test_dataset_lifetime(tmp_path, from_file):
    values = np.ones((2, 4, 1), dtype=np.float32)
    path = tmp_path / "samples.h5"
    if from_file:
        with h5py.File(path, "w") as handle:
            handle["X"] = values

    # A cyclic collection between dropping the dataset and reopening the file
    # would hide a self-reference. Keep normal reference counting active.
    enabled = gc.isenabled()
    gc.disable()
    try:
        dataset = BaseDataset(str(path) if from_file else {"X": values}, False, False, False)
        reference = weakref.ref(dataset)
        torch.testing.assert_close(dataset.fetch_data(0)[1], dataset[0][1])
        del dataset
        if from_file:
            with h5py.File(path, "a") as handle:
                del handle["X"]
        assert reference() is None
    finally:
        if enabled:
            gc.enable()
