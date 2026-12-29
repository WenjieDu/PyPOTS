"""HDF5 datasets must work in DataLoader workers under every start method."""

# License: BSD-3-Clause

import multiprocessing

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from pypots.data.dataset.base import BaseDataset
from pypots.data.saving import save_dict_into_h5


@pytest.mark.parametrize("start_method", multiprocessing.get_all_start_methods())
def test_workers_read_h5_file(tmp_path, start_method):
    X_ori = np.arange(24, dtype=np.float32).reshape(4, 3, 2)
    X = X_ori.copy()
    X[:, 1, 0] = np.nan
    path = str(tmp_path / "samples.h5")
    save_dict_into_h5({"X": X, "X_ori": X_ori, "y": np.arange(4)}, path)

    dataset = BaseDataset(path, return_X_ori=True, return_X_pred=False, return_y=True)
    expected = list(DataLoader(dataset, batch_size=2))
    loader = DataLoader(dataset, batch_size=2, num_workers=2, multiprocessing_context=start_method)
    batches = list(loader)
    assert len(batches) == len(expected) == 2
    for batch, reference in zip(batches, expected):
        for value, target in zip(batch, reference, strict=True):
            torch.testing.assert_close(value, target)
    # The parent keeps its own open file.
    assert dataset.file_handle
