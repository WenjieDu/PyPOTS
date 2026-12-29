"""GRU-D's HDF5 loader must keep the time and feature axes of the LOCF values."""

# License: BSD-3-Clause

import numpy as np
import pytest
import torch

from pypots.classification.grud.data import DatasetForGRUD as ClassificationDataset
from pypots.data.saving import save_dict_into_h5
from pypots.imputation.grud.data import DatasetForGRUD as ImputationDataset


@pytest.mark.parametrize(
    "dataset, kwargs",
    [
        pytest.param(ClassificationDataset, {"return_y": False}, id="classification"),
        pytest.param(ImputationDataset, {"return_X_ori": False}, id="imputation"),
    ],
)
@pytest.mark.parametrize("n_steps, n_features", [(3, 1), (1, 3), (1, 1)])
def test_grud_hdf5_locf_shape(tmp_path, dataset, kwargs, n_steps, n_features):
    X = np.arange(1, n_steps * n_features + 1, dtype=np.float32).reshape(1, n_steps, n_features)
    expected = torch.from_numpy(X[0].copy())
    if n_steps > 1:
        X[0, 1, 0] = np.nan
        expected[1, 0] = expected[0, 0]
    path = str(tmp_path / "samples.h5")
    save_dict_into_h5({"X": X}, path)

    filled_locf = dataset(path, **kwargs)[0][2]
    torch.testing.assert_close(filled_locf, expected)
