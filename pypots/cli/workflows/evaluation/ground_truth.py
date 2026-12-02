"""Load the ground-truth arrays and their bound metadata."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause


def load_imputation_ground_truth(path):
    """Load HDF5 scoring arrays and their validated metadata."""
    from ....data.saving.h5 import load_bound_h5

    return load_bound_h5(path)
