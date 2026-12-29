"""
Helpers shared by the imputers that fill with a feature-wise median.
"""

# License: BSD-3-Clause

import numpy as np
import torch


def nanmedian_numpy(X: np.ndarray) -> np.ndarray:
    """Column-wise median ignoring NaNs, with a wider intermediate for float16."""
    # NumPy can add the two middle values in float16 for short columns.
    if X.dtype == np.float16:
        return np.nanmedian(X.astype(np.float32), axis=0).astype(X.dtype)
    return np.nanmedian(X, axis=0)


def nanmedian_torch(X: torch.Tensor) -> torch.Tensor:
    """Column-wise median of a 2-D tensor that ignores NaN, like ``np.nanmedian(X, axis=0)``.

    ``torch.nanmedian`` returns the lower of the two middle values when the number of observed values is even,
    whereas numpy averages them. Columns without any observed value are returned as NaN.
    """
    n_rows = X.shape[0]
    sorted_X = torch.sort(X, dim=0).values  # NaNs are sorted to the end
    n_observed = (~torch.isnan(X)).sum(dim=0)
    lower = ((n_observed - 1) // 2).clamp(min=0)
    upper = (n_observed // 2).clamp(max=max(n_rows - 1, 0))
    lower_values = sorted_X.gather(0, lower.unsqueeze(0)).squeeze(0)
    upper_values = sorted_X.gather(0, upper.unsqueeze(0)).squeeze(0)
    if X.dtype == torch.float16:
        return ((lower_values.float() + upper_values.float()) / 2).to(X.dtype)
    return (lower_values + upper_values) / 2
