"""
Helpers shared by the imputers that fill with a feature-wise median.
"""

# License: BSD-3-Clause

import torch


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
    return (lower_values + upper_values) / 2
