"""
Utilities for data visualization.
"""

# Created by Jun Wang <jwangfx@connect.ust.hk> and Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from ..logging import logger
from ._axes import _panel_axes
from ._style import SEMANTIC_COLORS, SURFACE, _plot_style


def plot_data(
    X: np.ndarray,
    X_ori: np.ndarray,
    X_imputed: np.ndarray,
    sample_idx: int | None = None,
    n_rows: int = 10,
    n_cols: int = 4,
    fig_size: list | None = None,
):
    """Plot the imputed values, the observed values, and the evaluated values of one multivariate timeseries.
    The observed values are marked with red 'x',  the evaluated values are marked with blue 'o',
    and the imputed values are marked with solid green line.

    Parameters
    ----------
    X :
        The observed values

    X_ori :
        The evaluated values

    X_imputed :
        The imputed values

    sample_idx :
        The index of the sample to be plotted.
        If None, a randomly-selected sample will be plotted for visualization.

    n_rows :
        The number of rows in the plot

    n_cols :
        The number of columns in the plot

    fig_size :
        The size of the figure
    """

    vals_shape = X.shape
    assert len(vals_shape) == 3, "vals_obs should be a 3D array of shape (n_samples, n_steps, n_features)"
    n_samples, n_steps, n_features = vals_shape

    if sample_idx is None:
        sample_idx = np.random.randint(low=0, high=n_samples)
        logger.warning(f"⚠️ No sample index is specified, a random sample {sample_idx} is selected for visualization.")

    if fig_size is None:
        fig_size = [24, 36]

    n_k = n_rows * n_cols
    K = np.min([n_features, n_k])
    L = n_steps
    # rc_context keeps the larger font inside this figure instead of changing the user's global settings
    with plt.rc_context({"font.size": 16}):
        _fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(fig_size[0], fig_size[1]), squeeze=False)

        for k in range(K):
            df = pd.DataFrame({"x": np.arange(0, L), "val": X_imputed[sample_idx, :, k]})
            df1 = pd.DataFrame({"x": np.arange(0, L), "val": X[sample_idx, :, k]})
            df2 = pd.DataFrame({"x": np.arange(0, L), "val": X_ori[sample_idx, :, k]})
            row = k // n_cols
            col = k % n_cols
            axes[row][col].plot(df1.x, df1.val, color="r", marker="x", linestyle="None")
            axes[row][col].plot(df2.x, df2.val, color="b", marker="o", linestyle="None")
            axes[row][col].plot(df.x, df.val, color="g", linestyle="solid")
            if col == 0:
                plt.setp(axes[row, 0], ylabel="value")
            # label the lowest plotted panel of each column, which is above the last row when it is partly empty
            if k + n_cols >= K:
                plt.setp(axes[row, col], xlabel="time")

    logger.info("Plotting finished. Please invoke matplotlib.pyplot.show() to display the plot.")


def plot_missingness(
    missing_mask: np.ndarray,
    min_step: int = 0,
    max_step: int | None = None,
    sample_idx: int | None = None,
    *,
    time: np.ndarray | None = None,
    axes=None,
    style: str | None = "pypots",
) -> plt.Figure:
    """Plot the missingness pattern of one multivariate timeseries. For each feature,
    the observed timestamp is marked with '|'. The distribution of sequence lengths is also plotted.
    Hereby, the sequence length is defined as the number of observed timestamps in one feature.

    Parameters
    ----------
    missing_mask :
        Observation mask of shape (steps, features) or (samples, steps, features).
        Use True or 1 for observed values and False or 0 for missing values.

    min_step :
        Lower bound of the observed-length histogram.

    max_step :
        Upper bound of the observed-length histogram. Defaults to the number of
        steps. This argument previously also rescaled the arrival times.

    sample_idx :
        The index of the sample to be plotted, if None, a randomly-selected sample will be plotted for visualization.

    time :
        Coordinates of the time steps. Defaults to the zero-based indices.

    axes :
        Two existing Matplotlib axes for the arrival times and histogram, in
        that order. If omitted, create a figure.

    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        The arrival-time and observed-length panels.
    """
    missing_mask = np.asarray(missing_mask)
    mask_shape = missing_mask.shape
    if not missing_mask.size:
        raise ValueError("missing_mask must be nonempty.")
    if not np.all((missing_mask == 0) | (missing_mask == 1)):
        raise ValueError("missing_mask must contain only 0 or 1.")
    if len(mask_shape) == 3:
        if sample_idx is None:
            sample_idx = np.random.randint(low=0, high=mask_shape[0])
            logger.warning(
                f"⚠️ No sample index is specified, a random sample {sample_idx} is selected for visualization."
            )
        mask_sample = missing_mask[sample_idx]
    elif len(mask_shape) == 2:
        mask_sample = missing_mask
    else:
        raise ValueError(
            f"missing_mask should be missing masks of multiple time series samples of "
            f"shape (n_samples, n_steps, n_features), "
            f"or of a single time series sample of shape (n_steps, n_features). "
            f"But got invalid shape of missing_mask: {mask_shape}."
        )

    n_steps = mask_sample.shape[0]
    steps = np.arange(n_steps) if time is None else np.asarray(time)
    if steps.shape != (n_steps,):
        raise ValueError("time must have one coordinate per step.")
    with _plot_style(style):
        fig, axes = _panel_axes(1, 2, axes, figsize=(12, 3.5), layout="constrained")
        for feature_idx, observed in enumerate(mask_sample.T):
            t = steps[observed == 1]
            axes[0].scatter(
                t, np.full(len(t), feature_idx), color=SEMANTIC_COLORS["observed"], marker="|", s=50, linewidths=1.0
            )
        axes[0].set_title("Observed time steps")
        axes[0].set_xlabel("Time")
        axes[0].set_ylabel("Feature")
        if time is None:
            axes[0].set_xlim(-1, n_steps)

        axes[1].set_title("Observed steps per feature")
        axes[1].hist(
            np.count_nonzero(mask_sample, axis=0),
            color=SEMANTIC_COLORS["bar"],
            edgecolor=SURFACE,
            linewidth=0.6,
            bins=n_steps,
            range=(min_step, n_steps if max_step is None else max_step),
        )
        axes[1].set_xlabel("Sequence length")
        axes[1].set_ylabel("Features")
        axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
        axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))

        logger.info("Plotting finished. Please invoke matplotlib.pyplot.show() to display the plot.")
        return fig
