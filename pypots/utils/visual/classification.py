"""Classification plots for time series."""

# License: BSD-3-Clause

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from ._axes import _panel_axes
from ._style import CATEGORICAL, INK, INK_MUTED, SURFACE, _colormap, _plot_style, _style_colorbar, _style_heatmap_axes


def plot_confusion_matrix(
    y_true,
    y_pred,
    *,
    labels=None,
    normalize: str | None = None,
    ax: Axes | None = None,
    style: str | None = "pypots",
) -> plt.Figure:
    """Plot true classes by row and predicted classes by column.

    Parameters
    ----------
    y_true :
        One true class label per sample.
    y_pred :
        Predicted labels or a PyPOTS ``predict()`` dictionary containing ``classification``.
    labels :
        Class order for both axes. Include each observed class once. Extra
        classes are allowed. By default, use the sorted union of both inputs.
    normalize :
        Show counts by default. Use ``"true"`` for row fractions, ``"pred"``
        for column fractions or ``"all"`` for fractions of all samples.
    ax :
        Existing axes for the heatmap. If omitted, create a figure.
    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        The confusion matrix and its colorbar.
    """
    from sklearn.metrics import confusion_matrix
    from sklearn.utils.multiclass import unique_labels

    if isinstance(y_pred, Mapping):
        if "classification" not in y_pred:
            raise ValueError("The prediction dictionary must contain 'classification' labels.")
        y_pred = y_pred["classification"]

    observed = unique_labels(y_true, y_pred)
    if not observed.size:
        raise ValueError("Provide at least one pair of class labels.")
    if labels is None:
        labels = observed
    else:
        labels = np.asarray(labels)
        if labels.ndim != 1 or len(set(labels)) != len(labels) or not set(observed).issubset(labels):
            raise ValueError("labels must contain each observed class once and have no duplicates.")

    matrix = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
    with _plot_style(style):
        fig, (ax,) = _panel_axes(1, 1, ax, layout="constrained")
        image = ax.imshow(
            matrix,
            interpolation="nearest",
            origin="upper",
            cmap=_colormap(style),
            vmin=0,
            vmax=1 if normalize else None,
        )
        _style_heatmap_axes(ax, style)
        ax.set_xticks(np.arange(len(labels)), labels=labels)
        ax.set_yticks(np.arange(len(labels)), labels=labels)
        ax.set(xlabel="Predicted label", ylabel="True label")
        unit = {
            None: "Count",
            "true": "Fraction of true class",
            "pred": "Fraction of predicted class",
            "all": "Fraction",
        }
        colorbar = fig.colorbar(image, ax=ax, label=unit[normalize], shrink=0.9, aspect=30)
        if normalize is None:
            colorbar.ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        _style_colorbar(colorbar, style)
        if style == "pypots" and len(labels) <= 12:
            for (row, col), value in np.ndenumerate(matrix):
                color = SURFACE if image.norm(value) > 0.55 else INK
                ax.text(col, row, f"{value:.2f}" if normalize else str(value), ha="center", va="center", color=color)
        return fig


def _binary_scores(y_true, y_score, pos_label):
    from sklearn.utils.multiclass import unique_labels

    labels = unique_labels(y_true).tolist()
    if len(labels) != 2 or pos_label not in labels:
        raise ValueError("y_true must contain exactly two classes including pos_label.")
    if isinstance(y_score, Mapping):
        if "classification_proba" not in y_score:
            raise ValueError("The prediction dictionary must contain 'classification_proba' scores.")
        y_score = y_score["classification_proba"]
    scores = np.asarray(y_score)
    if scores.ndim == 1 or (scores.ndim == 2 and scores.shape[1] == 1):
        return scores.ravel()
    if scores.ndim != 2 or scores.shape[1] != 2:
        raise ValueError("Provide one score per sample or a two-column probability matrix.")
    if labels != [0, 1]:
        raise ValueError("For labels other than 0 and 1, pass a single vector of scores for pos_label.")
    return scores[:, int(pos_label)]


def plot_roc_curve(
    y_true,
    y_score,
    *,
    pos_label: int = 1,
    ax: Axes | None = None,
    style: str | None = "pypots",
) -> plt.Figure:
    """Plot the receiver operating characteristic of a binary classifier.

    Parameters
    ----------
    y_true :
        True labels with both classes present.
    y_score :
        Scores for the positive class, a two-column probability matrix or a
        PyPOTS ``predict()`` dictionary containing ``classification_proba``.
    pos_label :
        Positive class. For a matrix, the labels must be 0 and 1 and
        ``pos_label`` selects the probability column.
    ax :
        Existing axes for the curve. If omitted, create a figure.
    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        The ROC curve with its area and a dashed chance diagonal.
    """
    from ...nn.functional import calc_roc_auc

    scores = _binary_scores(y_true, y_score, pos_label)
    area, fpr, tpr, _ = calc_roc_auc(scores, np.asarray(y_true), pos_label)
    with _plot_style(style):
        fig, (ax,) = _panel_axes(1, 1, ax, layout="constrained")
        ax.plot(fpr, tpr, color=CATEGORICAL[0])
        ax.plot([0, 1], [0, 1], color=INK_MUTED, linestyle="--", linewidth=1.1, zorder=1)
        ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
        ax.set_title(f"ROC curve (AUC = {area:.3f})")
        return fig


def plot_precision_recall_curve(
    y_true,
    y_score,
    *,
    pos_label: int = 1,
    ax: Axes | None = None,
    style: str | None = "pypots",
) -> plt.Figure:
    """Plot precision against recall for a binary classifier.

    Parameters
    ----------
    y_true :
        True labels with both classes present.
    y_score :
        Scores for the positive class, a two-column probability matrix or a
        PyPOTS ``predict()`` dictionary containing ``classification_proba``.
    pos_label :
        Positive class. For a matrix, the labels must be 0 and 1 and
        ``pos_label`` selects the probability column.
    ax :
        Existing axes for the curve. If omitted, create a figure.
    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        The precision-recall curve with its trapezoidal area and a dashed
        line at the fraction of positive samples.
    """
    from ...nn.functional import calc_pr_auc

    scores = _binary_scores(y_true, y_score, pos_label)
    y_true = np.asarray(y_true)
    area, precision, recall, _ = calc_pr_auc(scores, y_true, pos_label)
    prevalence = np.mean(y_true == pos_label)
    with _plot_style(style):
        fig, (ax,) = _panel_axes(1, 1, ax, layout="constrained")
        ax.plot(recall, precision, color=CATEGORICAL[0])
        ax.plot([0, 1], [prevalence, prevalence], color=INK_MUTED, linestyle="--", linewidth=1.1, zorder=1)
        ax.set(xlabel="Recall", ylabel="Precision", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
        ax.set_title(f"Precision-recall curve (AUC = {area:.3f})")
        return fig
