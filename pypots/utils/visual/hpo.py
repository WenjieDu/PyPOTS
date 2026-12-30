"""Plots for single-objective hyperparameter optimization."""

# License: BSD-3-Clause

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from ._axes import _figure_legend, _panel_axes
from ._style import INK, SEMANTIC_COLORS, _plot_style


def _study_and_trials(result):
    from pypots.hpo import HPOResult, _load_optuna

    optuna = _load_optuna()
    study = result.study if isinstance(result, HPOResult) else result
    if not isinstance(study, optuna.study.Study):
        raise TypeError("Provide an HPOResult with a study or an Optuna Study.")
    if len(study.directions) != 1:
        raise ValueError("Provide a single-objective study.")
    complete = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    trials = [t for t in complete if t.value is not None and np.isfinite(t.value)]
    if not trials:
        raise ValueError("At least one completed trial with a finite objective value is required.")
    return study, trials


def plot_hpo_history(result, *, ax: Axes | None = None, style: str | None = "pypots") -> plt.Figure:
    """Show trial values and the best finite value so far in trial-number order.

    Parameters
    ----------
    result :
        The result of ``pypots.hpo.optimize()`` or a single-objective Optuna
        study. Only completed trials with finite values are plotted.
    ax :
        Existing axes for the history. If omitted, create a figure.
    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        Trial values and the running minimum or maximum, following the study direction.
    """
    study, trials = _study_and_trials(result)
    numbers = [t.number for t in trials]
    values = [t.value for t in trials]
    best = np.minimum if study.direction.name == "MINIMIZE" else np.maximum
    with _plot_style(style):
        fig, (ax,) = _panel_axes(1, 1, ax, layout="constrained")
        ax.scatter(numbers, values, color=SEMANTIC_COLORS["bar"], label="Trial value", zorder=3)
        ax.step(numbers, best.accumulate(values), where="post", color=INK, label="Best finite value so far")
        ax.set(xlabel="Trial number", ylabel="Objective value")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        _figure_legend(fig)
        return fig


def plot_hpo_param_importances(
    result, *, seed: int = 0, ax: Axes | None = None, style: str | None = "pypots"
) -> plt.Figure:
    """Plot normalized parameter importances estimated by Optuna's fANOVA.

    Parameters
    ----------
    result :
        The result of ``pypots.hpo.optimize()`` or a single-objective Optuna
        study. Only completed trials with finite objective values are used.
        They must have at least two distinct values and at least one shared
        parameter that varies across trials.
    seed :
        Random seed for the evaluator's forest.
    ax :
        Existing axes for the bars. If omitted, create a figure.
    style :
        Use the "pypots" style or pass None to inherit the current Matplotlib settings.

    Returns
    -------
    Figure
        Horizontal bars with the most important parameter at the top.
    """
    study, trials = _study_and_trials(result)
    if len({t.value for t in trials}) < 2:
        raise ValueError("Parameter importance requires at least two distinct finite objective values.")
    shared = set.intersection(*(set(t.params) for t in trials))
    if not any(len({t.params[name] for t in trials}) > 1 for name in shared):
        raise ValueError("Parameter importance requires a shared parameter with multiple sampled values.")

    from optuna import create_study
    from optuna.importance import FanovaImportanceEvaluator, get_param_importances

    # Optuna infers shared parameters before filtering out infinite values.
    finite_study = create_study(direction=study.direction)
    finite_study.add_trials(trials)
    importances = get_param_importances(finite_study, evaluator=FanovaImportanceEvaluator(seed=seed))
    if not importances:
        raise ValueError("No shared parameters to evaluate across completed trials.")
    create_axes = ax is None
    with _plot_style(style):
        fig, (ax,) = _panel_axes(1, 1, ax, layout="constrained")
        names = list(reversed(importances))
        ax.barh(names, [importances[name] for name in names], color=SEMANTIC_COLORS["bar"])
        ax.set(xlabel="Parameter importance", xlim=(0, 1))
        if style == "pypots" and create_axes:
            ax.grid(False, axis="y")
            ax.grid(True, axis="x")
            ax.set_axisbelow(True)
        return fig
