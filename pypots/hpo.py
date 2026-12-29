"""Hyperparameter optimization for PyPOTS models."""

# License: BSD-3-Clause

import inspect
import math
import signal
from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Real
from os import PathLike, fspath
from threading import current_thread, main_thread
from time import monotonic
from typing import Any

from pypots.utils._model_registry import check_constructor, get_model_class, resolve_optimizer
from pypots.utils.refusals import invalid_config, refusal

# Mapping from config sampler names to Optuna sampler classes
_SAMPLER_MAPPING = {
    "TPE": "TPESampler",
    "Random": "RandomSampler",
    "CmaEs": "CmaEsSampler",
    "Grid": "GridSampler",
}

# Mapping from config pruner names to Optuna pruner classes
_PRUNER_MAPPING = {
    "MedianPruner": "MedianPruner",
    "PercentilePruner": "PercentilePruner",
    "HyperbandPruner": "HyperbandPruner",
    "NopPruner": "NopPruner",
}

# GAN models use G_optimizer and D_optimizer instead of a single optimizer
_GAN_OPTIMIZER_PARAMS = {"G_optimizer", "D_optimizer"}


def _suggest_param(trial, name: str, param_cfg: dict):
    """Use ``trial.suggest_*()`` to sample a hyperparameter value.

    Parameters
    ----------
    trial :
        An Optuna trial object.
    name : str
        The parameter name.
    param_cfg : dict
        The search space configuration for this parameter, containing at least ``type``.

    Returns
    -------
    value :
        The sampled value.
    """
    sp_type = param_cfg["type"]
    if sp_type == "int":
        kwargs = {"name": name, "low": param_cfg["low"], "high": param_cfg["high"]}
        if "step" in param_cfg:
            kwargs["step"] = param_cfg["step"]
        if param_cfg.get("log", False):
            kwargs["log"] = True
        return trial.suggest_int(**kwargs)
    elif sp_type == "float":
        kwargs = {"name": name, "low": param_cfg["low"], "high": param_cfg["high"]}
        if "step" in param_cfg:
            kwargs["step"] = param_cfg["step"]
        if param_cfg.get("log", False):
            kwargs["log"] = True
        return trial.suggest_float(**kwargs)
    elif sp_type == "categorical":
        return trial.suggest_categorical(name, param_cfg["choices"])
    else:
        raise ValueError(
            f"Unsupported search space type '{sp_type}' for parameter '{name}'. "
            f"Supported types: int, float, categorical"
        )


def _create_sampler(sampler_name: str, search_space: dict | None = None, **sampler_options):
    """Create an Optuna sampler instance from its config name.

    Parameters
    ----------
    sampler_name : str
        Sampler name as specified in the config file (e.g. "TPE", "Random").
    search_space : dict, optional
        Required for GridSampler — maps parameter names to lists of candidate values.
    **sampler_options : dict
        Optional sampler constructor parameters, for example ``seed``.

    Returns
    -------
    sampler :
        An Optuna sampler instance.
    """
    import optuna

    if sampler_name not in _SAMPLER_MAPPING:
        raise invalid_config(
            "tuner.sampler", f"Unknown sampler '{sampler_name}'. Supported samplers: {list(_SAMPLER_MAPPING)}"
        )
    cls_name = _SAMPLER_MAPPING[sampler_name]
    sampler_cls = getattr(optuna.samplers, cls_name)
    if sampler_name == "Grid":
        assert search_space is not None, "GridSampler requires the full search_space"
        # GridSampler needs a dict of {param: [values]}
        grid = {}
        for pname, pcfg in search_space.items():
            if pcfg["type"] == "categorical":
                grid[pname] = pcfg["choices"]
            else:
                raise ValueError(
                    f"GridSampler only supports categorical search spaces, "
                    f"but parameter '{pname}' has type '{pcfg['type']}'. "
                    f"Set search_space.{pname}.type to categorical with choices, or set tuner.sampler to TPE."
                )
        return sampler_cls(grid, **sampler_options)
    return sampler_cls(**sampler_options)


def _create_pruner(pruner: str | dict):
    """Create a supported Optuna pruner from its name or a configuration dictionary."""
    import optuna

    kwargs = dict(pruner) if isinstance(pruner, dict) else {"name": pruner}
    name = kwargs.pop("name", None)
    if not isinstance(name, str) or name not in _PRUNER_MAPPING:
        raise invalid_config("tuner.pruner", f"Unknown pruner '{name}'. Supported pruners: {list(_PRUNER_MAPPING)}")
    if name == "PercentilePruner":
        percentile = kwargs.get("percentile")
        if isinstance(percentile, bool) or not isinstance(percentile, Real) or not 0 <= percentile <= 100:
            raise invalid_config(
                "tuner.pruner",
                "PercentilePruner requires a numeric percentile from 0 to 100, "
                'e.g. {"name": "PercentilePruner", "percentile": 25.0}.',
            )
    try:
        return getattr(optuna.pruners, _PRUNER_MAPPING[name])(**kwargs)
    except (TypeError, ValueError) as error:
        raise invalid_config("tuner.pruner", f"{name}: {error}") from error


@dataclass
class HPOTrial:
    """One trial's number, status, metric, sampled parameters and duration in seconds."""

    number: int
    status: str
    metric: float | None
    params: dict[str, Any]
    duration: float | None


@dataclass
class HPOResult:
    """Hyperparameter optimization outcome and its Optuna study.

    Best fields are None when no trial completes. The summary fields describe
    the run at return time, even if the study is later extended.

    The live Optuna study is available as ``result.study``. It is excluded
    from ``dataclasses.asdict()`` and pickle. After unpickling, ``study`` is None.
    """

    best_trial_number: int | None
    best_params: dict[str, Any] | None
    best_metric: float | None
    trials: list[HPOTrial]
    model: Any | None
    timed_out: bool

    # Keep the live study outside the dataclass fields.
    study = None

    def __getstate__(self):
        return {key: value for key, value in vars(self).items() if key != "study"}


class _BudgetExpired(BaseException):
    # A model's training loop can catch Exception and continue from a checkpoint.
    pass


def _expire_budget(signum, frame):
    raise _BudgetExpired


@contextmanager
def _within_budget(deadline):
    if deadline is None:
        yield
        return
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise _BudgetExpired

    # shortcut: native operations may delay Python signals, use process isolation if hard native cancellation is needed
    if (
        hasattr(signal, "setitimer")
        and current_thread() is main_thread()
        and signal.getsignal(signal.SIGALRM) == signal.SIG_DFL
        and signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    ):
        previous_handler = signal.signal(signal.SIGALRM, _expire_budget)
        try:
            signal.setitimer(signal.ITIMER_REAL, remaining)
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
    else:
        yield
    if monotonic() >= deadline:
        raise _BudgetExpired


def _load_optuna():
    try:
        import optuna
    except ImportError as exc:
        raise ImportError("HPO requires Optuna. Install it with `pip install optuna`.") from exc
    return optuna


def optimize(
    model: str | type,
    *,
    task: str,
    train_set: dict | str | PathLike,
    val_set: dict | str | PathLike,
    search_space: dict | None = None,
    n_trials: int = 50,
    timeout: float | None = None,
    sampler: str = "TPE",
    pruner: str | dict | None = None,
    fixed_params: dict | None = None,
    device: str | None = "cpu",
    max_epochs: int | None = None,
    refit: bool = False,
    direction: str = "minimize",
    seed: int | None = None,
    optimizer_config: dict | None = None,
    _optuna_timeout: float | None = None,
) -> HPOResult:
    """Optimize hyperparameters for a model's validation metric on in-memory or HDF5 data.

    Parameters
    ----------
    model : str or type
        Model name from the task package, or a class whose fitted instance exposes ``best_loss``.
    task : str
        PyPOTS task used to resolve model names.
    train_set, val_set : dict or path-like
        Training and validation inputs in the formats accepted by the model's ``fit`` method.
    search_space : dict
        Required non-empty mapping of constructor parameters (or optimizer
        ``lr``) to ``int``, ``float``, or ``categorical`` distributions.
        See :ref:`hyperparameter-tuning` for examples.
    n_trials : int, default=50
        Maximum number of trials.
    timeout : float, optional
        Total wall-clock budget in seconds, including refit. On the POSIX
        main thread with an available interval timer, active Python training
        is interrupted. Elsewhere, the deadline is checked between fits
        and the remaining budget is passed to models supporting a training
        time limit. Model imports and native calls can delay deadline checks.
    sampler : str, default="TPE"
        TPE, Random, CmaEs, or Grid. Grid requires categorical distributions.
    pruner : str or dict, optional
        A supported pruner name (MedianPruner, HyperbandPruner or NopPruner)
        or a dictionary with ``name`` and Optuna constructor arguments.
        PercentilePruner requires an explicit percentile in [0, 100], e.g.
        ``{"name": "PercentilePruner", "percentile": 25.0}``. None uses Optuna's default.
    fixed_params : dict, optional
        Model constructor parameters. Sampled parameters override these.
        Set the model's ``training_time_limit`` to cap each fit in seconds.
        Where supported, the model limit is also capped by the remaining
        total budget.
    device : str, optional
        Device passed to the model. None leaves the constructor or fixed setting in effect.
    max_epochs : int, optional
        Cap on the model's ``epochs`` for each trial and refit.
    refit : bool, default=False
        Fit a fresh best model on the same train and validation inputs if time allows.
    direction : str, default="minimize"
        Optuna direction for the model's validation metric.
    seed : int, optional
        Seed the sampler and reset the model training seed for each fit, so that a
        repeated search samples the same hyperparameters if the metrics are the same.
    optimizer_config : dict, optional
        Optimizer settings, with an optional ``name`` (default Adam).
        A sampled ``lr`` uses the named optimizer with only that learning rate.

    Returns
    -------
    HPOResult
        Best sampled parameters and validation metric, trial table, optional
        refitted model, whether the time budget was reached, and the Optuna
        study with the original search distributions.
    """
    started = monotonic()
    if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
        raise ValueError("timeout must be a finite, non-negative number of seconds")
    if not search_space:
        raise refusal(
            AssertionError(
                "A non-empty 'search_space' is required. "
                "See https://docs.pypots.com/en/latest/hyperparameter_tuning.html for ranges and examples."
            ),
            "CONFIGURATION_INVALID",
            variant="correct",
            details={"field": "search_space", "check": "required"},
        )
    deadline = None if timeout is None else started + timeout
    optuna = _load_optuna()

    from pypots.base import BaseNNModel
    from pypots.utils.logging import logger

    model_name = model if isinstance(model, str) else model.__name__
    logger.info(f"Validating model: task='{task}', model='{model_name}'")
    model_class = get_model_class(task, model_name) if isinstance(model, str) else model
    constructor_params = inspect.signature(model_class).parameters
    invalid_params = search_space.keys() - {"lr"} - constructor_params.keys()
    if invalid_params:
        raise ValueError(
            f"Search space contains parameters not accepted by {model_name}.__init__(): "
            f"{sorted(invalid_params)}. "
            f"Remove those keys from search_space or use supported parameters: {sorted(constructor_params)}"
        )
    logger.info(f"Search space parameters validated: {sorted(search_space)}")

    if train_set is None:
        raise invalid_config("data.train_set", "Specify data.train_set in the config file.")
    if val_set is None:
        raise invalid_config("data.val_set", "Specify data.val_set in the config file.")
    train_set = fspath(train_set) if isinstance(train_set, PathLike) else train_set
    val_set = fspath(val_set) if isinstance(val_set, PathLike) else val_set

    if max_epochs is not None:
        if type(max_epochs) is not int or max_epochs < 1:
            raise refusal(
                ValueError("max_epochs must be a positive integer"),
                "TRAINING_DECLARATION_INVALID",
                variant="correct",
                details={"field": "max_epochs", "check": "positive_integer", "minimum": 1},
            )
        if "epochs" not in constructor_params:
            raise ValueError(f"{model_name} does not expose an epochs parameter")

    if seed is not None:
        from pypots.utils.random import set_random_seed

        set_random_seed(seed)
        logger.info(f"Random seed set to {seed}")

    study_kwargs = {"direction": direction, "sampler": _create_sampler(sampler, search_space, seed=seed)}
    if pruner is not None:
        study_kwargs["pruner"] = _create_pruner(pruner)
    study = optuna.create_study(**study_kwargs)
    logger.info(
        f"Created Optuna study (sampler={sampler}, direction={direction}, "
        f"pruner={pruner or 'None'}, n_trials={n_trials})"
    )

    fixed = dict(fixed_params or {})
    if device is not None:
        fixed["device"] = device
    accepted_params = inspect.signature(model_class.__init__).parameters
    has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in accepted_params.values())
    neural_model = isinstance(model_class, type) and issubclass(model_class, BaseNNModel)
    optimizer_names = (
        sorted(_GAN_OPTIMIZER_PARAMS) if _GAN_OPTIMIZER_PARAMS & constructor_params.keys() else ["optimizer"]
    )

    def fit(params=None, trial=None):
        with _within_budget(deadline):
            if seed is not None:
                set_random_seed(seed)
            if trial is not None:
                params = {name: _suggest_param(trial, name, cfg) for name, cfg in search_space.items()}
            kwargs = {**fixed, **{name: value for name, value in params.items() if name != "lr"}}
            sampled_lr = params.get("lr")
            if sampled_lr is not None or optimizer_config is not None:
                opt_class, opt_kwargs = resolve_optimizer({} if optimizer_config is None else optimizer_config)
                if sampled_lr is not None:
                    opt_kwargs = {"lr": sampled_lr}
                kwargs.update({name: opt_class(**opt_kwargs) for name in optimizer_names})
            if max_epochs is not None:
                epochs = kwargs.get("epochs", constructor_params["epochs"].default)
                kwargs["epochs"] = max_epochs if epochs in (None, inspect.Parameter.empty) else min(epochs, max_epochs)
            if trial is not None and ("optuna_trial" in accepted_params or has_var_keyword and not neural_model):
                kwargs["optuna_trial"] = trial
            if deadline is not None and "training_time_limit" in constructor_params:
                current_limit = kwargs.get("training_time_limit")
                remaining = max(1, math.floor(deadline - monotonic()))
                kwargs["training_time_limit"] = remaining if current_limit is None else min(current_limit, remaining)
            if not has_var_keyword:
                skipped = kwargs.keys() - accepted_params.keys()
                if skipped and trial is not None:
                    logger.debug(f"Trial {trial.number}: skipping params not accepted by {model_name}: {skipped}")
                kwargs = {k: v for k, v in kwargs.items() if k in accepted_params}

            if isinstance(model, str):
                check_constructor(model_class, kwargs)
            instance = model_class(**kwargs)
            if trial is not None and neural_model:
                instance.optuna_trial = trial
            instance.fit(train_set=train_set, val_set=val_set)
            return instance

    def objective(trial):
        try:
            return fit(trial=trial).best_loss
        except _BudgetExpired:
            study.stop()
            raise optuna.TrialPruned("HPO time budget exhausted.") from None

    logger.info(f"Starting Optuna optimization ({n_trials} trials)...")
    remaining = _optuna_timeout if deadline is None else max(0, deadline - monotonic())
    study.optimize(objective, n_trials=n_trials, timeout=remaining)
    trials = [
        HPOTrial(
            t.number, t.state.name, t.value, t.params, t.duration.total_seconds() if t.duration is not None else None
        )
        for t in study.trials
    ]
    best = study.best_trial if any(t.status == "COMPLETE" for t in trials) else None
    best_model = None
    if refit and best is not None:
        try:
            best_model = fit(best.params)
        except _BudgetExpired:
            pass

    result = HPOResult(
        best_trial_number=best.number if best is not None else None,
        best_params=best.params if best is not None else None,
        best_metric=best.value if best is not None else None,
        trials=trials,
        model=best_model,
        timed_out=deadline is not None and monotonic() >= deadline,
    )
    result.study = study
    return result
