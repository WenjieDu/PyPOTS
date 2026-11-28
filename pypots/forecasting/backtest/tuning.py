"""Validation-only Optuna search for forecasting candidates."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
from copy import deepcopy

from ...cli.tune import _create_pruner, _create_sampler, _suggest_param
from ...cli.utils import load_config


def search_options(path):
    """Read a portable mapping of Optuna parameter distributions."""
    from optuna.trial import FixedTrial

    space = load_config(path)
    if not isinstance(space, dict) or not space or any(not isinstance(name, str) for name in space):
        raise ValueError("--search_space must map parameter names to Optuna distributions.")
    try:
        json.dumps(space, allow_nan=False)
    except (ValueError, TypeError) as error:
        raise ValueError("--search_space must contain finite JSON-compatible distributions.") from error
    for name, spec in space.items():
        try:
            kind = spec["type"]
            example = spec["choices"][0] if kind == "categorical" else spec["low"]
            _suggest_param(FixedTrial({name: example}), name, spec)
        except (IndexError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid --search_space distribution for {name}: {error}") from error
    return space


def default_space(config):
    model = config["model"]
    space = {"lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True}}
    for key in ("d_model", "d_ffn"):
        width = model.get(key)
        if isinstance(width, int) and width > 0:
            space[key] = {"type": "categorical", "choices": sorted({max(1, width // 2), width, 2 * width})}
    if "n_layers" in model:
        space["n_layers"] = {"type": "int", "low": 1, "high": 3}
    if "dropout" in model:
        space["dropout"] = {"type": "float", "low": 0.0, "high": 0.3}
    if model["name"] == "TimesNet":
        space["top_k"] = {"type": "int", "low": 1, "high": max(1, model["top_k"])}
    return space


def trial_config(trial, space, anchor):
    config = deepcopy(anchor)
    for key, distribution in space.items():
        value = _suggest_param(trial, key, distribution)
        if key == "lr":
            optimizer = config["training"].get("optimizer") or {}
            config["training"]["optimizer"] = dict(optimizer, lr=value)
        elif key in config["model"] and key not in ("name", "n_steps", "n_features", "n_pred_steps", "n_pred_features"):
            config["model"][key] = value
        else:
            raise ValueError(
                f"Cannot tune {key} for {anchor['model']['name']}. Use lr or a supported model hyperparameter."
            )
    return config


def study_for_seed(seed):
    import optuna

    return optuna.create_study(
        direction="minimize",
        sampler=_create_sampler("TPE", seed=seed, n_startup_trials=3),
        pruner=_create_pruner("NopPruner"),
    )


def replay_trial(trial, space, params):
    """Advance the seeded sampler through the distributions used by a saved trial."""
    sampled = {key: _suggest_param(trial, key, space[key]) for key in params}
    if sampled != params:
        raise ValueError("Saved trial parameters no longer reproduce. Use the original runtime or a new run.")
