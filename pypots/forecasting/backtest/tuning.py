"""Validation-only Optuna search for forecasting candidates."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import shutil
from copy import deepcopy

from ai4ts.evaluation.receipts import artifact_hashes, read_json, write_json

from ...cli.workflows.configuration import load_config
from ...hpo import _create_pruner as create_pruner
from ...hpo import _create_sampler as create_sampler
from ...hpo import _suggest_param as suggest_parameter
from .artifacts import read_candidate
from .budget import _record_cost, _record_error
from .configuration import _merge_options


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
            suggest_parameter(FixedTrial({name: example}), name, spec)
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
    options = {}
    for key, distribution in space.items():
        value = suggest_parameter(trial, key, distribution)
        if key == "lr":
            optimizer = config["training"].get("optimizer") or {}
            config["training"]["optimizer"] = dict(optimizer, lr=value)
        elif key in config["model"] and key not in ("name", "n_steps", "n_features", "n_pred_steps", "n_pred_features"):
            options[key] = value
        else:
            raise ValueError(
                f"Cannot tune {key} for {anchor['model']['name']}. Use lr or a supported model hyperparameter."
            )
    _merge_options(config, "model", options)
    return config


def study_for_seed(seed):
    import optuna

    return optuna.create_study(
        direction="minimize",
        sampler=create_sampler("TPE", seed=seed, n_startup_trials=3),
        pruner=create_pruner("NopPruner"),
    )


def replay_trial(trial, space, params):
    """Advance the seeded sampler through the distributions used by a saved trial."""
    sampled = {key: suggest_parameter(trial, key, space[key]) for key in params}
    if sampled != params:
        raise ValueError("Saved trial parameters no longer reproduce. Use the original runtime or a new run.")


def _tune_candidate(
    record,
    anchor,
    count,
    space,
    name,
    splits,
    staging,
    device,
    seed,
    cap,
    remaining,
    fit,
    emit,
    selection_metric,
    *,
    clock,
    measure,
):
    from optuna.trial import TrialState

    study = study_for_seed(seed)
    space = space or default_space(anchor)
    trials = []
    for _ in range(count):
        trial = study.ask()
        directory = staging / "trials" / str(trial.number)
        if (directory / "result.json").is_file():
            row = read_candidate(directory)
            _record_cost(row)
            replay_trial(trial, space, row["params"])
            emit("trial_reused", record["method"], trial=trial.number, status=row["status"])
        else:
            row = _run_trial(
                trial,
                space,
                anchor,
                name,
                splits,
                directory,
                device,
                seed,
                cap,
                remaining,
                fit,
                clock=clock,
                measure=measure,
            )
            if row["status"] == "trained":
                row["forecast_column"] = f"{record['method']}/trial-{trial.number}"
            pending = directory.with_name(f".{trial.number}.pending")
            write_json(pending / "result.json", dict(row, artifact_hashes=artifact_hashes(pending)))
            pending.rename(directory)
            emit(
                "trial_completed",
                record["method"],
                trial=trial.number,
                status=row["status"],
                message=row.get("message", "")[:300],
            )
        if row["status"] == "trained":
            study.tell(trial, row["validation"][selection_metric])
        else:
            study.tell(trial, state=TrialState.FAIL)
        trials.append(row)

    record["trials"] = trials
    trained = [trial for trial in trials if trial["status"] == "trained"]
    if not trained:
        record["status"] = "over_budget" if any(t["status"] == "over_budget" for t in trials) else "failed"
        record["message"] = "No tuning trial completed. Check trial errors or increase the budget."
        return anchor

    best = study.best_trial.number
    record["best_trial"] = best
    record.update(
        {
            key: value
            for key, value in trials[best].items()
            if key not in ("number", "params", "elapsed_seconds", "forecast_column")
        }
    )
    record["budget_stopped"] = any(trial["budget_stopped"] for trial in trials)
    winner = staging / "trials" / str(best)
    for filename in ("model.pypots", "predictions.npy"):
        shutil.copyfile(winner / filename, staging / filename)
    return read_json(winner / "config.json")


def _run_trial(trial, space, anchor, name, splits, directory, device, seed, cap, remaining, fit, *, clock, measure):
    pending = directory.with_name(f".{trial.number}.pending")
    if pending.is_dir():
        shutil.rmtree(pending)
    pending.mkdir(parents=True)
    row = {"number": trial.number, "epochs": 0, "budget_stopped": False}
    started = clock()
    if remaining() <= 0:
        row["status"] = "over_budget"
    else:
        try:
            config = trial_config(trial, space, anchor)
            write_json(pending / "config.json", config)
            measure(row, name, config, splits, device, seed, cap)
        except Exception as error:  # noqa: BLE001 - one trial cannot abort the sweep
            _record_error(row, "invalid_config", error)
        else:
            fit(row, config, pending, trial.number)
    _record_cost(row)
    row.update(params=trial.params, elapsed_seconds=clock() - started)
    return row
