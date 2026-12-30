"""Present live training and scoring facts without changing saved results."""

import json
import os
from contextlib import contextmanager
from functools import partial

from ..utils import tsa_cli_core as core
from .agent_contract import PAYLOADS, _active, publish, report
from .data_payloads import h5_writer, invalid, writer
from .model_payloads import matches_file, observed

_METRICS = {
    "mse",
    "mae",
    "rmse",
    "mre",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "macro_f1",
    "rand_index",
    "adjusted_rand_index",
    "nmi",
    "cluster_purity",
    "silhouette",
    "chs",
    "dbs",
}


def _scores(values, standardized=False, units=None, reasons=None):
    rows = []
    for name, value in values.items():
        if name in _METRICS:
            unit = "dimensionless"
            if not standardized and name in ("mae", "mse", "rmse"):
                unit = (units or {}).get(name, "unknown")
            row = {"metric": name, "value": value, "unit": unit}
            if name in (reasons or {}):
                row["reason"] = reasons[name]
            rows.append(row)
    return rows


def scoring(results):
    data = dict(results)
    data.pop("raw_aggregate_unit", None)
    data.pop("standardized_unit", None)
    units = data.pop("raw_metric_units", None)
    data["scores"] = _scores(results, data.get("scale") == "standardized", units, data.pop("undefined_metrics", None))
    for key in _METRICS:
        data.pop(key, None)
    for side in ("raw", "standardized"):
        if side in data:
            data[side] = _scores(data[side], side == "standardized", units)
    for group in ("per_feature", "per_target"):
        if group not in data:
            continue
        data[group] = []
        seen = set()
        for source in results[group]:
            row = dict(source)
            feature = row["feature"]
            if type(feature) not in (int, str):
                invalid(group + ".feature")
            row.update(feature=str(feature), feature_json=core.encode(feature))
            if row["feature_json"] in seen:
                invalid(group + ".feature", "duplicate")
            seen.add(row["feature_json"])
            raw = row.pop("metric_units", {}).get("raw")
            for side in ("raw", "standardized"):
                if row.get(side) is not None:
                    row[side] = _scores(row[side], side == "standardized", raw)
            data[group].append(row)
    extras = {"feature_semantics": data.pop("feature_semantics")} if "feature_semantics" in data else {}
    schema = core.load_registry(PAYLOADS)["commands"]["evaluate"]["outcomes"]["ok"]["properties"]["metrics"]
    if problems := core.payload_value_problems(schema, data, strict=True, where="metrics"):
        invalid("metrics", message=problems[0])
    return data, extras


def identity(task, model, seed):
    result = {"task": task, "model": model}
    if seed is not None:
        result["seed"] = seed
    return result


def study(result, cfg, task, model):
    trials = []
    for trial in result.trials:
        params = []
        for key, value in trial.params.items():
            kind = cfg["search_space"][key]["type"]
            row = {"parameter": key, "kind": kind}
            if kind == "categorical":
                row["value_json"] = core.encode(value)
            else:
                row["integer" if kind == "int" else "number"] = value
            params.append(row)
        trials.append(
            {
                "number": trial.number,
                "status": trial.status,
                "metric": trial.metric,
                "duration_seconds": trial.duration,
                "params": params,
            }
        )
    publish(
        dict(
            identity(task, model, cfg.get("seed")),
            direction=cfg.get("tuner", {}).get("direction", "minimize"),
            best_trial_number=result.best_trial_number,
            trials=trials,
        )
    )


def benchmark(task, seed, models, results, failures):
    candidates = []
    extras = {}
    for model in models:
        name = model["name"]
        if name in failures:
            candidates.append({"model": name, "status": "failed"})
            if results:
                report(
                    [
                        core.diagnostic(
                            "pypots-cli",
                            "INPUT",
                            f"Candidate {name} failed. Inspect its configuration and failures.json before retrying.",
                            severity="warning",
                            target=name,
                        )
                    ]
                )
        else:
            metrics, metadata = scoring(results[name])
            candidates.append({"model": name, "status": "completed", "metrics": metrics})
            if metadata:
                extras[name] = metadata
    data = {"task": task, "seed": seed, "candidates": candidates}
    if extras:
        data["candidate_metadata"] = extras
    publish(data)


def _previous(file, role, model):
    response = _active.get()
    if response is not None:
        for i, (path, row, info) in enumerate(response.data_files):
            if (
                os.path.abspath(path) == os.path.abspath(file)
                and row["role"] == role
                and row.get("model") == model
                and row["access"] == "written"
            ):
                if not matches_file(path, info):
                    invalid(path, "binding")
                return i


@contextmanager
def output(file, role, *, display=None, model=None, **options):
    index = _previous(file, role, model)
    fields = {} if model is None else {"model": model}
    if display is not None:
        fields["path"] = observed(display, role)["path"]
    with writer(open(file, **options), file, role, **fields) as stream:
        if index is not None:
            _active.get().data_files.pop(index)
        yield stream


def save_json(file, value, role, model=None, *, display=None, indent=2, allow_nan=True):
    with output(file, role, display=display, model=model, mode="w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=indent, allow_nan=allow_nan)


def predictions(results, file, source, *, model=None, input_row=None):
    from ..data.saving.h5 import _save_bound_predictions

    fields = {} if model is None else {"model": model}
    digest = _save_bound_predictions(results, str(file), source, partial(h5_writer, role="predictions", **fields))
    if input_row is not None:
        input_row.update(sha256=digest, bytes=os.stat(source).st_size)


@contextmanager
def checkpoints(model=None, *, expected=None):
    from ..utils.checkpoint import _saved

    response = _active.get()
    if response is None:
        yield
        return

    saved = set()

    def before_save(path):
        index = _previous(path, "model", model)

        def record(info):
            saved.add(path)
            fields = {} if model is None else {"model": model}
            row = observed(path, "model", access="written", usable=True, **fields)
            if index is not None:
                response.data_files.pop(index)
            response.data_files.append((path, row, info))

        return record

    token = _saved.set(before_save)
    try:
        yield
        if expected is not None and expected not in saved:
            invalid(expected, "binding")
    finally:
        _saved.reset(token)


def candidate_failed(name):
    if (response := _active.get()) is not None:
        for _, row, _ in response.data_files:
            if row.get("model") == name:
                row.update(access="left", usable=False)
