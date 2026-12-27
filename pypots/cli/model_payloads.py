"""Machine views of model documentation, configurations and composition graphs."""

import os
import stat
from contextlib import contextmanager

from ..utils.tsa_cli_core import encode
from .agent_contract import _active
from .backtest.payloads import _details, path

_WINDOWS = os.name == "nt"


def capabilities(values):
    return [{"capability": key, **item} for key, item in values.items()]


def description(doc):
    doc["capabilities"] = capabilities(doc["capabilities"])
    doc["references"] = [{"resolved": True, **ref} for ref in doc["references"]]
    for param in doc["parameters"]:
        value = param.pop("default")
        param["default_text"] = None if param["required"] else encode(value)
    predict = doc["io"]["predict"]
    if "output_keys_by_option" in predict:
        predict["output_keys_by_option"] = [
            {"option": key, "output_keys": keys} for key, keys in predict["output_keys_by_option"].items()
        ]
    return doc


def block_contract(entry):
    entry["block"] = entry.pop("name")
    for item in entry["inputs"]:
        item["shape"] = list(map(str, item["shape"]))
    output = entry.pop("output")
    entry["outputs"] = []
    for port, item in output.get("ports", {None: output}).items():
        item["shape"] = list(map(str, item["shape"]))
        if port is not None:
            item["port"] = port
        entry["outputs"].append(item)
    params = entry.pop("params")
    entry["params"] = []
    for name, item in params.items():
        for key in ("min", "max", "default"):
            if key in item:
                item[key + "_text"] = encode(item.pop(key))
        entry["params"].append({"parameter": name, **item})
    entry["derived_params"] = [
        {"parameter": key, "expression": str(value)} for key, value in entry["derived_params"].items()
    ]
    return entry


def observed(file, role, **fields):
    return {"role": role, "access": "read", "path": path(file), "exists": True, "usable": False, **fields}


def _shape(axes):
    return {"batch": axes[0], "extents": axes[1:]}


def graph(report, spec_path):
    report.pop("valid")
    names = {"T": "n_steps", "F": "n_features", "H": "n_pred_steps", "K": "n_pred_features", "N_CLASSES": "n_classes"}
    report["dims"] = {names[key]: value for key, value in report["dims"].items()}
    report["artifacts"] = [observed(spec_path, "input")]
    for stage in report["stages"]:
        stage["inputs"] = [
            {"source": name, "shape": _shape(shape)}
            for name, shape in zip(stage.pop("input_names"), stage.pop("input_shapes"), strict=True)
        ]
        output = stage.pop("output_shape")
        stage["outputs"] = (
            [{"port": key, "shape": _shape(shape)} for key, shape in output.items()]
            if isinstance(output, dict)
            else [{"shape": _shape(output)}]
        )
        stage["resolved_params"] = [
            {"parameter": key, "value_text": encode(value)} for key, value in stage["resolved_params"].items()
        ]
        if "pretrained" in stage:
            stage["pretrained"] = path(stage["pretrained"])
    return {key: value for key, value in report.items() if value is not None}


def configuration(config):
    row = {"model": config["model"]["name"], "device": config["device"], "seed": config["seed"], "settings": []}
    for section in ("model", "training", "data"):
        for name, value in _details(config[section]).items():
            if section == "model" and name == "name":
                continue
            if section == "training" and name == "saving_path":
                if value is not None:
                    row["saving_path"] = path(value)
                continue
            if section == "data" and name in ("train_set", "val_set") and value and not value.startswith("<"):
                continue
            if value is not None and name.endswith(("_path", "_dir")) and not str(value).startswith("<"):
                continue
            row["settings"].append({"section": section, "parameter": name, "value_text": encode(value)})
    return row


@contextmanager
def config_writer(stream, config, destination):
    """Bind each output to the open descriptor, including a failed serialization."""
    with stream:
        try:
            yield stream
        finally:
            response = _active.get()
            if response is not None:
                try:
                    stream.flush()
                finally:
                    info = os.fstat(stream.fileno())
                    if stat.S_ISREG(info.st_mode):
                        response.writes.append((destination, config["model"]["name"], info))


def matches_file(file, original):
    try:
        current = os.stat(file)
    except OSError:
        return False
    # `original` was read by descriptor. Since Python 3.12, `st_ctime` on Windows is the last change by descriptor and
    # the creation by path.
    fields = ("st_size", "st_mtime_ns") if _WINDOWS else ("st_size", "st_mtime_ns", "st_ctime_ns")
    return os.path.samestat(original, current) and all(getattr(original, f) == getattr(current, f) for f in fields)


def config_artifacts(response):
    failed = any(item["severity"] == "error" for item in response.diagnostics)
    for file, model, original in response.writes:
        if matches_file(file, original):
            response.data.setdefault("artifacts", []).append(
                {
                    "role": "config",
                    "model": model,
                    "access": "left" if failed else "written",
                    "path": path(file),
                    "exists": True,
                    "usable": not failed,
                }
            )


def recommendations(task, summary, data_path):
    result = {"task": task, "artifacts": []}
    if data_path:
        result["artifacts"].append(observed(data_path, "input", split_role="train"))
        for sibling in _active.get().validation_files:
            result["artifacts"].append(observed(os.path.abspath(sibling), "input", split_role="val"))
    if "models" not in summary:
        result["models"] = [{"outcome": "suggested", **configuration(summary)}]
        return result
    result.update(device=summary["device"], data_properties=summary["data_properties"], models=[], probe_details=[])
    for record in summary["models"]:
        row = {"model": record["model"], "outcome": record["status"]}
        if row["outcome"] == "ok":
            row.update(
                configuration(record["config"]),
                parameter_count=record["n_parameters"],
                seconds_per_epoch=record["seconds_per_epoch"],
            )
        else:
            row["message"] = record["message"]
        result["models"].append(row)
        result["probe_details"].append(
            {
                key: record[key]
                for key in (
                    "model",
                    "train_seconds_per_epoch",
                    "validation_seconds_per_epoch",
                    "probe_batches",
                    "probe_seconds",
                    "error_type",
                )
                if key in record
            }
        )
    return result
