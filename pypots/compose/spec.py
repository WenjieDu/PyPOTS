"""Compile v1 model specs from the block catalog without allocating modules.

Stages are listed in topological order. A stage without ``inputs`` reads the previous stage (stage 0 reads the task
inputs its block declares), so a linear chain needs no wiring; ``id``/``inputs``/``output`` express graphs.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import re

from ..nn.blocks import _resolve, build_block, get_block, list_blocks
from ..nn.blocks.shapes import evaluate

_TASK_DIMS = {"forecasting": ("T", "F", "H", "K"), "imputation": ("T", "F"), "classification": ("T", "F", "N_CLASSES")}
_SWAPPED_LAYOUTS = {"time-first": "channel-first", "channel-first": "time-first"}
_TASK_INPUTS = {"X": "X", "x": "X", "missing_mask": "missing_mask"}


def _check_keys(value, field, required=(), optional=()):
    if type(value) is not dict:
        raise ValueError(f"{field} must be an object")
    for key in value:
        if type(key) is not str or (key not in required and key not in optional):
            raise ValueError(f"{field} has unknown field {key!r}")
    for key in required:
        if key not in value:
            raise ValueError(f"{field} is missing field {key!r}")


def _positive_int(value, field):
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _expression(value, dims, field):
    if type(value) is str:
        try:
            return evaluate(value, dims)
        except ValueError as error:
            raise ValueError(f"{field}: {error}") from error
    return value


def _reported_shape(shape):
    # Validate with B=1. Its multipliers describe folded per-sample axes.
    return ["B" if shape[0] == 1 else f"B * {shape[0]}", *shape[1:]]


def _mismatch(field, expected, actual, hint):
    return ValueError(f"{field} expected {expected}, actual {actual}. hint: {hint}")


_ID = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}\Z")
_BOUND_AXES = {"C", "D", "E", "L", "M", "P"}
_PARAMETER_FREE = {
    "swap_axes",
    "add",
    "multiply",
    "concat_axis1",
    "concat_axis2",
    "temporal_pool",
    "masked_temporal_pool",
}


def _bind_input(entry, values, dims, stage_dims, location, refs):
    """Bind a block's declared inputs to incoming values; return its scope and the layout it produces."""
    expected_shapes = [item["shape"] for item in entry["inputs"]]
    field = f"{location}. inputs"
    actual = [_reported_shape(value["shape"]) for value in values]
    layouts = {value["layout"] for value in values}
    required = entry["layout"]
    if required == "swap":
        if len(layouts) != 1 or next(iter(layouts)) not in _SWAPPED_LAYOUTS:
            raise _mismatch(field, expected_shapes, actual, "use swap_axes on a rank-three time or channel series")
        produced = _SWAPPED_LAYOUTS[next(iter(layouts))]
    elif required == "any":
        if len(layouts) != 1:
            raise _mismatch(
                field, f"one layout {expected_shapes}", f"{sorted(layouts)} {actual}", "align layouts first"
            )
        produced = next(iter(layouts))
    else:
        wrong = [ref for ref, value in zip(refs, values, strict=True) if value["layout"] != required]
        if wrong:
            given = ", ".join(value["layout"] for value in values)
            raise _mismatch(field, f"{required} {expected_shapes}", f"{given} {actual}", "insert swap_axes")
        produced = required if "ports" in entry["output"] else entry["output"].get("layout", required)

    name = entry["name"]
    scope = {**dims, "B": 1 if name == "patchtst_encoder" else values[0]["shape"][0]}
    if "D" in stage_dims:
        scope["D"] = stage_dims["D"]
    for expected_shape, value in zip(expected_shapes, values, strict=True):
        if len(expected_shape) != len(value["shape"]):
            raise _mismatch(field, expected_shapes, actual, "use a block that accepts the input's rank")
        for axis, size in zip(expected_shape, value["shape"], strict=True):
            if axis in _BOUND_AXES:
                scope.setdefault(axis, size)
    if name == "patchtst_encoder" and (not values[0]["patched"] or values[0]["shape"][0] != scope["D"]):
        raise _mismatch(
            field, expected_shapes, actual, "PatchTST encoder needs patches with exactly D channels per sample"
        )
    for expected_shape, value in zip(expected_shapes, values, strict=True):
        bound_shape = [evaluate(axis, scope) for axis in expected_shape]
        if bound_shape != value["shape"]:
            raise _mismatch(
                field, _reported_shape(bound_shape), _reported_shape(value["shape"]), "check dims and input shapes"
            )
    return scope, produced


def _stage_refs(stage, entry, index, previous, location):
    """Return the stage's input references, defaulting to a linear chain when ``inputs`` is omitted."""
    declared = [item["name"] for item in entry["inputs"]]
    if "inputs" not in stage:
        if index == 0:
            refs = [_TASK_INPUTS.get(key) for key in declared]
            if None in refs:
                raise ValueError(f"{location}. inputs must be listed: the block reads {declared}")
            return refs
        if len(declared) != 1:
            raise ValueError(f"{location}. inputs must be listed: the block reads {declared}")
        return [previous]
    refs = stage["inputs"]
    if type(refs) is not list or not all(type(ref) is str for ref in refs):
        raise ValueError(f"{location}. inputs must be an array of names")
    if len(refs) != len(declared):
        raise ValueError(f"{location}. inputs lists {len(refs)} names, but the block reads {declared}")
    return refs


def _compile(spec):
    _check_keys(spec, "spec", required=("spec_version", "task", "dims", "stages"), optional=("output",))
    if type(spec["spec_version"]) is not int or spec["spec_version"] != 1:
        raise ValueError("spec_version must be 1")
    task = spec["task"]
    if type(task) is not str or task not in _TASK_DIMS:
        raise ValueError(f"task must be one of {sorted(_TASK_DIMS)}")
    dims = spec["dims"]
    _check_keys(dims, "dims", required=_TASK_DIMS[task])
    for key in _TASK_DIMS[task]:
        _positive_int(dims[key], f"dims.{key}")
    if task == "forecasting" and dims["K"] > dims["F"]:
        raise ValueError("dims.K must be <= dims.F")
    if type(spec["stages"]) is not list or not spec["stages"]:
        raise ValueError("stages must be a nonempty array")

    task_value = {"shape": [1, dims["T"], dims["F"]], "layout": "time-first", "patched": False}
    values = {"X": task_value, "missing_mask": dict(task_value)}
    report, plan, previous = [], [], None
    for index, stage in enumerate(spec["stages"]):
        location = f"stage {index}"
        _check_keys(
            stage, location, required=("block",), optional=("id", "inputs", "params", "dims", "frozen", "pretrained")
        )
        frozen = stage.get("frozen", False)
        if type(frozen) is not bool:
            raise ValueError(f"{location}. frozen must be a boolean")
        stage_id = stage.get("id", f"stage{index}")
        if type(stage_id) is not str or not _ID.fullmatch(stage_id) or stage_id in values:
            raise ValueError(f"{location}. id must be a new identifier other than X and missing_mask")
        name = stage["block"]
        if type(name) is not str or not name:
            raise ValueError(f"{location}. block must be a nonempty name")
        location = f"{location} ({stage_id}: {name})" if "id" in stage else f"{location} ({name})"
        if "pretrained" in stage:
            if name != "ts2vec_masked_encoder":
                raise ValueError(f"{location}. pretrained is only supported for ts2vec_masked_encoder")
            if type(stage["pretrained"]) is not str or not stage["pretrained"].strip():
                raise ValueError(f"{location}. pretrained must be a nonempty local checkpoint path")
        try:
            entry = get_block(name)
        except KeyError as error:
            raise ValueError(f"{location}. block: {error.args[0]}") from error
        if task not in entry["tasks"]:
            raise ValueError(f"{location}. block does not support {task}. Run pypots-cli block list --task {task}.")
        stage_dims = stage.get("dims", {})
        _check_keys(stage_dims, f"{location}. dims", optional=("D",))
        stage_dims = {
            key: _positive_int(_expression(value, dims, f"{location}. dims.{key}"), f"{location}. dims.{key}")
            for key, value in stage_dims.items()
        }
        params = stage.get("params", {})
        _check_keys(params, f"{location}. params", optional=(*entry["params"], *entry["derived_params"]))
        if params.keys() & entry["derived_params"].keys():
            derived = sorted(params.keys() & entry["derived_params"].keys())
            raise ValueError(f"{location}. params {derived} are derived. Remove those keys from params.")
        params = {
            key: _expression(value, dims, f"{location}. params.{key}")
            if entry["params"][key]["type"] in {"int", "float"}
            else value
            for key, value in params.items()
        }
        refs = _stage_refs(stage, entry, index, previous, location)
        for position, ref in enumerate(refs):
            if ref not in values:
                ports = sorted(key for key in values if key.startswith(f"{ref}."))
                hint = f"; that stage has named outputs, reference one of {ports}" if ports else ""
                raise ValueError(
                    f"{location}. inputs[{position}] {ref!r} is not X, missing_mask or the id of an earlier stage{hint}"
                )
        incoming = [values[ref] for ref in refs]
        scope, layout = _bind_input(entry, incoming, dims, stage_dims, location, refs)
        output_specs = entry["output"]["ports"] if "ports" in entry["output"] else {None: entry["output"]}
        if "D" not in scope and any("D" in spec["shape"] for spec in output_specs.values()):
            raise ValueError(f"{location}. dims.D is required because the width cannot be inferred from inputs")
        try:
            resolved, shape = _resolve(entry, scope, params)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{location}. params or constraint: {error}") from error
        patched = name == "patchtst_embedding" or (name != "patchtst_encoder" and any(v["patched"] for v in incoming))
        if isinstance(shape, dict):
            for port, port_shape in shape.items():
                port_layout = output_specs[port].get("layout", layout)
                values[f"{stage_id}.{port}"] = {"shape": port_shape, "layout": port_layout, "patched": patched}
        else:
            values[stage_id] = {"shape": shape, "layout": layout, "patched": patched}
        ports = list(shape) if isinstance(shape, dict) else None
        plan.append({"id": stage_id, "block": name, "scope": scope, "params": params, "inputs": refs, "ports": ports})
        report.append(
            {
                "index": index,
                "id": stage_id,
                "block": name,
                "input_names": refs,
                "input_shapes": [_reported_shape(value["shape"]) for value in incoming],
                "output_shape": (
                    {port: _reported_shape(port_shape) for port, port_shape in shape.items()}
                    if isinstance(shape, dict)
                    else _reported_shape(shape)
                ),
                "resolved_params": resolved,
            }
        )
        plan[-1]["frozen"] = frozen
        if "frozen" in stage:
            report[-1]["frozen"] = frozen
        if "pretrained" in stage:
            plan[-1]["pretrained"] = report[-1]["pretrained"] = stage["pretrained"]
        previous = stage_id

    output = spec.get("output", previous)
    stage_ids = [step["id"] for step in plan]
    if type(output) is not str or output not in stage_ids:
        raise ValueError("output must be the id of a stage")
    if output not in values:
        raise ValueError(f"output {output!r} has named outputs; finish with a stage that has a single output")
    location = f"stage {stage_ids.index(output)} ({output})"
    final = values[output]
    if task == "classification":
        expected, layout = [1, dims["N_CLASSES"]], "vector"
        hint = "finish with a classification_head after temporal pooling"
    else:
        expected = [1, dims["H"], dims["K"]] if task == "forecasting" else [1, dims["T"], dims["F"]]
        layout = "time-first"
        hint = "finish with one time-first series per sample using swap_axes or the time and feature projections"
    if final["shape"] != expected or final["layout"] != layout or final["patched"]:
        raise _mismatch(
            f"{location}. output",
            f"{layout} {_reported_shape(expected)}",
            f"{final['layout']} {_reported_shape(final['shape'])}",
            hint,
        )
    needed, pending = set(), [output]
    by_id = {step["id"]: step for step in plan}
    while pending:
        current = pending.pop()
        if current in by_id and current not in needed:
            needed.add(current)
            pending.extend(ref.split(".")[0] for ref in by_id[current]["inputs"])
    unused = [f"stage {index} ({step['id']})" for index, step in enumerate(plan) if step["id"] not in needed]
    if unused:
        raise ValueError(f"{', '.join(unused)} do not reach the output {output!r}; remove them or wire them in")
    if all(step["frozen"] or step["block"] in _PARAMETER_FREE for step in plan):
        raise ValueError(
            f"{location}. block chain needs at least one trainable stage. Add a trainable block to the output path."
        )
    return report, plan


def _parameter_counts(plan):
    from torch import random

    total = trainable = 0
    with random.fork_rng(devices=[]):
        for step in plan:
            block = build_block(step["block"], step["scope"], **step["params"])
            for parameter in block.parameters():
                total += parameter.numel()
                if not step["frozen"] and parameter.requires_grad:
                    trainable += parameter.numel()
    return total, trainable


def validate_spec(spec: dict, *, count_params: bool = False) -> dict:
    """Return stage shapes, resolved parameters, and optional parameter counts.

    Invalid specs raise an error before any module is built. Counting allocates
    the blocks only after the entire spec has passed static validation.
    """
    stages, plan = _compile(spec)
    parameter_count, trainable = _parameter_counts(plan) if count_params else (None, None)
    return {
        "valid": True,
        "spec_version": 1,
        "task": spec["task"],
        "dims": spec["dims"].copy(),
        "stages": stages,
        "output": plan[-1]["id"] if "output" not in spec else spec["output"],
        "parameter_count": parameter_count,
        **(
            {"trainable_parameter_count": trainable}
            if spec["task"] == "classification" or any("frozen" in stage or "pretrained" in stage for stage in stages)
            else {}
        ),
    }


def spec_json_schema(task: str = "forecasting") -> dict:
    """Return the JSON Schema for v1 specs of ``task`` and catalog parameters."""
    if task not in _TASK_DIMS:
        raise ValueError(f"task must be one of {sorted(_TASK_DIMS)}")
    natural = {"type": "integer", "minimum": 1}
    expression = {"type": "string", "minLength": 1}
    types = {"int": "integer", "float": "number", "bool": "boolean", "str": "string"}
    stages = []
    for summary in list_blocks(task):
        name = summary["name"]
        entry = get_block(name)
        properties, required = {}, []
        for key, spec in entry["params"].items():
            kind = spec["type"]
            literal = {"type": types[kind]}
            for source, target in (("min", "minimum"), ("max", "maximum"), ("choices", "enum")):
                if source in spec:
                    literal[target] = spec[source]
            definition = {"anyOf": [literal, expression.copy()]} if kind in {"int", "float"} else literal
            if "default" in spec:
                definition["default"] = spec["default"]
            else:
                required.append(key)
            properties[key] = definition
        stage_required = ["block", "params"] if required else ["block"]
        stage_dims = {
            "type": "object",
            "additionalProperties": False,
            "properties": {"D": {"anyOf": [natural.copy(), expression.copy()]}},
        }
        output_shapes = [spec["shape"] for spec in entry["output"].get("ports", {None: entry["output"]}).values()]
        if any("D" in shape for shape in output_shapes) and not any("D" in item["shape"] for item in entry["inputs"]):
            stage_required.append("dims")
            stage_dims["required"] = ["D"]
        stages.append(
            {
                "type": "object",
                "additionalProperties": False,
                "required": stage_required,
                "properties": {
                    "block": {"const": name},
                    "frozen": {"type": "boolean", "default": False},
                    **({"pretrained": {"type": "string", "minLength": 1}} if name == "ts2vec_masked_encoder" else {}),
                    "id": {"type": "string", "pattern": "^" + _ID.pattern.replace("\\Z", "$")},
                    "inputs": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": len(entry["inputs"]),
                        "maxItems": len(entry["inputs"]),
                    },
                    "dims": stage_dims,
                    "params": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": required,
                        "properties": properties,
                    },
                },
            }
        )
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"PyPOTS {task} composition v1",
        "type": "object",
        "additionalProperties": False,
        "required": ["spec_version", "task", "dims", "stages"],
        "properties": {
            "spec_version": {"const": 1},
            "task": {"const": task},
            "dims": {
                "type": "object",
                "additionalProperties": False,
                "required": list(_TASK_DIMS[task]),
                "properties": {key: natural.copy() for key in _TASK_DIMS[task]},
            },
            "stages": {"type": "array", "minItems": 1, "items": {"oneOf": stages}},
            "output": {"type": "string", "description": "Id of the stage whose result is the model output"},
        },
    }
