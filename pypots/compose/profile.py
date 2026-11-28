"""Derive a model profile for a composed forecaster from its spec."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import hashlib
import inspect
import json
from importlib import import_module
from pathlib import Path

from ..model_profiles import _record
from ..nn.blocks import get_block
from ..version import __version__
from .spec import _compile

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_COMMON_EVIDENCE = {
    "dataset": ("pypots.data.dataset.base", "BaseDataset"),
    "catalog": ("pypots.nn.blocks.catalog", "CATALOG"),
}
_TASK_EVIDENCE = {
    "forecasting": {
        "compose_model": ("pypots.compose.model", "ComposedForecaster"),
        "task_base": ("pypots.forecasting.base", "BaseNNForecaster"),
    },
    "imputation": {
        "compose_model": ("pypots.compose.model", "ComposedImputer"),
        "task_base": ("pypots.imputation.base", "BaseNNImputer"),
        "masking_dataset": ("pypots.imputation.saits.data", "DatasetForSAITS"),
    },
}
_MODEL = {"forecasting": "ComposedForecaster", "imputation": "ComposedImputer"}


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _source(module_name, symbol):
    module = import_module(module_name)
    target = getattr(module, symbol)
    path = Path(inspect.getsourcefile(target) if inspect.isclass(target) else module.__file__).resolve()
    return {
        "kind": "source",
        "path": path.relative_to(_PACKAGE_ROOT).as_posix(),
        "symbol": symbol,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _claim(status, note, evidence):
    return {"status": status, "evidence_level": "documented", "note": note, "evidence": evidence}


def derive_profile(spec: dict) -> dict:
    """Return a schema-v1 profile record for the forecaster or imputer that ``spec`` describes.

    The record is derived from the validated spec and the block catalog's declared facts, so it describes interfaces,
    missing-value handling and cross-feature use, never quality. No module is instantiated.

    Parameters
    ----------
    spec : dict
        A forecasting or imputation composition v1 spec. It is validated first.

    Returns
    -------
    dict
        The profile, plus ``spec_sha256`` (canonical JSON of the spec) and ``profile_sha256`` (canonical JSON of the
        profile record before these identity fields are added).
    """
    _, plan = _compile(spec)
    task, dims = spec["task"], spec["dims"]
    model = _MODEL[task]
    n_steps, n_features = dims["T"], dims["F"]
    n_pred_steps, n_pred_features = (dims["H"], dims["K"]) if task == "forecasting" else (n_steps, n_features)
    names = [step["block"] for step in plan]
    entries = [get_block(name) for name in names]
    chain = " -> ".join(names)
    labels = [f"{step['id']}: {step['block']}" for step in plan]

    fixed = {**_TASK_EVIDENCE[task], **_COMMON_EVIDENCE}
    evidence = {key: _source(module, symbol) for key, (module, symbol) in fixed.items()}
    stage_keys = []
    for index, entry in enumerate(entries):
        module, symbol = entry["target"].split(":")
        key = f"stage{index}_{entry['name']}"
        evidence[key] = _source(module, symbol)
        stage_keys.append(key)

    # Every stage lies on a path to the output (the compiler rejects others), so graph facts follow from the wiring.
    # A block that uses the mask only for statistics (RevIN) does not tell later stages which values were missing.
    mask_readers = [
        index
        for index, (step, entry) in enumerate(zip(plan, entries, strict=True))
        if "missing_mask" in step["inputs"] and entry.get("mask_role", "features") == "features"
    ]
    mask_aware = bool(mask_readers)
    from_x, first_mix = {"X": True, "missing_mask": False}, {"X": None, "missing_mask": None}
    for index, (step, entry) in enumerate(zip(plan, entries, strict=True)):
        from_x[step["id"]] = any(from_x[ref] for ref in step["inputs"])
        earliest = [first_mix[ref] for ref in step["inputs"] if first_mix[ref] is not None]
        if entry["mixes_channels"] and any(from_x[ref] for ref in step["inputs"]):
            earliest.append(index)
        first_mix[step["id"]] = min(earliest) if earliest else None
        for port in step["ports"] or ():
            from_x[f"{step['id']}.{port}"], first_mix[f"{step['id']}.{port}"] = (
                from_x[step["id"]],
                first_mix[step["id"]],
            )
    output_index = len(plan) - 1 if "output" not in spec else [step["id"] for step in plan].index(spec["output"])
    first_mix = first_mix[plan[output_index]["id"]]
    if mask_aware:
        readers = ", ".join(f"stage {index} ({labels[index]})" for index in mask_readers)
        missing_note = (
            f"BaseDataset zero-fills missing values and supplies a mask; {readers} read the mask, so the model "
            "can tell missing values from observed zeros."
        )
    else:
        missing_note = (
            "BaseDataset zero-fills missing values; no stage reads missing_mask, so missing values reach the model as "
            "zeros it cannot tell apart from observed zeros."
        )
    if task == "imputation":
        cross_feature_key = "cross_feature_imputation"
        if first_mix is None:
            cross_feature = _claim(
                "unsupported",
                "No stage mixes channels, so each feature is imputed from its own history only.",
                ["catalog"],
            )
        else:
            cross_feature = _claim(
                "supported",
                f"Missing values of one feature can be imputed from other features, from stage {first_mix} "
                f"({labels[first_mix]}) on. This states what the architecture allows, not that it helps.",
                ["catalog", stage_keys[first_mix]],
            )
    elif n_pred_features == n_features:
        cross_feature_key, cross_feature = (
            "covariate_use",
            _claim(
                "unsupported",
                "K == F: every input column is also forecast, so no column can act as an input-only covariate.",
                ["catalog"],
            ),
        )
    elif first_mix is None:
        cross_feature_key, cross_feature = (
            "covariate_use",
            _claim(
                "unsupported",
                "No stage mixes channels, so other columns cannot change the target forecasts.",
                ["catalog"],
            ),
        )
    else:
        where = (
            f"only through the final stage ({labels[first_mix]}), i.e. late linear or MLP fusion"
            if first_mix == output_index
            else f"from stage {first_mix} ({labels[first_mix]}) onwards"
        )
        cross_feature_key, cross_feature = (
            "covariate_use",
            _claim(
                "supported",
                f"The {n_features - n_pred_features} input columns that are not forecast can affect the target forecasts "
                f"{where}. This states that the architecture can use them, not that it benefits from them.",
                ["catalog", stage_keys[first_mix]],
            ),
        )

    record = {
        "schema_version": 1,
        "task": task,
        "model": model,
        "implementation": f"pypots.compose.{model}",
        "summary": f"Composed {'forecaster' if task == 'forecasting' else 'imputer'}: {chain}.",
        "inputs": {
            "X": f"[samples, {n_steps}, {n_features}]",
            "container": "dict or supported HDF5 file path",
            "targets": (
                f"X_pred [samples, {n_pred_steps}, {n_pred_features}] for fit/validation"
                if task == "forecasting"
                else "None: training masks observed values artificially (DatasetForSAITS); validation needs X_ori"
            ),
            "sequence_length": f"Fixed n_steps = {n_steps} from the spec.",
        },
        "time": {
            "basis": "observation_index",
            "physical_time_input": "unsupported",
            "timestamp_parameters": [],
            "delta_unit": "not_applicable",
            "position_source": "Ordered record positions; no catalog block consumes timestamps or time deltas.",
            "horizon_unit": "record_steps",
        },
        "missingness": {
            "nan_input": "supported",
            "mask_aware": "supported" if mask_aware else "unsupported",
            "processing": missing_note,
            "external_interpolation": "None asserted; record any external preparation separately.",
        },
        "outputs": {
            "description": (
                f"forecasting: [samples, {n_pred_steps}, {n_pred_features}]"
                if task == "forecasting"
                else f"imputation: [samples, {n_steps}, {n_features}]; observed values are passed through unchanged"
            ),
            "time_meaning": "Record positions; physical timestamps are not generated by this API.",
        },
        "preprocessing": ["None inside the model beyond BaseDataset zero-filling and masks."],
        "limitations": [
            "Derived from the spec and declared catalog facts; it asserts no forecast or imputation quality.",
            "Feature meaning and order must match between training and prediction data.",
        ],
        "claims": {
            "input_shape": _claim(
                "supported", f"X must be [samples, {n_steps}, {n_features}].", ["compose_model", stage_keys[0]]
            ),
            "nan_input": _claim("supported", missing_note, ["dataset", stage_keys[0]]),
            "mask_aware": _claim(
                "supported" if mask_aware else "unsupported",
                missing_note,
                [stage_keys[index] for index in mask_readers] or [stage_keys[0]],
            ),
            cross_feature_key: cross_feature,
            "physical_time_input": _claim(
                "unsupported", "No catalog block consumes timestamps; positions are not elapsed time.", ["catalog"]
            ),
            "quality": {
                "status": "unknown",
                "evidence_level": "documented",
                "note": "A derived profile does not assess accuracy; compare against baselines on held-out data.",
                "evidence": [],
            },
        },
        "evidence": evidence,
        "sources": [f"Derived by pypots.compose.derive_profile from catalog contracts (PyPOTS {__version__})."],
    }
    raw = _canonical(record)
    profile = _record(raw, task, model)
    profile.update(
        status="derived",
        package_version=__version__,
        spec_sha256=hashlib.sha256(_canonical(spec)).hexdigest(),
        profile_sha256=hashlib.sha256(raw).hexdigest(),
    )
    return profile
