"""Derive model capabilities from a composition spec."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import hashlib
import json

from ..nn.blocks import get_block
from .spec import _compile

_MODEL = {"forecasting": "ComposedForecaster", "imputation": "ComposedImputer"}


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _capability(value, note):
    return {"value": value, "note": note}


def derive_profile(spec: dict) -> dict:
    """Derive capabilities from a validated composition spec without building modules.

    Facts describe interfaces, missing-value handling and cross-feature use, not quality.
    The returned spec_sha256 identifies the canonical JSON of the spec.
    """
    _, plan = _compile(spec)
    task, dims = spec["task"], spec["dims"]
    n_steps, n_features = dims["T"], dims["F"]
    n_pred_features = dims["K"] if task == "forecasting" else n_features
    entries = [get_block(step["block"]) for step in plan]
    labels = [f"{step['id']}: {step['block']}" for step in plan]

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
            "BaseDataset zero-fills missing values; no stage reads missing_mask as features. "
            "Mask-aware normalization, if present, uses the mask for statistics only."
        )
    capabilities = {
        "nan_input": _capability("supported", missing_note),
        "time_basis": _capability("observation_index", "No catalog block consumes timestamps or physical time deltas."),
        "variable_length": _capability("unsupported", f"The spec requires fixed history length T={n_steps}."),
        "training": _capability("from_scratch", "Fit learns the composed model's parameters from training data."),
    }
    if first_mix is None:
        mixing_note = "No stage mixes channels on a path from X to the output."
    else:
        mixing_note = f"Channels mix from stage {first_mix} ({labels[first_mix]}) onwards."
    if task == "imputation":
        # The common vocabulary has no imputation-only mixing key; retain the derived fact in the note.
        capabilities["nan_input"]["note"] += " " + mixing_note
        if first_mix is None:
            capabilities["nan_input"]["note"] += " Each feature is imputed from its own history only."
        else:
            capabilities["nan_input"]["note"] += " Other features can affect imputation."
    else:
        capabilities["channel_mixing"] = _capability(
            "supported" if first_mix is not None else "unsupported", mixing_note
        )
        if n_pred_features == n_features:
            covariate = _capability("unsupported", "K == F: every input column is forecast; no input-only covariates.")
        elif first_mix is None:
            covariate = _capability(
                "unsupported", "No stage mixes channels, so other columns cannot change target forecasts."
            )
        else:
            where = (
                f"only through the final stage ({labels[first_mix]}), i.e. late linear or MLP fusion"
                if first_mix == output_index
                else f"from stage {first_mix} ({labels[first_mix]}) onwards"
            )
            covariate = _capability(
                "supported",
                f"The {n_features - n_pred_features} input-only columns can affect target forecasts {where}.",
            )
        capabilities["covariate_use"] = covariate
        capabilities["output_channels"] = _capability(
            f"{n_pred_features} supervised target channels",
            "The output has shape [samples, H, K]; the spec fixes the output width.",
        )
    return {
        "task": task,
        "model": _MODEL[task],
        "capabilities": capabilities,
        "spec_sha256": hashlib.sha256(_canonical(spec)).hexdigest(),
    }
