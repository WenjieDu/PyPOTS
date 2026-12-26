"""Forecast input capabilities and the opt-in known-lead candidate schedule."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import re

from ...utils.refusals import refusal

_LOCAL = {"DLinear", "TEFN", "FITS", "SegRNN"}
_CHANNELWISE = _LOCAL | {"FiLM", "MixLinear"}
_UNSUPPORTED = {"BTTF", "CSDI", "LIFTS", "TSICL"}
_SCHEDULE = ("variant_schedule_version", "variant_schedule", "candidate_order")


def resolve_forecast_inputs(name, config, variant="full"):
    """Describe the input path for a frozen PyPOTS backtest configuration.

    Eligibility is structural; validate the constructor and probe to check the
    actual device, tensor dimensions, resources and numerical behavior. A True
    conditioning result means a path exists, not that the trained weights use
    it. Only joint and normalization_only consume an input observation mask.
    """

    def result(mode, branch, mixes=False, *, eligible=True):
        return {
            "eligible": eligible,
            "conditions_targets": mixes and variant == "full" and extra_channels,
            "input_missingness": mode,
            "reason": "targets_only" if eligible and variant == "targets_only" else mode,
            "branch": branch,
        }

    def unsupported(reason):
        return {**result("unqualified", reason, eligible=False), "reason": reason}

    if (
        not isinstance(name, str)
        or variant not in ("full", "targets_only")
        or not isinstance(config, dict)
        or not isinstance(config.get("model"), dict)
        or not isinstance(config.get("training", {}), dict)
        or config["model"].get("name", name) != name
    ):
        return unsupported("invalid_configuration")
    # As in build_candidate, training kwargs are applied after model kwargs.
    params = {**config["model"], **config.get("training", {})}
    width, targets = params.get("n_features"), params.get("n_pred_features")
    if any(v is not None and (type(v) is not int or v <= 0) for v in (width, targets)):
        return unsupported("invalid_width")
    if width is not None and targets is not None and targets > width:
        return unsupported("invalid_width")
    extra_channels = width is None or targets is None or width > targets
    if name in _UNSUPPORTED:
        return unsupported("no_point_validation_adapter")
    if name in _CHANNELWISE:
        return result("joint", "channel_local")
    if name in ("Transformer", "MICN"):
        return result("joint", "joint_embedding", True)
    if name in ("ModernTCN", "TimesNet"):
        enabled = params.get("apply_nonstationary_norm", False)
        if type(enabled) is not bool:
            return unsupported("invalid_normalization_option")
        if name == "ModernTCN" and "num_blocks" in params:
            blocks = params["num_blocks"]
            if not isinstance(blocks, (list, tuple)) or not blocks or any(type(n) is not int or n < 0 for n in blocks):
                return unsupported("invalid_block_count")
            if not any(blocks):  # no FFN2, so no path from the other channels to a target
                return result("normalization_only" if enabled else "ignored", "no_mixing_blocks")
        return result("normalization_only" if enabled else "ignored", f"apply_nonstationary_norm={enabled}", True)
    if name in ("TimeMixer", "TimeMixerPP"):
        independent = params.get("channel_independence", True)
        mixing = name == "TimeMixerPP" and params.get("channel_mixing", True)
        if type(independent) is not bool or type(mixing) is not bool:
            return unsupported("invalid_channel_option")
        normalized, former = params.get("apply_nonstationary_norm", False), params.get("use_norm")
        if type(normalized) is not bool or type(former) not in (bool, type(None)) or (normalized and former is False):
            return unsupported("invalid_normalization_option")
        normalized = normalized or former
        branch = f"channel_independence={independent}"
        if name == "TimeMixerPP":
            branch += f",channel_mixing={mixing}"
        return result("normalization_only" if normalized else "ignored", branch, not independent or mixing)
    if name == "MOMENT":
        from ...nn.modules.moment import MOMENT_CHECKPOINTS

        backbone = params.get("transformer_backbone")
        if not isinstance(backbone, str) or not backbone:
            return unsupported("missing_backbone")
        if backbone in MOMENT_CHECKPOINTS:
            return result("unqualified", "checkpoint_targets_only")
        return result("joint", "legacy_channel_local")
    if name in ("GPT4TS", "TimeLLM"):
        return unsupported("unqualified_optional_adapter")
    return unsupported("unknown_adapter")


def forecast_variant_schedule(candidates):
    """Map a new known-lead pool to ordered variants; preserve unruled comparisons."""
    if not isinstance(candidates, (list, tuple)):
        raise _invalid("Supply a list of names in candidate order.")
    schedule = {}
    for name in candidates:
        if not isinstance(name, str) or not name.isidentifier() or name in schedule:
            raise _invalid("Use each model name once in the forecast schedule.")
        if name in _LOCAL:
            schedule[name] = ["targets_only"]
        elif name == "ModernTCN":
            schedule[name] = ["full"]
        else:
            schedule[name] = ["full", "targets_only"]
    return schedule


def _invalid(message, check="variant_schedule"):
    return refusal(
        ValueError(message),
        "CONFIGURATION_INVALID",
        variant="correct",
        details={"field": "forecast_inputs", "check": check},
    )


def scheduled_inputs(plan, names, input_variants, variant_schedule):
    """Opt in explicitly, so legacy proposals and ordinary auto/both stay Cartesian."""
    if variant_schedule is None and input_variants != "scheduled":
        return {}
    expected = forecast_variant_schedule(names)
    known = any(item["role"] == "known" for item in (plan["request"].get("covariates") or {}).values())
    if (
        not known
        or not names
        or len(expected) != len(names)
        or input_variants not in ("scheduled", "auto", "both")
        or (variant_schedule is not None and variant_schedule != expected)
    ):
        raise _invalid("Use the scheduled variants for the declared candidates on a plan with known covariates.")
    return {"variant_schedule_version": 1, "variant_schedule": expected, "candidate_order": list(names)}


def check_scheduled_config(name, config):
    """Do not admit a different constructor path under the known-lead schedule."""
    if name == "ModernTCN":
        resolved = resolve_forecast_inputs(name, config)
        if (
            resolved["input_missingness"] != "normalization_only"
            or not resolved["conditions_targets"]
            or "apply_nonstationary_norm" in config.get("training", {})
        ):
            raise _invalid(
                "Keep model.apply_nonstationary_norm true for ModernTCN in the scheduled full input.",
                "modern_tcn_normalization",
            )


def scheduled_variants(identity, name):
    """Look up an arm in v1 or retain the original Cartesian rule."""
    if "variant_schedule" not in identity:
        return identity["variants"]
    schedule = identity["variant_schedule"]
    if not isinstance(schedule, dict) or schedule.get(name) != forecast_variant_schedule([name])[name]:
        raise _invalid("The recorded candidate variants differ from the forecast schedule.")
    return schedule[name]


def _check_override_slots(slots, name, arms):
    if not isinstance(slots, dict) or set(slots) != set(arms):
        raise _invalid("The recorded overrides differ from the planned variants.")
    for variant, files in slots.items():
        allowed = {f"{stem}.{ext}" for stem in (name, f"{name}.{variant}") for ext in ("json", "yaml", "yml")}
        if (
            not isinstance(files, dict)
            or not set(files) <= allowed
            or len({path.rsplit(".", 1)[0] for path in files}) != len(files)
            or any(not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha) for sha in files.values())
        ):
            raise _invalid("The recorded forecast schedule contains invalid override bindings.")


def _check_record(output, row):
    from ai4ts.evaluation.receipts import read_json

    directory = output / "candidates" / row["model"] / row["variant"]
    result = read_json(directory / "result.json")
    # Orchestrators may rescore and extend rows but not rewrite fit evidence.
    for key in (
        "model",
        "variant",
        "method",
        "seed",
        "status",
        "config",
        "time_share_seconds",
        "seconds_per_epoch",
        "epochs",
        "max_epochs",
        "best_epoch",
        "stop_reason",
        "still_improving",
        "error_type",
        "budget_stopped",
    ):
        if (key in result) != (key in row) or json.dumps(result.get(key), sort_keys=True) != json.dumps(
            row.get(key), sort_keys=True
        ):
            raise _invalid("The scheduled selection differs from its candidate record.", "candidate_record")
    if row.get("config") is not None and json.dumps(read_json(directory / "config.json"), sort_keys=True) != json.dumps(
        row["config"], sort_keys=True
    ):
        raise _invalid("The scheduled selection differs from its candidate configuration.", "candidate_config")


def check_estimate_schedule(estimate):
    """A scheduled estimate must probe exactly the announced ordered arms."""
    if not any(key in estimate for key in _SCHEDULE):
        return
    schedule = forecast_variant_schedule(estimate.get("candidate_order"))
    if (
        not schedule
        or type(estimate.get("variant_schedule_version")) is not int
        or estimate["variant_schedule_version"] != 1
        or estimate.get("variant_schedule") != schedule
        or estimate["estimate_scope"] != "candidate_configurations"
        or [row["method"] for row in estimate["candidates"]]
        != [f"{n}/{v}" for n, arms in schedule.items() for v in arms]
    ):
        raise _invalid("The probe methods differ from the scheduled forecast variants.")


def check_schedule(state, plan, selection=None, *, output=None):
    """Bind scheduled model arms to the plan, override slots and selected records."""
    identity = state["identity"]
    protocol = selection["protocol"] if selection is not None else identity
    if not any(field in identity or field in protocol for field in _SCHEDULE):
        return
    names = identity.get("candidate_order")
    if (
        not isinstance(names, list)
        or not all(isinstance(name, str) for name in names)
        or not isinstance(state.get("candidates"), dict)
        or set(names) != set(state["candidates"])
        or identity.get("variants") != ["full", "targets_only"]
        or type(identity.get("hpo_trials")) is not int
        or identity["hpo_trials"] != 0
    ):
        raise _invalid("The scheduled candidate order differs from the saved run.")
    expected = scheduled_inputs(plan, names, "scheduled", None)
    for document in (identity, protocol):
        if type(document.get("variant_schedule_version")) is not int or any(
            document.get(key) != value for key, value in expected.items()
        ):
            raise _invalid("The recorded forecast schedule differs from the planned variants.")
    schedule = expected["variant_schedule"]
    for name, arms in schedule.items():
        _check_override_slots(state["candidates"][name], name, arms)
    if selection is not None:
        if protocol.get("input_variants") != {
            "full": plan["parameters"]["input_features"],
            "targets_only": plan["parameters"]["targets"],
        }:
            raise _invalid("The recorded forecast inputs differ from the planned feature layout.")
        rows = [
            row
            for row in selection["candidates"]
            if row.get("source", "pypots") == "pypots" or row.get("status") == "trained" or "variant" in row
        ]
        if [row.get("method") for row in rows] != [f"{n}/{v}" for n, arms in schedule.items() for v in arms]:
            raise _invalid("The recorded methods differ from the planned variants.")
        for row in rows:
            if (
                row.get("source", "pypots") != "pypots"
                or row["method"] != f"{row.get('model')}/{row.get('variant')}"
                or "config" not in row
                or "status" not in row
            ):
                raise _invalid("The recorded forecast model or variant differs from the selected method.")
            if row.get("config") is not None or row["status"] == "trained":
                check_scheduled_config(row["model"], row.get("config"))
            if output is not None:
                _check_record(output, row)
