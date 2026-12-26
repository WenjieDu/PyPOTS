"""Resolve candidate inputs, defaults, and variant-specific overrides."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from ...cli.workflows.configuration import load_config
from ...utils.logging import silent_logging
from ...utils.refusals import refusal
from .candidates import build_candidate, forecast_config, forecast_properties
from .data import model_data, prepare_validation
from .inputs import check_scheduled_config, scheduled_inputs

DEFAULT_EPOCHS = 100
DEFAULT_PATIENCE = 10


def candidate_variants(plan, input_variants):
    if input_variants not in ("auto", "both", "full", "targets", "scheduled"):
        raise ValueError("Choose auto, both, full, targets or scheduled for input_variants.")
    has_covariates = plan["preview"]["train"]["X_shape"][-1] != len(plan["parameters"]["targets"])
    variants = [] if input_variants == "targets" else ["full"]
    if input_variants in ("both", "targets", "scheduled") or (input_variants == "auto" and has_covariates):
        variants.append("targets_only")
    return variants


@silent_logging()
def validate_candidates(
    source,
    plan,
    candidates,
    *,
    configs=None,
    input_variants="auto",
    device="cpu",
    seed=2024,
    max_epochs=DEFAULT_EPOCHS,
    variant_schedule=None,
):
    """Validate forecast constructors for their planned input variants."""
    schedule = scheduled_inputs(plan, candidates, input_variants, variant_schedule)
    if not candidates:
        return
    variants = candidate_variants(plan, input_variants)
    train, val, _ = prepare_validation(source, plan)
    splits, properties = _candidate_inputs(train, val, variants)
    for name in candidates:
        arms = schedule["variant_schedule"][name] if schedule else variants
        for variant, overrides in _override_paths(configs, name, arms).items():
            config = _candidate_config(name, variant, properties, overrides, device)
            if schedule:
                check_scheduled_config(name, config)
            build_candidate(name, config, splits[variant][0], device, seed, max_epochs)


def _candidate_inputs(train, val, variants):
    splits = {variant: (model_data(train, variant), model_data(val, variant)) for variant in variants}
    properties = {variant: forecast_properties(split[0]) for variant, split in splits.items()}
    if "full" not in properties:
        properties["full"] = forecast_properties(model_data(train, "full"))
    return splits, properties


def _feature_names(prepared, variant):
    registry = prepared["registry"]
    return registry.target_features if variant == "targets_only" else registry.feature_columns


def _override_paths(configs, name, variants):
    if configs is None:
        return dict.fromkeys(variants, ())
    common = tuple(path for suffix in ("yaml", "yml", "json") if (path := configs / f"{name}.{suffix}").is_file())
    return {
        variant: common
        + tuple(
            path for suffix in ("yaml", "yml", "json") if (path := configs / f"{name}.{variant}.{suffix}").is_file()
        )
        for variant in variants
    }


def _merge_options(config, section, options):
    model = config["model"]
    if model["name"] in ("TimeMixer", "TimeMixerPP"):
        # Keep the effective choice in one place even when a later file switches sections.
        key = "apply_nonstationary_norm"
        if key in options:
            model[key] = options.pop(key)
            model["use_norm"] = options.pop("use_norm", None)
        elif (former := options.pop("use_norm", None)) is not None:
            model[key] = former
            model["use_norm"] = None
    config[section].update(options)


def _candidate_config(name, variant, properties, overrides, device, *, scheduled=False):
    config = forecast_config(name, properties[variant])
    config.pop("data")
    config["device"] = device
    seen = set()
    supplied_patience = supplied_epochs = False
    for path in overrides:
        scope = path.stem
        if scope in seen:
            raise refusal(
                ValueError(f"Keep only one YAML or JSON override for {scope}."),
                "CONFIGURATION_INVALID",
                variant="correct",
                details={"field": "override", "check": "duplicate"},
            )
        seen.add(scope)
        patch = load_config(path)
        if not isinstance(patch, dict) or patch.get("task", "forecasting") != "forecasting":
            raise refusal(
                ValueError(f"Set {path.name} to a forecasting config mapping."),
                "CONFIGURATION_INVALID",
                variant="correct",
                details={"field": "override", "check": "task_mapping"},
            )
        for section in ("model", "training"):
            options = patch.get(section, {})
            if not isinstance(options, dict):
                raise refusal(
                    TypeError(f"Set the {section} section of {path.name} to a mapping."),
                    "CONFIGURATION_INVALID",
                    variant="correct",
                    details={"field": section, "check": "mapping"},
                )
            options = dict(options)
            if section == "model" and options.get("name", name) != name:
                raise refusal(
                    ValueError(f"Set the model name in {path.name} to {name}."),
                    "CONFIGURATION_INVALID",
                    variant="correct",
                    details={"field": "model", "check": "name"},
                )
            # A shared recommend config may describe the full input width.
            if (
                variant == "targets_only"
                and scope == name
                and options.get("n_features") == properties["full"]["n_features"]
            ):
                options.pop("n_features")
            _merge_options(config, section, options)
            supplied_patience |= section == "training" and "patience" in options
            supplied_epochs |= section == "training" and "epochs" in options
    # Backtest defaults: up to 100 epochs with early stopping after 10 epochs without validation improvement.
    if not supplied_epochs:
        config["training"]["epochs"] = DEFAULT_EPOCHS
    if not supplied_patience:
        config["training"]["patience"] = min(config["training"]["epochs"], DEFAULT_PATIENCE)
    config["training"].update(saving_path=None, model_saving_strategy=None)
    if scheduled:
        check_scheduled_config(name, config)
    return config
