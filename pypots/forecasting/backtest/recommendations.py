"""Suggest eligible untried models and retries after validation."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import shlex

from ...utils.logging import logger
from .candidates import forecast_config


def _inconclusive_candidates(records, args, output):
    suggestions = []
    for row in records:
        if not row["still_improving"]:
            continue
        name, variant = row["model"], row["variant"]
        destination = output.with_name(f"{output.name}-{name}-{variant}-retry")
        suffix = 2
        while destination.exists():
            destination = output.with_name(f"{output.name}-{name}-{variant}-retry-{suffix}")
            suffix += 1
        retry = ["--candidates", name, "--input_variants", "targets" if variant == "targets_only" else "full"]
        retry.extend(("--output_dir", str(destination)))
        suggestions.append(
            {
                "method": row["method"],
                "message": "Comparison is inconclusive because the budget stopped training near its best epoch.",
                "command": shlex.join([*args, *retry]),
            }
        )
    return suggestions


def _next_steps(available, tried, variants, properties, splits, device, seed, max_epochs, remaining, *, build, probe):
    eligible = []
    for name in available:
        if name in tried or name in ("GPT4TS", "MOMENT", "TimeLLM"):
            continue
        for variant in variants:
            if remaining() <= 0:
                break
            train_set = splits[variant][0]
            try:
                config = forecast_config(name, properties[variant])
                model = build(name, config, train_set, device, seed, max_epochs)
                cost = probe(model, *splits[variant])
            except Exception as error:  # noqa: BLE001 - untried suggestions require a successful probe
                logger.debug(f"Skipping untried suggestion {name}/{variant}: {error}")
                continue
            eligible.append(
                {
                    "method": f"{name}/{variant}",
                    "estimated_seconds": cost["seconds_per_epoch"] * model.epochs,
                }
            )
            del model
    return {
        "untried_eligible_models": sorted(eligible, key=lambda row: row["estimated_seconds"]),
        "tuning": "Use --hpo_trials 10 in a new --output_dir to optimize validation macro MAE.",
        "budget": "Increase --budget_seconds in a new run to try higher-cost configurations.",
    }
