"""Bind resume state and assemble forecast selection receipts."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json

from ai4ts.data_protocols.preparation.registry import file_sha256
from ai4ts.evaluation import FORECAST_PROTOCOL_VERSION
from ai4ts.evaluation.receipts import check_artifacts, read_json, recover_pending
from ai4ts.evaluation.receipts import commit_selection as commit_receipt

from pypots.utils.refusals import refusal, resume_variant

from .artifacts import run_lock
from .attempts import require_selection_open
from .configuration import _feature_names, _override_paths
from .inputs import _SCHEDULE, scheduled_variants


def commit_selection(run, receipt, selector, *, prior_sha256=None):
    """Commit an external selector's validation choice under the run lock.

    Supply the digest of the selection the decision used to detect stale changes.
    The returned digest binds the final receipt to the run manifest.
    """
    with run_lock(run):
        recover_pending(run)
        prior = file_sha256(run / "selection.json") if prior_sha256 is None else prior_sha256
        return _commit(run, receipt, selector=selector, prior_sha256=prior)


def _commit(run, receipt, *, selector, prior_sha256):
    manifest = read_json(run / "manifest.json")
    if manifest["test_access"] or manifest.get("failed_test_attempts"):
        digest = manifest["artifacts"]["selection.json"]
        if (
            prior_sha256 == digest == file_sha256(run / "selection.json")
            and read_json(run / "selection.json") == receipt
        ):
            return digest
        require_selection_open(run)
    return commit_receipt(run, receipt, selector=selector, prior_sha256=prior_sha256)


def recover_selection(run):
    """Finish a pending selection commit, including a legacy workflow handoff."""
    pending = run / ".workflow-selection.json"
    recover_pending(run)
    if pending.is_file():
        with run_lock(run):
            if pending.is_file():
                update = read_json(pending)
                receipt = json.loads(update["receipt"])
                selector = {
                    "name": "agentictsa",
                    "metric": receipt["selection_metric"],
                    "tie_rule": receipt["tie_rule"],
                }
                return _commit(run, receipt, selector=selector, prior_sha256=update["prior_sha256"])
    return None


def read_selection_run(output, state_path, resume, identity, source, baselines_only, names, variants, configs):
    """Validate saved state and resolve candidate override paths."""
    manifest_path = output / "manifest.json"
    recover_pending(output)
    previous = read_json(manifest_path) if manifest_path.is_file() else None
    require_selection_open(output)
    state = (
        read_json(state_path)
        if resume
        else {
            "task": "forecasting",
            "identity": identity,
            "candidates": {},
            "commands": [],
            "source": str(source.resolve()),
        }
    )
    if state["identity"] != identity:
        raise refusal(
            ValueError("Run inputs or execution settings changed. Use the original settings or a new --output_dir."),
            "RUN_RESUME_MISMATCH",
            variant=resume_variant(output / "plan.json", state),
            details={"field": "identity"},
        )
    if baselines_only and state["candidates"]:
        raise refusal(
            ValueError("This run already has candidates. Use a new --output_dir for --baselines_only."),
            "RUN_RESUME_MISMATCH",
            variant="bound_config_changed",
            details={"field": "baselines_only"},
        )
    if "variant_schedule" not in identity:
        names = list(dict.fromkeys([*state["candidates"], *names]))
    elif resume and (not isinstance(state.get("candidates"), dict) or set(state["candidates"]) != set(names)):
        raise refusal(
            ValueError("Restore the scheduled candidates or start a new run."),
            "RUN_RESUME_MISMATCH",
            variant="bound_config_changed",
            details={"field": "variant_schedule"},
        )
    paths = {name: _override_paths(configs, name, scheduled_variants(identity, name)) for name in names}
    for name, options in paths.items():
        hashes = {variant: {path.name: file_sha256(path) for path in files} for variant, files in options.items()}
        if name in state["candidates"] and hashes != state["candidates"][name]:
            raise refusal(
                ValueError(f"{name} configuration changed. Restore the original configs or use a new --output_dir."),
                "RUN_RESUME_MISMATCH",
                variant="bound_config_changed",
                message="Candidate configuration hashes differ from the recorded run.",
                details={"field": "candidate_config"},
            )
        state["candidates"][name] = hashes
    if previous is not None and previous.get("selection_status") == "completed":
        check_artifacts(output, previous)
    if previous is not None:
        state["commands"] = previous["commands"]

    return manifest_path, previous, [], state, names, paths


def selection_protocol(plan, train, registry, positions, identity, orchestrator_id, selection_metric, tie_margin):
    """Describe the selection protocol from the frozen settings and inputs."""
    return {
        **({"orchestrator": orchestrator_id} if orchestrator_id is not None else {}),
        **{key: identity[key] for key in _SCHEDULE if key in identity},
        "version": FORECAST_PROTOCOL_VERSION,
        "positions_sha256": positions.sha256,
        "phase": "select",
        "task": "forecasting",
        "evaluation_role": "val",
        "preprocessing": "standard-v1",
        "selection_metric": selection_metric,
        **({"tie_margin": tie_margin} if tie_margin else {}),
        "scale": "raw",
        "time_basis": plan["time_basis"],
        "window_size": train["registry"].window_size,
        "window_stride": train["registry"].window_stride,
        "n_pred_steps": registry.n_pred_steps,
        "split_policy": plan["split"]["policy"],
        "target_features": registry.target_features,
        "input_variants": {variant: _feature_names(train, variant) for variant in identity["variants"]},
        "seasonal_period": identity["seasonal_period"],
        "budget_seconds": identity["budget_seconds"],
        "max_epochs": identity["max_epochs"],
        "hpo_trials": identity["hpo_trials"],
        "seed": identity["seed"],
        "device": identity["device"],
    }


def selection_summary(status, winner, baselines_only, baselines, records, budget, next_steps):
    """Return the selection outcome and lightweight candidate diagnostics."""
    return {
        "status": status,
        "selected_method": winner["method"],
        **({"baselines_only": True} if baselines_only else {}),
        "validation": [
            {
                "method": row["method"],
                "status": row["status"],
                "macro_mae": row.get("validation", {}).get("macro_mae"),
                **({"message": row["message"]} if "message" in row else {}),
            }
            for row in [*baselines, *records]
        ],
        "budget": budget,
        "costs": [
            {
                key: row.get(key)
                for key in (
                    "model",
                    "variant",
                    "seconds_per_epoch",
                    "actual_seconds_per_epoch",
                    "epochs",
                    "best_epoch",
                    "stop_reason",
                    "still_improving",
                )
            }
            for row in records
            if row.get("kind", "trained") == "trained"
        ],
        "next_steps": next_steps,
    }
