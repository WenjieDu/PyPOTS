"""
CLI command for model management (list, describe, inspect, config).
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import os
from math import prod

import click

from pypots.utils.refusals import refusal

from . import model_payloads as views
from .agent_contract import CommandError, machine_requested, publish, report
from .base import safe_print

TASK_CHOICES = ["imputation", "classification", "forecasting", "anomaly_detection", "clustering", "representation"]


def save_yaml(data: dict, path: str):
    """Save a dictionary as a YAML file."""
    try:
        import yaml
    except ImportError:
        raise ImportError("PyYAML is required to save YAML config files. Install it with: pip install pyyaml")
    with views.config_writer(open(path, "w", encoding="utf-8"), data, path) as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    from ..utils.logging import logger

    logger.info(f"Config template saved to {path}")


_save_yaml = save_yaml


def _format_file_size(size_bytes: int) -> str:
    """Format a file size in bytes to a human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if size_bytes < 1024:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.2f} TB"


@click.group(name="model", help="Model facts and management: list, describe, profile, inspect, config")
def model():
    """Model management operations: list, describe, inspect, config."""


def _print_capabilities(capabilities):
    safe_print("\nCapabilities:")
    if not capabilities:
        safe_print("  (No capabilities declared)")
    for key, entry in capabilities.items():
        safe_print(f"  {key}: {entry['value']}")
        if entry["note"]:
            safe_print(f"    {entry['note']}")


@model.command(name="profile", help="Alias for the capabilities in model describe")
@click.option("--task", required=True, type=click.Choice(TASK_CHOICES))
@click.option("--name", required=True)
@click.option("--json", "json_output", is_flag=True)
@click.pass_context
def model_profile(ctx, task, name, json_output):
    """Print the capabilities declared in the model's docstring."""
    json_output = json_output or machine_requested()
    from ..model_docs import describe_model

    try:
        capabilities = describe_model(task, name)["capabilities"]
    except (ImportError, OSError, ValueError) as error:
        if json_output:
            if machine_requested():
                raise CommandError(str(error), target="--name", fix="Run pypots-cli model list --json.") from error
            click.echo(json.dumps({"status": "error", "error": str(error)}))
        else:
            safe_print(str(error))
        ctx.exit(1)
    if json_output:
        if machine_requested():
            publish({"capabilities": views.capabilities(capabilities)})
        else:
            click.echo(json.dumps(capabilities, ensure_ascii=False, allow_nan=False))
    else:
        _print_capabilities(capabilities)


@model.command(name="list", help="List available models, optionally filtered by task")
@click.option("--task", default=None, type=click.Choice(TASK_CHOICES), help="Task type to filter models")
@click.option("--json", "json_output", is_flag=True, help="Emit a JSON array of model summaries")
def model_list(task, json_output):
    """List available models, optionally filtered by task."""
    json_output = json_output or machine_requested()
    if json_output:
        from ..model_docs import list_model_docs

        models = list_model_docs(task)
        if machine_requested():
            for row in models:
                row["capabilities"] = views.capabilities(row["capabilities"])
            publish({"models": models})
        else:
            click.echo(json.dumps(models, ensure_ascii=False, allow_nan=False))
        return

    from .utils import SUPPORTED_TASKS, list_available_models

    models = list_available_models(task)

    safe_print("\n" + "=" * 70)
    safe_print(f"{'Task':<25} {'Count':<8} {'Models'}")
    safe_print("=" * 70)
    for task_name in SUPPORTED_TASKS:
        if task_name not in models:
            continue
        model_list_items = models[task_name]
        count = len(model_list_items)
        names_str = ", ".join(model_list_items) if model_list_items else "(none)"
        safe_print(f"{task_name:<25} {count:<8} {names_str}")
    safe_print("=" * 70 + "\n")


@model.command(name="describe", help="Show detailed information about a specific model")
@click.option("--name", required=True, type=str, help="Model class name (e.g. SAITS, BRITS)")
@click.option("--task", required=True, type=click.Choice(TASK_CHOICES), help="Task type to specify the model")
@click.option("--json", "json_output", is_flag=True, help="Emit machine-readable model documentation")
@click.pass_context
def model_describe(ctx, name, task, json_output):
    """Show detailed information about a specific model."""
    json_output = json_output or machine_requested()
    if json_output:
        from ..model_docs import describe_model

        try:
            value = describe_model(task, name)
        except (ImportError, OSError, ValueError) as error:
            if machine_requested():
                raise CommandError(str(error), target="--name", fix="Run pypots-cli model list --json.") from error
            click.echo(json.dumps({"status": "error", "error": str(error)}, ensure_ascii=False))
            ctx.exit(1)
        if machine_requested():
            publish(views.description(value))
        else:
            click.echo(json.dumps(value, ensure_ascii=False, allow_nan=False))
        return

    from ..model_docs import parse_model_docstring
    from .utils import get_model_class, get_model_init_params

    model_class = get_model_class(task, name)

    # Print model docstring
    safe_print("\n" + "=" * 70)
    safe_print(f"Model: {name}  |  Task: {task}")
    safe_print("=" * 70)

    docstring = model_class.__doc__
    if docstring:
        safe_print("\nDescription:")
        safe_print(docstring.partition("\n    Capabilities\n")[0].rstrip())
    else:
        safe_print("\n(No docstring available)")

    _print_capabilities(parse_model_docstring(docstring)["capabilities"])

    # Print __init__ parameters
    params = get_model_init_params(task, name)
    if params:
        safe_print("-" * 70)
        safe_print(f"{'Parameter':<25} {'Type':<30} {'Default'}")
        safe_print("-" * 70)
        for param_name, info in params.items():
            type_str = info.get("type", "-")
            default_str = repr(info["default"]) if "default" in info else "(required)"
            safe_print(f"{param_name:<25} {type_str:<30} {default_str}")
        safe_print("-" * 70 + "\n")
    else:
        safe_print("(No __init__ parameters found)\n")


@model.command(name="inspect", help="Inspect a saved .pypots model file")
@click.option("--path", required=True, type=click.Path(exists=True), help="Path to a saved .pypots model file")
@click.option("--trusted-legacy", is_flag=True, help="Allow code-executing legacy deserialization; trusted files only.")
@click.option("--check-compatibility", is_flag=True, help="Report preliminary static compatibility diagnostics.")
@click.option("--verify-integrity", is_flag=True, help="Stream and verify the tensor-payload SHA256 digest.")
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def model_inspect(path, trusted_legacy, check_compatibility, verify_integrity, as_json):
    """Inspect a model artifact without loading its weights by default."""
    as_json = as_json or machine_requested()
    from ..utils.model_artifact import inspect_model

    checked = check_compatibility or verify_integrity
    data = {}
    try:
        shapes = {}
        if trusted_legacy and machine_requested() and not checked:
            # A pickle dictionary can imitate a v1 header. Only a static read establishes identity.
            from ..utils.checkpoint import LegacyCheckpointError

            try:
                found = inspect_model(path)
            except LegacyCheckpointError:
                pass
            else:
                publish({"artifacts": [views.observed(path, "model")], "checks": [], "identity": _identity(found)})
                return
        if trusted_legacy:
            if check_compatibility or verify_integrity:
                raise click.UsageError("Static compatibility and integrity checks require a new-format artifact.")
            from ..utils.checkpoint import load_checkpoint

            checkpoint = load_checkpoint(path, trusted_legacy=True)
            if not isinstance(checkpoint, dict):
                raise refusal(
                    TypeError("Full-module legacy files must be migrated with BaseModel.load() and save()."),
                    "ARTIFACT_FORMAT_LEGACY",
                    variant="recover",
                )
            found = checkpoint.get("metadata")
            legacy = checkpoint if found is None else found
            if not isinstance(legacy, dict):
                raise refusal(ValueError("Invalid legacy metadata mapping."), "ARTIFACT_METADATA_INVALID")
            for key in ("model_class", "pypots_version"):
                if key in legacy and not isinstance(legacy[key], str):
                    raise refusal(ValueError(f"Invalid legacy {key}."), "ARTIFACT_METADATA_INVALID")
            if "model_class" in legacy:
                data["legacy"] = {"model": legacy["model_class"]}
                if "pypots_version" in legacy:
                    data["legacy"]["package_version"] = legacy["pypots_version"]
                _text_fields(data["legacy"], "legacy")
            if not as_json:
                shapes = {
                    name: list(tensor.shape)
                    for name, tensor in checkpoint.get("model_state_dict", {}).items()
                    if hasattr(tensor, "shape")
                }
            if found is None and not machine_requested():
                # Only the old descriptive fields, never arbitrary object conversion.
                from ..utils.artifact import normalize_metadata

                found = normalize_metadata(
                    {
                        key: checkpoint[key]
                        for key in ("model_class", "pypots_version", "hyperparameters", "save_timestamp")
                        if key in checkpoint
                    }
                )
        else:
            found = inspect_model(path, check_compatibility=check_compatibility, verify_integrity=verify_integrity)
            if not as_json and (not (check_compatibility or verify_integrity) or found["metadata"] is not None):
                from ..utils.checkpoint import checkpoint_tensor_shapes

                shapes = checkpoint_tensor_shapes(path)
        if not as_json:
            click.echo(f"Model file: {path}")
            click.echo(f"File size: {_format_file_size(os.path.getsize(path))}")
        if not trusted_legacy:
            metadata = found["metadata"] if checked else found
            if metadata is not None:
                data["identity"] = _identity(metadata)
        if machine_requested():
            data["artifacts"] = [views.observed(path, "model")]
            data["checks"] = _checker_data(found, check_compatibility, verify_integrity) if checked else []
            if checked:
                report([_finding(item) for item in found["compatibility"]["diagnostics"]])
            publish(data)
        else:
            click.echo(json.dumps(found, indent=2, ensure_ascii=True, allow_nan=False))
        if shapes:
            size = sum(prod(shape) for shape in shapes.values())
            click.echo(f"\nModel state dict ({len(shapes)} layers, {size:,} parameters):")
            for name, shape in shapes.items():
                safe_print(f"{name!r:<50} {shape}")
    except click.ClickException:
        raise
    except Exception as e:
        if reason := getattr(e, "reason", None):
            if machine_requested() and reason.startswith("ARTIFACT_"):
                publish({"artifacts": [views.observed(path, "model")]})
            message = _metadata_message(str(e)) if reason == "ARTIFACT_METADATA_INVALID" else str(e)
            raise CommandError(
                f"Cannot read model file '{path}': {message}",
                category=e.category,
                reason=reason,
                target="--path",
                details=getattr(e, "details", None),
                protects=getattr(e, "protects", None),
                fix=getattr(e, "fix", None),
                requires_approval=getattr(e, "requires_approval", None),
                fix_commands=getattr(e, "fix_commands", None),
            ) from None
        if not trusted_legacy and not isinstance(e, (OSError, ValueError)):
            raise  # a defect, not an unreadable file: reported as INTERNAL
        if trusted_legacy and not isinstance(e, OSError):
            raise refusal(
                click.ClickException("Cannot read legacy checkpoint metadata."), "ARTIFACT_METADATA_INVALID"
            ) from None
        raise click.ClickException(
            f"Failed to inspect model file '{path}': {e}. Check that --path points to a readable PyPOTS checkpoint."
        ) from e
    failed = checked and any(item["severity"] == "error" for item in found["compatibility"]["diagnostics"])
    if failed and not machine_requested():
        raise click.exceptions.Exit(1)


def _text_fields(value, field):
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except ValueError:
        raise refusal(ValueError(f"Invalid text in {field}."), "ARTIFACT_METADATA_INVALID") from None


def _identity(metadata):
    model = metadata["model"]
    restoration = model["restoration"]
    if restoration.get("reason") is not None and not isinstance(restoration["reason"], str):
        raise refusal(ValueError("Invalid model.restoration.reason."), "ARTIFACT_METADATA_INVALID")
    identity = {
        **metadata["identity"],
        "model": model["name"],
        "task": model["task"],
        "format_version": metadata["format"]["version"],
        "restoration_supported": restoration["supported"],
        "state_type": metadata["state"]["type"],
        "software": [{"package": key, "version": value} for key, value in metadata["environment"]["software"].items()],
    }
    _text_fields(identity, "identity")
    return identity


def _metadata_message(message):
    if "Duplicate checkpoint metadata key" in message:
        return "Duplicate checkpoint metadata key."
    return message


def _finding(item):
    # Keep the finding, never copy caller-supplied constructor or dependency details into the envelope.
    reason = item["reason"]
    if reason == "ARTIFACT_METADATA_INVALID":
        return {**item, "message": _metadata_message(item["message"])}
    if reason in {"MODEL_RESTORATION_UNSUPPORTED", "EXTERNAL_WEIGHTS_REQUIRED"}:
        return {
            **item,
            "details": {key: value for key, value in item.get("details", {}).items() if key.endswith("_total")},
        }
    if reason in {"MODEL_PARAMETER_UNKNOWN", "MODEL_PARAMETER_INVALID"}:
        return {
            **item,
            "message": "Check model.hyperparameters against the installed constructor.",
            "details": {key: value for key, value in item.get("details", {}).items() if key != "parameter"},
        }
    return item


def _checker_data(found, check_compatibility, verify_integrity):
    """Map the artifact check values to tsa-cli/1 check states; the findings are diagnostics."""
    from ..utils.model_artifact import CHECK_OF

    values = found["compatibility"]["checks"]
    requested = ["format", "metadata"]
    if check_compatibility:
        requested += ["architecture", "environment", "external_dependencies"]
    if verify_integrity:
        requested.append("integrity")
    counts = {name: {"errors": 0, "warnings": 0} for name in requested}
    for item in found["compatibility"]["diagnostics"]:
        if (check := CHECK_OF.get(item.get("reason"))) in counts and item["severity"] in ("error", "warning"):
            counts[check][f"{item['severity']}s"] += 1
    checks, blocking = [], None
    for name in requested:
        errors, warnings = counts[name]["errors"], counts[name]["warnings"]
        if values[name] == "not_checked":
            state = "not_executed"
        elif errors:
            state = "findings"
        elif values[name] == "unknown":
            state = "inconclusive"
        else:
            state = "findings" if warnings else "passed"
        checks.append(
            {"check": name, "state": state, "errors": errors, "warnings": warnings, "compatibility": values[name]}
        )
        if state == "not_executed" and not errors and blocking:
            checks[-1]["blocked_by"] = blocking
        if name in ("format", "metadata") and errors and blocking is None:
            blocking = name
    return checks


@model.command(name="config", help="Generate a template configuration file for a model")
@click.option("--name", required=True, type=str, help="Model class name (e.g. SAITS, BRITS)")
@click.option("--task", required=True, type=click.Choice(TASK_CHOICES), help="Task type to specify the model")
@click.option(
    "--output", default=None, type=str, help="Output file path for generated config (supports .yaml, .yml, .json)"
)
def model_config(name, task, output):
    """Generate a template configuration file for a model."""
    from .utils import generate_model_config_template, list_available_models

    if name not in list_available_models(task)[task]:
        raise CommandError(
            f"Unknown model name {name!r} for {task}.", target="--name", fix="Run pypots-cli model list --json."
        )
    template = generate_model_config_template(task, name)

    if output:
        ext = os.path.splitext(output)[1].lower()
        if ext in (".yaml", ".yml"):
            save_yaml(template, output)
        elif ext == ".json":
            with views.config_writer(open(output, "w", encoding="utf-8"), template, output) as f:
                json.dump(template, f, indent=2, default=str)

            from ..utils.logging import logger

            logger.info(f"Config template saved to {output}")
        else:
            raise ValueError(f"Unsupported output format '{ext}'. Use .yaml, .yml, or .json.")
        publish({"task": template["task"], "model": template["model"]["name"], "artifacts": []})
    elif machine_requested():
        publish({"task": template["task"], **views.configuration(template), "artifacts": []})
    else:
        # Print to stdout: prefer YAML, fall back to JSON
        try:
            import yaml

            safe_print(yaml.dump(template, default_flow_style=False, sort_keys=False, allow_unicode=False))
        except ImportError:
            safe_print(json.dumps(template, indent=2, default=str))
