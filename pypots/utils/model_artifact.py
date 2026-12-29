"""Public model artifact inspection and restoration."""

# License: BSD-3-Clause

from inspect import Parameter, signature
from pathlib import Path

from .artifact import ArtifactFormatError, ArtifactFormatUnsupported, software_versions
from .refusals import refusal
from .tsa_cli_core import MAX_DETAILS_BYTES, encode, load_registry, reason_fields

# The identity of these reasons is (origin, reason), registered in reasons.json under this origin.
ORIGIN = "pypots-cli"

# The check that reports each reason; the CLI counts findings per check (tsa-cli/1 data.checks).
CHECK_OF = {
    "ARTIFACT_FORMAT_LEGACY": "format",
    "ARTIFACT_FORMAT_UNSUPPORTED": "format",
    "ARTIFACT_PAYLOAD_INVALID": "format",
    "ARTIFACT_METADATA_INVALID": "metadata",
    "MODEL_IDENTITY_MISSING": "architecture",
    "MODEL_NOT_REGISTERED": "architecture",
    "MODEL_NAME_CHANGED": "architecture",
    "MODEL_PARAMETER_MISSING": "architecture",
    "MODEL_PARAMETER_UNKNOWN": "architecture",
    "MODEL_PARAMETER_INVALID": "architecture",
    "MODEL_PARAMETER_UNSAFE": "architecture",
    "MODEL_RESTORATION_UNSUPPORTED": "architecture",
    "DEPENDENCY_VERSION_CHANGED": "environment",
    "DEPENDENCY_MISSING": "environment",
    "EXTERNAL_WEIGHTS_REQUIRED": "external_dependencies",
    "ARTIFACT_DIGEST_MISMATCH": "integrity",
    "ARTIFACT_DIGEST_MISSING": "integrity",
}
# Each existing artifact reason has a single context-approved recovery or none.
# Format and constructor producers select the reason by the observed failure.
_ARTIFACT_VARIANT = {
    "ARTIFACT_FORMAT_UNSUPPORTED": "environment",
    "ARTIFACT_FORMAT_LEGACY": "recover",
    "MODEL_NOT_REGISTERED": "environment",
    "MODEL_PARAMETER_MISSING": "environment",
    "MODEL_PARAMETER_UNKNOWN": "environment",
    "MODEL_PARAMETER_INVALID": "environment",
    "MODEL_RESTORATION_UNSUPPORTED": "choice",
    "DEPENDENCY_VERSION_CHANGED": "environment",
    "DEPENDENCY_MISSING": "environment",
    "EXTERNAL_WEIGHTS_REQUIRED": "environment",
    "FILE_INACCESSIBLE": "rerun",
}
_PARAMETER_CHECK = {
    "MODEL_PARAMETER_MISSING": "required",
    "MODEL_PARAMETER_UNKNOWN": "accepted",
    "MODEL_PARAMETER_INVALID": "value",
    "MODEL_PARAMETER_UNSAFE": "runtime_only",
}


def _checks():
    return {
        "format": "compatible",
        "metadata": "compatible",
        "architecture": "not_checked",
        "environment": "not_checked",
        "external_dependencies": "not_checked",
        "runtime": "not_checked",
        "integrity": "not_checked",
    }


def _report(metadata, checks, diagnostics):
    status = "incompatible" if "incompatible" in checks.values() else "warning" if diagnostics else "unknown"
    return {"metadata": metadata, "compatibility": {"status": status, "checks": checks, "diagnostics": diagnostics}}


def _bounded_details(details):
    """Artifact metadata is available in the report; omit optional oversized values, never cut them."""
    values = {}
    for key, value in details.items():
        if value is None and key == "sources":
            continue
        if isinstance(value, list):
            # The whole declaration remains in the artifact's metadata, not in a truncated detail.
            values[key + "_total"] = len(value)
            if len(value) > 20 or any(isinstance(item, dict) and len(item.get("files", [])) > 20 for item in value):
                continue
            value = [
                {**item, "files_total": len(item["files"])} if isinstance(item, dict) and "files" in item else item
                for item in value
            ]
        candidate = {**values, key: value}
        try:
            fits = len(encode(candidate).encode("utf-8")) <= MAX_DETAILS_BYTES
        except (ValueError, UnicodeError):
            fits = False
        if fits:
            values = candidate
    return values


def _diagnostic(reason, message, severity="error", **details):
    registry = load_registry(Path(__file__).with_name("reasons.json"))
    return {
        "severity": severity,
        "message": message,
        **reason_fields(registry, reason, variant=_ARTIFACT_VARIANT.get(reason), details=_bounded_details(details)),
    }


def _refusal(error, reason, details=None):
    """Give an exception the contract attributes of its reason, keeping its type."""
    return refusal(error, reason, variant=_ARTIFACT_VARIANT.get(reason), details=details)


def _format_reason(error):
    """The reason of a failure to read an artifact, or None for a failure this module does not classify."""
    from safetensors import SafetensorError

    from .checkpoint import CheckpointMetadataError, LegacyCheckpointError

    if isinstance(error, LegacyCheckpointError):
        return "ARTIFACT_FORMAT_LEGACY"
    if isinstance(error, ArtifactFormatUnsupported):
        return "ARTIFACT_FORMAT_UNSUPPORTED"
    if isinstance(error, (ArtifactFormatError, CheckpointMetadataError)):
        return "ARTIFACT_METADATA_INVALID"
    if isinstance(error, SafetensorError):
        return "ARTIFACT_PAYLOAD_INVALID"
    return None


def _inaccessible(error, path):
    """A file that exists but cannot be opened or read."""
    return _refusal(error, "FILE_INACCESSIBLE", _bounded_details({"path": str(path)}))


def _architecture(metadata):
    from .artifact_registry import constructor_plan, resolve_restorer, restoration_limit

    saved = metadata["model"]
    task, name = saved["task"], saved["name"]
    if task is None or name is None:
        return (
            "unknown",
            [_diagnostic("MODEL_IDENTITY_MISSING", "The artifact records no model task or name.")],
            None,
        )

    model_class, factory, registered = resolve_restorer(task, name)
    if model_class is None:
        return (
            "incompatible",
            [
                _diagnostic(
                    "MODEL_NOT_REGISTERED",
                    f"Model '{task}/{name}' is not registered in this installation.",
                    task=task,
                    model=name,
                )
            ],
            None,
        )
    diagnostics = []
    if name != model_class.__name__:
        diagnostics.append(
            _diagnostic(
                "MODEL_NAME_CHANGED",
                f"'{name}' is now registered as '{model_class.__name__}'.",
                "warning",
                recorded=name,
                registered=model_class.__name__,
            )
        )
    config = saved["hyperparameters"]
    limit = restoration_limit(task, model_class.__name__, model_class, metadata["state"]["type"], registered=registered)
    if limit is None and config is not None:
        _, issues = constructor_plan(model_class, config, registered=registered)
        recorded = (metadata["environment"].get("software") or {}).get("pypots")
        installed = software_versions().get("pypots")
        diagnostics.extend(
            _diagnostic(
                reason,
                message,
                parameter=param,
                check=_PARAMETER_CHECK[reason],
                recorded_version=recorded,
                installed_version=installed,
            )
            for reason, param, message in issues
        )

    if limit is not None or config is None or not saved["restoration"]["supported"]:
        diagnostics.append(
            _diagnostic(
                "MODEL_RESTORATION_UNSUPPORTED",
                "Construct the matching model with trusted settings and load its weights with model.load(path).",
                limit=limit or saved["restoration"].get("reason"),
                unavailable_parameters=saved["restoration"].get("unavailable_parameters", []),
            )
        )
    if any(item["severity"] == "error" for item in diagnostics):
        return "incompatible", diagnostics, None
    return "warning" if diagnostics else "compatible", diagnostics, (model_class, factory, registered)


def inspect_model(path, *, check_compatibility=False, verify_integrity=False):
    """Inspect a local artifact without loading its tensor payload.

    Parameters
    ----------
    path :
        Path to a new-format .pypots artifact.
    check_compatibility :
        Return preliminary static diagnostics. Differences in versions are
        warnings. Invalid formats return a report with no metadata.
    verify_integrity :
        Stream the raw tensor payload and compare its SHA256 digest with the
        embedded checksum. This does not verify authenticity.

    Returns
    -------
    dict
        JSON metadata by default, or a report with metadata and diagnostics.

    Notes
    -----
    No model is instantiated, no tensor is materialized, and no external
    resource is downloaded.
    """
    from safetensors import SafetensorError

    from .checkpoint import CheckpointMetadataError, inspect_checkpoint, verify_checkpoint_integrity

    checks = _checks()
    try:
        metadata = inspect_checkpoint(path)
    except (ArtifactFormatError, CheckpointMetadataError, SafetensorError) as error:
        reason = _format_reason(error)
        if not check_compatibility and not verify_integrity:
            raise _refusal(error, reason)
        if reason == "ARTIFACT_METADATA_INVALID":
            checks["metadata"] = "incompatible"
        else:
            checks.update(format="incompatible", metadata="not_checked")
        return _report(None, checks, [_diagnostic(reason, str(error))])
    except OSError as error:
        if isinstance(error, FileNotFoundError):
            raise
        raise _inaccessible(error, path)
    if not check_compatibility and not verify_integrity:
        return metadata

    diagnostics = []
    if check_compatibility:
        checks["architecture"], model_diagnostics, _ = _architecture(metadata)
        diagnostics.extend(model_diagnostics)
        current = software_versions()
        saved = metadata["environment"]["software"]
        checks["environment"] = "compatible" if saved.get("pypots") and saved.get("torch") else "unknown"
        for name, saved_version in saved.items():
            if saved_version is not None and current.get(name) is not None and saved_version != current[name]:
                checks["environment"] = "warning"
                diagnostics.append(
                    _diagnostic(
                        "DEPENDENCY_VERSION_CHANGED",
                        f"Saved with {name} {saved_version}; current version is {current[name]}.",
                        "warning",
                        dependency=name,
                        saved_version=saved_version,
                        current_version=current[name],
                    )
                )
            elif saved_version is not None and name in current and current[name] is None:
                checks["environment"] = "warning"
                diagnostics.append(
                    _diagnostic(
                        "DEPENDENCY_MISSING",
                        f"Saved with {name}, which is not installed here.",
                        "warning",
                        dependency=name,
                        saved_version=saved_version,
                    )
                )
        dependencies = metadata["state"]["external_dependencies"]
        pretrained = metadata["provenance"].get("pretrained_backbones")
        if dependencies or pretrained or metadata["state"]["type"] == "partial":
            checks["external_dependencies"] = "unknown"
            diagnostics.append(
                _diagnostic(
                    "EXTERNAL_WEIGHTS_REQUIRED",
                    "Verify the required pretrained sources with the environment that will construct the model.",
                    "warning",
                    sources=dependencies or pretrained,
                )
            )
        else:
            checks["external_dependencies"] = "compatible" if dependencies == [] else "unknown"
    if verify_integrity:
        try:
            checks["integrity"] = verify_checkpoint_integrity(path, metadata)
        except OSError as error:
            raise _inaccessible(error, path)
        if checks["integrity"] == "incompatible":
            diagnostics.append(
                _diagnostic(
                    "ARTIFACT_DIGEST_MISMATCH", "The tensor payload does not match the recorded SHA-256 digest."
                )
            )
        elif checks["integrity"] == "not_checked":
            diagnostics.append(
                _diagnostic(
                    "ARTIFACT_DIGEST_MISSING",
                    "The artifact records no payload digest, so its integrity cannot be verified.",
                )
            )
    return _report(metadata, checks, diagnostics)


def load_model(path, *, device="cpu"):
    """Restore a model from a self-describing PyPOTS artifact.

    Parameters
    ----------
    path :
        Local path to a PyPOTS artifact with full tensor state and a registered
        reconstruction rule. Legacy PyTorch files require instance-level migration.
    device :
        Local device override, defaulting to CPU.

    Returns
    -------
    BaseModel
        The reconstructed model in evaluation mode. The optimizer contains
        freshly initialized runtime state.

    Notes
    -----
    PyPOTS never downloads external weights on this path. For an artifact
    requiring them, construct the model yourself and use its load method.
    """
    from safetensors import SafetensorError

    from .artifact_registry import constructor_plan
    from .checkpoint import CheckpointMetadataError, load_checkpoint
    from .logging import quiet_logging

    try:
        checkpoint = load_checkpoint(path)
    except (ArtifactFormatError, CheckpointMetadataError, SafetensorError) as error:
        raise _refusal(error, _format_reason(error))
    except ValueError as error:
        # The remaining checks of the loader compare the stored tensors with their declaration.
        raise _refusal(error, "ARTIFACT_PAYLOAD_INVALID")
    except OSError as error:
        if isinstance(error, FileNotFoundError):
            raise
        raise _inaccessible(error, path)
    metadata = checkpoint["metadata"]
    _, diagnostics, plan = _architecture(metadata)
    if plan is None:
        errors = [item for item in diagnostics if item["severity"] == "error"]
        raise _refusal(
            ValueError(" ".join(f"{item['reason']}: {item['message']}" for item in errors)),
            errors[0]["reason"],
            errors[0].get("details"),
        )
    model_class, factory, registered = plan
    config, issues = constructor_plan(
        model_class, metadata["model"]["hyperparameters"], registered=registered, construct=True
    )
    if issues:
        reason, parameter, _ = issues[0]
        raise _refusal(
            ValueError(" ".join(f"{code}: {text}" for code, _, text in issues)),
            reason,
            {"parameter": parameter, "check": _PARAMETER_CHECK[reason]},
        )
    parameters = signature(factory).parameters
    takes_keywords = any(parameter.kind is Parameter.VAR_KEYWORD for parameter in parameters.values())
    if "device" in parameters or takes_keywords and "device" in signature(model_class).parameters:
        config["device"] = device
    if "verbose" in parameters:
        config["verbose"] = False
    with quiet_logging(True):
        instance = factory(**config)
        if type(instance) is not model_class:
            raise TypeError("Registered factory did not return the registered model type.")
        instance._apply_checkpoint(checkpoint)
    return instance
