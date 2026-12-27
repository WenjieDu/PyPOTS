"""Public model artifact inspection and restoration."""

# License: BSD-3-Clause

from inspect import Parameter, signature

from .artifact import ArtifactFormatError, software_versions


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


def _diagnostic(code, message, severity="error", **details):
    return {"code": code, "severity": severity, "message": message, **details}


def _architecture(metadata):
    from .artifact_registry import constructor_plan, resolve_restorer, restoration_limit

    saved = metadata["model"]
    task, name = saved["task"], saved["name"]
    if task is None or name is None:
        return (
            "unknown",
            [_diagnostic("MODEL_IDENTITY_UNKNOWN", "The artifact has no registered model identity.")],
            None,
        )

    model_class, factory, registered = resolve_restorer(task, name)
    if model_class is None:
        return (
            "incompatible",
            [_diagnostic("MODEL_NOT_REGISTERED", f"Model '{task}/{name}' is unavailable. Check for a rename.")],
            None,
        )
    diagnostics = []
    if name != model_class.__name__:
        diagnostics.append(
            _diagnostic("MODEL_RENAMED", f"'{name}' is now registered as '{model_class.__name__}'.", "warning")
        )
    config = saved["hyperparameters"]
    limit = restoration_limit(task, model_class.__name__, model_class, metadata["state"]["type"], registered=registered)
    if limit is None and config is not None:
        _, issues = constructor_plan(model_class, config, registered=registered)
        diagnostics.extend(_diagnostic(code, message, parameter=param) for code, param, message in issues)

    if limit is not None or config is None or not saved["restoration"]["supported"]:
        diagnostics.append(
            _diagnostic(
                "RESTORATION_UNSUPPORTED",
                "Construct the matching model with trusted settings and load its weights with model.load(path).",
                reason=limit or saved["restoration"].get("reason"),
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

    from .checkpoint import (
        CheckpointMetadataError,
        LegacyCheckpointError,
        inspect_checkpoint,
        verify_checkpoint_integrity,
    )

    checks = _checks()
    try:
        metadata = inspect_checkpoint(path)
    except (ArtifactFormatError, CheckpointMetadataError, SafetensorError) as error:
        if not check_compatibility:
            raise
        if isinstance(error, CheckpointMetadataError):
            checks["metadata"] = "incompatible"
            code = "INVALID_ARTIFACT_METADATA"
        else:
            checks.update(format="incompatible", metadata="not_checked")
            if isinstance(error, LegacyCheckpointError):
                code = "LEGACY_FORMAT_UNSAFE"
            elif isinstance(error, ArtifactFormatError):
                code = "UNSUPPORTED_FORMAT_VERSION"
            else:
                code = "INVALID_SAFETENSORS"
        return _report(None, checks, [_diagnostic(code, str(error))])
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
                        "PYPOTS_VERSION_CHANGED" if name == "pypots" else "DEPENDENCY_VERSION_CHANGED",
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
                    _diagnostic("DEPENDENCY_NOT_AVAILABLE", f"Saved with {name}, which is unavailable here.", "warning")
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
        checks["integrity"] = verify_checkpoint_integrity(path, metadata)
        if checks["integrity"] == "incompatible":
            diagnostics.append({"code": "INTEGRITY_CHECK_FAILED", "severity": "error"})
        elif checks["integrity"] == "not_checked":
            diagnostics.append({"code": "INTEGRITY_DIGEST_MISSING", "severity": "warning"})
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
    from .artifact_registry import constructor_plan
    from .checkpoint import load_checkpoint
    from .logging import quiet_logging

    checkpoint = load_checkpoint(path)
    metadata = checkpoint["metadata"]
    _, diagnostics, plan = _architecture(metadata)
    if plan is None:
        errors = [f"{item['code']}: {item['message']}" for item in diagnostics if item["severity"] == "error"]
        raise ValueError(" ".join(errors))
    model_class, factory, registered = plan
    config, issues = constructor_plan(
        model_class, metadata["model"]["hyperparameters"], registered=registered, construct=True
    )
    if issues:
        raise ValueError(f"Invalid constructor parameters: {issues}")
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
