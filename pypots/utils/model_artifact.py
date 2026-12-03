"""Public read-only model artifact inspection."""

# License: BSD-3-Clause

from .artifact import software_versions


def inspect_model(path, *, check_compatibility=False, verify_integrity=False):
    """Inspect a versioned model artifact without loading its tensor payload.

    Parameters
    ----------
    path :
        Path to a new-format .pypots artifact.
    check_compatibility :
        Return an additional preliminary static compatibility report. Version
        differences alone are warnings; runtime checks are never implied.
    verify_integrity :
        Stream the raw tensor payload and compare its SHA256 digest with the
        embedded checksum. This is not an authenticity or runtime check.

    Returns
    -------
    dict
        JSON metadata by default, or a report with metadata and diagnostics.

    Notes
    -----
    Legacy pickle artifacts are refused. No model is instantiated, no tensor
    is materialized, and no external resource is downloaded.
    """
    from .checkpoint import inspect_checkpoint, verify_checkpoint_integrity

    metadata = inspect_checkpoint(path)
    if not check_compatibility and not verify_integrity:
        return metadata

    diagnostics = []
    checks = {
        "format": "compatible",
        "metadata": "compatible",
        "architecture": "unknown",
        "environment": "unknown",
        "external_dependencies": "unknown",
        "runtime": "not_checked",
        "integrity": "not_checked",
    }
    if check_compatibility:
        current = software_versions()
        saved = metadata["environment"]["software"]
        for name, saved_version in saved.items():
            if (
                name in current
                and current[name] is not None
                and saved_version is not None
                and saved_version != current[name]
            ):
                diagnostics.append(
                    {
                        "code": "PYPOTS_VERSION_CHANGED" if name == "pypots" else "DEPENDENCY_VERSION_CHANGED",
                        "severity": "warning",
                        "dependency": name,
                        "saved_version": saved_version,
                        "current_version": current[name],
                    }
                )
        if diagnostics:
            checks["environment"] = "warning"
        if not metadata["model"]["restoration"]["supported"]:
            diagnostics.append(
                {
                    "code": "RESTORATION_NOT_ESTABLISHED",
                    "severity": "warning",
                    "reason": metadata["model"]["restoration"].get("reason"),
                }
            )
        if metadata["state"]["type"] == "partial":
            diagnostics.append({"code": "PARTIAL_STATE", "severity": "warning"})
    else:
        for key in ("architecture", "environment", "external_dependencies"):
            checks[key] = "not_checked"
    if verify_integrity:
        checks["integrity"] = verify_checkpoint_integrity(path, metadata)
        if checks["integrity"] == "incompatible":
            diagnostics.append({"code": "INTEGRITY_CHECK_FAILED", "severity": "error"})
        elif checks["integrity"] == "not_checked":
            diagnostics.append({"code": "INTEGRITY_DIGEST_MISSING", "severity": "warning"})
    status = "incompatible" if "incompatible" in checks.values() else "warning" if diagnostics else "unknown"
    return {
        "metadata": metadata,
        "compatibility": {
            "status": status,
            "checks": checks,
            "diagnostics": diagnostics,
        },
    }
