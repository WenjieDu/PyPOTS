"""Read source-bound model facts without importing a model or a numerical backend.

Profile JSON is generated; regenerate with python -m pypots.model_profiles.generate.
"""

import hashlib
import json
import re
from pathlib import Path, PurePosixPath

from ..version import __version__

__all__ = ["check_model_context", "get_model_profile", "list_profiles", "model_profile_reference"]

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_TASKS = {"imputation", "classification", "forecasting", "clustering", "anomaly_detection", "representation"}
_ID = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,79}\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_STATES = {"supported", "unsupported", "unknown"}
_LEVELS = {"documented", "source_inspected", "locally_verified"}
_PROFILE_ID = ("task", "model", "package_version", "profile_sha256", "evidence_state")


def _identifier(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("Expected a model/task identifier, not a path")
    return value


def _task(value):
    if _identifier(value) not in _TASKS:
        raise ValueError(f"Unknown task {value!r}. Set --task to one of {sorted(_TASKS)}.")
    return value


def _package_path(relative):
    if not isinstance(relative, str) or "\\" in relative:
        raise ValueError("Invalid package-relative evidence path")
    path = PurePosixPath(relative)
    if path.is_absolute() or not path.parts or any(part in {".", ".."} for part in path.parts):
        raise ValueError("Evidence must stay inside the package")
    current = _PACKAGE_ROOT
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Symbolic links are not profile evidence")
    return current


def _read(path, limit):
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Profile or evidence exceeds its read limit")
    return raw


def _pairs(items):
    value = {}
    for key, item in items:
        if key in value:
            raise ValueError("Duplicate JSON field")
        value[key] = item
    return value


def _invalid_constant(value):
    raise ValueError("Non-finite JSON value: " + value)


def _record(raw, task, name):
    try:
        value = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_invalid_constant)
        json.dumps(value, allow_nan=False)
    except RecursionError as error:
        raise ValueError("Profile JSON is nested too deeply") from error
    if not isinstance(value, dict) or type(value.get("schema_version")) is not int or value["schema_version"] != 1:
        raise ValueError("Unsupported profile schema_version")
    if value.get("task") != task or value.get("model") != name:
        raise ValueError("Profile identity differs from its package path")
    for field in ("summary", "implementation"):
        if not isinstance(value.get(field), str) or not value[field]:
            raise ValueError("Missing profile field: " + field)
    if not re.fullmatch(r"pypots(?:\.[A-Za-z_][A-Za-z0-9_]*)+", value["implementation"]):
        raise ValueError("Invalid implementation import path")
    for field in ("inputs", "time", "missingness", "outputs", "claims", "evidence"):
        if not isinstance(value.get(field), dict) or not value[field]:
            raise ValueError("Expected a nonempty profile object: " + field)
    for field in ("preprocessing", "limitations", "sources"):
        if (
            not isinstance(value.get(field), list)
            or not value[field]
            or not all(isinstance(item, str) and item for item in value[field])
        ):
            raise ValueError("Expected a nonempty text list: " + field)
    for key, evidence in value["evidence"].items():
        _identifier(key)
        if not isinstance(evidence, dict) or evidence.get("kind") != "source":
            raise ValueError("Expected source evidence")
        _package_path(evidence.get("path"))
        if not isinstance(evidence.get("symbol"), str) or not evidence["symbol"]:
            raise ValueError("Evidence needs a source symbol")
        if not isinstance(evidence.get("sha256"), str) or not _SHA.fullmatch(evidence["sha256"]):
            raise ValueError("Invalid evidence digest")
    for key, claim in value["claims"].items():
        _identifier(key)
        if not isinstance(claim, dict) or not isinstance(claim.get("status"), str) or claim["status"] not in _STATES:
            raise ValueError("Invalid claim support status")
        if not isinstance(claim.get("evidence_level"), str) or claim["evidence_level"] not in _LEVELS:
            raise ValueError("Invalid claim evidence level")
        if not isinstance(claim.get("note"), str) or not claim["note"]:
            raise ValueError("Claim needs an explanation")
        refs = claim.get("evidence")
        if not isinstance(refs, list) or any(not isinstance(ref, str) or ref not in value["evidence"] for ref in refs):
            raise ValueError("Claim refers to missing evidence")
        if claim["status"] != "unknown" and not refs:
            raise ValueError("A known claim needs evidence")
    return value


def _combined(states):
    states = set(states)
    return "stale" if "stale" in states else "unavailable" if "unavailable" in states else "current"


def get_model_profile(task, name):
    """Return the packaged facts and current source identity for one task/model.

    Parameters
    ----------
    task : str
        The PyPOTS task, such as ``classification``.
    name : str
        The public class name, such as ``GRUD`` (case sensitive).

    Returns
    -------
    dict
        A finite JSON-compatible record. ``not_profiled`` means missing coverage,
        not that a model is unavailable. ``current`` is identity, not quality.

    Raises
    ------
    ValueError
        If identifiers, profile contents or evidence paths are invalid.
    """
    task, name = _task(task), _identifier(name)
    path = _package_path(f"model_profiles/{task}/{name}.json")
    identity = {"task": task, "model": name, "package_version": __version__, "environment": "installed_not_probed"}
    try:
        raw = _read(path, 256 * 1024)
    except FileNotFoundError:
        return dict(identity, status="not_profiled", profile_sha256=None, evidence_state="unavailable")
    value = _record(raw, task, name)
    for evidence in value["evidence"].values():
        try:
            actual = hashlib.sha256(_read(_package_path(evidence["path"]), 32 * 1024 * 1024)).hexdigest()
        except (FileNotFoundError, PermissionError):
            evidence.update(state="unavailable", actual_sha256=None)
        else:
            evidence.update(state="current" if actual == evidence["sha256"] else "stale", actual_sha256=actual)
    for claim in value["claims"].values():
        claim["evidence_state"] = _combined(value["evidence"][key]["state"] for key in claim["evidence"])
        if not claim["evidence"]:
            claim["evidence_state"] = "unavailable"
    value.update(
        identity,
        status="profiled",
        profile_sha256=hashlib.sha256(raw).hexdigest(),
        evidence_state=_combined(e["state"] for e in value["evidence"].values()),
    )
    return value


def list_profiles(task=None):
    """List covered model identities and evidence states, optionally by task.

    Parameters
    ----------
    task : str, optional
        Restrict coverage to this task. This is not the executable model list.

    Returns
    -------
    dict
        Coverage summaries with actual package/profile/source identities.
    """
    tasks = [_task(task)] if task is not None else sorted(_TASKS)
    profiles = []
    for item in tasks:
        directory = _package_path(f"model_profiles/{item}")
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*.json")):
            record = get_model_profile(item, path.stem)
            profiles.append(
                {key: record[key] for key in ("task", "model", "profile_sha256", "package_version", "evidence_state")}
            )
    return {
        "status": "ok",
        "profiles": profiles,
        "package_version": __version__,
        "evidence_state": _combined(p["evidence_state"] for p in profiles),
    }


def check_model_context(selection, *, expected_models=None):
    """Check an optional saved reference against the actual local profile bytes."""
    reference = selection.get("context", {}).get("model_profile")
    if reference is None:
        return
    if not isinstance(reference, dict) or set(reference) != set(_PROFILE_ID):
        raise ValueError("Invalid model profile reference")
    if selection.get("context", {}).get("task", reference["task"]) != reference["task"]:
        raise ValueError("Model profile task differs from the chosen operation")
    if expected_models is not None and reference["model"] not in expected_models:
        raise ValueError(
            "Confirmed model differs from the fixed workflow model; use generic composition or resolve the choice"
        )
    if reference != model_profile_reference(reference["task"], reference["model"]):
        raise ValueError("Model profile reference differs from the matching local package/source")


def model_profile_reference(task, model_name):
    """Return the PyPOTS identity fields recorded in an ingestion plan."""
    profile = get_model_profile(task, model_name)
    return {key: profile[key] for key in _PROFILE_ID}
