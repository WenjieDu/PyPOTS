"""Versioned JSON metadata for PyPOTS model artifacts (issues #959 and #934)."""

# License: BSD-3-Clause

import json
import math
import os
import platform
from collections import OrderedDict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath
from re import fullmatch
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..version import __version__

FORMAT_ID = "pypots-safetensors-v1"
FORMAT = {
    "name": "pypots",
    "version": 1,
    "artifact_type": "model",
    "serialization": "safetensors",
    "metadata_encoding": "json",
}
MAX_METADATA_BYTES = 1024 * 1024
TASKS = ("imputation", "classification", "forecasting", "anomaly_detection", "clustering", "representation")


class ArtifactFormatError(ValueError):
    """The file does not use a supported PyPOTS artifact format."""


class ArtifactFormatUnsupported(ArtifactFormatError):
    """The artifact uses a newer PyPOTS format than this installation supports."""


def normalize_metadata(value):
    """Convert finite JSON data to built-in types, without invoking arbitrary object conversion."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) in (list, tuple):
        return [normalize_metadata(item) for item in value]
    if type(value) in (dict, OrderedDict) and all(type(key) is str for key in value):
        return {key: normalize_metadata(item) for key, item in value.items()}
    raise ValueError("Checkpoint metadata must contain only finite JSON values and string keys.")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate checkpoint metadata key: {key}.")
        result[key] = value
    return result


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _save_time():
    local = datetime.now().astimezone()
    offset = local.strftime("%z")
    tz_name = None
    candidates = [os.environ.get("TZ")]
    try:
        target = Path("/etc/localtime").resolve()
        if "zoneinfo/" in str(target):
            candidates.append(str(target).split("zoneinfo/", 1)[1])
    except (OSError, RuntimeError):
        pass
    for name in candidates:
        if not name or name.startswith(("/", ":")) or ".." in name.split("/"):
            continue
        try:
            zone = ZoneInfo(name)
            if local.astimezone(zone).utcoffset() == local.utcoffset():
                tz_name = zone.key
                break
        except (ZoneInfoNotFoundError, ValueError):
            continue
    return {
        "save_timestamp": local.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "timezone": tz_name,
        "utc_offset_at_save": offset[:3] + ":" + offset[3:] if len(offset) == 5 else None,
    }


def software_versions():
    versions = {"pypots": __version__, "python": platform.python_version()}
    for name in ("torch", "numpy", "safetensors", "transformers"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def new_metadata(*, name=None, task=None, user_metadata=None, created_timestamp=None):
    """Create the common envelope; unavailable observations are explicitly null."""
    return {
        "format": dict(FORMAT),
        "identity": {"artifact_id": str(uuid4()), "training_run_id": None, "parent_artifact_id": None},
        "model": {
            "name": name,
            "task": task,
            "model_type": None,
            "learning_paradigm": None,
            "hyperparameters": None,
            "parameters": None,
            "restoration": {"supported": False, "reason": "constructor_not_captured"},
        },
        "training": dict.fromkeys(("config", "execution", "result", "model_selection", "snapshot", "stages")),
        "data": dict.fromkeys(
            (
                "input_contract",
                "output_contract",
                "training_dataset",
                "validation_dataset",
                "feature_names",
                "sampling_frequency",
                "preprocessing",
            )
        ),
        "environment": {
            "software": software_versions(),
            "platform": {"os": platform.system(), "architecture": platform.machine()},
            "accelerator": None,
        },
        "provenance": {
            "created_timestamp": created_timestamp,
            "training_started_timestamp": None,
            "training_finished_timestamp": None,
            **_save_time(),
            "pypots_git_commit": None,
            "pretrained_backbones": None,
            "migration": None,
        },
        "state": {
            "type": "unknown",
            "tensor_count": 0,
            "tensor_size_bytes": 0,
            "dtypes": [],
            "omitted_keys": None,
            "external_dependencies": None,
            "complex_keys": [],
            "module_versions": {},
            "integrity": None,
        },
        "user_metadata": {} if user_metadata is None else normalize_metadata(user_metadata),
    }


def _validate_weight_sources(sources):
    if sources is None:
        return
    if not isinstance(sources, list):
        raise TypeError("Invalid external weight requirements.")
    for source in sources:
        if (
            not isinstance(source, dict)
            or not isinstance(source.get("source"), str)
            or not isinstance(source.get("identifier"), str)
            or any(value is not None and not isinstance(value, str) for key, value in source.items() if key != "files")
        ):
            raise ValueError("Invalid external weight source.")
        if "files" not in source:
            continue
        revision = source.get("revision")
        if revision is not None and not fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("External weight revisions must be commit hashes.")
        files = source["files"]
        if not isinstance(files, list) or not files:
            raise ValueError("External weight sources must list their weight files.")
        filenames = set()
        for file in files:
            if not isinstance(file, dict) or set(file) != {"filename", "sha256"}:
                raise ValueError("Invalid external weight file.")
            name, digest = file["filename"], file["sha256"]
            if (
                not isinstance(name, str)
                or not name
                or name == "."
                or "\\" in name
                or PurePosixPath(name).is_absolute()
                or ".." in PurePosixPath(name).parts
                or name in filenames
                or not isinstance(digest, str)
                or not fullmatch(r"[0-9a-f]{64}", digest)
            ):
                raise ValueError("Invalid external weight filename or digest.")
            filenames.add(name)


def validate_metadata(metadata):
    """Validate the v1 envelope and safety-critical codec fields."""
    metadata = normalize_metadata(metadata)
    keys = {"format", "identity", "model", "training", "data", "environment", "provenance", "state", "user_metadata"}
    if (
        not isinstance(metadata, dict)
        or set(metadata) != keys
        or not all(isinstance(v, dict) for v in metadata.values())
    ):
        raise ValueError("Invalid model artifact metadata namespaces.")
    if metadata["format"] != FORMAT or type(metadata["format"].get("version")) is not int:
        version = metadata["format"].get("version")
        if metadata["format"].get("name") == FORMAT["name"] and type(version) is int and version > FORMAT["version"]:
            raise ArtifactFormatUnsupported(
                f"The artifact uses PyPOTS format version {version}; this installation reads up to {FORMAT['version']}."
            )
        raise ArtifactFormatError("Unsupported PyPOTS artifact format version.")
    identity = metadata["identity"]
    if set(identity) != {"artifact_id", "training_run_id", "parent_artifact_id"}:
        raise ValueError("Invalid artifact identity.")
    for key, value in identity.items():
        if value is None and key != "artifact_id":
            continue
        if not isinstance(value, str):
            raise TypeError("Invalid artifact ID.")
        UUID(value)
    model = metadata["model"]
    if not {"name", "task", "hyperparameters", "restoration"} <= model.keys():
        raise ValueError("Missing required model metadata fields.")
    for key in ("name", "task"):
        if model.get(key) is not None and not isinstance(model[key], str):
            raise ValueError(f"Invalid model {key}.")
    if model.get("task") is not None and model["task"] not in TASKS:
        raise ValueError("Unknown model task.")
    if model.get("hyperparameters") is not None and not isinstance(model["hyperparameters"], dict):
        raise ValueError("Invalid constructor configuration.")
    restoration = model.get("restoration")
    if not isinstance(restoration, dict) or type(restoration.get("supported")) is not bool:
        raise ValueError("Invalid restoration declaration.")
    if "unavailable_parameters" in restoration and (
        not isinstance(restoration["unavailable_parameters"], list)
        or not all(isinstance(name, str) for name in restoration["unavailable_parameters"])
    ):
        raise ValueError("Invalid unavailable constructor parameters.")
    state = metadata["state"]
    if "external_dependencies" not in state:
        raise ValueError("Missing external weight requirements declaration.")
    if state.get("type") not in ("full", "partial", "unknown"):
        raise ValueError("Invalid model state type.")
    for key in ("tensor_count", "tensor_size_bytes"):
        if type(state.get(key)) is not int or state[key] < 0:
            raise ValueError(f"Invalid state {key}.")
    for key in ("complex_keys", "dtypes", "omitted_keys"):
        value = state.get(key)
        if key == "omitted_keys" and value is None:
            continue
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value) or len(set(value)) != len(value):
            raise ValueError(f"Invalid state {key}.")
    if state["type"] == "full" and state["omitted_keys"] != []:
        raise ValueError("Full state must declare no omitted keys.")
    if state["type"] == "partial" and not state["omitted_keys"]:
        raise ValueError("Partial state must declare omitted keys.")
    _validate_weight_sources(state["external_dependencies"])
    _validate_weight_sources(metadata["provenance"].get("pretrained_backbones"))
    integrity = state.get("integrity")
    if integrity is not None and (
        not isinstance(integrity, dict)
        or set(integrity) != {"algorithm", "scope", "digest"}
        or integrity["algorithm"] != "sha256"
        or integrity["scope"] != "tensor_payload"
        or not isinstance(integrity["digest"], str)
        or len(integrity["digest"]) != 64
        or any(c not in "0123456789abcdef" for c in integrity["digest"])
    ):
        raise ValueError("Invalid artifact integrity declaration.")
    versions = state.get("module_versions")
    if not isinstance(versions, dict):
        raise TypeError("Invalid state_dict version metadata.")
    for entry in versions.values():
        if not isinstance(entry, dict) or set(entry) - {"version"}:
            raise ValueError("Invalid state_dict version metadata.")
        if "version" in entry and type(entry["version"]) is not int:
            raise ValueError("Invalid state_dict module version.")
    software = metadata["environment"].get("software")
    if not isinstance(software, dict) or not all(v is None or isinstance(v, str) for v in software.values()):
        raise ValueError("Invalid environment software versions.")
    for key in ("save_timestamp", "timezone", "utc_offset_at_save"):
        value = metadata["provenance"].get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"Invalid provenance {key}.")
    if not metadata["provenance"].get("save_timestamp"):
        raise ValueError("Missing save timestamp.")
    for key in ("created_timestamp", "training_started_timestamp", "training_finished_timestamp", "save_timestamp"):
        stamp = metadata["provenance"].get(key)
        if stamp is not None:
            if not isinstance(stamp, str) or not stamp.endswith("Z"):
                raise ValueError(f"Invalid UTC timestamp: {key}.")
            datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    return metadata


def encode_metadata(metadata):
    encoded = json.dumps(validate_metadata(metadata), allow_nan=False, ensure_ascii=False)
    if len(encoded.encode("utf-8")) > MAX_METADATA_BYTES:
        raise ValueError("Checkpoint metadata is too large.")
    return encoded


def decode_metadata(encoded):
    if not isinstance(encoded, str) or len(encoded.encode("utf-8")) > MAX_METADATA_BYTES:
        raise ValueError("Checkpoint metadata is missing or too large.")
    return validate_metadata(json.loads(encoded, object_pairs_hook=_unique_object))
