"""
Offline-friendly resolution of Hugging Face model ids.

`from_pretrained("gpt2")` with a *short* alias needs a call to the Hub API to
resolve the full repo id — that fails in offline/air-gapped environments
(HF_HUB_OFFLINE=1) even when the model is fully cached, because the alias→id
mapping itself is API metadata. Passing the full repo id ("openai-community/gpt2")
reads the local cache directly and needs no network.

This module maps the short aliases used inside PyPOTS to their full repo ids,
so the LLM-backed models (GPT4TS/TimeLLM/MOMENT) load from a pre-seeded HF
cache on machines without Hub connectivity. Users can seed the cache from a
connected machine and set HF_HUB_OFFLINE=1.

Usage:
    from pypots.utils.hf_offline import resolve_hf_repo_id
    GPT2Model.from_pretrained(resolve_hf_repo_id("gpt2"))

The mapping only applies to known aliases; anything else (already-full ids,
local paths) comes back unchanged. When online, resolution is a no-op anyway
because the Hub resolves aliases itself.
"""

# Created by Jun Wang <jwangfx@connect.ust.hk>
# License: BSD-3-Clause

_SHORT_ALIAS_TO_REPO_ID = {
    "gpt2": "openai-community/gpt2",
    "bert-base-uncased": "google-bert/bert-base-uncased",
    "t5-small": "t5-small",  # canonical id is already short
    "t5-base": "t5-base",
    "t5-large": "t5-large",
    "t5-3b": "t5-3b",
    "t5-11b": "t5-11b",
}


def resolve_hf_repo_id(model_id: str) -> str:
    """Map a short HF alias to its full repo id; pass through anything else.

    Full repo ids, local directory paths, and unknown strings are returned
    unchanged — this never raises, so it is safe to wrap any from_pretrained
    argument.
    """
    if not isinstance(model_id, str) or "/" in model_id or model_id.startswith("."):
        return model_id
    return _SHORT_ALIAS_TO_REPO_ID.get(model_id, model_id)


def pretrained_weight_options():
    """Prefer safetensors and restrict any upstream binary fallback."""
    import torch
    import transformers
    from packaging.version import Version

    if Version(torch.__version__) >= Version("2.6") and Version(transformers.__version__) >= Version("4.57.6"):
        # Some official repositories or local caches only provide PyTorch weights.
        return {"weights_only": True}
    return {"use_safetensors": True}


def snapshot_revision(path):
    """Identify the commit from a Hugging Face snapshot path without following blob links."""
    from pathlib import Path
    from re import fullmatch

    for directory in (Path(path), *Path(path).parents):
        if directory.parent.name == "snapshots" and fullmatch(r"[0-9a-f]{40}", directory.name):
            return directory.name
    return None


def weight_file_digest(path):
    """Hash the complete checkpoint file without keeping its contents in memory."""
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as weights:
        for chunk in iter(lambda: weights.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pretrained_backbone(model_type, repo_id, **options):
    """Resolve one pinned Hub weight set and load that same snapshot with Transformers."""
    from pathlib import Path

    from transformers.utils import (
        CONFIG_NAME,
        SAFE_WEIGHTS_INDEX_NAME,
        SAFE_WEIGHTS_NAME,
        WEIGHTS_INDEX_NAME,
        WEIGHTS_NAME,
    )
    from transformers.utils.hub import cached_file, get_checkpoint_shard_files, is_offline_mode

    is_local = Path(repo_id).is_dir()
    config = Path(cached_file(repo_id, CONFIG_NAME))
    revision = snapshot_revision(config)
    weight_options = pretrained_weight_options()
    safe_only = weight_options.get("use_safetensors", False)
    formats = [(SAFE_WEIGHTS_NAME, False, True), (SAFE_WEIGHTS_INDEX_NAME, True, True)]
    if not safe_only:
        formats.extend([(WEIGHTS_NAME, False, False), (WEIGHTS_INDEX_NAME, True, False)])
    for filename, sharded, safe in formats:
        archive = cached_file(
            repo_id,
            filename,
            revision=revision,
            _raise_exceptions_for_missing_entries=False,
            _raise_exceptions_for_connection_errors=False,
        )
        if archive:
            break
    else:
        # Preserve the upstream safetensors conversion path for known Hub models.
        converted = None
        if safe_only and not is_local and not is_offline_mode():
            try:
                from transformers.safetensors_conversion import auto_conversion
            except ImportError:
                pass
            else:
                converted = auto_conversion(
                    repo_id,
                    revision="main",
                    _commit_hash=revision,
                    ignore_errors_during_conversion=True,
                )
        if not converted or not converted[0]:
            raise OSError(f"No supported pretrained weights found for '{repo_id}'.")
        archive, revision, sharded = converted
        safe = True

    archive = Path(archive)
    weights_root = archive.parent
    revision = snapshot_revision(archive) or revision
    files = [archive]
    if sharded:
        paths, _ = get_checkpoint_shard_files(repo_id, str(archive), revision=revision)
        files = sorted(map(Path, paths))
    source = {
        "source": "local" if is_local else "huggingface",
        "identifier": Path(repo_id).name if is_local else repo_id,
        "revision": revision,
        "files": [
            {"filename": file.relative_to(weights_root).as_posix(), "sha256": weight_file_digest(file)}
            for file in files
        ],
    }
    weight_options["use_safetensors"] = safe
    model = model_type.from_pretrained(str(weights_root), config=str(config), **weight_options, **options)
    return model, source
