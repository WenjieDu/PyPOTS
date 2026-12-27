"""Tensor-only PyPOTS checkpoints and explicitly trusted legacy loading."""

# License: BSD-3-Clause

import errno
import hashlib
import inspect
import json
import os
import pickle
import secrets
import shutil
from collections import OrderedDict
from contextvars import ContextVar
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .artifact import (
    FORMAT_ID,
    ArtifactFormatError,
    ArtifactFormatUnsupported,
    decode_metadata,
    encode_metadata,
    new_metadata,
)
from .logging import logger
from .refusals import refusal

_TORCH_LOAD_SUPPORTS_WEIGHTS_ONLY = "weights_only" in inspect.signature(torch.load).parameters
# Match torch.save's legacy binary format by its serialized constant, not by
# a single byte that can also occur in a safetensors header length.
_LEGACY_MAGIC = tuple(
    pickle.dumps(torch.serialization.MAGIC_NUMBER, protocol=protocol) for protocol in range(pickle.HIGHEST_PROTOCOL + 1)
)
_LEGACY_REFUSAL = (
    "Legacy PyTorch checkpoint refused. Only for a file you trust, use BaseModel.load(path, trusted_legacy=True) "
    "and save it to a new path to migrate it."
)


class LegacyCheckpointError(ArtifactFormatError):
    """The file requires an explicit legacy trust decision."""


class CheckpointMetadataError(ValueError):
    """Artifact metadata failed validation."""


def _payload_header(source):
    """Read the bounded raw safetensors header; leave the file at payload start."""
    length = source.read(8)
    if len(length) != 8:
        raise ValueError("Truncated safetensors header length.")
    size = int.from_bytes(length, "little")
    if not 0 < size <= 100_000_000:
        raise ValueError("Invalid safetensors header length.")
    header = source.read(size)
    if len(header) != size:
        raise ValueError("Truncated safetensors header.")
    return header


def _hash_payload(source):
    digest = hashlib.sha256()
    size = 0
    while chunk := source.read(1024 * 1024):
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


def _seal_payload(path, marker, expected_size):
    """Hash the exact on-disk payload and replace only a fixed-width header marker.

    This operates on our private temporary output, before publication; no
    tensor payload is rewritten and no second copy is allocated.
    """
    with open(path, "r+b") as source:
        header = _payload_header(source)
        digest, size = _hash_payload(source)
        placeholder = marker.encode("ascii")
        if size != expected_size or header.count(placeholder) != 1:
            raise ValueError("Unable to seal model artifact integrity.")
        source.seek(8)
        source.write(header.replace(placeholder, digest.encode("ascii"), 1))


def verify_checkpoint_integrity(path, metadata):
    """Read the raw payload, not tensors; verify the embedded digest.

    An embedded checksum detects corruption, not provenance or authenticity.
    A caller must not infer runtime weight compatibility from this check.
    """
    declaration = metadata["state"]["integrity"]
    if declaration is None:
        return "not_checked"
    with open(path, "rb") as source:
        before = os.fstat(source.fileno())
        header = json.loads(_payload_header(source))
        embedded = decode_metadata(header["__metadata__"]["metadata"])
        if embedded != metadata:
            raise ValueError("Artifact metadata changed during inspection.")
        digest, size = _hash_payload(source)
        after = os.fstat(source.fileno())
        if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
            raise ValueError("Artifact changed during integrity verification.")
    if size != metadata["state"]["tensor_size_bytes"] or digest != declaration["digest"]:
        return "incompatible"
    return "compatible"


_saved = ContextVar("checkpoint_saved", default=None)
_WINDOWS = os.name == "nt"
_EXTRA_TENSOR_PREFIX = "__extra__/"


def save_checkpoint(path, checkpoint, *, overwrite=False):
    """Write a self-contained safetensors file, with validated JSON metadata.

    Besides ``model_state_dict``, a checkpoint may carry ``extra_tensors``:
    fitted tensors that are not part of the model weights (for example,
    training representations a downstream classifier is fitted on). They are
    stored under a reserved prefix and returned separately by
    :func:`load_checkpoint`, so they never enter ``load_state_dict``.
    """
    state = checkpoint["model_state_dict"]
    if set(checkpoint) - {"model_state_dict", "metadata", "extra_tensors"}:
        raise ValueError("Unexpected checkpoint fields.")
    extra_tensors = checkpoint.get("extra_tensors") or {}
    metadata = checkpoint.get("metadata")
    if metadata is None:
        metadata = new_metadata()
    from copy import deepcopy

    metadata = deepcopy(metadata)
    metadata["state"]["module_versions"] = getattr(state, "_metadata", {})
    tensors = {}
    complex_keys = []
    for key, value in state.items():
        if (
            not isinstance(key, str)
            or key == "__metadata__"
            or key.startswith(_EXTRA_TENSOR_PREFIX)
            or not isinstance(value, torch.Tensor)
        ):
            raise ValueError("Checkpoint state_dict must contain named tensors only.")
        if value.layout != torch.strided or value.is_quantized:
            raise ValueError(f"Unsupported checkpoint tensor layout: {key}.")
        # Independent contiguous CPU copies also handle tied/shared weights.
        tensor = value.detach().cpu().contiguous().clone()
        # Complex support differs among safetensors releases. Store portable
        # real/imaginary pairs (including complex128) and restore explicitly.
        if tensor.is_complex():
            if tensor.dtype not in (torch.complex64, torch.complex128):
                raise ValueError(f"Unsupported complex checkpoint dtype: {key}.")
            tensor = torch.view_as_real(tensor.resolve_conj()).contiguous()
            complex_keys.append(key)
        tensors[key] = tensor
    for key, value in extra_tensors.items():
        if not isinstance(key, str) or not key or not isinstance(value, torch.Tensor):
            raise ValueError("Checkpoint extra_tensors must contain named tensors only.")
        if value.layout != torch.strided or value.is_quantized or value.is_complex():
            raise ValueError(f"Unsupported checkpoint extra tensor: {key}.")
        tensors[_EXTRA_TENSOR_PREFIX + key] = value.detach().cpu().contiguous().clone()
    metadata["state"].update(
        complex_keys=complex_keys,
        tensor_count=len(tensors),
        tensor_size_bytes=sum(t.numel() * t.element_size() for t in tensors.values()),
        dtypes=sorted(
            {str(t.dtype).removeprefix("torch.") for t in state.values()}
            | {str(t.dtype).removeprefix("torch.") for t in extra_tensors.values()}
        ),
    )
    marker = secrets.token_hex(32)
    metadata["state"]["integrity"] = {"algorithm": "sha256", "scope": "tensor_payload", "digest": marker}
    encoded = encode_metadata(metadata)

    path = Path(path)
    temp_path = path.parent / f".pypots-{secrets.token_hex(8)}"
    with open(temp_path, "xb") as file:
        usual = os.fstat(file.fileno()).st_mode
    observer = _saved.get()
    handle = None
    published = False
    try:
        save_file(tensors, temp_path, metadata={"format": FORMAT_ID, "metadata": encoded})
        os.chmod(temp_path, usual)  # safetensors can leave a file that only its owner may read.
        _seal_payload(temp_path, marker, metadata["state"]["tensor_size_bytes"])
        if observer:
            record = observer(path)
            if not _WINDOWS:  # It neither replaces nor removes an open file.
                # Keep the published inode through unlink, which changes its ctime.
                handle = os.open(temp_path, os.O_RDONLY)
        if overwrite:
            os.replace(temp_path, path)
        else:
            # Publish without clobbering a file created concurrently. Hard links
            # are atomic; filesystems without them use an exclusive copy.
            try:
                os.link(temp_path, path)
            except OSError as error:
                if error.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS, errno.EXDEV):
                    raise
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
                try:
                    with os.fdopen(fd, "wb") as output, open(temp_path, "rb") as source:
                        shutil.copyfileobj(source, output)
                        if handle is not None:
                            output.flush()
                            duplicate = os.dup(output.fileno())
                            os.close(handle)
                            handle = duplicate
                except BaseException:
                    os.unlink(path)
                    raise
        published = True
    finally:
        try:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
        finally:
            if handle is not None:
                try:
                    if published:
                        record(os.fstat(handle))
                finally:
                    os.close(handle)
            elif published and observer:
                record(os.stat(path))


def load_checkpoint(path, *, trusted_legacy=False):
    """Load tensor-only checkpoints on CPU, never implicitly invoke pickle.

    Old PyTorch files require an explicit trust decision, regardless of the
    installed torch version. Only recognized legacy file signatures reach
    the legacy loader. Malformed new-format files never fall back to pickle.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint is not a regular file: {path}")
    with open(path, "rb") as source:
        prefix = source.read(64)
        if prefix.startswith((b"PK\x03\x04", *_LEGACY_MAGIC)):
            if trusted_legacy is not True:
                raise refusal(LegacyCheckpointError(_LEGACY_REFUSAL), "ARTIFACT_FORMAT_LEGACY", variant="recover")
            logger.warning("Loading a trusted legacy PyTorch checkpoint can execute code. Verify its provenance.")
            source.seek(0)
            kwargs = {"map_location": "cpu"}
            if _TORCH_LOAD_SUPPORTS_WEIGHTS_ONLY:
                kwargs["weights_only"] = False
            return torch.load(source, **kwargs)

    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        metadata = _read_metadata(checkpoint)
        keys = checkpoint.keys()
        state = OrderedDict((key, checkpoint.get_tensor(key)) for key in keys)
        for key in metadata["state"]["complex_keys"]:
            tensor = state.get(key)
            if (
                tensor is None
                or tensor.dtype not in (torch.float32, torch.float64)
                or not tensor.ndim
                or tensor.shape[-1] != 2
            ):
                raise ValueError("Invalid encoded complex checkpoint tensor.")
            state[key] = torch.view_as_complex(tensor.contiguous())
        declaration = metadata["state"]
        size = sum(tensor.numel() * tensor.element_size() for tensor in state.values())
        dtypes = sorted({str(tensor.dtype).removeprefix("torch.") for tensor in state.values()})
        if size != declaration["tensor_size_bytes"] or dtypes != sorted(declaration["dtypes"]):
            raise ValueError("Checkpoint tensor declaration does not match the stored weights.")
        extra_tensors = {
            key.removeprefix(_EXTRA_TENSOR_PREFIX): state.pop(key)
            for key in list(state)
            if key.startswith(_EXTRA_TENSOR_PREFIX)
        }
        state._metadata = metadata["state"]["module_versions"]
        return {"model_state_dict": state, "extra_tensors": extra_tensors, "metadata": metadata}


def _read_metadata(checkpoint):
    header = checkpoint.metadata() or {}
    if header.get("format") != FORMAT_ID or set(header) != {"format", "metadata"}:
        stem, _, version = str(header.get("format", "")).rpartition("-v")
        current = FORMAT_ID.rpartition("-v")
        if stem == current[0] and version.isdigit() and int(version) > int(current[2]):
            raise ArtifactFormatUnsupported(f"The artifact uses the newer format {header['format']}.")
        raise ArtifactFormatError("Unsupported PyPOTS checkpoint format.")
    try:
        metadata = decode_metadata(header["metadata"])
    except ArtifactFormatError:
        raise
    except (ValueError, TypeError, KeyError, RecursionError) as error:
        raise refusal(
            CheckpointMetadataError(f"Invalid PyPOTS checkpoint metadata: {error}"), "ARTIFACT_METADATA_INVALID"
        ) from error
    keys = set(checkpoint.keys())
    state = metadata["state"]
    if len(keys) != state["tensor_count"]:
        raise CheckpointMetadataError("Checkpoint tensor count does not match metadata.")
    if not set(state["complex_keys"]).issubset(keys):
        raise CheckpointMetadataError("Invalid encoded complex checkpoint tensor.")
    if set(state["omitted_keys"] or []).intersection(keys):
        raise CheckpointMetadataError("Omitted keys must not be present in the tensor directory.")
    return metadata


def inspect_checkpoint(path):
    """Read the validated header without fetching tensors or deserializing legacy files."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint is not a regular file: {path}")
    with open(path, "rb") as source:
        if source.read(64).startswith((b"PK\x03\x04", *_LEGACY_MAGIC)):
            raise refusal(LegacyCheckpointError(_LEGACY_REFUSAL), "ARTIFACT_FORMAT_LEGACY", variant="recover")
    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        return _read_metadata(checkpoint)


def checkpoint_tensor_shapes(path):
    """Return logical shapes of the model weights from the header without reading them."""
    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        complex_keys = set(_read_metadata(checkpoint)["state"]["complex_keys"])
        keys = checkpoint.keys()
        shapes = {
            name: checkpoint.get_slice(name).get_shape() for name in keys if not name.startswith(_EXTRA_TENSOR_PREFIX)
        }
    return {name: shape[:-1] if name in complex_keys else shape for name, shape in shapes.items()}
