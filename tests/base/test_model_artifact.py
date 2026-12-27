"""First-increment regression tests for the shared artifact envelope and inspection."""

# License: BSD-3-Clause

import json
from datetime import datetime
from unittest.mock import patch
from uuid import UUID

import pytest
from click.testing import CliRunner

import pypots
from pypots.cli.model import model_inspect
from tests.base.test_model_loading import DummyModel


def test_metadata_only_inspection(tmp_path):
    path = tmp_path / "model.pypots"
    model = DummyModel()
    model.save(str(path), metadata={"dataset": "synthetic"})
    # A wrapper allows access to safe_open's header but refuses all tensor reads.
    from safetensors import safe_open

    class HeaderOnly:
        def __init__(self, *args, **kwargs):
            self.reader = safe_open(*args, **kwargs)

        def __enter__(self):
            self.reader.__enter__()
            return self

        def __exit__(self, *args):
            return self.reader.__exit__(*args)

        def metadata(self):
            return self.reader.metadata()

        def keys(self):
            return self.reader.keys()

        def get_tensor(self, _key):
            raise AssertionError("Inspection materialized a tensor")

    with (
        patch("pypots.utils.checkpoint.safe_open", HeaderOnly),
        patch("torch.load", side_effect=AssertionError("Inspection used pickle")),
    ):
        metadata = pypots.inspect_model(path)
        report = pypots.inspect_model(path, check_compatibility=True)
        result = CliRunner().invoke(model_inspect, ["--path", str(path), "--json"])
    assert len(metadata) == 9
    assert metadata["model"]["name"] == "DummyModel"
    assert metadata["model"]["task"] is None
    assert metadata["model"]["restoration"]["supported"] is False
    assert metadata["state"]["type"] == "full"
    assert metadata["state"]["tensor_count"] == 2
    assert metadata["state"]["tensor_size_bytes"] == 24
    assert metadata["user_metadata"] == {"dataset": "synthetic"}
    assert UUID(metadata["identity"]["artifact_id"])
    assert (
        datetime.fromisoformat(metadata["provenance"]["save_timestamp"].replace("Z", "+00:00"))
        .utcoffset()
        .total_seconds()
        == 0
    )
    assert metadata["provenance"]["utc_offset_at_save"] is not None
    assert report["compatibility"]["checks"]["runtime"] == "not_checked"
    assert report["compatibility"]["checks"]["architecture"] == "unknown"
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == metadata


def test_distinct_artifact_identity_and_user_metadata_validation(tmp_path):
    model = DummyModel()
    first, second = tmp_path / "first.pypots", tmp_path / "second.pypots"
    model.save(str(first))
    model.save(str(second))
    assert (
        pypots.inspect_model(first)["identity"]["artifact_id"]
        != pypots.inspect_model(second)["identity"]["artifact_id"]
    )
    bad = tmp_path / "bad.pypots"
    with pytest.raises(RuntimeError, match="finite JSON"):
        model.save(str(bad), metadata={"bad": object()})
    assert not bad.exists()


def test_streamed_payload_integrity(tmp_path):
    import hashlib

    path = tmp_path / "model.pypots"
    model = DummyModel()
    model.save(str(path))
    raw = path.read_bytes()
    payload = raw[8 + int.from_bytes(raw[:8], "little") :]
    declaration = pypots.inspect_model(path)["state"]["integrity"]
    assert declaration == {
        "algorithm": "sha256",
        "scope": "tensor_payload",
        "digest": hashlib.sha256(payload).hexdigest(),
    }
    assert pypots.inspect_model(path, verify_integrity=True)["compatibility"]["checks"]["integrity"] == "compatible"
    # Flip one payload byte without touching the structurally valid header.
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    assert pypots.inspect_model(path)["state"]["integrity"] == declaration
    report = pypots.inspect_model(path, verify_integrity=True)
    assert report["compatibility"]["status"] == "incompatible"
    assert report["compatibility"]["checks"]["integrity"] == "incompatible"
    assert report["compatibility"]["checks"]["runtime"] == "not_checked"
    result = CliRunner().invoke(model_inspect, ["--path", str(path), "--verify-integrity", "--json"])
    assert result.exit_code == 1, result.output
    assert json.loads(result.output)["compatibility"]["diagnostics"] == [
        {"code": "INTEGRITY_CHECK_FAILED", "severity": "error"}
    ]


def test_missing_integrity_is_not_pass(tmp_path):
    import torch
    from safetensors.torch import save_file

    from pypots.utils.artifact import FORMAT_ID, encode_metadata, new_metadata

    path = tmp_path / "no-digest.pypots"
    metadata = new_metadata()
    metadata["state"].update(tensor_count=1, tensor_size_bytes=4, dtypes=["float32"])
    save_file(
        {"weight": torch.ones(1)}, str(path), metadata={"format": FORMAT_ID, "metadata": encode_metadata(metadata)}
    )
    report = pypots.inspect_model(path, verify_integrity=True)
    assert report["compatibility"]["checks"]["integrity"] == "not_checked"
    assert report["compatibility"]["diagnostics"][0]["code"] == "INTEGRITY_DIGEST_MISSING"


def test_missing_model_fields_return_structured_metadata_error(tmp_path):
    from safetensors.torch import save_file

    from pypots.utils.artifact import FORMAT_ID, new_metadata

    path = tmp_path / "invalid.pypots"
    metadata = new_metadata()
    del metadata["model"]["task"]
    save_file({}, str(path), metadata={"format": FORMAT_ID, "metadata": json.dumps(metadata)})
    report = pypots.inspect_model(path, check_compatibility=True)
    assert report["metadata"] is None
    assert report["compatibility"]["checks"]["metadata"] == "incompatible"
    assert report["compatibility"]["diagnostics"][0]["code"] == "INVALID_ARTIFACT_METADATA"
