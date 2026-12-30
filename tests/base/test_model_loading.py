"""Checkpoint serialization, compatibility and trust-boundary regression tests."""

# License: BSD-3-Clause

import errno
import os
from unittest.mock import patch

import pytest
import torch
from click.testing import CliRunner
from safetensors import SafetensorError
from safetensors.torch import save_file

from pypots.base import BaseModel
from pypots.cli.model import model_inspect
from pypots.utils.artifact import new_metadata
from pypots.utils.checkpoint import load_checkpoint, save_checkpoint


class DummyModel(BaseModel):
    def __init__(self):
        super().__init__(device=torch.device("cpu"), verbose=False)
        self.model = torch.nn.Linear(2, 2)
        self.example_metadata = {"nested": [1, ("a", 2)], "enabled": True}

    def fit(self, train_set, val_set=None, file_type: str = "hdf5"):
        raise NotImplementedError

    def predict(self, test_set, file_type: str = "hdf5"):
        raise NotImplementedError


def test_reserved_weight_prefix(tmp_path):
    path = tmp_path / "weights.pypots"
    extra = {"w": torch.zeros(1)}
    with pytest.raises(ValueError):
        save_checkpoint(path, {"model_state_dict": {"__extra__/w": torch.ones(1)}, "extra_tensors": extra})
    assert not path.exists()
    save_checkpoint(path, {"model_state_dict": {"w": torch.ones(1)}, "extra_tensors": extra})
    loaded = load_checkpoint(path)
    torch.testing.assert_close(loaded["extra_tensors"], extra)
    torch.testing.assert_close(loaded["model_state_dict"]["w"], torch.ones(1))


def test_safe_roundtrip_no_pickle(tmp_path):
    source, target = DummyModel(), DummyModel()
    source.model.bias.data.fill_(3.14)
    path = tmp_path / "model.pypots"
    with (
        patch("torch.save", side_effect=AssertionError("pickle save")),
        patch("torch.load", side_effect=AssertionError("pickle load")),
    ):
        source.save(str(path), metadata=source.example_metadata)
        target.load(str(path))
        saved = load_checkpoint(path)
        result = CliRunner().invoke(model_inspect, ["--path", str(path)])
    assert result.exit_code == 0, result.output
    assert "DummyModel" in result.output
    assert "Model state dict (2 layers, 6 parameters)" in result.output
    assert saved["metadata"]["user_metadata"] == {"nested": [1, ["a", 2]], "enabled": True}
    assert saved["model_state_dict"]._metadata == source.model.state_dict()._metadata
    assert torch.equal(target.model.bias, source.model.bias)
    assert not target.model.training


@pytest.mark.parametrize("legacy_zip", [True, False])
def test_legacy_refused_without_explicit_trust(tmp_path, legacy_zip):
    path = tmp_path / "legacy.pypots"
    torch.save({"model_state_dict": DummyModel().model.state_dict()}, path, _use_new_zipfile_serialization=legacy_zip)
    with patch("torch.load", side_effect=AssertionError("legacy deserialization reached")) as mocked:
        with pytest.raises(ValueError, match="trusted_legacy=True"):
            DummyModel().load(str(path))
        result = CliRunner().invoke(model_inspect, ["--path", str(path)])
        assert result.exit_code != 0
        assert "trusted_legacy=True" in result.output
        mocked.assert_not_called()


def test_legacy_objects_never_reach_deserializer_by_default(tmp_path):
    path = tmp_path / "legacy-object.pypots"
    # A full module requires object deserialization. The rejection test uses a harmless instance.
    torch.save(DummyModel().model, path)
    with patch("torch.load", side_effect=AssertionError("deserialization reached")) as load:
        with pytest.raises(ValueError, match="trusted_legacy=True"):
            DummyModel().load(path, trusted_legacy=1)
        with pytest.raises(ValueError, match="trusted_legacy=True"):
            DummyModel().load(path)
        load.assert_not_called()


@pytest.mark.parametrize("field, value", [("tensor_size_bytes", 1), ("dtypes", ["int64"])])
def test_invalid_tensor_declaration_is_refused_before_model_update(tmp_path, field, value):
    from pypots.utils.artifact import FORMAT_ID, encode_metadata

    path = tmp_path / "invalid-state.pypots"
    model = DummyModel()
    bias = model.model.bias.detach().clone()
    metadata = new_metadata()
    metadata["state"].update(tensor_count=2, tensor_size_bytes=24, dtypes=["float32"])
    metadata["state"][field] = value
    save_file(
        {"weight": torch.ones(2, 2), "bias": torch.ones(2)},
        str(path),
        metadata={"format": FORMAT_ID, "metadata": encode_metadata(metadata)},
    )
    with pytest.raises(ValueError, match="tensor declaration"):
        model.load(path)
    assert torch.equal(model.model.bias, bias)


def test_trusted_legacy_dict_and_full_module_migrate(tmp_path):
    source = DummyModel()
    source.model.bias.data.fill_(3.14)
    for old in (source.model, {"model_state_dict": source.model.state_dict()}):
        legacy_path = tmp_path / "old.pypots"
        new_path = tmp_path / "new.pypots"
        torch.save(old, legacy_path)
        target = DummyModel()
        target.load(str(legacy_path), trusted_legacy=True)
        target.save(str(new_path), overwrite=True)
        with patch("torch.load", side_effect=AssertionError("pickle load")):
            DummyModel().load(str(new_path))
        assert torch.equal(target.model.bias, source.model.bias)


def test_invalid_metadata_and_corrupt_file_never_fallback(tmp_path):
    path = tmp_path / "bad.pypots"
    import json

    invalid = new_metadata()
    invalid["state"]["module_versions"] = {"": {"version": "bad"}}
    wrong_complex = new_metadata()
    wrong_complex["state"]["complex_keys"] = ["missing"]
    wrong_complex["state"]["tensor_count"] = 1
    for metadata in (
        {"format": "unknown", "metadata": "{}"},
        {"format": "pypots-safetensors-v1", "metadata": '{"user_metadata":NaN}'},
        {"format": "pypots-safetensors-v1", "metadata": '{"model":{},"model":{}}'},
        {"format": "pypots-safetensors-v1", "metadata": json.dumps(invalid)},
        {"format": "pypots-safetensors-v1", "metadata": json.dumps(wrong_complex)},
    ):
        save_file({"weight": torch.zeros(2, 2)}, str(path), metadata=metadata)
        with patch("torch.load", side_effect=AssertionError("pickle fallback")), pytest.raises((ValueError, TypeError)):
            load_checkpoint(path, trusted_legacy=True)
    path.write_bytes(b"not a checkpoint")
    with patch("torch.load", side_effect=AssertionError("pickle fallback")), pytest.raises(SafetensorError):
        load_checkpoint(path, trusted_legacy=True)


def test_partial_and_invalid_state(tmp_path):
    target = DummyModel()
    previous_weight = target.model.weight.detach().clone()
    path = tmp_path / "partial.pypots"
    metadata = new_metadata()
    metadata["state"].update(type="partial", omitted_keys=["weight"])
    save_checkpoint(path, {"model_state_dict": {"bias": torch.ones(2)}, "metadata": metadata})
    target.load(str(path))
    assert torch.equal(target.model.weight, previous_weight)
    assert torch.equal(target.model.bias, torch.ones(2))
    save_checkpoint(path, {"model_state_dict": {"bias": torch.zeros(2), "weight": torch.zeros(3, 3)}}, overwrite=True)
    with pytest.raises(ValueError, match="shape mismatch"):
        target.load(str(path))
    assert torch.equal(target.model.bias, torch.ones(2))


def test_complex_and_shared_tensor_roundtrip(tmp_path):
    path = tmp_path / "complex.pypots"
    complex64 = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex64)
    complex128 = complex64.to(torch.complex128)
    shared = torch.arange(4)
    state = {"complex64": complex64, "complex128": complex128, "shared": shared, "alias": shared}
    save_checkpoint(path, {"model_state_dict": state})
    loaded = load_checkpoint(path)["model_state_dict"]
    for key, value in state.items():
        assert loaded[key].dtype == value.dtype
        assert torch.equal(loaded[key], value)


def test_save_refuses_unsafe_metadata_and_non_tensor_state(tmp_path):
    path = tmp_path / "invalid.pypots"
    with pytest.raises(ValueError):
        save_checkpoint(path, {"model_state_dict": {"state": object()}})
    with pytest.raises(ValueError):
        save_checkpoint(path, {"model_state_dict": {}, "hyperparameters": {"invalid": object()}})
    assert not path.exists()


def test_existing_checkpoint_not_overwritten(tmp_path):
    model = DummyModel()
    path = tmp_path / "checkpoint.pypots"
    model.save(str(path))
    original = path.read_bytes()
    model.model.bias.data.fill_(42)
    model.save(str(path))
    assert path.read_bytes() == original
    model.save(str(path), overwrite=True)
    assert path.read_bytes() != original


@pytest.mark.parametrize("links", [True, False])
def test_a_saved_model_has_the_usual_permissions(tmp_path, links):
    usual = tmp_path / "usual"
    usual.touch()
    path = tmp_path / "shared.pypots"
    with patch("os.link", wraps=os.link, side_effect=None if links else OSError(errno.EPERM, "no links")):
        DummyModel().save(str(path))
    assert path.stat().st_mode == usual.stat().st_mode  # Colleagues can load it, as before 2.2.
    assert sorted(file.name for file in tmp_path.iterdir()) == ["shared.pypots", "usual"]


def test_trusted_cli_legacy_inspection(tmp_path):
    path = tmp_path / "legacy.pypots"
    torch.save({"model_state_dict": DummyModel().model.state_dict(), "model_class": "DummyModel"}, path)
    result = CliRunner().invoke(model_inspect, ["--path", str(path), "--trusted-legacy"])
    assert result.exit_code == 0, result.output
    assert "DummyModel" in result.output


def test_unsupported_path_and_no_overwrite(tmp_path):
    path = tmp_path / "checkpoint.pypots"
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_checkpoint(path)
    state = {"model_state_dict": {"weight": torch.ones(2)}}
    save_checkpoint(path, state)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_checkpoint(path, state)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
