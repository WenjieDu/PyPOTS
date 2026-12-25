"""Artifact checks: real saved files, actual constructors and both CLI modes."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from click.testing import CliRunner
from safetensors.torch import save_file

import pypots
from pypots.cli.pypots_cli import cli
from pypots.utils import artifact_registry, model_artifact
from pypots.utils.artifact import FORMAT_ID, new_metadata
from pypots.utils.checkpoint import load_checkpoint, save_checkpoint
from pypots.utils.tsa_cli_core import from_error, load_child
from tests.base.test_model_loading import DummyModel
from tests.cli.test_tsa_cli_reasons import PACKAGE, REGISTRY, assert_produced, assert_producing_coverage

CASES = [
    ("legacy", "ARTIFACT_FORMAT_LEGACY", "recover", 1),
    ("newer", "ARTIFACT_FORMAT_UNSUPPORTED", "environment", 1),
    ("metadata", "ARTIFACT_METADATA_INVALID", None, 1),
    ("payload", "ARTIFACT_PAYLOAD_INVALID", None, 1),
    ("identity", "MODEL_IDENTITY_MISSING", None, 1),
    ("unknown", "MODEL_NOT_REGISTERED", "environment", 1),
    ("renamed", "MODEL_NAME_CHANGED", None, 0),
    ("missing_parameter", "MODEL_PARAMETER_MISSING", "environment", 1),
    ("extra_parameter", "MODEL_PARAMETER_UNKNOWN", "environment", 1),
    ("invalid_parameter", "MODEL_PARAMETER_INVALID", "environment", 1),
    ("unsafe_parameter", "MODEL_PARAMETER_UNSAFE", None, 1),
    ("unsupported", "MODEL_RESTORATION_UNSUPPORTED", "choice", 1),
    ("version", "DEPENDENCY_VERSION_CHANGED", "environment", 0),
    ("dependency", "DEPENDENCY_MISSING", "environment", 0),
    ("weights", "EXTERNAL_WEIGHTS_REQUIRED", "environment", 0),
    ("digest", "ARTIFACT_DIGEST_MISMATCH", None, 1),
    ("no_digest", "ARTIFACT_DIGEST_MISSING", None, 1),
    ("inaccessible", "FILE_INACCESSIBLE", "rerun", 1),
]


@pytest.mark.parametrize(("fault", "reason", "variant", "exit_code"), CASES)
def test_artifact_producer(tmp_path, monkeypatch, fault, reason, variant, exit_code):
    path = tmp_path / "model.pypots"
    options = ["--check-compatibility"]
    if fault == "legacy":
        torch.save(DummyModel().model.state_dict(), path)
    elif fault == "payload":
        path.write_bytes(b"\x00" * 16)
    elif fault in ("newer", "metadata", "identity", "no_digest"):
        metadata = new_metadata()
        if fault == "newer":
            metadata["format"]["version"] += 1
        elif fault == "metadata":
            del metadata["model"]["task"]
        elif fault == "no_digest":
            options = ["--verify-integrity"]
        save_file({}, str(path), metadata={"format": FORMAT_ID, "metadata": json.dumps(metadata)})
    elif fault == "renamed":
        monkeypatch.setattr(artifact_registry, "_RESTORERS", {})
        monkeypatch.setattr(artifact_registry, "_ALIASES", {})

        class RegisteredModel(DummyModel):
            def __init__(self, width=2):
                super().__init__()
                self.model = torch.nn.Linear(width, width)

        pypots.register_model_restorer("imputation", RegisteredModel, aliases=("OldRegisteredModel",))
        RegisteredModel().save(path)
        checkpoint = load_checkpoint(path)
        checkpoint["metadata"]["model"]["name"] = "OldRegisteredModel"
        save_checkpoint(path, checkpoint, overwrite=True)
    else:
        model = pypots.imputation.SAITS(
            n_steps=4, n_features=2, n_layers=1, d_model=4, n_heads=1, d_k=4, d_v=4, d_ffn=4, device="cpu"
        )
        model.save(path)
        checkpoint = load_checkpoint(path)
        metadata = checkpoint["metadata"]
        config = metadata["model"]["hyperparameters"]
        if fault == "unknown":
            metadata["model"]["name"] = "NotAnInstalledModel"
        elif fault == "missing_parameter":
            del config["n_steps"]
        elif fault == "extra_parameter":
            config["not_a_parameter"] = 1
        elif fault == "invalid_parameter":
            config["n_steps"] = {"invalid": True}
        elif fault == "unsafe_parameter":
            config["saving_path"] = str(tmp_path / "must-not-be-created")
        elif fault == "unsupported":
            metadata["model"]["restoration"]["supported"] = False
        elif fault == "version":
            metadata["environment"]["software"]["pypots"] = "0.0.1"
        elif fault == "dependency":
            metadata["environment"]["software"]["transformers"] = "1.0"
            versions = model_artifact.software_versions()
            versions["transformers"] = None
            monkeypatch.setattr(model_artifact, "software_versions", lambda: versions)
        elif fault == "weights":
            metadata["state"]["external_dependencies"] = [
                {
                    "source": "local",
                    "identifier": "frozen-weights",
                    "files": [{"filename": "weights", "sha256": "a" * 64}],
                }
            ]
        save_checkpoint(path, checkpoint, overwrite=True)
        if fault == "digest":
            raw = path.read_bytes()
            path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            options = ["--verify-integrity"]

    original = path.read_bytes()
    args = ["model", "inspect", "--path", str(path), *options]
    if fault == "inaccessible":
        # Simulate a real read-boundary OS error without chmod or changing the file.
        with patch("pypots.utils.checkpoint.inspect_checkpoint", side_effect=PermissionError("denied")):
            with pytest.raises(PermissionError) as raised:
                pypots.inspect_model(path, check_compatibility=True)
            assert_produced(from_error(raised.value, "pypots-cli"), REGISTRY, reason, variant)
            machine = CliRunner().invoke(cli, [*args, "--json"])
            human = CliRunner().invoke(cli, args)
    else:
        report = pypots.inspect_model(
            path,
            check_compatibility="--check-compatibility" in options,
            verify_integrity="--verify-integrity" in options,
        )
        assert_produced(report["compatibility"], REGISTRY, reason, variant)
        machine = CliRunner().invoke(cli, [*args, "--json"])
        human = CliRunner().invoke(cli, args)
    assert human.exit_code == machine.exit_code == exit_code, (human.output, machine.output, machine.exception)
    assert_produced(load_child(machine.stdout), REGISTRY, reason, variant)
    assert path.read_bytes() == original
    assert not (tmp_path / "must-not-be-created").exists()


def test_artifact_producing_coverage():
    assert_producing_coverage(
        REGISTRY,
        {(reason, variant) for _, reason, variant, _ in CASES}
        | {("FILE_INACCESSIBLE", "restore_access")}
        # Produced in tests/base/test_released_models.py.
        | {("MODEL_COMPUTATION_CHANGED", "retrain"), ("MODEL_COMPUTATION_CHANGED", "settings")},
        ["artifact_checks"],
    )


def test_artifact_ast_coverage():
    from tests.cli.round7b_artifacts_coverage import snapshot

    actual, _ = snapshot(PACKAGE, REGISTRY)
    assert actual == json.loads(Path(__file__).with_name("round7b_artifacts_sites.json").read_text())
    assert {row[2] for rows in actual.values() for row in rows} == {
        name for name, entry in REGISTRY["reasons"].items() if "artifact_checks" in entry["groups"]
    }


@pytest.mark.parametrize("field", ["external_dependencies", "module_versions", "artifact_id"])
def test_external_metadata_type_is_input(tmp_path, field):
    path = tmp_path / "model.pypots"
    metadata = new_metadata()
    if field == "artifact_id":
        metadata["identity"][field] = 17
    else:
        metadata["state"][field] = 17
    save_file({}, str(path), metadata={"format": FORMAT_ID, "metadata": json.dumps(metadata)})
    for mode in ([], ["--json"]):
        reply = CliRunner().invoke(cli, ["model", "inspect", "--path", str(path), *mode])
        assert reply.exit_code == 1, reply.output
        if mode:
            assert_produced(load_child(reply.stdout), REGISTRY, "ARTIFACT_METADATA_INVALID", None)
    with pytest.raises(ValueError) as raised:
        load_checkpoint(path)
    assert_produced(from_error(raised.value, "pypots-cli"), REGISTRY, "ARTIFACT_METADATA_INVALID", None)


def test_legacy_load_refuses_at_producer(tmp_path):
    path = tmp_path / "legacy.pt"
    torch.save(DummyModel().model.state_dict(), path)
    with pytest.raises(ValueError) as raised:
        load_checkpoint(path)
    assert_produced(from_error(raised.value, "pypots-cli"), REGISTRY, "ARTIFACT_FORMAT_LEGACY", "recover")


def test_trusted_full_module_inspection_refusal(tmp_path):
    path = tmp_path / "legacy.pt"
    torch.save(DummyModel().model, path)
    before = path.read_bytes()
    for mode in ([], ["--json"]):
        reply = CliRunner().invoke(cli, ["model", "inspect", "--path", str(path), "--trusted-legacy", *mode])
        assert reply.exit_code == 1, reply.output
        if mode:
            assert_produced(load_child(reply.stdout), REGISTRY, "ARTIFACT_FORMAT_LEGACY", "recover")
    assert path.read_bytes() == before


def test_public_invalid_restorer_factory_category():
    with pytest.raises(TypeError) as caught:
        pypots.register_model_restorer("imputation", DummyModel, factory=0)
    assert from_error(caught.value, "pypots-cli")["category"] == "INPUT"
