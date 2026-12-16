"""Real model, block, composition and recommendation responses on all transports."""

import hashlib
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import yaml
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.utils import tsa_cli_core as core

GOLDEN = Path(__file__).with_name("golden")
CASES = {
    "registry": "model list",
    "anomaly": "model describe --task anomaly_detection --name TimesNet",
    "documented": "model describe --task imputation --name SAITS",
    "undocumented": "model describe --task imputation --name BRITS",
    "unknown-model": "model describe --task forecasting --name Absent",
    "capabilities": "model profile --task forecasting --name DLinear",
    "unknown-profile": "model profile --task forecasting --name Absent",
    "inline": "model config --task forecasting --name DLinear",
    "template": "model config --task forecasting --name DLinear --output template.json",
    "yaml": "model config --task forecasting --name DLinear --output ../template.yaml",
    "extension": "model config --task forecasting --name DLinear --output old.txt",
    "metadata": "model inspect --path model.pypots",
    "legacy": "model inspect --path old.pypots --trusted-legacy",
    "legacy-invalid": "model inspect --path old.pypots --trusted-legacy",
    "unchecked-invalid": "model inspect --path bad.pypots",
    "compatibility": "model inspect --path model.pypots --check-compatibility",
    "malformed": "model inspect --path bad.pypots --check-compatibility",
    "integrity": "model inspect --path model.pypots --verify-integrity",
    "corrupt": "model inspect --path model.pypots --verify-integrity",
    "both": "model inspect --path model.pypots --check-compatibility --verify-integrity",
    "blocked": "model inspect --path bad.pypots --check-compatibility --verify-integrity",
    "catalog": "block list",
    "empty": "block list --task nonexistent",
    "single": "block describe transformer_encoder",
    "ports": "block describe series_decomposition",
    "inventory": "block coverage",
    "schema": "compose schema",
    "linear": "compose validate ./spec.json",
    "count": "compose validate ./spec.json --count-params",
    "branch": "compose validate ./spec.json",
    "frozen": "compose validate ./spec.json --count-params",
    "bad-stage": "compose validate ./spec.json",
    "forecast": "compose profile ./spec.json",
    "classifier": "compose profile ./spec.json",
    "bad-profile": "compose profile ./spec.json",
    "dimensions": "recommend --task forecasting --model DLinear --n_steps 5 --n_features 2",
    "suggestion": "recommend --task imputation --data train.h5 --output config.yaml",
    "probe": "recommend --task forecasting --data train.h5 --model DLinear",
    "mixed": "recommend --task forecasting --data train.h5 --models DLinear,CSDI,FITS --output_dir out",
    "ineligible": "recommend --task forecasting --data train.h5 --model CSDI --output none.yaml",
    "left": "recommend --task forecasting --data train.h5 --models DLinear,TEFN --output_dir out",
    "dataset": "recommend --task forecasting --data train.h5",
}
ERRORS = {
    "unknown-model",
    "unknown-profile",
    "extension",
    "legacy-invalid",
    "unchecked-invalid",
    "malformed",
    "corrupt",
    "blocked",
    "bad-stage",
    "bad-profile",
    "left",
    "dataset",
}
GOLDENS = {"template", "extension", "legacy", "blocked", "ports", "linear", "bad-stage", "dimensions"}


def _spec(case):
    if case in ("classifier", "frozen"):
        return {
            "spec_version": 1,
            "task": "classification",
            "dims": {"T": 5, "F": 2, "N_CLASSES": 2},
            "stages": [{"block": "temporal_pool", "frozen": False}, {"block": "classification_head"}],
        }
    if case == "branch":
        return {
            "spec_version": 1,
            "task": "imputation",
            "dims": {"T": 5, "F": 2},
            "stages": [
                {"block": "series_decomposition", "id": "parts", "params": {"kernel_size": 3}},
                {"block": "add", "inputs": ["parts.seasonal", "parts.trend"]},
            ],
        }
    return {
        "spec_version": 1,
        "task": "forecasting",
        "dims": {"T": 5, "F": 2, "H": 2, "K": 2},
        "stages": [{"block": "time_linear", "params": {"out_len": 1 if case.startswith("bad-") else "H"}}],
    }


def _prepare(case, args):
    if args[0] == "compose" and args[1] != "schema":
        Path("spec.json").write_text(json.dumps(_spec(case)))
    if "old.pypots" in args:
        torch.save(
            {
                "model_class": "DLinear" if case == "legacy" else [],
                "pypots_version": "2.0",
                "hyperparameters": {"secret": "private"},
            },
            "old.pypots",
        )
    if "bad.pypots" in args:
        Path("bad.pypots").write_bytes(bytes(16))
    if "model.pypots" in args:
        from pypots.forecasting import DLinear

        model = DLinear(5, 2, 2, 2, moving_avg_window_size=3, epochs=1, device="cpu")
        file = Path("model.pypots")
        model.save(str(file.absolute()), metadata={"secret": "private"})
        if case == "corrupt":
            raw = file.read_bytes()
            file.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    if "--data" in args:
        with h5py.File("train.h5", "w") as handle:
            handle["X"] = np.arange(8, dtype="f").reshape(4, 1, 2)
            handle["X_pred"] = np.arange(16, dtype="f").reshape(4, 2, 2)
            if case != "probe":
                handle.attrs["task_state"] = json.dumps(
                    {"target_features": ["001", "001" if case == "dataset" else "1"]}
                )
        if case == "mixed":
            with h5py.File("val.h5", "w") as handle:
                handle["X"] = np.ones((4, 1, 2))
        if case == "left":
            Path("out/TEFN.yaml").mkdir(parents=True)
            Path("out/obsolete.yaml").touch()
    if case == "extension":
        Path("old.txt").write_text("old")


def _run(args, transport):
    if transport == "subprocess":
        result = subprocess.run(
            [sys.executable, "-c", "from pypots.cli.pypots_cli import main; main()", *args],
            capture_output=True,
            check=False,
            timeout=600,
        )
        raw, code = result.stdout, result.returncode
    else:
        result = CliRunner().invoke(cli, args)
        raw, code = result.stdout_bytes, result.exit_code
    assert raw, result.stderr
    doc = core.load_child(raw)
    assert doc["command"] == ("recommend" if args[0] == "recommend" else " ".join(args[:2]))
    assert doc["payloads"] == 1 and "stage" not in doc["data"] and not doc["questions"]
    shown = json.loads(raw)
    if transport == "compact" or not shown["complete"]:
        assert not shown["complete"] and shown["payloads"] == 1 and shown["data"] == {}
    assert code == int(doc["status"] == "error")
    return doc


def _artifacts(case, args, data):
    expected = []
    if "--path" in args:
        expected.append(("model", "read", args[args.index("--path") + 1]))
    if args[0] == "compose" and args[1] != "schema" and case not in ERRORS:
        expected.append(("input", "read", "./spec.json"))
    if "--data" in args and case not in ERRORS:
        expected.append(("input", "read", "train.h5"))
        if case == "mixed":
            expected.append(("input", "read", str(Path("val.h5").absolute())))
    if case in ("template", "yaml", "suggestion"):
        file = args[args.index("--output") + 1]
        expected.append(("config", "written", str(Path(file).resolve()) if case == "yaml" else file))
    if case in ("mixed", "left"):
        expected.append(("config", "left" if case == "left" else "written", "out/DLinear.yaml"))
    rows = data.get("artifacts", [])
    assert [(r["role"], r["access"], r["path"]["path"]) for r in rows] == expected
    for row in rows:
        file = Path(row["path"]["path"])
        assert row["path"]["base"] == ("absolute" if file.is_absolute() else "cwd")
        assert row["exists"] and file.is_file() and row["usable"] == (row["access"] == "written")
        assert "sha256" not in row and "bytes" not in row
        if row["role"] == "config":
            assert yaml.safe_load(file.read_text())["model"]["name"] == row["model"]
        if row["role"] == "input" and file.suffix == ".h5":
            assert row["split_role"] == file.stem


@pytest.mark.parametrize("transport", ["in-process", "subprocess", "compact"])
@pytest.mark.parametrize("case", CASES)
def test_model_payload(tmp_path, monkeypatch, case, transport):
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")
    if transport == "compact":
        monkeypatch.setattr(core, "render", partial(core.render, bound=128))
    args = CASES[case].split()
    _prepare(case, args)
    doc = _run([*args, "--json"], transport)
    data = doc["data"]
    assert doc["status"] == ("error" if case in ERRORS else "ok"), doc
    _artifacts(case, args, data)
    if case in ERRORS:
        assert not (set(data) - {"artifacts", "identity", "checks"})
    if "--path" in args:
        assert "private" not in core.encode(doc)
        expected = []
        if "--check-compatibility" in args or "--verify-integrity" in args:
            expected = ["format", "metadata"]
            if "--check-compatibility" in args:
                expected += ["architecture", "environment", "external_dependencies"]
            if "--verify-integrity" in args:
                expected += ["integrity"]
        assert [r["check"] for r in data.get("checks", [])] == expected
        if "model.pypots" in args:
            from pypots import inspect_model

            metadata = inspect_model("model.pypots")
            assert data["identity"]["artifact_id"] == metadata["identity"]["artifact_id"]
            assert data["identity"]["model"] == "DLinear"
            if case == "corrupt":
                assert data["checks"][-1]["state"] == "findings"
        else:
            assert "identity" not in data
    if case in ("forecast", "classifier"):
        canonical = json.dumps(_spec(case), sort_keys=True, separators=(",", ":")).encode()
        assert data["spec_sha256"] == hashlib.sha256(canonical).hexdigest()
    if case in ("classifier", "frozen"):
        assert data["parameter_count"] == data["trainable_parameter_count"] > 0
    if case == "classifier":
        assert data["frozen_stages"] == []
    if case == "branch":
        assert [r["port"] for r in data["stages"][0]["outputs"]] == ["seasonal", "trend"]
    if case == "schema":
        from pypots.compose import spec_json_schema

        assert json.loads(data["schema_json"]) == spec_json_schema() and '"$ref"' not in data["schema_json"]
    if case == "mixed":
        assert [r["outcome"] for r in data["models"]] == ["ok", "ineligible", "invalid_config"]
        assert data["data_properties"]["target_features"] == ["001", "1"]
        assert [r["model"] for r in data["unstable"]["probe_details"]] == ["DLinear", "CSDI", "FITS"]
    if case == "probe":
        assert data["data_properties"]["target_features"] is None
    if case == "ineligible":
        assert data["models"][0]["outcome"] == "ineligible" and not Path("none.yaml").exists()
    if case == "anomaly":
        assert [r["option"] for r in data["io"]["predict"]["output_keys_by_option"]] == [
            "return_scores=True",
            "threshold supplied",
        ]
    if case == "registry":
        pairs = [(row["task"], row["model"]) for row in data["models"]]
        assert len(pairs) == len(set(pairs))
    if case == "inventory":
        assert "counts" in data["unstable"]
        for field in ("catalogued", "excluded"):
            names = [row["module_class"] for row in data[field]]
            assert len(names) == len(set(names))
    if case == "empty":
        assert data == {"blocks": []}
    if case == "extension":
        assert Path("old.txt").read_text() == "old"
    if case == "bad-stage":
        message = doc["diagnostics"][0]["message"]
        assert "stage 0" in message and "expected" in message and "actual" in message
    if case in GOLDENS:
        assert doc == json.loads((GOLDEN / f"models-{case}.json").read_text())


def test_controls_stay_outside_projection(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("control was projected")

    monkeypatch.setattr(core, "project", forbidden)
    for words in (
        "model list --help",
        "model describe",
        "block describe absent",
        "compose validate",
        "compose schema --task unknown",
        "recommend --task imputation",
    ):
        result = CliRunner().invoke(cli, [*words.split(), "--json"])
        doc = core.load_child(result.stdout_bytes)
        assert result.exit_code == (0 if "--help" in words else 2)
        assert "payloads" not in doc and not doc["data"]

    taken = tmp_path / "taken"
    taken.write_text("original")
    for case in ("registry", "catalog", "single", "inventory", "schema"):
        result = CliRunner().invoke(cli, [*CASES[case].split(), "--json", "--detail-output", str(taken)])
        doc = core.load_child(result.stdout_bytes)
        assert doc["command"] == "pypots-cli" and doc["status"] == "error" and "payloads" not in doc
        assert doc["diagnostics"][0]["reason"] == "DETAIL_OUTPUT_OCCUPIED"
        assert taken.read_text() == "original"


def test_writer_evidence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = [*CASES["template"].split(), "--json"]
    file = Path("template.json")
    file.write_text("previous")

    def interrupted(value, stream, **kwargs):
        stream.write("partial")
        raise OSError("interrupted")

    def replaced(value, stream, **kwargs):
        interrupted_file = Path("other")
        interrupted_file.write_text("unrelated")
        interrupted_file.replace(file)
        raise OSError("replaced")

    for writer in (interrupted, replaced):
        with monkeypatch.context() as patch:
            patch.setattr(json, "dump", writer)
            doc = _run(args, "in-process")
        assert doc["status"] == "error"
        if writer == interrupted:
            assert file.read_text() == "partial"
            assert doc["data"] == {
                "artifacts": [
                    {
                        "role": "config",
                        "access": "left",
                        "model": "DLinear",
                        "path": {"path": "template.json", "base": "cwd"},
                        "exists": True,
                        "usable": False,
                    }
                ]
            }
        else:
            assert file.read_text() == "unrelated" and doc["data"] == {}
    Path("occupied.yaml").mkdir()
    assert _run([*args[:-2], "occupied.yaml", "--json"], "in-process")["data"] == {}


def test_literal_order_and_exact_keys():
    from pypots.cli.model_payloads import capabilities, configuration, graph

    literals = {"001": "001", "1": 1, "true": True, "null": None}
    config = {
        "model": dict(name="001", **literals),
        "training": {"saving_path": "../runs", "token": "private"},
        "data": {},
        "device": "cpu",
        "seed": 1,
    }
    row = configuration(config)
    assert [setting["parameter"] for setting in row["settings"]] == list(literals)
    assert [setting["value_text"] for setting in row["settings"]] == ['"001"', "1", "true", "null"]
    assert row["saving_path"] == {"path": str(Path.cwd().parent / "runs"), "base": "absolute"}
    assert capabilities({}) == []
    stage = {
        "input_names": ["001", "001"],
        "input_shapes": [["B * 2", 1], ["B * 2", 1]],
        "resolved_params": {},
        "output_shape": {"001": ["B", 1], "1": ["B", 2]},
    }
    result = graph({"valid": True, "stages": [stage], "dims": {"T": 1, "F": 1}}, "spec.json")
    item = result["stages"][0]
    assert [v["source"] for v in item["inputs"]] == ["001", "001"]
    assert [v["port"] for v in item["outputs"]] == ["001", "1"]
    assert item["resolved_params"] == [] and item["inputs"][0]["shape"]["batch"] == "B * 2"


def test_missing_bibliography(monkeypatch):
    monkeypatch.setattr("pypots.model_docs.load_references", dict)
    doc = _run([*CASES["documented"].split(), "--json"], "in-process")
    assert doc["data"]["references"] == [{"key": "du2023SAITS", "resolved": False}]


def test_catalog_contracts():
    from pypots.cli.agent_contract import PAYLOADS
    from pypots.cli.model_payloads import block_contract
    from pypots.nn.blocks import get_block, list_blocks

    schema = core.load_registry(PAYLOADS)["commands"]["block describe"]["outcomes"]["ok"]
    for block in list_blocks():
        contract = block_contract(get_block(block["name"]))
        public = {
            key: value
            for key, value in contract.items()
            if key not in {"factory", "call_kwargs", "test_dims", "test_params"}
        }
        assert not core.payload_value_problems(schema, public, strict=True)
        for field, key in (
            ("inputs", "name"),
            ("outputs", "port"),
            ("params", "parameter"),
            ("derived_params", "parameter"),
        ):
            keys = [row.get(key) for row in public[field]]
            assert len(keys) == len(set(keys))


def test_pretrained(tmp_path, monkeypatch):
    from pypots.representation import TS2Vec
    from tests.compose.pretrained import _classifier_spec

    monkeypatch.chdir(tmp_path)
    model = TS2Vec(5, 3, 4, 5, 1, batch_size=8, epochs=1, device="cpu", verbose=False)
    model.save(tmp_path / "encoder.pypots")
    Path("spec.json").write_text(json.dumps(_classifier_spec("./encoder.pypots")))
    data = _run(["compose", "validate", "spec.json", "--count-params", "--json"], "in-process")["data"]
    assert data["stages"][0]["pretrained"] == {"path": "./encoder.pypots", "base": "cwd"}
    assert data["parameter_count"] > data["trainable_parameter_count"]
    profile = _run(["compose", "profile", "spec.json", "--json"], "in-process")["data"]
    assert profile["pretrained_stages"] == profile["frozen_stages"] == ["stage0"]


def _refused(args, reason, field):
    for machine in (False, True):
        result = CliRunner().invoke(cli, [*args, *(["--json"] if machine else [])])
        assert result.exit_code == 1, (result.output, result.exception)
        if machine:
            doc = core.load_child(result.stdout_bytes)
            assert doc["payloads"] == 1 and doc["status"] == "error"
            assert doc["diagnostics"][0]["reason"] == reason
            assert "identity" not in doc["data"] and "unstable" not in doc["data"]
            assert "private" not in core.encode(doc)
        assert field in result.output, result.output


def test_malformed_spec(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for patch, field in (
        ({"inputs": [1]}, "inputs"),
        ({"frozen": 1}, "frozen"),
        ({"params": {"out_len": True}}, "out_len"),
    ):
        spec = _spec("linear")
        spec["stages"][0].update(patch)
        Path("spec.json").write_text(json.dumps(spec))
        for command in ("validate", "profile"):
            _refused(["compose", command, "spec.json"], "CONFIGURATION_INVALID", field)
    spec = _spec("branch")
    spec["stages"][1]["id"] = "parts"
    Path("spec.json").write_text(json.dumps(spec))
    _refused(["compose", "validate", "spec.json"], "CONFIGURATION_INVALID", "stage 1. id")
    Path("spec.json").write_text('{"task":"private","task":"imputation"}')
    _refused(["compose", "validate", "spec.json"], "CONFIGURATION_INVALID", "model_spec")


def test_malformed_recommendation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for field, value in (
        ("n_pred_steps", '{"n_pred_steps":true}'),
        ("task_state", "{"),
        ("task_state", np.array([1, 2])),
        ("target_features", '{"target_features":[true]}'),
        ("split_role", np.array([1, 2])),
        ("X_pred_valid_mask", None),
        ("y", None),
    ):
        with h5py.File("train.h5", "w") as handle:
            handle["X"] = np.ones((4, 5, 2))
            handle["X_pred"] = np.ones((4, 1, 1))
            if value is None:
                handle.create_group(field)
            else:
                handle.attrs["split_role" if field == "split_role" else "task_state"] = value
        task = "classification" if field == "y" else "forecasting"
        _refused(
            ["recommend", "--task", task, "--data", "train.h5", "--output", "unused.yaml"], "DATASET_INVALID", field
        )
        assert not Path("unused.yaml").exists()


def test_derived_validation_path_is_normalized(tmp_path, monkeypatch):
    data, work = tmp_path / "data", tmp_path / "work"
    data.mkdir()
    work.mkdir()
    with h5py.File(data / "train.h5", "w") as handle:
        handle["X"] = np.arange(8, dtype="f").reshape(4, 1, 2)
        handle["X_pred"] = np.arange(16, dtype="f").reshape(4, 2, 2)
        handle.attrs["task_state"] = json.dumps({"target_features": ["001", "1"]})
    with h5py.File(data / "val.h5", "w") as handle:
        handle["X"] = np.ones((4, 1, 2))
    monkeypatch.chdir(work)
    doc = _run(
        ["recommend", "--task", "forecasting", "--data", "../data/train.h5", "--model", "DLinear", "--json"],
        "in-process",
    )
    paths = {
        item.get("split_role"): item["path"]["path"] for item in doc["data"]["artifacts"] if item["role"] == "input"
    }
    assert paths["val"] == os.path.abspath("../data/val.h5")


def test_bad_metadata(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from pypots.utils.artifact import FORMAT_ID, new_metadata

    monkeypatch.chdir(tmp_path)
    for field in ("software", "restoration", "state"):
        metadata = new_metadata()
        metadata["user_metadata"] = {"secret": "private"}
        if field == "software":
            metadata["environment"]["software"] = {"001": []}
        elif field == "restoration":
            metadata["model"]["restoration"]["supported"] = 1
        else:
            metadata["state"]["type"] = ["full"]
        save_file({}, "model.pypots", metadata={"format": FORMAT_ID, "metadata": json.dumps(metadata)})
        for flags in ([], ["--check-compatibility"]):
            _refused(["model", "inspect", "--path", "model.pypots", *flags], "ARTIFACT_METADATA_INVALID", field)
    # A field only the identity reader checks: human output is refused before any partial report.
    metadata = new_metadata()
    metadata["model"]["restoration"]["reason"] = 123
    save_file({}, "model.pypots", metadata={"format": FORMAT_ID, "metadata": json.dumps(metadata)})
    human = CliRunner().invoke(cli, ["model", "inspect", "--path", "model.pypots"])
    assert human.exit_code == 1 and "Model file:" not in human.stdout
    torch.save({"metadata": metadata}, "old.pypots")
    assert _run([*CASES["legacy"].split(), "--json"], "in-process")["data"].keys() == {"artifacts", "checks"}
    torch.save({"metadata": {"model_class": "001", "pypots_version": [1]}}, "old.pypots")
    _refused(CASES["legacy"].split(), "ARTIFACT_METADATA_INVALID", "pypots_version")
