"""Read-only model facts; no model construction, fitting or inference."""

import ast
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

ROOT = Path(__file__).resolve().parents[2]


def reader():
    assert (ROOT / "pypots/model_profiles/__init__.py").is_file(), "Canonical profile reader is missing"
    return importlib.import_module("pypots.model_profiles")


def test_profiles_cover_task_specific_interfaces():
    profiles = reader().list_profiles()
    assert len(profiles["profiles"]) == 30
    forecasting = {item["model"] for item in profiles["profiles"] if item["task"] == "forecasting"}
    assert forecasting == {
        "BTTF",
        "CSDI",
        "DLinear",
        "FiLM",
        "FITS",
        "GPT4TS",
        "LIFTS",
        "MICN",
        "MixLinear",
        "ModernTCN",
        "MOMENT",
        "SegRNN",
        "TEFN",
        "TimeLLM",
        "TimeMixer",
        "TimeMixerPP",
        "TimesNet",
        "Transformer",
        "TSICL",
    }
    for item in profiles["profiles"]:
        profile = reader().get_model_profile(item["task"], item["model"])
        assert profile["status"] == "profiled" and profile["evidence_state"] == "current"
        assert profile["package_version"] and len(profile["profile_sha256"]) == 64
        assert profile["claims"]["physical_time_input"]["status"] == "unsupported"
        if item["model"] == "TSICL" and item["task"] == "forecasting":
            assert profile["claims"]["all_empty_window"]["status"] == "supported"
        else:
            assert profile["claims"]["all_empty_window"]["status"] == "unknown"
        if item["task"] == "forecasting":
            assert {"channel_mixing", "covariate_use"} <= profile["claims"].keys()
        assert all(e["state"] == "current" for e in profile["evidence"].values())
    assert reader().get_model_profile("forecasting", "SAITS")["status"] == "not_profiled"
    assert reader().get_model_profile("classification", "iTransformer")["status"] == "not_profiled"
    assert len(reader().list_profiles("clustering")["profiles"]) == 2


def test_locf_has_no_trained_shape_contract():
    profile = reader().get_model_profile("imputation", "LOCF")
    assert "no learned" in profile["inputs"]["sequence_length"].lower()
    assert "fixed trained" not in profile["claims"]["input_shape"]["note"]


def isolated_package(tmp_path, monkeypatch):
    module = reader()
    root = tmp_path / "pypots"
    shutil.copytree(ROOT / "pypots/model_profiles", root / "model_profiles")
    for profile in module.list_profiles()["profiles"]:
        record = module.get_model_profile(profile["task"], profile["model"])
        for evidence in record["evidence"].values():
            target = root / evidence["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "pypots" / evidence["path"], target)
    monkeypatch.setattr(module, "_PACKAGE_ROOT", root)
    return root, root / "model_profiles/classification/GRUD.json"


def test_changed_or_missing_source_is_not_current(tmp_path, monkeypatch):
    root, path = isolated_package(tmp_path, monkeypatch)
    original = path.read_bytes()
    target = root / "data/utils.py"
    target.write_bytes(target.read_bytes() + b"\n# change\n")
    record = reader().get_model_profile("classification", "GRUD")
    assert record["evidence_state"] == "stale"
    assert record["claims"]["time_delta"]["evidence_state"] == "stale"
    assert record["claims"]["input_shape"]["evidence_state"] == "current"
    assert path.read_bytes() == original
    target.unlink()
    assert reader().get_model_profile("classification", "GRUD")["evidence_state"] == "unavailable"


@pytest.mark.parametrize(
    "task,name",
    [("../classification", "GRUD"), ("classification", "../GRUD"), ("not_a_task", "GRUD"), ("classification", "a/b")],
)
def test_unsafe_or_invalid_identifiers(task, name):
    with pytest.raises(ValueError):
        reader().get_model_profile(task, name)


@pytest.mark.parametrize(
    "fault", ["nan", "duplicate", "status", "escape", "oversize", "symlink", "status_type", "depth"]
)
def test_malformed_profiles_and_evidence_reject(tmp_path, monkeypatch, fault):
    root, path = isolated_package(tmp_path, monkeypatch)
    record = json.loads(path.read_text())
    if fault == "nan":
        path.write_text(path.read_text().replace('"schema_version": 1', '"schema_version": NaN'))
    elif fault == "duplicate":
        path.write_text('{"schema_version":1,' + path.read_text()[1:])
    elif fault == "status":
        record["claims"]["time_delta"]["status"] = "maybe"
    elif fault == "escape":
        next(iter(record["evidence"].values()))["path"] = "../outside.py"
    elif fault == "oversize":
        path.write_bytes(b" " * (256 * 1024 + 1))
    elif fault == "status_type":
        record["claims"]["time_delta"]["status"] = []
    elif fault == "depth":
        path.write_text("[" * 2000 + "0" + "]" * 2000)
    else:
        source = root / "data/utils.py"
        source.unlink()
        source.symlink_to(ROOT / "pypots/data/utils.py")
    if fault in {"status", "escape", "status_type"}:
        path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        reader().get_model_profile("classification", "GRUD")


def test_query_is_lightweight_and_read_only(tmp_path):
    before = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "pypots/model_profiles").rglob("*.json")
    }
    code = """
import importlib.abc, sys, json
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','numpy','h5py','sklearn','transformers'}:
            raise AssertionError('Heavy import: '+fullname)
sys.meta_path.insert(0,Block())
from pypots.model_profiles import get_model_profile
p=get_model_profile('classification','GRUD')
assert not any(k.startswith('pypots.classification') for k in sys.modules)
print(json.dumps(p,allow_nan=False))
"""
    process = subprocess.run(  # noqa: PLW1510 - the return code is asserted below
        [sys.executable, "-B", "-c", code],
        cwd=tmp_path,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout)["evidence_state"] == "current"
    assert before == {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "pypots/model_profiles").rglob("*.json")
    }


@pytest.mark.parametrize(
    "args,code,status",
    [
        (["--task", "classification", "--name", "GRUD"], 0, "profiled"),
        (["--task", "classification", "--name", "BRITS"], 2, "not_profiled"),
        (["--task", "../bad", "--name", "GRUD"], 1, "error"),
        (["--name", "GRUD"], 1, "error"),
        ([], 0, "ok"),
    ],
)
def test_profile_cli_finite_json_and_exit(args, code, status):
    from pypots.cli.model import model

    result = CliRunner().invoke(model, ["profile", "--json", *args])
    assert result.exit_code == code, result.output
    assert json.loads(result.output)["status"] == status


def test_cli_reports_stale_without_changing_evidence(tmp_path, monkeypatch):
    from pypots.cli.model import model

    root, _path = isolated_package(tmp_path, monkeypatch)
    (root / "data/utils.py").write_text("changed")
    result = CliRunner().invoke(model, ["profile", "--task", "classification", "--name", "GRUD", "--json"])
    assert result.exit_code == 2
    assert json.loads(result.output)["evidence_state"] == "stale"


@pytest.mark.parametrize(
    "args", [["--json", "--bogus"], ["--bogus", "--json"], ["--json", "--task"], ["--json", "extra"]]
)
def test_invalid_arguments_always_keep_json_intent(args):
    from pypots.cli.model import model

    result = CliRunner().invoke(model, ["profile", *args])
    assert result.exit_code == 1
    assert json.loads(result.output)["status"] == "error"


def test_time_interface_source_contracts_without_nn_execution():
    reader()
    delta = (ROOT / "pypots/data/utils.py").read_text()
    assert "torch.ones(1, n_features, device=device) + (1 - mask[step - 1])" in delta
    raindrop = (ROOT / "pypots/classification/raindrop/model.py").read_text()
    assert (
        sum(
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == "torch.tensor"
            and node.args
            and ast.unparse(node.args[0]) == "range(n_steps)"
            for node in ast.walk(ast.parse(raindrop))
        )
        == 2
    )
    seft = (ROOT / "pypots/nn/modules/seft/backbone.py").read_text()
    assert "torch.linspace(0.0, 1.0, n_steps" in seft


def test_generated_profiles_are_current():
    from pypots.model_profiles.generate import generate

    assert generate(check=True) == []


def test_generator_detects_and_repairs_drift(tmp_path):
    from pypots.model_profiles.generate import generate

    root = tmp_path / "pypots"
    # Use real declarations and evidence without touching the working tree.
    shutil.copytree(ROOT / "pypots", root, ignore=shutil.ignore_patterns("__pycache__"))
    assert generate(root, check=True) == []
    output = root / "model_profiles/forecasting/TEFN.json"
    before = output.read_bytes()
    source = root / "forecasting/tefn/model.py"
    source.write_text(
        source.read_text().replace("The PyTorch implementation of the TEFN", "An implementation of the TEFN", 1)
    )
    assert output in generate(root, check=True)
    assert output.read_bytes() == before
    env = dict(os.environ, PYTHONPATH=str(root.parent))
    result = subprocess.run(
        [sys.executable, "-m", "pypots.model_profiles.generate", "--check"],
        cwd=root.parent,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1, result.stderr
    assert "model_profiles/forecasting/TEFN.json" in result.stdout
    assert output.read_bytes() == before
    assert output in generate(root)
    assert output.read_bytes() != before
    evidence = root / "nn/modules/tefn/backbone.py"
    evidence.write_bytes(evidence.read_bytes() + b"\n# evidence drift\n")
    assert output in generate(root, check=True)
    assert output in generate(root)
    assert generate(root, check=True) == []
    assert generate(root) == []
    output.unlink()
    assert output in generate(root, check=True)
