"""Producer tests for approved category-only boundaries."""

import json
import os
import shlex
import subprocess
import sys

import pytest
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.utils.tsa_cli_core import from_error


def failure(args, category, message, code=1):
    for mode in ([], ["--json"]):
        result = CliRunner().invoke(cli, [*args, *mode])
        assert result.exit_code == code, (result.output, result.exception)
        assert message in result.output or message in str(result.exception)
        if mode:
            item = json.loads(result.stdout)["diagnostics"][0]
            assert item["category"] == category, item


@pytest.mark.parametrize("device", [1, ["cpu", 1]])
def test_user_device_config(tmp_path, device):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "task": "imputation",
                "model": {
                    "name": "SAITS",
                    "n_steps": 4,
                    "n_features": 1,
                    "n_layers": 1,
                    "d_model": 8,
                    "d_ffn": 8,
                    "n_heads": 1,
                    "d_k": 8,
                    "d_v": 8,
                },
                "device": device,
            }
        )
    )
    failure(["train", "--config", str(config)], "INPUT", "device")


def test_bad_search_space(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"task": "imputation", "model": {"name": "SAITS"}, "search_space": {}}))
    failure(["hpo", "--config", str(config)], "INPUT", "non-empty 'search_space'")


def test_missing_checkout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    failure(["dev"], "ENVIRONMENT", "missing PyPOTS checkout files")


def test_failed_subprocess_diagnostic_does_not_disclose_child_output(tmp_path, monkeypatch):
    from pypots.cli import dev
    from pypots.cli.base import execute_command

    monkeypatch.setattr(dev, "check_if_under_root_dir", lambda **_: True)
    monkeypatch.setattr(
        dev,
        "execute_command",
        lambda _: execute_command(
            (subprocess.list2cmdline if os.name == "nt" else shlex.join)(
                [
                    sys.executable,
                    "-c",
                    "import sys; print('private stdout'); print('private stderr', file=sys.stderr); sys.exit(7)",
                ]
            ),
            verbose=False,
        ),
    )
    monkeypatch.chdir(tmp_path)
    human = CliRunner().invoke(cli, ["dev", "--run-tests"])
    assert human.exit_code == 1 and "private stderr" in str(human.exception)
    machine = CliRunner().invoke(cli, ["dev", "--run-tests", "--json"])
    assert machine.exit_code == 1
    item = json.loads(machine.stdout)["diagnostics"][0]
    assert item["category"] == "INTERNAL" and "exit code 7" in item["message"]
    assert "private" not in json.dumps(item) and "fix" not in item


def test_public_block_parameters_and_internal_catalogue():
    from pypots.nn.blocks import _get_entry, _resolve, infer_output_shape

    with pytest.raises(KeyError) as raised:
        _get_entry("invalid-block")
    assert from_error(raised.value, "pypots-cli")["category"] == "INPUT"
    with pytest.raises(TypeError) as raised:
        infer_output_shape("transformer_encoder", {}, [])
    assert from_error(raised.value, "pypots-cli")["category"] == "INPUT"
    with pytest.raises(TypeError) as raised:
        _resolve(_get_entry("transformer_encoder"), {}, [], supplied=False)
    assert from_error(raised.value, "pypots-cli")["category"] == "INTERNAL"


def test_training_device_unavailable_is_environment(tmp_path, monkeypatch):
    import h5py
    import numpy as np

    from pypots.forecasting.backtest import candidates

    data = tmp_path / "train.h5"
    with h5py.File(data, "w") as f:
        f["X"] = np.zeros((2, 4, 1))
        f["X_pred"] = np.zeros((2, 2, 1))

    def unavailable(device_type):
        raise AssertionError("CUDA unavailable in this environment")

    monkeypatch.setattr(candidates, "check_device_availability", unavailable)
    args = [
        "recommend",
        "--task",
        "forecasting",
        "--data",
        str(data),
        "--models",
        "DLinear",
        "--output_dir",
        str(tmp_path / "output"),
        "--device",
        "cuda",
    ]
    failure(args, "ENVIRONMENT", "CUDA unavailable")
    assert not (tmp_path / "output").exists()
