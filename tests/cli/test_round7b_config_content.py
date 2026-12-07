"""Actual CLI file-content refusals under class rule 8."""

import json

import pytest
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced


@pytest.mark.parametrize(
    "case,field,check",
    [
        ("benchmark", "output", "path_boundary"),
        ("spec_model", "model", "exclusive_spec"),
        ("spec_task", "task", "spec_task"),
        ("train_class", "model.name", "exclusive_class"),
        ("predict_class", "model.name", "exclusive_class"),
        ("train_set", "data.train_set", "required"),
        ("class_task", "task", "supported"),
    ],
)
def test_config_document_conflicts(tmp_path, case, field, check):
    config = tmp_path / "config.json"
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "spec_version": 1,
                "task": "forecasting",
                "dims": {"T": 5, "F": 3, "H": 2, "K": 1},
                "stages": [
                    {"block": "time_linear", "params": {"out_len": "H"}},
                    {"block": "feature_linear", "params": {"d_out": "K"}},
                ],
            }
        )
    )
    data = tmp_path / "data.h5"
    data.touch()
    value = {"task": "forecasting"}
    if case == "benchmark":
        value["output"] = "../outside.json"
        args = ["benchmark", "--config", str(config)]
    elif case == "spec_task":
        args = ["train", "--task", "imputation", "--model-spec", str(spec)]
    elif case in ("spec_model", "train_set"):
        if case == "spec_model":
            value["model"] = {"name": "DLinear"}
        args = ["train", "--config", str(config), "--model-spec", str(spec)]
    else:
        if case == "class_task":
            value["task"] = "unsupported"
        else:
            value["model"] = {"name": "DLinear"}
        args = [
            "predict" if case == "predict_class" else "train",
            "--config",
            str(config),
            "--model-class",
            "custom.py:Model",
        ]
        if case == "predict_class":
            args.extend(["--model_path", str(data), "--test_set", str(data)])
    config.write_text(json.dumps(value))
    original = config.read_bytes()
    for mode in ([], ["--json"]):
        reply = CliRunner().invoke(cli, [*args, *mode])
        assert reply.exit_code == 1, (reply.output, reply.exception)
        if mode:
            assert_produced(
                json.loads(reply.stdout),
                REGISTRY,
                "CONFIGURATION_INVALID",
                "correct",
                details={"field": field, "check": check},
            )
    assert config.read_bytes() == original
