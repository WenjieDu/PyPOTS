"""Reject invalid configuration file contents at the command reader boundary."""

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


def test_config_reader_coverage():
    from pathlib import Path

    from tests.cli.round7b_artifacts_coverage import sites
    from tests.cli.test_tsa_cli_reasons import assert_producing_coverage, coverage_problems

    expected = {
        "cli/compose.py": 2,
        "cli/training_records.py": 2,
        "cli/workflows/benchmarking.py": 1,
        "cli/workflows/composition.py": 4,
        "cli/workflows/configuration.py": 3,
        "cli/workflows/model_registry.py": 1,
        "cli/workflows/prediction.py": 1,
        "cli/workflows/training.py": 2,
        "compose/checkpoint.py": 2,
        "compose/model.py": 2,
        "forecasting/backtest/candidates.py": 1,
        "forecasting/backtest/configuration.py": 4,
        "forecasting/backtest/inputs.py": 1,
        "utils/probe.py": 3,
        "hpo.py": 1,
        "utils/refusals.py": 3,
    }
    package = Path(__file__).resolve().parents[2] / "pypots"
    actual = {}
    for file in package.rglob("*.py"):
        source = file.read_text(encoding="utf-8")
        rows, raises = sites(source, {"CONFIGURATION_INVALID"})
        if rows:
            actual[file.relative_to(package).as_posix()] = sum(rows.values())
            assert not coverage_problems(source, set(REGISTRY["reasons"]), required_lines=raises)
    assert actual == expected
    assert_producing_coverage(
        REGISTRY,
        {
            ("CONFIGURATION_INVALID", "correct"),
            ("CONFIGURATION_INVALID", "overrides"),
            ("CONFIGURATION_INVALID", "constructor"),
            ("CONFIGURATION_INVALID", "required"),
            ("CONFIGURATION_INVALID", "pretrained"),
            ("MODEL_NAME_UNKNOWN", "correct"),
            # test_refusal_recovery.py::test_a_model_that_cannot_compete_is_named_with_its_reason
            ("CANDIDATE_UNSUPPORTED", "choose"),
            ("VALIDATION_PREDICTIONS_MISSING", "correct"),
        },
        ["reader_refusals"],
    )


@pytest.mark.parametrize(
    "name,content,check",
    [
        ("list.json", "[]", "mapping"),
        ("number.json", "42", "mapping"),
        ("broken.json", "{", "decode"),
        ("list.yaml", "- 1\n", "mapping"),
        ("empty.yaml", "", "mapping"),
        ("broken.yaml", "a: [1\n", "decode"),
    ],
)
def test_config_file_must_hold_a_mapping(tmp_path, name, content, check):
    """Every --config/--configs reader: a non-mapping or undecodable file is INPUT, never INTERNAL."""
    config = tmp_path / name
    config.write_text(content)
    args = ["train", "--config", str(config), "--train_set", str(tmp_path / "train.h5")]
    for mode in ([], ["--json"]):
        reply = CliRunner().invoke(cli, [*args, *mode])
        assert reply.exit_code == 1, (reply.output, reply.exception)
        if mode:
            details = {"field": "config", "check": check}
            assert_produced(json.loads(reply.stdout), REGISTRY, "CONFIGURATION_INVALID", "correct", details=details)


@pytest.mark.parametrize("content,check", [("{", "decode"), ("[]", "mapping"), ("42", "mapping")])
@pytest.mark.parametrize("command", ["train", "compose validate", "compose profile"])
def test_model_spec_file_must_hold_an_object(tmp_path, content, check, command):
    """--model-spec and compose: an undecodable or non-object spec is CONFIGURATION_INVALID, not a bare error."""
    spec = tmp_path / "spec.json"
    spec.write_text(content)
    if command == "train":
        args = ["train", "--model-spec", str(spec), "--train_set", str(tmp_path / "train.h5")]
    else:
        args = [*command.split(), str(spec)]
    for mode in ([], ["--json"]):
        reply = CliRunner().invoke(cli, [*args, *mode])
        assert reply.exit_code == 1, (reply.output, reply.exception)
        if mode:
            details = {"field": "model_spec", "check": check}
            assert_produced(json.loads(reply.stdout), REGISTRY, "CONFIGURATION_INVALID", "correct", details=details)
