"""Qualify the producer-owned fingerprint and binding refusals."""

import json
import shutil
from hashlib import sha256

import h5py
import numpy as np
import pandas as pd
import pytest
from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan
from ai4ts.evaluation.samples import create_plan
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.data.saving.h5 import load_bound_h5, save_bound_predictions, validate_bound_predictions
from pypots.sample_backtest import SampleCandidate, SamplePrediction, select, validate_candidates
from pypots.sample_backtest import test_run as score_test
from pypots.utils.tsa_cli_core import from_error
from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced, assert_producing_coverage, fix_reference_problems


def _ok(args):
    result = CliRunner().invoke(cli, [*map(str, args), "--json"])
    assert result.exit_code == 0, (result.output, repr(result.exception))
    return json.loads(result.stdout)["data"]


def _cli_refusal(args, expected=1):
    args = list(map(str, args))
    human = CliRunner().invoke(cli, args)
    machine = CliRunner().invoke(cli, [*args, "--json"])
    assert human.exit_code == machine.exit_code == expected, (human.output, machine.output, repr(machine.exception))
    result = json.loads(machine.stdout)
    assert not fix_reference_problems(result, {"pypots-cli": cli})
    return result


def _library_refusal(call):
    with pytest.raises(ValueError) as caught:
        call()
    return from_error(caught.value, "pypots-cli")


def _prepared(root):
    root.mkdir()
    source = root / "source.csv"
    source.write_text("a,b,c\n" + "\n".join(f"{i},{i * 2},{i * 3}" for i in range(20)))
    output = root / "prepared"
    _ok(
        [
            "data",
            "prepare",
            "--train",
            source,
            "--output_dir",
            output,
            "--task",
            "forecasting",
            "--preprocessing",
            "standard-v1",
            "--window_size",
            "4",
            "--n_pred_steps",
            "2",
            "--target_features",
            "c,a",
            "--missing_rate",
            "0",
        ]
    )
    return source, output / "train.h5"


def _change_binding(path, key, value):
    with h5py.File(path, "a") as handle:
        binding = json.loads(handle.attrs["pypots_binding"])
        binding[key] = value
        handle.attrs["pypots_binding"] = json.dumps(binding)


def _h5_cases(root, witness):
    source, prepared = _prepared(root)
    fake_plan = root / "plan.json"
    fake_plan.write_text("{}")
    witness(
        _cli_refusal(["data", "prepare", "--train", source, "--output_dir", root / "other", "--plan", fake_plan], 2),
        "PLAN_INPUT_MISMATCH",
        "syntax",
    )
    from ai4ts.data_protocols.preparation.registry import WindowRegistry
    from ai4ts.data_protocols.preparation.scaling import state_sha256

    registry_path = prepared.with_name("train_registry.json")
    for field in ("scaler", "task_state", "target"):
        for bound in (False, True):
            damaged = root / f"{field}-{bound}.h5"
            shutil.copyfile(prepared, damaged)
            registry = WindowRegistry.from_json(registry_path)
            with h5py.File(damaged, "a") as handle:
                if field == "scaler":
                    state = json.loads(handle.attrs["scaler_state"])
                    state["mean"][0] += 1
                    handle.attrs["scaler_state"] = json.dumps(state)
                else:
                    state = json.loads(handle.attrs["task_state"])
                    state["n_pred_steps"] += 1
                    handle.attrs["task_state"] = json.dumps(state)
                    if field == "target":
                        registry.task_state_sha256 = state_sha256(state)
                        handle.attrs["pypots_binding"] = json.dumps(registry.prediction_binding())
            if bound:
                registry.to_json(damaged.with_name(damaged.stem + "_registry.json"))
            reason = "PREDICTION_BINDING_MISMATCH" if bound else "DATASET_INVALID"
            variant = "recover" if bound else "matching_dataset"
            details = {"field": field} if bound else {"field": field, "check": "binding"}
            witness(_library_refusal(lambda damaged=damaged: load_bound_h5(damaged)), reason, variant, details)
            witness(
                _cli_refusal(
                    ["evaluate", "--task", "forecasting", "--predictions", prepared, "--ground_truth", damaged]
                ),
                reason,
                variant,
                details,
            )
    prediction = root / "prediction.h5"
    save_bound_predictions({"forecasting": np.zeros((15, 2, 2))}, prediction, prepared)
    another = root / "another.h5"
    shutil.copyfile(prepared, another)
    with h5py.File(another, "a") as handle:
        handle["X"][0, 0, 0] = 100
    for bound in (False, True):
        if bound:
            shutil.copyfile(registry_path, another.with_name("another_registry.json"))
        reason = "PREDICTION_BINDING_MISMATCH" if bound else "DATASET_INVALID"
        variant = "recover" if bound else "matching_dataset"
        details = {"field": "input_sha256"} if bound else {"field": "input_sha256", "check": "binding"}
        witness(_library_refusal(lambda: validate_bound_predictions(prediction, another)), reason, variant, details)
        witness(
            _cli_refusal(["evaluate", "--task", "forecasting", "--predictions", prediction, "--ground_truth", another]),
            reason,
            variant,
            details,
        )
    with h5py.File(prediction, "a") as handle:
        del handle.attrs["input_sha256"]
    _change_binding(prediction, "registry_sha256", "0" * 64)
    details = {"field": "registry", "check": "binding"}
    witness(
        _library_refusal(lambda: validate_bound_predictions(prediction, prepared)),
        "DATASET_INVALID",
        "matching_dataset",
        details,
    )
    witness(
        _cli_refusal(["evaluate", "--task", "forecasting", "--predictions", prediction, "--ground_truth", prepared]),
        "DATASET_INVALID",
        "matching_dataset",
        details,
    )
    plain_input, plain_prediction = root / "plain-input.h5", root / "plain-prediction.h5"
    for path in (plain_input, plain_prediction):
        with h5py.File(path, "w") as handle:
            handle["X"] = np.zeros((2, 3, 1))
            if path == plain_prediction:
                handle.attrs["input_sha256"] = "fake"
    details = {"field": "input_sha256", "check": "binding"}
    witness(
        _library_refusal(lambda: validate_bound_predictions(plain_prediction, plain_input)),
        "DATASET_INVALID",
        "matching_dataset",
        details,
    )
    witness(
        _cli_refusal(
            ["evaluate", "--task", "imputation", "--predictions", plain_prediction, "--ground_truth", plain_input]
        ),
        "DATASET_INVALID",
        "matching_dataset",
        details,
    )
    raw = root / "raw.h5"
    with h5py.File(raw, "w") as handle:
        handle["X"] = np.zeros((2, 4, 2))
        handle["X_pred"] = np.zeros((2, 2, 1))
        handle.attrs["task_state"] = json.dumps({"n_pred_steps": 5})
    with h5py.File(prepared, "a") as handle:
        state = json.loads(handle.attrs["task_state"])
        state["n_pred_steps"] = 5
        handle.attrs["task_state"] = json.dumps(state)
    for path, reason, variant in (
        (raw, "DATASET_INVALID", "correct_input"),
        (prepared, "PREDICTION_BINDING_MISMATCH", "recover"),
    ):
        witness(
            _cli_refusal(
                [
                    "recommend",
                    "--task",
                    "forecasting",
                    "--data",
                    path,
                    "--models",
                    "DLinear",
                    "--output_dir",
                    root / "configs",
                ]
            ),
            reason,
            variant,
        )
        assert not (root / "configs").exists()


def _imputation_cases(root, witness):
    root.mkdir()
    source, plan, run = root / "raw.csv", root / "plan.json", root / "run"
    pd.DataFrame({"x": np.sin(np.arange(160)), "y": np.arange(160, dtype=float)}).to_csv(source, index=False)
    plan.write_text(
        json.dumps(
            create_ingestion_plan(
                source,
                "imputation",
                roles={"sample_id_col": None, "timestamp_col": None, "label_col": None, "feature_cols": ["x", "y"]},
                split_policy="row_order",
                window_size=24,
                missing_rate=0.5,
            )
        )
    )
    args = ["backtest", "imputation", "select", "--input", source, "--plan", plan, "--output_dir", run]
    _ok(args)
    target = root / "report.md"
    target.write_text("wrong report")
    witness(
        _cli_refusal(["backtest", "imputation", "report", "--run", run, "--output", target, "--check"]),
        "REPORT_MISMATCH",
        "report_only",
    )
    assert target.read_text() == "wrong report"
    before = (run / "run.json").read_bytes()
    witness(_cli_refusal([*args, "--resume", "--max_epochs", "1"]), "RUN_RESUME_MISMATCH", "invocation_mismatch")
    assert (run / "run.json").read_bytes() == before
    bound = run / "plan.json"
    bound.write_bytes(bound.read_bytes() + b"\n")
    witness(_cli_refusal([*args, "--resume"]), "RUN_RESUME_MISMATCH", "bound_config_changed")


def _sample_cases(root, witness, monkeypatch):
    root.mkdir()
    source = root / "source.json"
    np.save(root / "values.npy", np.arange(48 * 4, dtype=float).reshape(48, 4, 1))
    source.write_text(
        json.dumps({"values": "values.npy", "labels": [0, 1] * 24, "split": ["train"] * 40 + ["test"] * 8})
    )
    plan_path = root / "plan.json"
    plan = create_plan(source, "classification")
    plan_path.write_text(json.dumps(plan))
    wrong = _cli_refusal(
        ["backtest", "imputation", "select", "--input", source, "--plan", plan_path, "--output_dir", root / "other"]
    )
    assert wrong["diagnostics"][0]["cause"]["reason"] == "PLAN_KIND_MISMATCH"
    witness(
        _library_refusal(
            lambda: validate_candidates(source, plan, ["TS2Vec-LR"], configs={"TS2Vec-LR": {"device": "cpu"}})
        ),
        "CANDIDATE_OVERRIDE_INVALID",
        "rerun",
    )
    np.save(root / "steps.npy", np.zeros((48, 1, 1)))
    rows = root / "rows.json"
    rows.write_text(json.dumps({**json.loads(source.read_text()), "values": "steps.npy"}))
    witness(
        _library_refusal(lambda: validate_candidates(rows, create_plan(rows, "classification"), ["TS2Vec-LR"])),
        "DATASET_INVALID",
        "sample_steps",
        {"check": "sample_steps", "expected": "at least 2", "actual": "1"},
    )

    def predict(train, values):
        return SamplePrediction(np.zeros(len(values), dtype=int), probabilities=np.tile([0.8, 0.2], (len(values), 1)))

    external = {"fixed": SampleCandidate(predict, {"version": "1"}, kind="fit_free")}
    run = root / "run"
    select(source, plan_path, run, task="classification", external=external)
    before = (run / "manifest.json").read_bytes()
    witness(
        _library_refusal(
            lambda: select(source, plan_path, run, task="classification", external=external, resume=True, max_epochs=1)
        ),
        "RUN_RESUME_MISMATCH",
        "invocation_mismatch",
    )
    witness(
        _library_refusal(lambda: score_test(run, task="classification")),
        "TEST_RUNTIME_MISMATCH",
        "matching",
        {"dependency": "external"},
    )
    from pypots.sample_backtest import heldout

    original = heldout.versions
    monkeypatch.setattr(heldout, "versions", lambda: {**original(), "pypots": "different"})
    witness(
        _library_refusal(lambda: score_test(run, task="classification", external=external)),
        "TEST_RUNTIME_MISMATCH",
        "matching",
        {"dependency": "runtime"},
    )
    assert (run / "manifest.json").read_bytes() == before


def _anomaly_cases(root, witness):
    from ai4ts.evaluation.anomaly import build_plan

    root.mkdir()

    def write(name, array):
        path = root / f"{name}.npy"
        np.save(path, array)
        return {"path": path.name, "rows": len(array), "sha256": sha256(path.read_bytes()).hexdigest()}

    source, plan, output = root / "source.json", root / "plan.json", root / "run"
    values = np.sin(np.arange(24)[:, None] / 3)
    truth = (np.arange(24) == 7).astype(int)
    files = {
        "train": write("train", values),
        "val": write("val", values + truth[:, None]),
        "test": write("test", values),
    }
    files.update(val_truth=write("val-truth", truth), test_truth=write("test-truth", truth))
    source.write_text(json.dumps({"mode": "point", "entities": {"series": files}}))
    plan.write_text(json.dumps(build_plan(source)))
    args = [
        "backtest",
        "anomaly",
        "select",
        "--input",
        source,
        "--plan",
        plan,
        "--output_dir",
        output,
        "--max_epochs",
        "1",
        "--window",
        "8",
    ]
    _ok(args)
    target = root / "report.md"
    target.write_text("wrong report")
    witness(
        _cli_refusal(["backtest", "anomaly", "report", "--run", output, "--output", target, "--check"]),
        "REPORT_MISMATCH",
        "report_only",
    )
    witness(_cli_refusal([*args, "--resume", "--window", "9"]), "RUN_RESUME_MISMATCH", "invocation_mismatch")
    changed = json.loads(plan.read_text())
    changed["seed"] += 1
    plan.write_text(json.dumps(changed))
    witness(_cli_refusal([*args, "--resume"]), "RUN_RESUME_MISMATCH", "invocation_mismatch")


def test_fingerprints_binding_producing_coverage(tmp_path, monkeypatch):
    observed = set()

    def witness(result, reason, variant, details=None):
        assert_produced(result, REGISTRY, reason, variant, details=details)
        observed.add((reason, variant))

    _h5_cases(tmp_path / "h5", witness)
    _imputation_cases(tmp_path / "imputation", witness)
    _sample_cases(tmp_path / "samples", witness, monkeypatch)
    _anomaly_cases(tmp_path / "anomaly", witness)
    _extra_binding_cases(tmp_path / "extra", witness)
    (tmp_path / "manifest.json").write_text("{")
    witness(
        _cli_refusal(["backtest", "status", "--run", tmp_path]),
        "BACKTEST_RECORD_INVALID",
        "restore",
        {"record": "manifest.json", "check": "manifest"},
    )
    (tmp_path / "run.json").write_text(json.dumps({"task": "imputation"}))
    for verb in ("verify", "status", "show", "test"):
        result = _cli_refusal(["backtest", verb, "--run", tmp_path])
        witness(result, "BACKTEST_RECORD_INVALID", "task")
        message = result["diagnostics"][0]["message"]
        assert "forecasting" in message and "backtest imputation" in message
    assert_producing_coverage(REGISTRY, observed, ["fingerprints_bindings"])


def test_fingerprints_ast_coverage():
    """All reviewed producer raises remain reason-bearing, without line-number coupling."""
    import ast
    from collections import Counter
    from pathlib import Path

    from tests.cli.test_tsa_cli_reasons import coverage_problems

    expected = {
        "anomaly_detection/backtest/heldout.py": {"TEST_RUNTIME_MISMATCH": 1},
        "anomaly_detection/backtest/run.py": {"RUN_RESUME_MISMATCH": 2},
        "cli/backtest/anomaly.py": {"REPORT_MISMATCH": 1},
        "cli/backtest/imputation.py": {"REPORT_MISMATCH": 1},
        "cli/backtest/options.py": {"BACKTEST_RECORD_INVALID": 1},
        "cli/backtest/report.py": {"REPORT_MISMATCH": 1},
        "cli/data_payloads.py": {"DATASET_INVALID": 1},
        "cli/data/prepare.py": {"PLAN_INPUT_MISMATCH": 1, "PLAN_OVERRIDE_MISMATCH": 1},
        "cli/workflows/data_operations/partitioning.py": {"PREDICTION_BINDING_MISMATCH": 1},
        "cli/workflows/evaluation/anomaly.py": {"DATASET_INVALID": 7},
        "cli/workflows/evaluation/clustering.py": {"DATASET_INVALID": 4},
        "cli/workflows/recommendation.py": {"DATASET_INVALID": 2, "PREDICTION_BINDING_MISMATCH": 2},
        "data/dataset/base.py": {"DATASET_INVALID": 3},
        "data/saving/h5.py": {"DATASET_INVALID": 1, "PREDICTION_BINDING_MISMATCH": 1},
        "forecasting/backtest/artifacts.py": {"RUN_RESUME_MISMATCH": 1},
        "forecasting/backtest/attempts.py": {"BACKTEST_RECORD_INVALID": 1},
        "forecasting/backtest/candidates.py": {"CANDIDATE_OVERRIDE_INVALID": 1},
        "forecasting/backtest/selection_receipts.py": {"RUN_RESUME_MISMATCH": 4},
        "imputation/backtest/candidates.py": {"CANDIDATE_OVERRIDE_INVALID": 1},
        "imputation/backtest/heldout.py": {"PREDICTION_BINDING_MISMATCH": 1},
        "imputation/backtest/run.py": {"RUN_RESUME_MISMATCH": 1},
        "sample_backtest/candidates.py": {"CANDIDATE_OVERRIDE_INVALID": 1, "DATASET_INVALID": 1},
        "sample_backtest/heldout.py": {"TEST_RUNTIME_MISMATCH": 2},
        "sample_backtest/run.py": {"RUN_RESUME_MISMATCH": 1},
    }
    root = Path(__file__).resolve().parents[2] / "pypots"
    names = {name for name, reason in REGISTRY["reasons"].items() if "fingerprints_bindings" in reason["groups"]}
    actual = {}
    for path in root.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        rows = [
            (node.exc.args[1].value, node.lineno)
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Raise)
            and isinstance(node.exc, ast.Call)
            and isinstance(node.exc.func, ast.Name)
            and node.exc.func.id == "refusal"
            and len(node.exc.args) > 1
            and isinstance(node.exc.args[1], ast.Constant)
            and node.exc.args[1].value in names
        ]
        if rows:
            actual[path.relative_to(root).as_posix()] = dict(Counter(name for name, _ in rows))
            assert not coverage_problems(source, set(REGISTRY["reasons"]), required_lines=[line for _, line in rows])
    assert actual == expected


@pytest.mark.parametrize("fault", ["split_role", "rank", "dtype", "format"])
def test_recommend_general_h5_content(tmp_path, fault):
    path = tmp_path / "data.h5"
    if fault == "format":
        path.write_bytes(b"not HDF5")
    else:
        with h5py.File(path, "w") as handle:
            handle["X"] = np.zeros((2, 4) if fault == "rank" else (2, 4, 2), dtype="S1" if fault == "dtype" else "f4")
            if fault == "split_role":
                handle.attrs["split_role"] = "test"
    before = path.read_bytes()
    response = _cli_refusal(["recommend", "--task", "imputation", "--data", path])
    entry = assert_produced(response, REGISTRY, "DATASET_INVALID", "matching_dataset")
    assert entry["details"]["check"] == fault
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "fault", ["split_role", "rank", "dtype", "window_count", "mask", "feature_width", "horizon", "format"]
)
@pytest.mark.parametrize("bound", [False, True])
def test_recommend_forecast_h5_content(tmp_path, fault, bound):
    if bound:
        _, path = _prepared(tmp_path / "fixture")
    else:
        path = tmp_path / "data.h5"
        with h5py.File(path, "w") as handle:
            handle["X"] = np.zeros((2, 4, 2))
            handle["X_pred"] = np.zeros((2, 2, 1))
    if fault == "format":
        path.write_bytes(b"not HDF5")
    else:
        with h5py.File(path, "a") as handle:
            shape = handle["X_pred"].shape
            if fault == "split_role":
                handle.attrs["split_role"] = "test"
            elif fault in ("rank", "dtype", "window_count"):
                del handle["X_pred"]
                new_shape = (
                    shape[:2] if fault == "rank" else (shape[0] + 1, *shape[1:]) if fault == "window_count" else shape
                )
                handle["X_pred"] = np.zeros(new_shape, dtype="S1" if fault == "dtype" else "f4")
            elif fault == "mask":
                if "X_pred_valid_mask" in handle:
                    del handle["X_pred_valid_mask"]
                handle["X_pred_valid_mask"] = np.zeros((1, 1, 1))
            else:
                state = json.loads(handle.attrs.get("task_state", "{}"))
                state["target_features" if fault == "feature_width" else "n_pred_steps"] = (
                    ["a"] * (shape[-1] + 1) if fault == "feature_width" else shape[1] + 1
                )
                handle.attrs["task_state"] = json.dumps(state)
    before = path.read_bytes()
    output = tmp_path / "configs"
    reply = _cli_refusal(
        ["recommend", "--task", "forecasting", "--data", path, "--models", "DLinear", "--output_dir", output]
    )
    if bound and fault != "format":
        assert_produced(reply, REGISTRY, "PREDICTION_BINDING_MISMATCH", "recover")
    else:
        entry = assert_produced(
            reply, REGISTRY, "DATASET_INVALID", "correct_input" if fault == "horizon" else "matching_dataset"
        )
        assert entry["details"]["check"] == fault
    assert path.read_bytes() == before and not output.exists()


@pytest.mark.parametrize("task", ["imputation", "forecasting"])
def test_recommend_h5_os_access_failure(tmp_path, monkeypatch, task):
    from pathlib import Path

    path = tmp_path / "data.h5"
    path.write_bytes(b"not HDF5")
    original_open = h5py.File

    def denied(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file) == path:
            raise PermissionError(13, "Permission denied", str(path))
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr(h5py, "File", denied)
    before = path.read_bytes()
    output = tmp_path / "configs"
    args = ["recommend", "--task", task, "--data", path]
    args += ["--models", "DLinear", "--output_dir", output] if task == "forecasting" else ["--output", output]
    response = _cli_refusal(args)
    assert_produced(response, REGISTRY, "FILE_INACCESSIBLE", "restore_access", details={"path": path.name})
    assert path.read_bytes() == before and not output.exists()


def _extra_binding_cases(root, witness):
    _, prepared = _prepared(root)
    witness(
        _cli_refusal(["data", "split", "--input", prepared, "--output_dir", root / "split"]),
        "PREDICTION_BINDING_MISMATCH",
        "preserve_split",
        {"field": "split_role"},
    )
    plan_source = root / "plan_source.csv"
    plan_source.write_text("a,b,c\n" + "\n".join(f"{i},{i * 2},{i * 3}" for i in range(60)))
    plan = create_ingestion_plan(
        plan_source,
        task="forecasting",
        roles={"feature_cols": ["a", "b", "c"]},
        window_size=4,
        horizon=2,
        targets=["c", "a"],
        split_policy="chronological",
        rows_are_time=True,
    )
    assert plan["status"] == "ready", plan
    path = root / "plan.json"
    path.write_text(json.dumps(plan))
    witness(
        _cli_refusal(
            [
                "data",
                "prepare",
                "--input",
                plan_source,
                "--output",
                root / "bad.h5",
                "--set_type",
                "train",
                "--task",
                "imputation",
                "--plan",
                path,
            ]
        ),
        "PLAN_OVERRIDE_MISMATCH",
        "inherit",
        {"field": "task", "option": "--task"},
    )
    assert not (root / "bad.h5").exists() and not (root / "split").exists()
