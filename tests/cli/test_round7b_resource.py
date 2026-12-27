"""Real fitting declaration guards, including Click's actual numeric parsing boundary."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from ai4ts.data_protocols.contracts.fingerprints import content_sha256
from ai4ts.evaluation.anomaly import build_plan
from ai4ts.evaluation.samples import create_plan

from pypots.anomaly_detection.backtest.run import select as anomaly_select
from pypots.forecasting.backtest.selection import select as forecast_select
from pypots.hpo import optimize
from pypots.imputation.backtest.run import select as impute_select
from pypots.sample_backtest.run import select as sample_select
from tests.cli.test_round7b_fingerprints import _cli_refusal, _library_refusal
from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced, assert_producing_coverage, coverage_problems


def test_training_declaration_producers(tmp_path):
    reason = "TRAINING_DECLARATION_INVALID"
    cases = set()

    def witness(call, field, check, minimum):
        doc = _library_refusal(call)
        assert_produced(doc, REGISTRY, reason, "correct", details={"field": field, "check": check, "minimum": minimum})
        cases.add((reason, "correct"))

    source = tmp_path / "series.csv"
    source.write_text("x\n1\n2\n")
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    output = tmp_path / "run"
    args = {
        "source": source,
        "plan_path": plan,
        "candidates": None,
        "configs": None,
        "period": None,
        "input_variants": "auto",
        "budget_seconds": float("nan"),
        "max_epochs": None,
        "device": "cpu",
        "seed": 2024,
        "output": output,
        "resume": False,
        "command": (),
        "baselines_only": True,
    }
    witness(lambda: forecast_select(**args), "budget_seconds", "finite_positive", 0)
    ingestion = {"version": 2}
    plan.write_text(json.dumps({**ingestion, "sha256": content_sha256(ingestion)}))
    witness(lambda: impute_select(source, plan, output, max_epochs=0), "max_epochs", "positive_integer", 1)
    witness(
        lambda: impute_select(source, plan, output, budget_seconds=float("inf")), "budget_seconds", "finite_positive", 0
    )
    anomaly_plan = {"schema": "timeseries-anomaly-plan-v1"}
    witness(
        lambda: anomaly_select(source, output, plan=anomaly_plan, candidates=["X"], window=1, max_epochs=0),
        "window",
        "positive_integer",
        2,
    )
    witness(
        lambda: anomaly_select(source, output, plan=anomaly_plan, candidates=["X"], max_epochs=True),
        "max_epochs",
        "positive_integer",
        1,
    )
    witness(
        lambda: anomaly_select(source, output, plan=anomaly_plan, candidates=["X"], budget_seconds=float("nan")),
        "budget_seconds",
        "finite_positive",
        0,
    )
    sample = tmp_path / "sample.json"
    np.save(tmp_path / "values.npy", np.arange(48 * 4, dtype=float).reshape(48, 4, 1))
    sample.write_text(
        json.dumps({"values": "values.npy", "labels": [0, 1] * 24, "split": ["train"] * 40 + ["test"] * 8})
    )
    sample_plans = {}
    for task in ("classification", "clustering"):
        path = tmp_path / (task + ".json")
        path.write_text(json.dumps(create_plan(sample, task)))
        sample_plans[task] = path
        witness(
            lambda path=path, task=task: sample_select(sample, path, output, task=task, candidates=["X"], max_epochs=0),
            "max_epochs",
            "positive_integer",
            1,
        )
        witness(
            lambda path=path, task=task: sample_select(
                sample, path, output, task=task, candidates=["X"], budget_seconds=float("inf")
            ),
            "budget_seconds",
            "finite_positive",
            0,
        )
    # The HPO guard precedes any trial or model construction.
    witness(
        lambda: optimize(
            "SAITS",
            task="imputation",
            train_set={},
            val_set={},
            search_space={"lr": {"type": "float", "low": 0.001, "high": 0.01}},
            max_epochs=0,
        ),
        "max_epochs",
        "positive_integer",
        1,
    )
    assert not output.exists()
    # test_refusal_recovery.py::test_an_impossible_device_or_epoch_number_states_its_fix
    cases |= {("TRAINING_DECLARATION_INVALID", "device"), ("TRAINING_DEVICE_MISSING", "choose")}
    assert_producing_coverage(REGISTRY, cases, ["resource_bounds"])

    def write(name, array):
        path = tmp_path / (name + ".npy")
        np.save(path, array)
        return {"path": path.name, "rows": len(array), "sha256": sha256(path.read_bytes()).hexdigest()}

    values = np.sin(np.arange(24)[:, None] / 3)
    truth = (np.arange(24) == 7).astype(int)
    anomaly = tmp_path / "anomaly.json"
    anomaly.write_text(
        json.dumps(
            {
                "mode": "point",
                "entities": {
                    "entity": {
                        "train": write("train", values),
                        "val": write("val", values),
                        "test": write("test", values),
                        "val_truth": write("val-truth", truth),
                        "test_truth": write("test-truth", truth),
                    }
                },
            }
        )
    )
    anomaly_plan = tmp_path / "anomaly-plan.json"
    anomaly_plan.write_text(json.dumps(build_plan(anomaly)))
    commands = [
        ["backtest", "select", "--input", source, "--plan", plan, "--baselines_only"],
        ["backtest", "imputation", "select", "--input", source, "--plan", plan],
        ["backtest", "anomaly", "select", "--input", anomaly, "--plan", anomaly_plan, "--candidates", "X"],
        *[
            ["backtest", task, "select", "--input", sample, "--plan", path, "--candidates", "X"]
            for task, path in sample_plans.items()
        ],
    ]
    for command in commands:
        for value in ("0", "-1"):
            doc = _cli_refusal([*command, "--output_dir", output, "--budget_seconds", value], expected=2)
            actual = doc["diagnostics"][0]
            assert actual["category"] == "USAGE" and actual["target"] == "--budget_seconds" and "reason" not in actual
        for value in ("nan", "inf"):
            # The approved table explicitly says no CLI change. Click admits these;
            # preserve the actual baseline INPUT/1 at the existing library guard.
            doc = _cli_refusal([*command, "--output_dir", output, "--budget_seconds", value], expected=1)
            assert_produced(
                doc,
                REGISTRY,
                reason,
                "correct",
                details={"field": "budget_seconds", "check": "finite_positive", "minimum": 0},
            )
        assert not output.exists()


def test_resource_ast_coverage():
    from tests.cli.round7b_resource_coverage import snapshot

    package = Path(__file__).resolve().parents[2] / "pypots"
    actual, required = snapshot(package, REGISTRY)
    assert actual == json.loads(Path(__file__).with_name("round7b_resource_sites.json").read_text())
    assert {name for rows in actual.values() for _, _, name, _, _ in rows}.issuperset(
        name for name, entry in REGISTRY["reasons"].items() if "resource_bounds" in entry["groups"]
    )
    for path, raises in required.items():
        assert not coverage_problems(
            (package / path).read_text(encoding="utf-8"), set(REGISTRY["reasons"]), required_lines=raises
        ), path
