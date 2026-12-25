"""Split and holdout refusals at library and direct CLI option boundaries."""

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan

from pypots.cli.workflows.evaluation.classification import evaluate_classification
from pypots.cli.workflows.evaluation.regression import imputation_scoring_mask
from pypots.imputation.backtest.holdout import build_positions
from pypots.imputation.lifts.core import _LIFTS
from tests.cli.test_round7b_fingerprints import _cli_refusal, _library_refusal
from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced, assert_producing_coverage, coverage_problems


def test_split_producers(tmp_path):
    cases = set()

    def witness(document, reason, variant, details):
        assert_produced(document, REGISTRY, reason, variant, details=details)
        cases.add((reason, variant))

    reason = "EVALUATION_TRUTH_MISSING"
    witness(
        _library_refusal(lambda: evaluate_classification({"classification": [0, 1]}, {"y": [0, 1]}, ["roc_auc"])),
        reason,
        "recover",
        {"field": "classification_proba", "task": "classification"},
    )
    witness(
        _library_refusal(lambda: imputation_scoring_mask({"X": np.ones((2, 3, 1)), "X_ori": np.ones((2, 3, 1))})),
        reason,
        "recover",
        {"field": "X_ori", "task": "imputation"},
    )
    # Actual LIFTS core forward, with no artificial holdout and a tiny valid input.
    model = _LIFTS(4, 1, 2, 4, 1, 8, 1, 1, 0.1, 1.0, 1.0, 1, torch.nn.MSELoss()).eval()
    x = torch.ones(1, 4, 1)
    witness(
        _library_refusal(
            lambda: model(
                {"X": x, "missing_mask": x, "X_ori": x, "indicating_mask": torch.zeros_like(x)},
                calc_criterion=True,
                n_sampling_times=1,
            )
        ),
        reason,
        "recover",
        {"field": "indicating_mask", "task": "imputation"},
    )
    for field, kwargs in [("rate", {"rate": 0.0}), ("seed", {"seed": -1}), ("block_length", {"block_length": 2})]:
        plan = {"parameters": {"missing_rate": 0.2, "seed": 2024}}
        witness(
            _library_refusal(
                lambda plan=plan, kwargs=kwargs: build_positions(
                    tmp_path / "source.csv", plan, "val", pattern="natural", **kwargs
                )
            ),
            "HOLDOUT_DECLARATION_INVALID",
            "recover",
            {"field": field},
        )

    source = tmp_path / "source.csv"
    source.write_text("x\n" + "\n".join(map(str, range(100))) + "\n")
    roles = {"sample_id_col": None, "timestamp_col": None, "label_col": None, "feature_cols": ["x"]}
    plan = create_ingestion_plan(
        source, "imputation", roles=roles, split_policy="row_order", window_size=4, rows_are_time=True
    )
    witness(
        _library_refusal(lambda: build_positions(source, plan, "val", pattern="natural")),
        "HOLDOUT_DECLARATION_INVALID",
        "too_few_gaps",
        {"field": "pattern"},
    )
    for value in ("-0.1", "nan"):
        output = tmp_path / "data.h5"
        witness(
            _cli_refusal(
                [
                    "data",
                    "prepare",
                    "--input",
                    source,
                    "--output",
                    output,
                    "--task",
                    "imputation",
                    "--set_type",
                    "val",
                    "--missing_rate",
                    value,
                ],
                expected=2,
            ),
            "SPLIT_OPTIONS_INVALID",
            "rerun",
            {"option": "--missing_rate", "minimum": 0, "maximum": 1},
        )
        assert not output.exists()
    samples = tmp_path / "samples.json"
    values = tmp_path / "values.npy"
    np.save(values, np.zeros((20, 4, 1)))
    samples.write_text(json.dumps({"values": "values.npy", "labels": [i % 2 for i in range(20)]}))
    for task in ("classification", "clustering"):
        for flag in ("--validation_fraction", "--test_fraction"):
            output = tmp_path / "split.json"
            witness(
                _cli_refusal(
                    ["backtest", task, "plan", "--input", samples, "--output", output, flag, "nan"], expected=2
                ),
                "SPLIT_OPTIONS_INVALID",
                "rerun",
                {"option": flag, "minimum": 0, "maximum": 1},
            )
            assert not output.exists()
    bound = tmp_path / "unverified.h5"
    with h5py.File(bound, "w") as handle:
        handle["X"] = np.zeros((4, 2, 1))
        handle.attrs["pypots_binding"] = "unverified"
    output = tmp_path / "unverified-split"
    witness(
        _cli_refusal(["data", "split", "--input", bound, "--output_dir", output]),
        "SPLIT_POLICY_UNSUPPORTED",
        "choice",
        {"policy": "random", "operation": "split", "boundary": "binding_metadata"},
    )
    assert not output.exists()
    from tests.cli.test_q2_validity import baseline_refusal

    baseline_refusal("support")
    cases.add(("SPLIT_SUPPORT_TOO_SHORT", "choice"))
    assert_producing_coverage(REGISTRY, cases, ["splits_leakage"])


def test_split_ast_coverage():
    from tests.cli.round7b_splits_coverage import snapshot

    package = Path(__file__).resolve().parents[2] / "pypots"
    actual, required = snapshot(package, REGISTRY)
    expected = json.loads(Path(__file__).with_name("round7b_splits_sites.json").read_text())
    assert actual == expected
    assert {name for rows in actual.values() for _, _, name, _, _ in rows}.issuperset(
        name for name, entry in REGISTRY["reasons"].items() if "splits_leakage" in entry["groups"]
    )
    for path, raises in required.items():
        assert not coverage_problems((package / path).read_text(), set(REGISTRY["reasons"]), required_lines=raises), (
            path
        )
