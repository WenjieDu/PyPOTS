"""Check the actual PyPOTS boundary preserves AI4TS reader ownership."""

from pathlib import Path

import ai4ts
from ai4ts.tsa_cli_core import load_registry

from tests.cli.test_round7b_fingerprints import _cli_refusal
from tests.cli.test_tsa_cli_reasons import assert_produced


def test_invalid_csv_header_both_modes(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("x,x\n1,2\n3,4\n")
    before = source.read_bytes()
    document = _cli_refusal(
        [
            "data",
            "prepare",
            "--train",
            source,
            "--output_dir",
            tmp_path / "prepared",
            "--task",
            "forecasting",
            "--preprocessing",
            "standard-v1",
            "--window_size",
            "2",
            "--n_pred_steps",
            "1",
            "--target_features",
            "x",
        ]
    )
    registry = load_registry(Path(ai4ts.__file__).with_name("reasons.json"))
    assert_produced(document, registry, "CSV_UNREADABLE", "repair_csv", wrapped=True, details={"check": "header"})
    assert source.read_bytes() == before
