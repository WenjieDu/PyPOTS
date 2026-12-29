"""Optional refusal detail echoes are kept whole or omitted."""

import pytest

from pypots.utils.refusals import refusal
from pypots.utils.tsa_cli_core import from_error
from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced


def test_refusal_detail_bounds():
    for field in ("x" * 80, "測" * 80, "x" * 81):
        details = {"check": "binding", "field": field}
        error = refusal(ValueError("bad binding"), "DATASET_INVALID", variant="matching_dataset", details=details)
        expected = details if len(field) <= 80 else {"check": "binding"}
        assert_produced(
            from_error(error, "pypots-cli"), REGISTRY, "DATASET_INVALID", "matching_dataset", details=expected
        )
        assert details["field"] == field
    with pytest.raises(RuntimeError, match="Required detail check"):
        refusal(ValueError("bad binding"), "DATASET_INVALID", variant="matching_dataset", details={"check": "x" * 81})
