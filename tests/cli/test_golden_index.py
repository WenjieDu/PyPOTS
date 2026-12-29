"""Check the reviewed golden inventory, not a fresh export of the product."""

import hashlib
import json
import re

import pytest
from golden_index import GOLDEN, INDEX, release_problems

INVENTORY = json.loads(INDEX.read_bytes())
REQUIRED = {"empty", "partial-worker"}
CASES = INVENTORY["cases"]


def test_every_family_and_outcome():
    assert set(CASES) == {path.name for path in GOLDEN.glob("*.json")}
    assert set(INVENTORY["families"]) == {case["family"] for case in CASES.values()}
    for family, outcomes in INVENTORY["families"].items():
        assert set(outcomes) == {case["outcome"] for case in CASES.values() if case["family"] == family}
    assert {case["special"] for case in CASES.values() if case.get("special")} == REQUIRED


@pytest.mark.parametrize("name", sorted(CASES))
def test_golden_index(name):
    case = CASES[name]
    raw = (GOLDEN / name).read_bytes()
    doc = json.loads(raw)
    assert hashlib.sha256(raw).hexdigest() == case["sha256"]
    assert doc["schema"] == "tsa-cli/1" and doc["complete"] and doc["payloads"] == 1
    assert (doc["command"], doc["status"]) == (case["command"], case["outcome"])
    assert sorted(set(re.findall(r"<[-\w. ]{1,32}>", raw.decode()))) == case["substitutions"]
    data = doc["data"]
    special = case.get("special")
    if special == "wide":
        assert len(data["columns"]) == data["dataset_stats"]["n_features"] == 24
    elif special == "preparation":
        assert data["stage"] == "needs_preparation" and doc["status"] == "ok"
    elif special == "pending":
        assert len(data["review"]) >= 10 and any(row.get("pending") for row in data["review"])
        assert doc["questions"] and not doc["next_steps"]
    elif special == "read-only-review":
        assert doc["command"].endswith(" status") and data["review"] and not doc["questions"]
    elif special == "regimes":
        assert [row["regime"] for row in data["regimes"]] == ["001", "1"]
    elif special == "partial-worker":
        assert [item["status"] for item in data["candidates"]] == ["failed", "completed"]
        assert {"failure", "predictions", "metrics"} <= {row["role"] for row in data["artifacts"]}
    elif special == "empty":
        assert data["process"]["state"] == "not_started" and "stage" not in data


def test_a_missing_or_wrong_witness_cannot_close_the_index(tmp_path):
    name = next(iter(CASES))
    assert f"unreferenced golden: {name}" in release_problems(tmp_path, "test")
    bad = {"run": "test", "node": "another.py::test_wrong[0]", "fixture": name, "sha256": CASES[name]["sha256"]}
    (tmp_path / "goldens-0.ndjson").write_text(json.dumps(bad))
    assert any("wrong fixture" in problem for problem in release_problems(tmp_path, "test"))
