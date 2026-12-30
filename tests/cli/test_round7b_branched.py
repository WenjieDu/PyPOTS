"""Freeze the reviewed producers of contract-branching diagnostics."""

import json
from pathlib import Path


def test_branched_condition_sites():
    import importlib.util

    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("branched_gate", here / "round7b_branched_coverage.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    actual = gate.snapshot(gate.package_path())
    expected = json.loads((here / "round7b_branched_sites.json").read_text())
    assert actual == expected
    assert sum(map(len, actual.values())) == (6 if gate.package_path().name == "agentictsa" else 4)
