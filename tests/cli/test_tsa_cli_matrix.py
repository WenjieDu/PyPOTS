"""A matrix cell is a real, distinct invocation at the declared route and bound."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest
from tsa_cli_matrix import ROUTES, inventory, match, obligations


def test_reviewed_denominator():
    registry, rows, review = inventory()
    obligations(registry, rows, review)


def test_damaged_table():
    registry, rows, review = inventory()
    with pytest.raises(ValueError, match="reviewed variants"):
        obligations(registry, rows[:-1], review)
    with pytest.raises(ValueError, match="duplicate"):
        obligations(registry, [*rows, rows[0]], review)
    with pytest.raises(ValueError, match="transport"):
        obligations(registry, [{k: v for k, v in rows[0].items() if k != "compact"}, *rows[1:]], review)
    missing = next(row for row in rows if isinstance(row["compact"], dict))
    missing["compact"]["unreachable"] = " "
    with pytest.raises(ValueError, match="empty exclusion"):
        obligations(registry, rows, review)


def _fixture():
    # Two variants with the same node, command, status, launch mode and representation.
    expected, claims, producers = {}, [], []
    for index, name in enumerate(("empty", "interrupted")):
        expected[("status", name, "ok", "in-process")] = "test_flow[a]"
        claims.append({"test": "test_flow[a]", "case": name, "slot": "in-process", "identity": [1, index]})
        producers.append(
            {
                "test": "test_flow[a]",
                "case": name,
                "command": "status",
                "status": "ok",
                "id": None,
                "pid": 1,
                "render": index,
                "tool": "tool",
                "where": "process",
                "disposition": "producer",
                "transport": "compact",
                "bound": 8192,
                "detail": True,
                "problems": [],
                "exempt": [],
            }
        )
    return expected, claims, producers, {"test_flow[a]"}


def test_one_to_one():
    expected, claims, producers, passed = _fixture()
    result = match("tool", expected, claims, producers, passed)
    assert result["matched"] == 2 and result["automatic_compact"] == 2
    with pytest.raises(ValueError, match="missing witnesses"):
        match("tool", expected, claims[:-1], producers, passed)
    with pytest.raises(ValueError, match="duplicate render"):
        match("tool", expected, [*claims, claims[0]], producers, passed)
    with pytest.raises(ValueError, match="duplicate render"):
        match("tool", expected, claims, [*producers, producers[0]], passed)
    with pytest.raises(ValueError, match="not passed"):
        match("tool", expected, claims, producers, set())
    with pytest.raises(ValueError, match="missing clean"):
        match("tool", expected, claims, producers[:-1], passed)
    with pytest.raises(ValueError, match="unexpected cell"):
        match("tool", dict.fromkeys(expected, "stale"), claims, producers, passed)
    swapped = deepcopy(claims)
    swapped[0]["identity"], swapped[1]["identity"] = swapped[1]["identity"], swapped[0]["identity"]
    with pytest.raises(ValueError, match="swapped witness"):
        match("tool", expected, swapped, producers, passed)


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"where": "child"}, "route"),
        ({"detail": False}, "detail"),
        ({"bound": 128}, "bound"),
        ({"exempt": ["status"]}, "not eligible"),
        ({"disposition": "helper"}, "not eligible"),
        ({"problems": ["invalid"]}, "not eligible"),
        ({"command": "select"}, "unexpected cell"),
        ({"status": "error"}, "unexpected cell"),
        ({"test": "other"}, "swapped witness"),
        ({"tool": "other"}, "not eligible"),
    ],
)
def test_bad_witness(change, reason):
    expected, claims, producers, passed = _fixture()
    producers[0].update(change)
    with pytest.raises(ValueError, match=reason):
        match("tool", expected, claims, producers, passed)


def test_unreachable_is_not_a_waiver():
    expected, claims, producers, passed = _fixture()
    for slot in ROUTES:
        expected[("status", "all", "error", slot)] = None
    producers.append(dict(producers[0], status="error", render=5, case=None))
    with pytest.raises(ValueError, match="contradicts exclusion"):
        match("tool", expected, claims, producers, passed)


def test_status_stage_contradiction():
    expected, claims, producers, passed = _fixture()
    for slot in ROUTES:
        expected[("status", "tested", "ok", slot)] = None
    producers.append(dict(producers[0], stage="tested", render=5, case=None))
    with pytest.raises(ValueError, match="contradicts exclusion"):
        match("tool", expected, claims, producers, passed)


def test_forced_bound_needs_a_compact_render():
    expected, claims, producers, passed = _fixture()
    expected[("status", "empty", "ok", "compact")] = expected.pop(("status", "empty", "ok", "in-process"))
    claims[0]["slot"] = "compact"
    producers[0].update(bound=128, transport="full")
    with pytest.raises(ValueError, match="representation"):
        match("tool", expected, claims, producers, passed)


def test_an_arbitrary_test_cannot_waive_an_exclusion():
    expected, claims, producers, passed = _fixture()
    producers.append(dict(producers[0], status="error", render=5, case="!callback-replaced"))
    with pytest.raises(ValueError, match="unexpected mock"):
        match("tool", expected, claims, producers, passed)
