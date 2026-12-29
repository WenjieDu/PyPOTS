"""Independently pin every raise in every package module."""

import ast
import json

import pytest

from tests.cli.round7b_raise_inventory import paths, snapshot

HERE, PACKAGE, REGISTRY = paths()
PROBE = "sample_backtest/candidates.py"


@pytest.fixture(scope="module")
def current():
    return snapshot(PACKAGE, REGISTRY)


def test_reviewed_raise_inventory(current):
    expected = json.loads((HERE / "round7b_raise_inventory.json").read_text(encoding="utf-8"))
    assert current == expected
    assert set(current) == {p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*.py")}
    # Every module covered by the earlier per-reason gates must also be in scope.
    for path in HERE.glob("round7b_*sites.json"):
        gated = json.loads(path.read_text(encoding="utf-8"))
        assert set(gated) <= current.keys(), path.name


@pytest.mark.parametrize(
    "body, reason",
    [
        (
            '        reason = "RESOURCE_LIMIT_EXCEEDED"\n        raise refusal(ValueError("negative budget"), reason)',
            "<dynamic>",
        ),
        ('        raise ValueError("negative budget")', "none"),
    ],
)
def test_added_raise_is_visible(current, body, reason):
    path = PACKAGE / PROBE
    original = path.read_text(encoding="utf-8")
    mutated = original + "\n\ndef review_added_budget(limit):\n    if limit < 0:\n" + body + "\n"
    changed = snapshot(PACKAGE, REGISTRY, source_overrides={PROBE: mutated})
    assert changed != current
    assert ["review_added_budget", "ValueError", reason, 1] in changed[PROBE]
    assert path.read_text(encoding="utf-8") == original


def test_removed_raise_is_visible(current):
    path = PACKAGE / PROBE
    original = path.read_text(encoding="utf-8")
    tree = ast.parse(original)

    class RemoveOneRaise(ast.NodeTransformer):
        removed = False

        def visit_Raise(self, node):
            if not self.removed:
                self.removed = True
                return ast.copy_location(ast.Pass(), node)
            return node

    change = RemoveOneRaise()
    mutated = ast.unparse(change.visit(tree))
    assert change.removed
    changed = snapshot(PACKAGE, REGISTRY, source_overrides={PROBE: mutated})
    assert changed != current
    assert sum(row[-1] for row in changed[PROBE]) == sum(row[-1] for row in current[PROBE]) - 1
    assert path.read_text(encoding="utf-8") == original
