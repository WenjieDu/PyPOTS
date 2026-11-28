"""Every nn.modules class must be catalogued, excluded with a reason, or listed as pending."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json

from click.testing import CliRunner

from pypots.cli.block import block
from pypots.nn.blocks.inventory import EXCLUDED, PENDING, coverage


def test_inventory_accounts_for_every_module_class():
    report = coverage()
    assert report["unaccounted"] == [], "add new module classes to the catalog, EXCLUDED or PENDING"
    assert report["stale"] == [], "remove inventory entries for classes that no longer exist"
    counts = report["counts"]
    assert counts["catalogued"] + counts["excluded"] + counts["pending"] == counts["total"]


def test_inventory_lists_are_disjoint_and_reasoned():
    assert len(PENDING) == len(set(PENDING))
    assert not set(PENDING) & set(EXCLUDED)
    assert not set(coverage()["catalogued"]) & (set(PENDING) | set(EXCLUDED))
    assert all(isinstance(reason, str) and len(reason) > 10 for reason in EXCLUDED.values())


def test_cli_coverage():
    result = CliRunner().invoke(block, ["coverage", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["counts"]["unaccounted"] == 0
    result = CliRunner().invoke(block, ["coverage"])
    assert result.exit_code == 0 and "module classes:" in result.output
