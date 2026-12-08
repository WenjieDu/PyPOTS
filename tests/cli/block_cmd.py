"""CLI queries for composable neural network blocks."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import subprocess
import sys

from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.utils.tsa_cli_core import load_child


def test_block_list_json_and_task_filter():
    runner = CliRunner()
    result = runner.invoke(cli, ["block", "list", "--json"])
    assert result.exit_code == 0, result.output
    all_blocks = load_child(result.stdout)["data"]["blocks"]
    assert {"saits_embedding", "transformer_encoder", "time_linear"} <= {entry["name"] for entry in all_blocks}
    filtered = runner.invoke(cli, ["block", "list", "--task", "classification", "--json"])
    assert filtered.exit_code == 0, filtered.output
    entries = load_child(filtered.stdout)["data"]["blocks"]
    assert 0 < len(entries) < len(all_blocks)
    assert entries == [entry for entry in all_blocks if "classification" in entry["tasks"]]


def test_block_describe_json_and_unknown_name():
    runner = CliRunner()
    result = runner.invoke(cli, ["block", "describe", "transformer_encoder", "--json"])
    assert result.exit_code == 0, result.output
    entry = json.loads(result.stdout)["data"]
    assert entry["target"] == "pypots.nn.modules.transformer:TransformerEncoder"
    assert entry["inputs"] == [{"name": "x", "shape": ["B", "L", "D"]}]
    assert entry["output"] == {"shape": ["B", "L", "D"], "select": 0}
    missing = runner.invoke(cli, ["block", "describe", "transformer_encodr", "--json"])
    assert missing.exit_code == 2
    diagnostic = json.loads(missing.stdout)["diagnostics"][0]
    assert diagnostic["category"] == "USAGE" and "transformer_encoder" in diagnostic["message"]
    human = runner.invoke(cli, ["block", "describe", "transformer_encodr"])
    assert human.exit_code == 2 and "transformer_encoder" in human.output


def test_block_commands_print_summary_and_description():
    runner = CliRunner()
    summary = runner.invoke(cli, ["block", "list"])
    assert summary.exit_code == 0, summary.output
    assert "time_linear" in summary.output and "forecasting" in summary.output
    detail = runner.invoke(cli, ["block", "describe", "saits_embedding"])
    assert detail.exit_code == 0, detail.output
    assert "missing_mask" in detail.output and "derived_params" in detail.output


def test_block_cli_queries_stay_lightweight():
    program = """
import importlib.abc
import sys
from click.testing import CliRunner
from pypots.cli.pypots_cli import cli

class RejectHeavyImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith(('pypots.nn.modules', 'pypots.nn.blocks.ops')):
            raise AssertionError(f'Unexpected import: {fullname}')

sys.meta_path.insert(0, RejectHeavyImports())
runner = CliRunner()
for args in [['list', '--json'], ['describe', 'saits_embedding', '--json']]:
    result = runner.invoke(cli, ['block', *args])
    assert result.exit_code == 0, (result.output, result.exception)
assert 'torch' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", program], check=False, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
