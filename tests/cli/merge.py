"""Thin merge CLI preserves shared semantics and one JSON result."""

import json

from ai4ts.cli import cli as ai4ts_cli
from click.testing import CliRunner


def test_merge_errors_help_and_clarification(tmp_path):
    runner = CliRunner()
    for args in (["merge", "--bad"], ["merge", "plan", "--bad"]):
        result = runner.invoke(ai4ts_cli, ["data", *args])
        assert result.exit_code == 1 and json.loads(result.stdout)["status"] == "failed"
    assert runner.invoke(ai4ts_cli, ["data", "merge", "--help"]).exit_code == 0
    sources = []
    for i in range(2):
        path = tmp_path / f"{i}.csv"
        path.write_text(f"id,time,x{i}\n001,2024-01-01T00:00:00Z,{i}\n")
        sources.append(
            {
                "source_id": f"s{i}",
                "path": str(path),
                "roles": {"sample_id_col": "id", "timestamp_col": "time", "feature_cols": [f"x{i}"]},
                "retain_columns": [],
                "drop_columns": [],
            }
        )
    declaration = tmp_path / "sources.json"
    declaration.write_text(json.dumps({"sources": sources}))
    args = ["merge", "plan", "--sources", str(declaration), "--join", "outer", "--output", str(tmp_path / "clarify")]
    result = runner.invoke(ai4ts_cli, ["data", *args])
    assert result.exit_code == 2 and json.loads(result.stdout)["status"] == "needs_clarification"
    args[args.index(str(tmp_path / "clarify"))] = str(tmp_path / "ready")
    result = runner.invoke(ai4ts_cli, ["data", *args, "--entity-meaning", "same devices"])
    assert result.exit_code == 0 and json.loads(result.stdout)["status"] == "ready"
    result = runner.invoke(
        ai4ts_cli,
        ["data", "merge", "run", "--plan", str(tmp_path / "ready/plan.json"), "--output", str(tmp_path / "merged")],
    )
    assert result.exit_code == 0, result.stdout
    result = runner.invoke(ai4ts_cli, ["data", "merge", "inspect", "--result", str(tmp_path / "merged")])
    assert result.exit_code == 0 and json.loads(result.stdout)["status"] == "success"
    result = runner.invoke(
        ai4ts_cli,
        [
            "data",
            "time-basis",
            "--input",
            str(tmp_path / "merged/data.csv"),
            "--merge-result",
            str(tmp_path / "merged"),
        ],
    )
    assert result.exit_code == 0 and json.loads(result.stdout)["status"] == "ready"
