"""Bounded text and JSON views of forecasting backtest receipts."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import csv
import json
import shlex
import tempfile
from pathlib import Path

import click

from ..agent_contract import publish

GUIDANCE = {"untried": "untried_eligible_models", "inconclusive": "inconclusive_candidates"}
SECTIONS = ("summary", "validation", "cost", "test", "entities", *GUIDANCE)
PAGE_SIZE = 10
COLUMNS = {
    "validation": ("method", "status", "macro_mae", "macro_rmse"),
    "cost": (
        "method",
        "seconds_per_epoch",
        "actual_seconds_per_epoch",
        "epochs",
        "best_epoch",
        "stop_reason",
        "still_improving",
    ),
    "test": ("method", "macro_mae", "macro_rmse"),
    "comparisons": ("baseline", "macro_mae_skill", "macro_rmse_skill", "interval_95"),
    "entities": ("method", "entity", "mae", "rmse", "scored_positions"),
}


def next_steps_view(steps, *, offset=0, commands=False):
    result = {key: steps[key] for key in ("budget", "tuning", "message", "add_candidates") if key in steps}
    for key, limit, columns in (
        ("untried_eligible_models", 8, ("method", "estimated_seconds")),
        (
            "inconclusive_candidates",
            1 if commands else 8,
            ("method", "message", "command") if commands else ("method",),
        ),
    ):
        if key in steps:
            rows = steps[key]
            result[key] = [{col: row[col] for col in columns if col in row} for row in rows[offset : offset + limit]]
            if offset + limit < len(rows):
                result[f"{key}_next_offset"] = offset + limit
    return result


def _metrics_row(method, metrics, section, extra=()):
    return {"method": method, **{key: metrics.get(key) for key in (*COLUMNS[section], *extra) if key != "method"}}


def _validation_rows(selection, *, machine=False, extra=()):
    return [
        {
            **_metrics_row(row["method"], row.get("validation", {}), "validation", extra),
            "status": row["status"],
            **({"message": row["message"] if machine else row["message"][:300]} if row.get("message") else {}),
        }
        for row in [*selection["baselines"], *selection["candidates"]]
    ]


def _cost_rows(selection):
    return [{key: row.get(key) for key in COLUMNS["cost"]} for row in selection["candidates"]]


def test_comparisons(comparison):
    return [
        {
            "baseline": name,
            "macro_mae_skill": row["skill"]["macro_mae"],
            "macro_rmse_skill": row["skill"]["macro_rmse"],
            **{
                key: row["bootstrap"][key] for key in ("interval_95", "blocks", "blocks_won") if key in row["bootstrap"]
            },
        }
        for name, row in comparison.items()
    ]


def _test_rows(tested, extra=()):
    methods = {tested["selected_method"]: tested["selected"], **tested["baselines"]}
    return [_metrics_row(method, row["metrics"], "test", extra) for method, row in methods.items()]


def _entity_rows(tested):
    methods = {
        tested["selected_method"]: tested["selected"],
        **tested["baselines"],
        **tested["non_selected_candidates"],
    }
    return [
        {"method": method, "entity": entity, **metrics}
        for method, row in methods.items()
        for entity, metrics in row.get("metrics", {}).get("per_entity", {}).items()
    ]


def _page(rows, offset):
    from ..agent_contract import machine_requested

    if machine_requested() and offset > len(rows):
        raise ValueError("Offset exceeds the collection size.")
    end = offset + PAGE_SIZE
    return {"rows": rows[offset:end], "total": len(rows), "next_offset": end if end < len(rows) else None}


def show_run(run, section, offset):
    from ai4ts.evaluation.receipts import read_receipts

    from ...forecasting.backtest.attempts import test_state
    from ..agent_contract import machine_requested

    selected, tested, _ = read_receipts(run, selection=section not in ("test", "entities"))
    if section in ("test", "entities"):
        state = test_state(run)
        if state["used"]:
            _, tested, _ = read_receipts(run, test=True)
    if section in GUIDANCE:
        key = GUIDANCE[section]
        rows = selected["next_steps"].get(key, [])
        if offset > len(rows):
            raise ValueError("Offset exceeds the collection size.")
        return {
            "next_steps": {
                key: rows[offset : offset + 8],
                **({key + "_next_offset": offset + 8} if len(rows) > offset + 8 else {}),
            }
        }
    if section == "summary":
        return {
            "status": selected["status"],
            "selected_method": selected["selected_method"],
            **({"baselines_only": True} if selected.get("baselines_only") else {}),
            "budget": selected["budget"],
            "next_steps": next_steps_view(selected["next_steps"], offset=offset, commands=True),
        }
    if section == "validation":
        return _page(_validation_rows(selected, machine=machine_requested()), offset)
    if section == "cost":
        return _page(_cost_rows(selected), offset)
    if section == "test":
        attempts = state["attempts"]
        if tested is None:
            return {"status": "not_tested", "test_attempts": attempts}
        return {
            "status": tested["status"],
            "selected_method": tested["selected_method"],
            "rows": _test_rows(tested),
            "comparisons": test_comparisons(tested["comparison"]),
            "test_attempts": attempts,
        }
    if tested is None:
        return {"status": "not_tested", "test_attempts": state["attempts"]}
    rows = _entity_rows(tested)
    page = _page(rows, offset)
    path = Path(tempfile.mkdtemp(prefix="pypots-backtest-")) / "entities.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS["entities"])
        writer.writeheader()
        writer.writerows(rows)
    return {**page, "csv": str(path)}


def _value(value):
    if value is None:
        return "-"
    if isinstance(value, list):
        return f"[{', '.join(_value(item) for item in value)}]"
    if isinstance(value, float):  # the receipts keep every digit
        return f"{value:.6g}"
    return str(value).replace("\r", " ").replace("\n", " ")


def table(section, rows, *, markdown=False, extra=()):
    from ...utils.interval_report import blocks_won

    columns = (*COLUMNS[section], *extra)
    labels = {
        "seconds_per_epoch": "Est. s/epoch",
        "actual_seconds_per_epoch": "Act. s/epoch",
        "macro_mae": "Macro MAE",
        "macro_rmse": "Macro RMSE",
        "micro_mae": "Micro MAE",
        "micro_rmse": "Micro RMSE",
        "macro_mae_skill": "Macro MAE skill",
        "macro_rmse_skill": "Macro RMSE skill",
        "interval_95": "95% paired macro MAE difference",
        "mae": "MAE",
        "rmse": "RMSE",
    }
    titles = [labels.get(key, key.replace("_", " ").capitalize()) for key in columns]
    values = [
        [blocks_won(row) if key == "interval_95" and "blocks" in row else _value(row.get(key)) for key in columns]
        for row in rows
    ]
    if markdown:
        return "\n".join(
            "| " + " | ".join(cell.replace("\\", "\\\\").replace("|", "\\|") for cell in row) + " |"
            for row in [titles, ["---"] * len(titles), *values]
        )
    widths = [max(map(len, column)) for column in zip(titles, *values, strict=True)]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in [titles, *values]
    )


def _answer(tested, metric="macro_mae"):
    """The test result in words, for a reader who knows none of the terms in the tables."""
    from ...utils.interval_report import compared

    name = tested["selected_method"]
    simple = {"persistence": "repeats the last value", "seasonal_naive": "repeats the value one cycle earlier"}
    error = tested["selected"]["metrics"][metric]
    weighting, measure = metric.split("_")
    unit = "in the units of the data" + (", where large errors weigh more" if measure == "rmse" else "")
    weight = "series" if weighting == "macro" else "value"
    lines = [
        (
            f"In the test period, the forecasts of `{name}` were off by {error:.4g} on average ({weighting} "
            f"{measure.upper()}: {unit}, and every {weight} counts the same)."
        )
    ]
    for baseline, row in tested["baselines"].items():
        other = row["metrics"][metric]
        if baseline == name or not other:
            continue
        lines.append(
            f"`{baseline}`, which {simple.get(baseline, 'is a simple rule')}, was off by {other:.4g}: the error of "
            f"`{name}` is {compared(error, other)} that."
        )
    if any(row["bootstrap"].get("interval_95") for row in tested["comparison"].values()):
        lines.append(
            "The last table shows how sure each difference is."
            if metric == "macro_mae"
            else "The intervals in the last table are for the macro MAE, not for this metric."
        )
    return " ".join(lines)


def _fallbacks(rows):
    """Name the scores that hold values of a simpler rule, because the method could not forecast everything."""
    found = [
        f"`{method}` ({row['scored_fallback_count']} of "
        f"{sum(entity['scored_positions'] for entity in metrics['per_entity'].values())})"
        for method, row, metrics in rows
        if row.get("scored_fallback_count")
    ]
    if not found:
        return []
    return [
        "Not all scored forecasts come from the method itself. Where it could not forecast, a simpler rule did, such as "
        "repeating the last season: " + ", ".join(found) + "."
    ]


def render_report(run, *, validation_only=False):
    from ...forecasting.backtest.attempts import read_receipts, test_state
    from ...utils.interval_report import bootstrap_summary

    selection, tested, hashes = read_receipts(run, selection=True, test=not validation_only)

    def source(name):
        return f"Source `{run / name}` (SHA-256 `{hashes[name]}`)."

    inconclusive = [
        row["method"] + ("" if row["stop_reason"] == "budget" else " (a tuning trial other than its best)")
        for row in selection["candidates"]
        if row.get("still_improving")
    ]
    metric = selection.get("protocol", {}).get("selection_metric", "macro_mae")
    extra = () if metric in COLUMNS["test"] else (metric,)
    parts = [
        "## Backtest",
        *([_answer(tested, metric)] if tested else []),
        f"Selected method `{selection['selected_method']}`.",
        "### Validation",
        source("selection.json"),
        table("validation", _validation_rows(selection, extra=extra), markdown=True, extra=extra),
        *_fallbacks(
            (row["method"], row, row.get("validation")) for row in [*selection["baselines"], *selection["candidates"]]
        ),
        "### Cost",
        source("selection.json"),
        table("cost", _cost_rows(selection), markdown=True),
        "Inconclusive comparisons (budget stopped while still improving) — "
        + (", ".join(inconclusive) or "none")
        + ".",
        "### Test",
    ]
    if tested is None:
        parts.append("No completed test receipt.")
    else:
        attempt = test_state(run)["confirmatory"]
        receipt = run / attempt.get("directory", ".") / "test.json"
        parts.extend(
            [
                f"Source `{receipt}` (SHA-256 `{attempt['artifacts']['test.json']}`).",
                table("test", _test_rows(tested, extra), markdown=True, extra=extra),
                *_fallbacks(
                    (method, row, row["metrics"])
                    for method, row in {tested["selected_method"]: tested["selected"], **tested["baselines"]}.items()
                ),
                table("comparisons", test_comparisons(tested["comparison"]), markdown=True),
            ]
        )
        if summary := bootstrap_summary(tested):
            parts.append(summary)
    return "\n\n".join(parts) + "\n"


def echo_json(value):
    if not publish(value):
        click.echo(json.dumps(value, allow_nan=False, separators=(",", ":")))


def show_command(output, section):
    return shlex.join(["pypots-cli", "backtest", "show", "--run", str(output), "--section", section])


def selection_summary(output, summary):
    if summary["status"] == "estimated":
        rows = summary["candidates"]
        return {
            **summary,
            "candidates": rows[:6],
            "candidates_total": len(rows),
            "paths": {"estimate": str(output / "estimate.json")},
            "next_steps": {"retry": "Drop --estimate_only and choose an adequate --budget_seconds to select."},
        }
    rows = summary["validation"]
    winner = summary["selected_method"]
    preview = rows[:18]
    if all(row["method"] != winner for row in preview):
        preview[-1] = next(row for row in rows if row["method"] == winner)
    return {
        "status": summary["status"],
        "selected_method": winner,
        **({"baselines_only": True} if summary.get("baselines_only") else {}),
        "validation": [
            {k: row[k] for k in ("method", "status", "macro_mae", "message") if k in row} for row in preview
        ],
        "validation_total": len(rows),
        "budget": summary["budget"],
        "paths": {"selection": str(output / "selection.json")},
        "next_steps": {**next_steps_view(summary["next_steps"]), "command": show_command(output, "summary")},
    }
