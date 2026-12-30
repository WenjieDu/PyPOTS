"""Read and render the same sealed receipts used by both command-line workflows."""

from ...forecasting.backtest.attempts import read_receipts
from ...forecasting.backtest.budget import budget_stop_lines
from ...utils.interval_report import compared, paired_interval_lines
from .candidates import BASELINES


def _feature_table(rows, metric):
    features = tuple(rows[0]["score"]["per_feature"])
    heading = ["Method", *features]
    yield f"| {' | '.join(heading)} |"
    yield "| " + " | ".join(["---"] * len(heading)) + " |"
    for row in rows:
        values = [row["score"]["per_feature"][feature][metric] for feature in features]
        cells = [row["method"], *("—" if value is None else f"{value:.6g}" for value in values)]
        yield f"| {' | '.join(cells)} |"


def _error(row, metric):
    score = row["score"]
    return score[metric] if metric in score else score["entity_aggregation"][metric]


def _answer(tested, metric="pooled_standardized_mae"):
    """The test result in words, for a reader who knows none of the terms in the tables."""
    scores = {row["method"]: row["score"] for row in tested["candidates"] if row["status"] == "evaluated"}
    name = tested["selected_method"]
    errors = [
        f"{row['mae']:.4g} for {feature}"
        for feature, row in scores[name]["per_feature"].items()
        if row["mae"] is not None
    ]
    more = f" and as listed below for {len(errors) - 5} more" if len(errors) > 5 else ""
    text = (
        f"In the test period, known values were hidden and then filled in. The values of `{name}` were off by "
        f"{', '.join(errors[:5])}{more} on average, in the units of the data."
    )
    causal = tested["holdout"]["context"] == "causal"
    simple = {
        "LOCF": "repeats the last value",
        "Lerp": "draws a straight line across the gap",
        "Mean": f"fills in the average of the {'training data' if causal else 'series in that period'}",
    }
    errors = {row["method"]: _error(row, metric) for row in tested["candidates"] if row["status"] == "evaluated"}
    others = [
        f"{compared(errors[name], errors[baseline])} that of `{baseline}`, which {words}"
        for baseline, words in simple.items()
        if baseline != name and errors.get(baseline)
    ]
    measure = (
        "Over all columns" if metric == "pooled_standardized_mae" else f"By `{metric}`, the metric of the selection"
    )
    return text + (f" {measure}, its error is {'; '.join(others)}." if others else "")


def render_report(output, *, validation_only=False):
    """Report raw-feature metrics before scores used to rank validation candidates."""
    selection, tested, _ = read_receipts(output, selection=True, test=not validation_only)
    metric = selection.get("selection_metric", "pooled_standardized_mae")
    ranked = sorted(
        selection["candidates"],
        key=lambda row: _error(row, metric) if row["status"] == "evaluated" else float("inf"),
    )
    lines = ["# Imputation backtest", "", f"Selected on validation: **{selection['selected_method']}**.", ""]
    if tested is not None:
        lines += [_answer(tested, metric), ""]
    if selection["holdout"]["context"] == "causal":
        lines += [
            f"Causal context, reporting delay {selection['holdout']['delay']} rows.",
            "Neural candidates retain their published training masks. These masks can differ from the trailing gaps in use.",
            "",
            "Excluded methods",
            "",
            *(f"- **{name}**. {reason}" for name, reason in selection["excluded_methods"].items()),
            "",
        ]
    for title, result in (("Validation", selection), ("Test", tested)):
        if result is None:
            continue
        lines += [f"## {title}", ""]
        holdout = result["holdout"]
        pattern = holdout["pattern"]
        if holdout["block_length"] is not None:
            pattern += f" of {holdout['block_length']} observations"
        lines += [f"Holdout: {holdout['rate']:.1%} {pattern}, seed {holdout['seed']}.", ""]
        if pattern == "natural":
            lines += [
                f"Realised mask rate: {holdout['realised_rate']:.2%} of observed cells.",
                "",
                "Training gap lengths (observations and counts):",
                "",
            ]
            for feature, lengths in holdout["gap_lengths"].items():
                counts = ", ".join(f"{length}: {count}" for length, count in lengths.items())
                lines += [f"- {feature}: {counts or 'no training gaps'}"]
            lines += ["", "Training co-missing groups (event counts):", ""]
            for group in holdout["co_missing_groups"]:
                lines += [f"- {', '.join(group['features'])}: {group['events']}"]
            lines += [""]
        counts = result["counts"]
        if "queries" in counts:
            lines += [f"Evaluation used {counts['queries']} causal queries.", ""]
        lines += [
            (
                f"Scored {counts['held_out']} cells. Excluded {counts['natural_missing']} natural gaps and "
                f"{counts['padding']} padding cells."
            ),
            "",
        ]
        rows = [row for row in result["candidates"] if row["status"] == "evaluated"]
        for label, measure in (("MAE", "mae"), ("RMSE", "rmse")):
            lines += [f"### Per-feature {label} in original units", "", *_feature_table(rows, measure), ""]
        shown = {
            "pooled_standardized_mae": "MAE",
            metric: "MAE" if metric == "pooled_standardized_mae" else f"`{metric}`",
        }
        lines += [
            "### Pooled standardized MAE" if len(shown) == 1 else f"### Pooled standardized MAE and `{metric}`",
            "",
            f"| Validation rank | Method | Kind | {' | '.join(shown.values())} |",
            f"| ---: | --- | --- |{' ---: |' * len(shown)}",
        ]
        order = {row["method"]: rank for rank, row in enumerate(ranked, 1)}
        for row in rows:
            values = " | ".join(f"{_error(row, key):.6g}" for key in shown)
            lines.append(f"| {order[row['method']]} | {row['method']} | {row['kind']} | {values} |")
        best_baseline = min(_error(row, metric) for row in rows if row["method"] in BASELINES)
        if not any(_error(row, metric) < best_baseline for row in rows if row["method"] not in BASELINES):
            lines += ["", "No candidate model beat the best baseline on this split."]
        for row in result["candidates"]:
            if row["status"] != "evaluated":
                lines += ["", f"- {row['method']} ({row['status']}) — {row.get('message', '')}"]
            elif row.get("missing_values"):
                lines += [
                    "",
                    f"- {row['method']} ({row['library']} {row['library_version']}) — {row['missing_values']}",
                ]
            if title == "Validation" and row.get("budget_stopped"):
                lines += budget_stop_lines(row["method"], [(row, row["config"]["epochs"])])
        lines.append("")
    if intervals := paired_interval_lines(tested):
        lines.extend([*intervals, ""])
    return "\n".join(lines)
