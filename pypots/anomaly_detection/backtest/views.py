"""Render validation, held-out and unlabelled anomaly reports from receipts."""

from pathlib import Path

from ai4ts.evaluation.receipts import read_receipts

from ...forecasting.backtest.budget import budget_stop_lines
from ...utils.interval_report import paired_interval_lines


def _metric(value):
    return "—" if value is None else f"{value:.6g}"


def _answer(tested):
    """The test result in words, for a reader who knows none of the terms in the tables."""
    lines = []
    for row in sorted(tested["candidates"], key=lambda row: row["method"] != tested["selected_method"]):
        name, metrics = row["method"], row.get("metrics", {})
        chosen = name == tested["selected_method"]
        if not chosen and row["kind"] != "fit_free":
            continue
        subject = f"In the test period, `{name}`" if chosen else f"The simple rule `{name}`"
        if metrics.get("events") == 0:
            return "The test period has no labelled anomaly, so it cannot show what the detector finds."
        if metrics.get("events_found") == 0:
            lines.append(f"{subject} found none of the {metrics['events']} labelled anomalies.")
        elif "events_found" in metrics:
            lines.append(
                f"{subject} found {metrics['events_found']} of the {metrics['events']} labelled anomalies, and "
                f"{metrics['point_precision']:.0%} of the rows it flagged were anomalous."
            )
        elif "top1_accuracy" in metrics:
            lines.append(f"{subject} found the labelled anomaly in {metrics['top1_accuracy']:.0%} of the series.")
    return " ".join(lines)


def render_report(output, *, validation_only=False):
    """Show baselines, candidate metrics and costs across available roles."""
    output = Path(output)
    selection, tested, _ = read_receipts(output, selection=True, test=not validation_only)
    plan = selection["plan"]
    mode = plan["mode"]
    lines = ["# Anomaly detection", "", f"Protocol version {plan['version']}, {mode} mode, seed {plan['seed']}."]
    if mode == "unlabelled":
        lines += ["", selection["message"]]
        rate = plan["anomaly_rate"]
        location = output / "ranks.csv"
        if rate is None:
            lines += ["", f"Per-entity ranked scores are in `{location}`."]
        else:
            lines += ["", f"The top {rate:.2%} per entity are flagged in `{location}`."]
        metric_fields = []
    elif mode == "point":
        lines += ["", f"Validation winner is **{selection['selected_method']}**.", ""]
        lines += [f"Threshold rule is `{plan['threshold_rule']}`."]
        if plan["quantile"] is not None:
            lines += [f"The threshold uses the {plan['quantile']:.2%} validation score quantile."]
        metric_fields = [
            ("point_pr_auc", "Point PR-AUC"),
            ("point_f1", "Point F1"),
        ]
        if plan["version"] >= 2:
            metric_fields.append(("composite_f1", "Composite F1"))
        metric_fields.append(("threshold", "Threshold"))
    else:
        lines += [
            "",
            f"Validation winner is **{selection['selected_method']}**.",
            "",
            f"Hit rule is `{plan['hit_rule']}`.",
        ]
        metric_fields = [("top1_accuracy", "Top-1 accuracy")]
    if tested is not None and (answer := _answer(tested)):
        lines += ["", answer]
    if not any(row["kind"] == "fit_free" for row in selection["candidates"]):
        lines += ["", "Run the AgenticTSA detect workflow to include the robust-score baselines."]
    for heading, result in (("Ranked scores" if mode == "unlabelled" else "Validation", selection), ("Test", tested)):
        if result is None:
            continue
        columns = ["Candidate", "Kind", *[label for _, label in metric_fields], "Seconds", "Status"]
        lines += [
            "",
            f"## {heading}",
            "",
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |",
        ]
        for row in result["candidates"]:
            metrics = row.get("metrics", {})
            status = row.get("message", row["status"]).replace("|", r"\|").replace("\n", " ")
            cells = [
                row["method"],
                row["kind"],
                *[_metric(metrics.get(key)) for key, _ in metric_fields],
                _metric(row["elapsed_seconds"]),
                status,
            ]
            lines.append("| " + " | ".join(cells) + " |")
        if mode == "point":
            prefix = "legacy_" if plan["version"] >= 2 else ""
            lines += [
                "",
                "### Event metrics",
                "",
                (
                    "An event counts as found once one of its rows is flagged. Each run of rows flagged by mistake is one "
                    "false alarm, however long it is."
                ),
                "",
                "| Candidate | Event PR-AUC | Event F1 |",
                "| --- | ---: | ---: |",
            ]
            for row in result["candidates"]:
                metrics = row.get("metrics", {})
                pr_auc = _metric(metrics.get(prefix + "event_pr_auc"))
                f1 = _metric(metrics.get(prefix + "event_f1"))
                lines.append(f"| {row['method']} | {pr_auc} | {f1} |")
        for row in result["candidates"]:
            if result is selection:
                models = row.get("details", {}).get("models", ())
                lines += budget_stop_lines(row["method"], [(model, model["parameters"]["epochs"]) for model in models])
            references = row.get("details", {}).get("reference_modes", {})
            if references:
                full = sum(item["mode"] == "full" for item in references.values())
                lines += [
                    "",
                    f"{row['method']} used a full training reference for {full} entities within the pair cap.",
                ]
                for entity, item in references.items():
                    if item["mode"] == "sampled":
                        lines.append(
                            f"- {entity} used a sampled reference because its {item['row_product']:,} row pairs exceed the cap."
                        )
        if metric_fields:
            field = metric_fields[0][0]
            baseline_values = [
                row["metrics"][field]
                for row in result["candidates"]
                if row["kind"] == "fit_free" and row.get("metrics", {}).get(field) is not None
            ]
            compared = [
                row["metrics"][field]
                for row in result["candidates"]
                if row["kind"] != "fit_free" and row.get("metrics", {}).get(field) is not None
            ]
            if baseline_values and compared and max(compared) <= max(baseline_values):
                lines += [
                    "",
                    "The best baseline matched or exceeded every fitted and trained candidate on the headline metric.",
                ]
    lines.extend(paired_interval_lines(tested))
    adapters = [row for row in selection["candidates"] if row["kind"] != "trained"]
    if adapters:
        lines += ["", "## Baselines and statistical detector settings", ""]
        for row in adapters:
            details = ", ".join(
                f"{key.replace('_', ' ')} = {value}"
                for key, value in row["details"].items()
                if key != "reference_modes"
            )
            lines.append(f"- **{row['method']}** uses {details}.")
    return "\n".join(lines) + "\n"
