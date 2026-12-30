"""Render a sample backtest report from the verified result receipts."""

from ai4ts.evaluation.bootstrap import SHARED_TIME_BLOCKS
from ai4ts.evaluation.receipts import read_json

from ..forecasting.backtest.attempts import read_receipts
from ..forecasting.backtest.budget import budget_stop_lines
from ..utils.interval_report import paired_interval_lines


def _answer(tested, task):
    """The test result in words, for a reader who knows none of the terms in the tables."""
    lines = []
    for row in sorted(tested["candidates"], key=lambda row: row["method"] != tested["selected_method"]):
        name, score = row["method"], row.get("score", {})
        chosen = name == tested["selected_method"]
        if not chosen and not row.get("baseline") or row["status"] != "evaluated":
            continue
        subject = f"In the test, `{name}`" if chosen else f"The simple rule `{name}`"
        if task == "classification":
            lines.append(f"{subject} named the right class for {score['accuracy']:.0%} of the samples.")
        elif score.get("ari") is not None:
            lines.append(f"{subject} agreed with the reference groups to {score['ari']:.2f}.")
    if task == "clustering" and lines:
        lines.append("This is the adjusted Rand index: 1 is full agreement, and 0 is what chance gives.")
    return " ".join(lines)


def render_report(output, *, validation_only=False):
    """Describe the split, eligible methods, scores and held-out access."""
    plan = read_json(output / "plan.json")
    validation, test, _ = read_receipts(output, selection=True, test=not validation_only)
    task = plan["protocol"]
    counts = ", ".join(f"{role} {len(indices)}" for role, indices in plan["roles"].items())
    lines = [
        f"# {task.capitalize()} backtest",
        "",
        f"Split from {plan['split_basis']}, seed {plan['seed']} ({counts}).",
        f"Validation stratification was {plan['stratification']}.",
    ]
    if names := plan.get("period_overlap"):
        shown = ", ".join(names[:20]) + (f" and {len(names) - 20} more" if len(names) > 20 else "")
        lines.append(f"Training or validation of {shown} falls in a period in which another timeline is tested.")
    elif "window_length" in plan and plan["split_basis"] == "entity":
        lines.append(
            "Whole entities are held out. Their periods can overlap, so an event that reaches several of them can be both "
            "in training and in the test."
        )
    elif "window_length" in plan and "cutoffs" not in plan and names is None:
        lines.append(
            "The split places the windows on no common clock. If they come from several timelines, it cannot tell whether one "
            "is trained in a period in which another is tested."
        )
    if task == "clustering":
        from_labels = plan["cluster_count_basis"] == "training labels"
        lines.extend(
            [
                f"The number of groups, {plan['n_clusters']}, "
                + ("comes from the training labels." if from_labels else "was set for the plan."),
                (
                    "Silhouette says how compact and separate the groups are (1 is best). Each method measures it in its own "
                    "feature space, so it does not rank the methods. A dash means that it cannot be measured, "
                    "for example because all samples are in one group."
                ),
            ]
        )
    else:
        lines.append(f"Class order for probabilities and the confusion matrix is {plan['classes']}.")
    selected = validation["selected_method"]
    lines.append(
        f"Validation selected **{selected}**."
        if selected
        else "Labels were unavailable, so no method was selected. `val_predictions.csv` in the run folder lists the group that "
        "each method gives to each validation sample."
    )
    if test is not None and (answer := _answer(test, task)):
        lines.extend(["", answer])
    fields = ("macro_f1", "accuracy", "pr_auc") if task == "classification" else ("ari", "nmi", "silhouette")
    for name, result in (("Validation", validation), ("Test", test)):
        if result is None:
            continue
        lines.extend(
            [
                "",
                f"## {name}",
                "",
                "| Method | Status | " + " | ".join(fields) + " | Seconds |",
                "| --- | --- | " + " | ".join(["---:"] * (len(fields) + 1)) + " |",
            ]
        )
        for row in result["candidates"]:
            metrics = row.get("score", {})
            scores = ["—" if metrics.get(key) is None else f"{metrics[key]:.6g}" for key in fields]
            method = row["method"].replace("|", "\\|")
            lines.append(f"| {method} | {row['status']} | " + " | ".join(scores) + f" | {row['elapsed_seconds']:.3f} |")
        if name == "Validation":
            for row in result["candidates"]:
                if row.get("message"):
                    lines.extend(["", f"- {row['method']}. {row['message']}"])
                if row.get("silhouette_space"):
                    lines.extend(["", f"- {row['method']} silhouette space is {row['silhouette_space']}."])
                if row.get("budget_stopped"):
                    lines.extend(budget_stop_lines(row["method"], [(row, row["config"]["epochs"])]))
    intervals = paired_interval_lines(test)
    if test and (test.get("bootstrap") or {}).get("scheme") == SHARED_TIME_BLOCKS:
        axis = (
            "Sample starts share the clock that start_times gives."
            if "cutoffs" in plan
            else "Sample starts share a position axis. This remains valid for unrelated timelines, with lower efficiency. "
            "Timelines on one clock that start apart need start_times in the source."
        )
        intervals.extend(["", axis])
    lines.extend(intervals)
    baselines = [
        row
        for row in validation["candidates"]
        if (row.get("baseline") or row["kind"] == "fit_free") and row["status"] == "evaluated"
    ]
    if baselines and selected is not None:
        metric = validation.get("selection_metric", fields[0])
        best = max(row["score"][metric] for row in baselines)
        # A score is absent for a failed candidate and None where the data do not define it.
        if not any(
            (value := row.get("score", {}).get(metric)) is not None and value > best
            for row in validation["candidates"]
            if not row.get("baseline") and row["kind"] != "fit_free"
        ):
            lines.extend(["", "No candidate exceeded the baseline on the validation selection metric."])
    if validation["ineligible_models"]:
        lines.extend(["", "## Ineligible models", ""])
        lines.extend(f"- {name}. {reason}" for name, reason in validation["ineligible_models"].items())
    return "\n".join(lines) + "\n"
