"""Render uncertainty settings and paired comparisons from a sealed test result."""

_SCHEMES = {
    "shared_time_blocks": "Shared time blocks",
    "independent_entity_blocks": "Independent entity blocks",
    "series_bootstrap": "Independent series",
    "entity_cluster_bootstrap": "Entity clusters",
    "independent_sample_bootstrap": "Independent samples",
}


def _default_block(settings):
    """Describe a default block by the rule that decided it, saying whether whole seasons applied."""
    from ai4ts.evaluation.bootstrap import cube_root

    rule, length, stride = settings["block_rule"], settings["block_length"], settings["block_rule"].get("stride", 1)
    unit = "origin" if "block_origins" in settings else "observation"
    spaced = "" if stride == 1 else f", with one {unit} every {stride} steps"
    steps = max(rule["floor"], cube_root(rule["span"]))
    text = (
        f"the default length, {length} {unit}{'s' if length > 1 else ''} each{spaced}: the larger of the evaluation's dependence ({rule['floor']}) and "
        f"the ceiling cube root of the {rule['span']}-step test span ({cube_root(rule['span'])})"
    )
    if season := rule.get("season"):
        text += (
            f", in whole seasons of {season}"
            if length == -(-(-(-steps // season) * season) // stride)
            else f"; whole seasons of {season} would leave fewer than 20 blocks"
        )
    return text


def compared(error, other):
    """Say in words how one error relates to another one that is not zero."""
    share = f"{abs(error / other - 1):.0%}"
    if share == "0%":
        return "about the same as"
    return f"{share} {'smaller' if error < other else 'larger'} than"


def blocks_won(result):
    """Say what a comparison shows when the test is too short for an interval."""
    return f"none; better in {result['blocks_won']} of {result['blocks']} blocks"


def bootstrap_summary(result):
    settings = (result or {}).get("bootstrap") or {}
    if "scheme" not in settings:
        return None
    scheme = settings["scheme"]
    if scheme is None:
        return settings["reason"]
    count = settings["block_count"]
    if "block" in settings and settings["block"] is None:
        units = f"{count} complete blocks of {_default_block(settings)}"
    elif "block" in settings:
        length, unit = settings["block_length"], "origin" if "block_origins" in settings else "step"
        units = f"{count} complete blocks of length `{settings['block']}` ({length} {unit}{'s' if length > 1 else ''})"
    else:
        units = f"{count} resampling units with one unit per draw"
    return f"{_SCHEMES[scheme]} (`{scheme}`) used {units}, {settings['replicates']} replicates and seed {settings['seed']}."


def paired_interval_lines(result):
    """Render interval estimates only when their stored resampling scheme is available."""
    summary = bootstrap_summary(result)
    if summary is None:
        return []
    title = "Paired 95% intervals" if result["bootstrap"]["scheme"] else "No interval"
    lines = ["", f"### {title}", "", summary]
    if "longest_test_event" in result:
        lines.append(f"The longest labelled test event spans {result['longest_test_event']} steps.")
    if not (comparison := result.get("comparison")):
        return lines
    lines += [
        "",
        f"Differences are `{result['selected_method']}` minus each comparison method.",
        "",
        "| Comparator | Metric | 95% interval | Valid replicates |",
        "| --- | --- | --- | ---: |",
    ]
    for name, metrics in comparison.items():
        if "per_feature" in metrics:
            metrics = {
                "Normalized MAE, equal weight for each series (macro_mae)": metrics["macro_mae"],
                "Normalized MAE, equal weight for each value (micro_mae)": metrics["micro_mae"],
                **{f"Normalized MAE ({feature})": interval for feature, interval in metrics["per_feature"].items()},
            }
        for label, interval in metrics.items():
            text = "—"
            if bounds := interval["interval_95"]:
                text = f"[{bounds[0]:.6g}, {bounds[1]:.6g}]"
            elif "blocks" in interval:
                text = blocks_won(interval)
            label = label.replace("_", " ").replace("|", r"\|").replace("\n", " ")
            lines.append(f"| {name} | {label} | {text} | {interval['valid_replicates']} |")
    return lines
