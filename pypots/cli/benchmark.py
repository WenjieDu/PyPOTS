"""CLI command for benchmarking models on a shared dataset."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json

import click

from .base import safe_print
from .workflows.benchmarking import (
    compute_metrics,
    resolve_output_path,
    run_benchmark,
    validate_benchmark_config,
    write_benchmark_results,
)

# Retain the original helper imports for existing callers.
_checkup = validate_benchmark_config
_compute_metrics = compute_metrics
_resolve_output_path = resolve_output_path
_save_results = write_benchmark_results

__all__ = [
    "_checkup",
    "_compute_metrics",
    "_resolve_output_path",
    "benchmark",
    "compute_metrics",
    "resolve_output_path",
    "validate_benchmark_config",
]


def _print_comparison_table(task: str, all_results: dict, metrics_list: list):
    """Print a formatted comparison table of benchmark results.

    Parameters
    ----------
    task : str
        The task type.
    all_results : dict
        Mapping from model name to its metrics dict.
    metrics_list : list
        Ordered list of metric names for column headers.
    """
    # Determine which metrics actually have values
    available_metrics = []
    for m in metrics_list:
        m_lower = m.lower()
        if any(m_lower in model_metrics for model_metrics in all_results.values()):
            available_metrics.append(m_lower)

    if not available_metrics:
        # Fall back: collect all metric keys across models
        for model_metrics in all_results.values():
            for k in model_metrics:
                if k not in available_metrics:
                    available_metrics.append(k)

    # Column widths
    model_col_width = max(15, max((len(name) for name in all_results), default=5) + 2)
    metric_col_width = 10

    header_line = f"{'Model':<{model_col_width}}"
    for m in available_metrics:
        header_line += f"| {m.upper():<{metric_col_width}}"

    separator_width = model_col_width + (metric_col_width + 2) * len(available_metrics)

    safe_print("\n" + "=" * separator_width)
    safe_print(f"Benchmark Results - Task: {task}")
    safe_print("=" * separator_width)
    safe_print(header_line)
    safe_print("-" * separator_width)

    for model_name, model_metrics in all_results.items():
        row = f"{model_name:<{model_col_width}}"
        for m in available_metrics:
            value = model_metrics.get(m)
            if isinstance(value, (int, float)):
                row += f"| {value:<{metric_col_width}.4f}"
            elif value is not None:
                row += f"| {json.dumps(value, allow_nan=False):<{metric_col_width}}"
            else:
                row += f"| {'N/A':<{metric_col_width}}"
        safe_print(row)

    safe_print("=" * separator_width + "\n")


@click.command(name="benchmark", help="Benchmark multiple models on the same dataset and compare metrics")
@click.option(
    "--config", required=True, type=click.Path(exists=True), help="Path to YAML/JSON benchmark configuration file"
)
@click.option("--device", default=None, type=str, help="Override device for all models (e.g. cpu, cuda:0)")
@click.option("--seed", type=int, default=None, help="Override random seed for reproducibility")
@click.option("--output", default=None, type=str, help="Override output file path for benchmark results JSON")
@click.option(
    "--artifacts_dir", type=click.Path(), help="New directory for per-candidate predictions, config and checkpoint"
)
def benchmark(config, device, seed, output, artifacts_dir=None):
    """Execute the benchmark: train each model, predict, compute metrics, and report results."""

    task, all_results, metrics_list, output_path = run_benchmark(config, device, seed, output, artifacts_dir)
    # Print comparison table
    _print_comparison_table(task, all_results, metrics_list)

    # Save results to JSON if output path is specified
    if output_path:
        write_benchmark_results(output_path, task, all_results, display=output)
    if not all_results:
        raise click.ClickException(
            "No benchmark candidate completed. Inspect failures.json and the model configurations."
        )
    return all_results
