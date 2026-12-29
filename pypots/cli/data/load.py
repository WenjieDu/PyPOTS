"""Load and display a benchmark dataset."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import click

from ..agent_contract import publish
from ..backtest.payloads import path
from ..base import safe_print
from ..workflows.data_operations.benchmarks import load_benchmark_dataset


@click.command(name="load", help="Load a benchmark dataset and save as train/val/test H5 files")
@click.option("--dataset", required=True, type=str, help="Benchmark dataset name to load (e.g., physionet_2012)")
@click.option("--output_dir", required=True, type=str, help="Output directory for saving dataset splits")
@click.option("--subset", default=None, type=str, help="Dataset subset to load (e.g., set-a for physionet_2012)")
@click.option("--rate", default=0.1, type=float, help="Artificially missing rate for benchmark dataset (default: 0.1)")
@click.option("--n_steps", default=None, type=int, help="Number of time steps for benchmark dataset")
@click.option(
    "--preprocessing", type=click.Choice(["standard-v1"]), default=None, help="Preserve standard benchmark state"
)
@click.option("--seed", default=2024, type=int, help="Actual NumPy masking seed for standard-v1")
@click.option(
    "--pattern",
    default="point",
    type=click.Choice(["point", "subseq", "block"]),
    help="Missing pattern for benchmark dataset (default: point)",
)
def data_load(dataset, output_dir, subset, rate, n_steps, pattern, preprocessing=None, seed=2024):
    """Load a benchmark dataset via benchpots and save as train/val/test H5 files."""
    metadata, train_data, val_data, test_data = load_benchmark_dataset(
        dataset, output_dir, subset, rate, n_steps, pattern, preprocessing, seed
    )

    # print dataset summary
    safe_print(f"\n{'=' * 60}")
    safe_print(f"Benchmark Dataset: {dataset}")
    safe_print(f"{'=' * 60}")
    if metadata:
        for k, v in metadata.items():
            safe_print(f"  {k}: {v}")
    if train_data and "X" in train_data:
        safe_print(f"  Train samples: {train_data['X'].shape[0]}")
    if val_data and "X" in val_data:
        safe_print(f"  Val samples: {val_data['X'].shape[0]}")
    if test_data and "X" in test_data:
        safe_print(f"  Test samples: {test_data['X'].shape[0]}")
    safe_print(f"\n  Saved to: {output_dir}/")
    safe_print("    train.h5  val.h5  test.h5")
    safe_print(f"{'=' * 60}\n")
    publish(
        {
            "dataset": dataset,
            "output_dir": path(output_dir),
            "artifacts": [],
            **({"seed": seed} if preprocessing else {}),
        }
    )
