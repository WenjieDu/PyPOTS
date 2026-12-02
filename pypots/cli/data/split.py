"""Split an unbound H5 dataset."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import click

from ..workflows.data_operations.partitioning import split_data


@click.command(name="split", help="Randomly split unbound H5 samples into train/val/test sets")
@click.option("--input", "input_path", required=True, type=click.Path(exists=True), help="Input H5 file path")
@click.option("--output_dir", required=True, type=str, help="Output directory for saving splits")
@click.option("--train_ratio", default=0.7, type=float, help="Training set ratio (default: 0.7)")
@click.option("--val_ratio", default=0.1, type=float, help="Validation set ratio (default: 0.1)")
@click.option("--test_ratio", default=0.2, type=float, help="Test set ratio (default: 0.2)")
@click.option("--seed", default=2024, type=int, help="Random seed for reproducible splitting (default: 2024)")
def data_split(input_path, output_dir, train_ratio, val_ratio, test_ratio, seed):
    """Shuffle existing H5 samples along X's first axis."""
    split_data(input_path, output_dir, train_ratio, val_ratio, test_ratio, seed)
