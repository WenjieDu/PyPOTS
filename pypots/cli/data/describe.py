"""Describe model-ready H5 datasets."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import os

import click

from ..agent_contract import machine_requested, publish
from ..base import safe_print
from ..workflows.data_operations.description import describe_h5


@click.command(name="describe", help="Inspect and describe H5 dataset statistics")
@click.option("--input", "input_path", required=True, type=click.Path(exists=True), help="Input H5 file path")
@click.option(
    "--json", "json_output", is_flag=True, default=False, help="Output in JSON format (for machine consumption)"
)
def data_describe(input_path, json_output):
    """Inspect and describe model datasets stored as H5."""
    json_output = json_output or machine_requested()
    from ...utils.logging import logger

    input_ext = os.path.splitext(input_path)[1].lower()
    if input_ext == ".csv":
        raise click.BadParameter("For CSV files, use ai4ts-cli data profile --input CSV.")
    if input_ext not in (".h5", ".hdf5"):
        raise click.BadParameter(f"Unsupported file format '{input_ext}'. Supported: .h5, .hdf5")
    render_h5_description(input_path, json_output, logger)


def render_h5_description(input_path, json_output, logger):
    """Render an H5 description in the requested format."""
    json_output = json_output or machine_requested()
    import numpy as np

    result, loaded = describe_h5(input_path, logger)
    n_samples, seq_length, n_features = result["n_samples"], result["n_steps"], result["n_features"]
    if json_output:
        if machine_requested():
            result.pop("file")
            result.pop("n_keys")
            result["keys"] = [{"key": name, **info} for name, info in result["keys"].items()]
            publish(result)
        else:
            safe_print(json.dumps(result, indent=2))
    else:
        safe_print(f"\n{'=' * 60}")
        safe_print(f"Dataset: {input_path}")
        safe_print(f"{'=' * 60}")
        safe_print(f"Number of keys: {len(loaded)}")
        safe_print(f"{'-' * 60}")

        for key, value in loaded.items():
            if isinstance(value, np.ndarray):
                safe_print(f"\n  Key: '{key}'")
                safe_print(f"    dtype: {value.dtype}")
                safe_print(f"    shape: {value.shape}")

                if np.issubdtype(value.dtype, np.number):
                    total_elements = value.size
                    nan_count = np.isnan(value).sum() if np.issubdtype(value.dtype, np.floating) else 0
                    missing_rate = nan_count / total_elements if total_elements > 0 else 0.0

                    safe_print(f"    min: {np.nanmin(value):.6g}")
                    safe_print(f"    max: {np.nanmax(value):.6g}")
                    safe_print(f"    mean: {np.nanmean(value):.6g}")
                    safe_print(f"    std: {np.nanstd(value):.6g}")
                    safe_print(f"    missing rate: {missing_rate:.4%} ({nan_count}/{total_elements})")
            else:
                safe_print(f"\n  Key: '{key}'")
                safe_print(f"    type: {type(value).__name__}")
                safe_print(f"    value: {value}")

        safe_print(f"\n{'-' * 60}")
        safe_print("Summary:")
        if n_samples is not None:
            safe_print(f"  Total samples: {n_samples}")
        if seq_length is not None:
            safe_print(f"  Sequence length: {seq_length}")
        if n_features is not None:
            safe_print(f"  Number of features: {n_features}")
        safe_print(f"{'=' * 60}\n")
