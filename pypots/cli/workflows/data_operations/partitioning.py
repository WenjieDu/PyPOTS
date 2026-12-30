"""Partition unbound model datasets into random sample splits."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os

import click

from pypots.utils.refusals import refusal

from ...agent_contract import publish
from ...backtest.payloads import path
from ...data_payloads import invalid, load_h5, save_h5
from ..recommendation import _recorded_registry


def split_data(input_path, output_dir, train_ratio, val_ratio, test_ratio, seed):
    """Shuffle and partition aligned H5 data along the sample axis."""
    import numpy as np

    from ....utils.logging import logger

    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise click.BadParameter(
            f"Train/val/test ratios must sum to 1.0, but got {ratio_sum:.6f} "
            f"({train_ratio} + {val_ratio} + {test_ratio}). "
            "Use --train_ratio 0.7 --val_ratio 0.1 --test_ratio 0.2 or another triplet that sums to 1."
        )

    binding_attrs = {"pypots_binding", "ingestion_plan_sha256", "ingestion_execution_sha256", "input_sha256"}

    def unbound(handle):
        if binding_attrs.intersection(handle.attrs):
            error = click.UsageError(
                "Cannot randomly split a source-bound H5 file. "
                "Use ai4ts-cli data plan on the original CSV to define the split."
            )
            if _recorded_registry(handle, input_path) is not None:
                raise refusal(
                    error, "PREDICTION_BINDING_MISMATCH", variant="preserve_split", details={"field": "split_role"}
                )
            raise refusal(
                error,
                "SPLIT_POLICY_UNSUPPORTED",
                variant="choice",
                details={"policy": "random", "operation": "split", "boundary": "binding_metadata"},
            )

    logger.info(
        f"Splitting {input_path} with ratios train={train_ratio}, val={val_ratio}, test={test_ratio}, seed={seed}"
    )

    loaded = load_h5(input_path, unbound)

    # determine number of samples from the "X" key
    if not isinstance(loaded.get("X"), np.ndarray) or not loaded["X"].ndim:
        invalid("X", "rank")
    n_samples = loaded["X"].shape[0]
    logger.info(f"Loaded dataset with {n_samples} samples")

    # shuffle indices
    rng = np.random.default_rng(seed)
    indices = np.arange(n_samples)
    rng.shuffle(indices)

    # compute split boundaries
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)

    train_indices = indices[:n_train]
    val_indices = indices[n_train : n_train + n_val]
    test_indices = indices[n_train + n_val :]

    logger.info(f"Split sizes: train={len(train_indices)}, val={len(val_indices)}, test={len(test_indices)}")

    # create split dicts by indexing all arrays
    train_data, val_data, test_data = {}, {}, {}
    for key, value in loaded.items():
        if isinstance(value, np.ndarray) and value.shape[0] == n_samples:
            train_data[key] = value[train_indices]
            val_data[key] = value[val_indices]
            test_data[key] = value[test_indices]
        else:
            # for non-array or non-sample-aligned data, keep as-is in all splits
            train_data[key] = value
            val_data[key] = value
            test_data[key] = value

    # save splits
    os.makedirs(output_dir, exist_ok=True)
    for role, split in (("train", train_data), ("val", val_data), ("test", test_data)):
        save_h5(split, os.path.join(output_dir, role + ".h5"), split_role=role, n_samples=len(split["X"]))
    publish({"output_dir": path(output_dir), "seed": seed})

    logger.info(f"Successfully saved splits to {output_dir}/{{train,val,test}}.h5")
