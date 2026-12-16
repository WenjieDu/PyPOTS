"""Summarize H5 arrays and metadata."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import warnings

from ....utils.tsa_cli_core import diagnostic
from ...agent_contract import TOOL, machine_requested, report
from ...data_payloads import load_h5


def describe_h5(input_path, logger):
    """Describe an H5 file."""
    import numpy as np

    logger.info(f"Describing H5 dataset: {input_path}")

    loaded = load_h5(input_path)

    n_samples = None
    n_features = None
    seq_length = None
    keys_info = {}

    for key, value in loaded.items():
        if isinstance(value, np.ndarray):
            info = {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
            }
            if np.issubdtype(value.dtype, np.number):
                total_elements = value.size
                nan_count = int(np.isnan(value).sum()) if np.issubdtype(value.dtype, np.floating) else 0
                info["missing_rate"] = round(nan_count / total_elements, 6) if total_elements > 0 else 0.0
                with warnings.catch_warnings():
                    if machine_requested():
                        warnings.simplefilter("ignore", RuntimeWarning)
                    for name, reduce in (
                        ("min", np.nanmin),
                        ("max", np.nanmax),
                        ("mean", np.nanmean),
                        ("std", np.nanstd),
                    ):
                        if not machine_requested():
                            info[name] = float(reduce(value))
                            continue
                        result = float(reduce(value)) if value.size and value.dtype.kind in "iuf" else np.nan
                        if np.isfinite(result):
                            info[name] = result
                        else:
                            report(
                                [
                                    diagnostic(
                                        TOOL,
                                        "INPUT",
                                        f"Omitted {name} for {key!r}: no finite real statistic.",
                                        severity="warning",
                                        reason="DATA_STATISTIC_INVALID",
                                    )
                                ]
                            )

            if key == "X":
                n_samples = value.shape[0]
                if value.ndim >= 3:
                    seq_length = value.shape[1]
                    n_features = value.shape[2]
                elif value.ndim == 2:
                    n_features = value.shape[1]

            keys_info[key] = info
        else:
            keys_info[key] = {"type": type(value).__name__}
            if not machine_requested():
                keys_info[key]["value"] = str(value)

    result = {
        "file": input_path,
        "format": "h5",
        "n_keys": len(loaded),
        "keys": keys_info,
        "n_samples": n_samples,
        "n_steps": seq_length,
        "n_features": n_features,
    }

    return result, loaded
