"""Resolve and package BenchPOTS datasets as H5 splits."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import os

import click

from pypots.utils.refusals import refusal

from ...data_payloads import h5_writer, invalid, save_h5, save_state

BENCHMARK_PROCESSORS = {
    "physionet_2012": "preprocess_physionet2012",
    "physionet_2019": "preprocess_physionet2019",
    "beijing_air_quality": "preprocess_beijing_air_quality",
    "electricity_load_diagrams": "preprocess_electricity_load_diagrams",
    "italy_air_quality": "preprocess_italy_air_quality",
    "pems_traffic": "preprocess_pems_traffic",
    "solar_alabama": "preprocess_solar_alabama",
    "ett_h1": "preprocess_ett",
    "ett_h2": "preprocess_ett",
    "ett_m1": "preprocess_ett",
    "ett_m2": "preprocess_ett",
}


def benchmark_processor(dataset, processors):
    name = "preprocess_ucr_uea_datasets" if dataset.startswith("ucr_uea_") else BENCHMARK_PROCESSORS.get(dataset)
    return getattr(processors, name, None) if name else None


def _validate_splits(result, standard):
    import numpy as np

    if not isinstance(result, dict) or not all(isinstance(key, str) for key in result):
        invalid("dataset")
    if standard:
        if (
            not isinstance(result.get("n_features"), (int, np.integer))
            or isinstance(result["n_features"], bool)
            or result["n_features"] <= 0
        ):
            invalid("n_features", "feature_width")
        scaler = result.get("scaler")
        width = result["n_features"]
        for name in ("mean_", "scale_", "var_", "n_samples_seen_"):
            value = np.asarray(getattr(scaler, name, None))
            if value.dtype.kind not in "iuf" or (
                value.shape != (width,) and not (name == "n_samples_seen_" and not value.ndim)
            ):
                invalid("scaler." + name)
        if hasattr(scaler, "feature_names_in_"):
            names = scaler.feature_names_in_
            if (
                np.shape(names) != (width,)
                or not all(isinstance(name, str) for name in names)
                or len(set(names)) != width
            ):
                invalid("scaler.feature_names_in_")
    for role in ("train", "val", "test"):
        key = role + "_X"
        if key not in result and not standard:
            continue
        x = result.get(key)
        if not isinstance(x, np.ndarray) or not x.ndim:
            invalid(key, "rank")
        if standard and (x.ndim != 3 or x.shape[-1] != result["n_features"]):
            invalid(key, "feature_width")
        if standard:
            original = result.get(key + "_ori", x)
            if not isinstance(original, np.ndarray) or original.shape != x.shape:
                invalid(key + "_ori", "rank")
            if x.dtype.kind not in "iuf" or original.dtype.kind not in "iuf":
                invalid(key if x.dtype.kind not in "iuf" else key + "_ori", "dtype")


def load_benchmark_dataset(dataset, output_dir, subset, rate, n_steps, pattern, preprocessing, seed):
    """Load the selected benchmark and write its model inputs and metadata."""
    import numpy as np

    from ....utils.logging import logger

    try:
        import benchpots.datasets as bpd
    except ImportError:
        raise ImportError(
            "The 'benchpots' package is required for loading benchmark datasets. Install it with: pip install benchpots"
        )

    dataset_name = dataset
    if preprocessing:
        if dataset != "beijing_air_quality" or pattern != "point" or not 0 <= rate < 1:
            raise click.UsageError(
                "standard-v1 benchmark supports Beijing imputation with point masking only. "
                "Use --dataset beijing_air_quality --pattern point --rate 0.1, or choose a rate in [0, 1)."
            )
        if os.path.lexists(output_dir):
            raise refusal(
                click.UsageError(
                    f"Standard benchmark output already exists: {output_dir}. Set --output_dir to a new directory."
                ),
                "OUTPUT_OCCUPIED",
                variant="rerun",
                message="The requested benchmark output directory already exists.",
            )
        n_steps = n_steps or 24
    logger.info(f"Loading benchmark dataset: {dataset_name}")

    preprocess_func = benchmark_processor(dataset_name, bpd)
    if not callable(preprocess_func):
        raise click.UsageError(
            f"No BenchPOTS H5 loader for {dataset_name!r}. Run pypots-cli data list to see available loaders."
        )

    # build preprocessing kwargs
    kwargs = {"rate": rate, "pattern": pattern}

    # add n_steps if provided and supported
    if n_steps is not None:
        kwargs["n_steps"] = n_steps

    # handle dataset-specific parameters
    import inspect

    sig = inspect.signature(preprocess_func)
    func_params = set(sig.parameters.keys())

    if "subset" in func_params and subset is not None:
        kwargs["subset"] = subset
    elif "subset" in func_params and subset is None:
        # default to 'all' for datasets that accept subset
        kwargs["subset"] = "all"

    if dataset_name.startswith("ett_"):
        kwargs["subset"] = dataset_name.replace("_", "-")  # ett_h1 -> ett-h1

    # for UCR/UEA and NL benchmark datasets, pass dataset_name
    if "dataset_name" in func_params:
        kwargs["dataset_name"] = dataset_name

    # remove kwargs not accepted by the function
    kwargs = {k: v for k, v in kwargs.items() if k in func_params}

    logger.info(f"Preprocessing with params: {kwargs}")
    if preprocessing:
        from importlib.metadata import version

        from ai4ts.data_protocols.preparation.scaling import scaler_state, state_sha256, training_sha256

        from ....data.saving.h5 import _file_sha256

        rng_state = np.random.get_state()
        try:
            np.random.seed(seed)
            result = preprocess_func(**kwargs)
            _validate_splits(result, preprocessing)
        finally:
            np.random.set_state(rng_state)
        reference = {
            "dataset": dataset,
            "preprocessing": preprocessing,
            "seed": seed,
            "parameters": kwargs,
            "split_policy": "first 28 months / next 10 months / remaining 10 months",
            "window_policy": "BenchPOTS non-overlapping windows, drop incomplete tail",
            "function": f"{preprocess_func.__module__}.{preprocess_func.__name__}",
            "code_sha256": _file_sha256(inspect.getfile(preprocess_func)),
            "dependencies": {name: version(name) for name in ("benchpots", "pygrinder", "scikit-learn")},
            "semantic_csv_export": False,
        }
        scaler = result["scaler"]
        features = list(getattr(scaler, "feature_names_in_", range(result["n_features"])))
        training = result.get("train_X_ori", result["train_X"])
        try:
            state = scaler_state(scaler, features, training_sha256(training, features))
        except ValueError as error:
            raise click.ClickException(f"Invalid scaler: {error}") from error
        reference["scaler_sha256"] = state_sha256(state)
        reference["prepared_source_sha256"] = training_sha256(
            np.concatenate([result.get(f"{role}_X_ori", result[f"{role}_X"]) for role in ("train", "val", "test")]),
            features,
        )
    else:
        result = preprocess_func(**kwargs)
        _validate_splits(result, preprocessing)

    os.makedirs(output_dir, exist_ok=True)

    # organize output by train/val/test splits
    train_data, val_data, test_data = {}, {}, {}
    metadata = {}

    for key, value in result.items():
        if isinstance(value, np.ndarray):
            if key.startswith("train_"):
                train_data[key.replace("train_", "")] = value
            elif key.startswith("val_"):
                val_data[key.replace("val_", "")] = value
            elif key.startswith("test_"):
                test_data[key.replace("test_", "")] = value
        elif key in ("n_steps", "n_features", "n_classes", "n_clusters"):
            metadata[key] = value

    if preprocessing:
        save_state(state, os.path.join(output_dir, "scaler.json"), "scaler")
        save_state(reference, os.path.join(output_dir, "benchmark.json"), "record")
        for role, split_data in (("train", train_data), ("val", val_data), ("test", test_data)):
            split_data.setdefault("X_ori", split_data["X"].copy())
            split_data["valid_mask"] = np.ones_like(split_data["X"], dtype=bool)
            split_data["indicating_mask"] = np.isfinite(split_data["X_ori"]) & np.isnan(split_data["X"])

    # save splits
    for role, label, split in (
        ("train", "training", train_data),
        ("val", "validation", val_data),
        ("test", "test", test_data),
    ):
        if split:
            counts = {"n_samples": len(split["X"])} if "X" in split else {}
            save_h5(split, os.path.join(output_dir, role + ".h5"), split_role=role, **counts)
            logger.info(f"Saved {label} set with keys: {list(split.keys())}")
    if preprocessing:
        for role in ("train", "val", "test"):
            with h5_writer(os.path.join(output_dir, role + ".h5")) as handle:
                handle.attrs["scaler_state"] = json.dumps(state, allow_nan=False)
                handle.attrs["split_role"] = role
                handle.attrs["pypots_binding"] = json.dumps(
                    {
                        "preprocessing": preprocessing,
                        "scaler_sha256": state_sha256(state),
                        "feature_columns": features,
                        "source_sha256": reference["prepared_source_sha256"],
                        "reference_sha256": state_sha256(reference),
                        "split_role": role,
                    }
                )
    return metadata, train_data, val_data, test_data
