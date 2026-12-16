"""Prepare source-bound files and package AI4TS results as H5."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import os

import click

from ...agent_contract import _active
from ...data_payloads import h5_writer, read, save_h5, save_state, verify_source


def prepare_files(
    input_path,
    output_path,
    train_path,
    val_path,
    test_path,
    output_dir,
    task,
    set_type,
    missing_rate,
    window_size,
    seed,
    logger,
    schema_mapping,
    allow_irregular,
    preprocessing,
    scaler_state,
    task_state,
    n_pred_steps,
    target_features,
    feature_units,
    unit_state,
    ingestion_plan,
):
    """Prepare single or batch inputs, carrying training state into later roles."""
    batch_mode = any([train_path, val_path, test_path])
    all_summaries = []

    if batch_mode:
        os.makedirs(output_dir, exist_ok=True)
        files = [
            ("train", train_path),
            ("val", val_path),
            ("test", test_path),
        ]
        for st, fpath in files:
            if fpath is None:
                continue
            out_h5 = os.path.join(output_dir, f"{st}.h5")
            logger.info(f"Preparing {st} set: {fpath} -> {out_h5}")
            summary = prepare_with_pipeline(
                fpath,
                out_h5,
                task,
                st,
                missing_rate,
                window_size,
                seed,
                logger,
                schema_mapping=schema_mapping,
                allow_irregular=allow_irregular,
                preprocessing=preprocessing,
                scaler_state=scaler_state,
                task_state=task_state,
                n_pred_steps=n_pred_steps,
                target_features=target_features,
                feature_units=feature_units if st == "train" or unit_state is None else None,
                unit_state=unit_state,
                ingestion_plan=ingestion_plan,
            )
            if preprocessing and st == "train":
                scaler_state = summary["scaler_state"]
            if st == "train" and summary.get("task_state"):
                task_state = summary["task_state"]
            if st == "train" and summary.get("feature_semantics"):
                unit_state = summary["feature_semantics"]
            if (
                st == "train"
                and task in ("imputation", "classification", "forecasting")
                and summary.get("column_roles")
            ):
                window_size = summary["n_steps"]
                schema_mapping = summary["column_roles"]
            all_summaries.append(summary)
            logger.info(
                f"  {st}: {summary['n_samples']} samples → "
                f"{summary.get('n_windows', summary['n_samples'])} windows, "
                f"{summary['n_steps']} steps, {summary['n_features']} features"
            )

    else:
        # single-file mode — auto-detect set_type from filename if not specified
        if set_type is None:
            basename = os.path.basename(input_path).lower()
            if "train" in basename:
                set_type = "train"
            elif "val" in basename:
                set_type = "val"
            elif "test" in basename:
                set_type = "test"
            else:
                set_type = "train"
                logger.warning(
                    f"Could not auto-detect set_type from filename '{basename}'. "
                    f"Defaulting to 'train'. Use --set_type to specify explicitly."
                )

        logger.info(f"Preparing {set_type} set: {input_path} -> {output_path}")
        summary = prepare_with_pipeline(
            input_path,
            output_path,
            task,
            set_type,
            missing_rate,
            window_size,
            seed,
            logger,
            schema_mapping=schema_mapping,
            allow_irregular=allow_irregular,
            preprocessing=preprocessing,
            scaler_state=scaler_state,
            task_state=task_state,
            n_pred_steps=n_pred_steps,
            target_features=target_features,
            feature_units=feature_units,
            unit_state=unit_state,
            ingestion_plan=ingestion_plan,
        )
        all_summaries.append(summary)
    return all_summaries


def require_source_bridge():
    """Fail before training when the installed AI4TS bridge lacks source support."""
    import inspect

    try:
        import ai4ts
        from ai4ts.data_protocols.preparation.pipeline import prepare_for_pypots
        from ai4ts.data_protocols.preparation.registry import WindowRegistry

        required = {"schema_mapping", "row_indices", "allow_irregular", "split_info"}
        if not required.issubset(inspect.signature(prepare_for_pypots).parameters) or not hasattr(
            WindowRegistry, "validate_binding"
        ):
            raise ImportError(f"AI4TS at {ai4ts.__file__} lacks the version 2 source bridge")
    except ImportError as error:
        location = getattr(locals().get("ai4ts"), "__file__", "not importable")
        raise click.ClickException(
            f"AI4TS at {location}: {error}. Install the tested AI4TS development package before using this workflow."
        ) from error


def prepare_with_pipeline(
    input_path,
    output_path,
    task,
    set_type,
    missing_rate,
    window_size,
    seed,
    logger,
    schema_mapping=None,
    allow_irregular=False,
    row_indices=None,
    split_info=None,
    preprocessing=None,
    scaler_state=None,
    task_state=None,
    n_pred_steps=None,
    target_features=None,
    feature_units=None,
    unit_state=None,
    ingestion_plan=None,
):
    """Prepare using ai4ts pipeline with windowing and registry support."""
    import inspect

    import numpy as np

    try:
        from ai4ts.data_protocols.preparation.pipeline import prepare_for_pypots
    except ImportError as error:
        raise click.ClickException(
            f"The AI4TS pipeline is required for data prepare ({error}). Install it with python -m pip install ai4ts."
        ) from error

    if preprocessing or scaler_state is not None:
        if not {"preprocessing", "scaler_state"}.issubset(inspect.signature(prepare_for_pypots).parameters):
            raise click.ClickException("Installed AI4TS lacks standard-v1; install the matching Alpha build")
        kwargs_preprocessing = {"preprocessing": preprocessing, "scaler_state": scaler_state}
    else:
        kwargs_preprocessing = {}

    kwargs = dict(
        csv_path=input_path,
        task=task,
        window_size=window_size,
        missing_rate=missing_rate,
        set_type=set_type,
        seed=seed,
        **kwargs_preprocessing,
    )
    if feature_units is not None or unit_state is not None:
        if not {"feature_units", "unit_state"}.issubset(inspect.signature(prepare_for_pypots).parameters):
            raise click.ClickException("Installed AI4TS lacks source-bound units; install matching packages")
        kwargs.update(feature_units=feature_units, unit_state=unit_state)
    if (
        task in ("classification", "forecasting", "clustering", "anomaly_detection", "representation")
        or task_state is not None
        or n_pred_steps is not None
        or target_features is not None
    ):
        if not {"task_state", "n_pred_steps", "target_features"}.issubset(
            inspect.signature(prepare_for_pypots).parameters
        ):
            raise click.ClickException(
                "Installed AI4TS lacks the task-state bridge; install matching task workflow packages"
            )
        kwargs.update(task_state=task_state, n_pred_steps=n_pred_steps, target_features=target_features)
    source_options = {
        "schema_mapping": schema_mapping,
        "allow_irregular": allow_irregular,
        "row_indices": row_indices,
        "split_info": split_info,
    }
    if set(source_options).issubset(inspect.signature(prepare_for_pypots).parameters):
        kwargs.update(source_options)
    else:
        if schema_mapping is not None or allow_irregular or row_indices is not None or split_info is not None:
            require_source_bridge()
        if set_type == "full":
            kwargs["set_type"] = "train"  # Legacy bridges only keep natural gaps for the training role.
    if ingestion_plan is not None:
        if "ingestion_plan" not in inspect.signature(prepare_for_pypots).parameters:
            raise click.ClickException("Installed AI4TS lacks ingestion plans; install matching packages")
        kwargs["ingestion_plan"] = ingestion_plan
    source = read(input_path, split_role=set_type)
    result = prepare_for_pypots(**kwargs)

    X = result["X"]
    X_ori = result["X_ori"]
    registry = result["registry"]
    profile = result["profile"]
    verify_source(input_path, source, getattr(registry, "source_sha256", None))

    n_windows, n_steps, n_features = X.shape
    n_samples = len(registry.original_sample_ids)

    # Build H5 data dict
    data_dict = {"X": X, "X_ori": X_ori}
    for key in ("valid_mask", "indicating_mask", "X_pred", "X_pred_valid_mask", "anomaly_y"):
        if key in result:
            data_dict[key] = result[key]
    if "y" in result:
        data_dict["y"] = result["y"]

    # Save H5
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    save_h5(data_dict, output_path, split_role=set_type)
    if hasattr(registry, "prediction_binding"):
        with h5_writer(output_path) as handle:
            handle.attrs["pypots_binding"] = json.dumps(registry.prediction_binding())
            handle.attrs["split_role"] = set_type
            if ingestion_plan is not None:
                handle.attrs["ingestion_plan_sha256"] = ingestion_plan["sha256"]
                if ingestion_plan.get("execution_identity"):
                    handle.attrs["ingestion_execution_sha256"] = ingestion_plan["execution_identity"]["sha256"]
            for key, role in (("feature_semantics", "units"), ("task_state", "task_state"), ("scaler_state", "scaler")):
                if key in result:
                    handle.attrs[key] = json.dumps(result[key], allow_nan=False)
                    save_state(
                        result[key], os.path.splitext(output_path)[0] + f"_{role}.json", role, split_role=set_type
                    )

    # Save registry alongside the H5 file
    registry_path = os.path.splitext(output_path)[0] + "_registry.json"
    save_state(registry, registry_path, "registry", split_role=set_type)
    logger.info(f"  Registry saved: {registry_path}")

    valid = np.asarray(result.get("valid_mask", np.ones_like(X_ori, dtype=bool)), dtype=bool)
    natural_missing_rate = np.isnan(X_ori)[valid].mean()
    actual_missing_rate = np.isnan(X)[valid].mean()

    summary = {
        "n_samples": n_samples,
        "n_windows": n_windows,
        "n_steps": n_steps,
        "n_features": n_features,
        "strategy": registry.strategy,
        "natural_missing_rate": float(natural_missing_rate),
        "actual_missing_rate": float(actual_missing_rate),
        "has_labels": "y" in result,
        "n_classes": (
            len(result["task_state"]["classes"]) if task == "classification" else profile.schema_mapping.n_classes
        ),
        "set_type": set_type,
        "keys_saved": list(data_dict.keys()),
        "registry_path": registry_path,
        "column_roles": getattr(registry, "column_roles", None),
        **({"scaler_state": result["scaler_state"]} if "scaler_state" in result else {}),
        **({"task_state": result["task_state"]} if "task_state" in result else {}),
        **({"feature_semantics": result["feature_semantics"]} if "feature_semantics" in result else {}),
    }

    if (response := _active.get()) is not None:
        row = {key: summary[key] for key in ("n_samples", "n_windows", "n_steps", "n_features", "strategy")}
        row["split_role"] = set_type
        if getattr(registry, "feature_columns", None) is not None:
            row["feature_columns"] = registry.feature_columns
        for key in ("natural_missing_rate", "actual_missing_rate"):
            if valid.any() and np.isfinite(summary[key]):
                row[key] = summary[key]
        response.data.setdefault("splits", []).append(row)
    return summary


def save_bound_predictions(predictions, output_path, input_path):
    from ....data.saving import h5

    return h5.save_bound_predictions(predictions, output_path, input_path)


def validate_bound_predictions(prediction_path, input_path):
    from ....data.saving import h5

    return h5.validate_bound_predictions(prediction_path, input_path)
