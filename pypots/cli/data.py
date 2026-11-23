"""
CLI command for data management operations (prepare, reconstruct, convert, split, describe, load, list).
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os
import json

import click

@click.group(
    name="data",
    help="Data management: prepare, reconstruct, convert, split, describe, load, list",
)
def data():
    """Data management operations: prepare, reconstruct, convert, split, describe, load, list."""
    pass


@data.command(name="prepare", help="Convert CSV data to PyPOTS H5 format with proper data structure for model training")
@click.option(
    "--input",
    "input_path",
    default=None,
    type=click.Path(exists=True),
    help="Single input CSV file path (use with --output and --set_type)",
)
@click.option("--output", "output_path", default=None, type=str, help="Single output H5 file path (use with --input)")
@click.option(
    "--train", "train_path", default=None, type=click.Path(exists=True), help="Training CSV file path (batch mode)"
)
@click.option(
    "--val", "val_path", default=None, type=click.Path(exists=True), help="Validation CSV file path (batch mode)"
)
@click.option("--test", "test_path", default=None, type=click.Path(exists=True), help="Test CSV file path (batch mode)")
@click.option(
    "--output_dir", default=None, type=str, help="Output directory for batch mode (saves train.h5, val.h5, test.h5)"
)
@click.option(
    "--task",
    required=False,
    type=click.Choice(
        ["imputation", "classification", "forecasting", "clustering", "anomaly_detection", "representation"]
    ),
    help="Target task type (determines which keys to generate in H5)",
)
@click.option(
    "--set_type",
    default=None,
    type=click.Choice(["train", "val", "test", "full"]),
    help="Dataset split type (single-file mode). If not specified, auto-detected from filename.",
)
@click.option(
    "--missing_rate", default=0.1, type=float, help="Artificial missing rate for val/test sets (default: 0.1)"
)
@click.option(
    "--window_size", default=None, type=int, help="Fixed window size for sliding window (auto-determined if omitted)"
)
@click.option("--seed", default=2024, type=int, help="Random seed for reproducibility (default: 2024)")
@click.option("--schema_mapping", type=click.Path(exists=True), help="JSON file with confirmed AI4TS column roles")
@click.option(
    "--require_pipeline",
    is_flag=True,
    help="Require source-aware AI4TS support and a training CSV in batch mode.",
)
@click.option("--allow_irregular", is_flag=True, help="Explicitly analyze irregular observations by record index")
@click.option("--preprocessing", type=click.Choice(["standard-v1"]), default=None, help="Opt-in training-only scaling")
@click.option(
    "--scaler", type=click.Path(exists=True), help="Saved training scaler JSON for standardized val/test/full"
)
@click.option("--task_state", type=click.Path(exists=True), help="Saved classification/forecasting training state JSON")
@click.option("--n_pred_steps", type=click.IntRange(min=1), help="Forecast horizon after the historical window")
@click.option("--target_features", help="Comma-separated ordered forecasting feature subset")
@click.option(
    "--feature_units", type=click.Path(exists=True), help="JSON confirmed feature units or source declaration"
)
@click.option("--unit_state", type=click.Path(exists=True), help="Saved training units JSON for evaluation inputs")
@click.option("--plan", "ingestion_plan", type=click.Path(exists=True), help="Ready source-bound ingestion plan JSON")
def data_prepare(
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
    schema_mapping,
    require_pipeline,
    allow_irregular,
    preprocessing=None,
    scaler=None,
    task_state=None,
    n_pred_steps=None,
    target_features=None,
    feature_units=None,
    unit_state=None,
    ingestion_plan=None,
):
    """Prepare CSV data for PyPOTS model training.

    The AI4TS pipeline prepares 3D arrays from CSV. PyPOTS validates model
    references and writes model-ready HDF5 with X, X_ori, and task-specific keys.

    Handles variable-length samples via:
    - Classification tasks: pad to max length with NaN (no sliding window)
    - Other tasks: non-overlapping sliding window if samples are long or variable-length

    A window registry (JSON) is saved alongside each H5 file for reconstruction.

    Supports two modes:
      - Single-file: --input + --output + --set_type
      - Batch: --train/--val/--test + --output_dir (recommended)
    """
    from ..utils.logging import logger

    batch_mode = any([train_path, val_path, test_path])
    single_mode = input_path is not None

    if not batch_mode and not single_mode:
        raise click.UsageError("Either provide --input (single-file mode) or --train/--val/--test (batch mode).")

    if batch_mode and single_mode:
        raise click.UsageError("Cannot mix single-file mode (--input) with batch mode (--train/--val/--test).")

    if batch_mode and output_dir is None:
        raise click.UsageError("--output_dir is required for batch mode.")

    if single_mode and output_path is None:
        raise click.UsageError("--output is required for single-file mode.")

    if (
        require_pipeline
        or schema_mapping
        or allow_irregular
        or preprocessing
        or feature_units
        or unit_state
        or task in ("classification", "forecasting", "clustering", "anomaly_detection", "representation")
    ):
        _require_source_bridge()
    if task_state:
        with open(task_state) as stream:
            task_state = json.load(stream)
    if feature_units is not None:
        with open(feature_units) as stream:
            feature_units = json.load(stream)
    if unit_state is not None:
        with open(unit_state) as stream:
            unit_state = json.load(stream)
    if target_features is not None:
        target_features = [c.strip() for c in target_features.split(",")]
    scaler_state = None
    if scaler:
        from ai4ts.data_protocols.preprocessing import load_scaler

        scaler_state = load_scaler(scaler)
    if preprocessing and batch_mode and not train_path and scaler_state is None:
        raise click.UsageError("standard-v1 requires training input or --scaler")
    if schema_mapping:
        with open(schema_mapping) as stream:
            schema_mapping = json.load(stream)
    if require_pipeline and batch_mode and not train_path:
        raise click.UsageError("Source-aware batch preparation requires --train to fix feature/window configuration.")

    if ingestion_plan is not None:
        if batch_mode:
            raise click.UsageError("A source-bound plan uses one original --input and an explicit --set_type")
        with open(ingestion_plan) as stream:
            ingestion_plan = json.load(stream)
        try:
            from ai4ts.data_protocols.ingestion import validate_ingestion_plan

            validate_ingestion_plan(ingestion_plan, input_path)
            if ingestion_plan["version"] == 2:
                from ..model_profiles import check_model_context

                check_model_context(ingestion_plan["time_selection"])
        except ImportError as error:
            raise click.ClickException("Installed AI4TS lacks ingestion plans; install matching packages") from error
        if task is not None and task != ingestion_plan["request"]["task"]:
            raise click.UsageError("Plan/task override conflict")
        task = ingestion_plan["request"]["task"]
        preprocessing = preprocessing or "standard-v1"
    if task is None:
        raise click.UsageError("Provide --task or a ready --plan")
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
            summary = _prepare_with_pipeline(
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
        summary = _prepare_with_pipeline(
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

    # print summary
    print(f"\n{'=' * 65}")
    print(f"Data Preparation Complete — Task: {task}")
    print(f"{'=' * 65}")
    for s in all_summaries:
        print(f"\n  [{s['set_type'].upper()}]")
        print(f"    Samples:   {s['n_samples']}")
        n_windows = s.get("n_windows", s["n_samples"])
        if n_windows != s["n_samples"]:
            print(f"    Windows:   {n_windows} (from sliding window)")
        print(f"    Steps:     {s['n_steps']}")
        print(f"    Features:  {s['n_features']}")
        print(f"    Strategy:  {s.get('strategy', 'direct')}")
        print(f"    Natural missing rate:  {s['natural_missing_rate']:.2%}")
        print(f"    Actual missing rate:   {s['actual_missing_rate']:.2%}")
        if s["has_labels"]:
            print(f"    Labels:    yes ({s['n_classes']} classes)")
        print(f"    H5 keys:   {s['keys_saved']}")
        if s.get("registry_path"):
            print(f"    Registry:  {s['registry_path']}")

    if batch_mode:
        print(f"\n  Output directory: {output_dir}/")

    # print recommended next steps
    print(f"\n{'=' * 65}")
    print("Next steps:")
    if batch_mode:
        desc_target = os.path.join(output_dir, "train.h5")
    else:
        desc_target = output_path
    print(f"  1. Inspect: pypots-cli data describe --input {desc_target}")
    print(f"  2. Recommend: pypots-cli recommend --task {task} --data {desc_target}")
    print("  3. Train:   pypots-cli train --config <config.yaml>")
    print(f"{'=' * 65}\n")


def _require_source_bridge():
    """Fail before training when the installed AI4TS bridge lacks source support."""
    import inspect

    try:
        import ai4ts
        from ai4ts.data_protocols.pipeline import prepare_for_pypots
        from ai4ts.data_protocols.registry import WindowRegistry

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


def _prepare_with_pipeline(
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
        from ai4ts.data_protocols.pipeline import prepare_for_pypots
    except ImportError as error:
        raise click.ClickException("The AI4TS pipeline is required for data prepare.") from error

    if preprocessing or scaler_state is not None:
        if not {"preprocessing", "scaler_state"}.issubset(inspect.signature(prepare_for_pypots).parameters):
            raise click.ClickException("Installed AI4TS lacks standard-v1; install the matching Alpha build")
        kwargs_preprocessing = {"preprocessing": preprocessing, "scaler_state": scaler_state}
    else:
        kwargs_preprocessing = {}

    from ..data.saving.h5 import save_dict_into_h5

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
    source_options = dict(
        schema_mapping=schema_mapping,
        allow_irregular=allow_irregular,
        row_indices=row_indices,
        split_info=split_info,
    )
    if set(source_options).issubset(inspect.signature(prepare_for_pypots).parameters):
        kwargs.update(source_options)
    else:
        if schema_mapping is not None or allow_irregular or row_indices is not None or split_info is not None:
            _require_source_bridge()
        if set_type == "full":
            kwargs["set_type"] = "train"  # Legacy bridges only keep natural gaps for the training role.
    if ingestion_plan is not None:
        if "ingestion_plan" not in inspect.signature(prepare_for_pypots).parameters:
            raise click.ClickException("Installed AI4TS lacks ingestion plans; install matching packages")
        kwargs["ingestion_plan"] = ingestion_plan
    result = prepare_for_pypots(**kwargs)

    X = result["X"]
    X_ori = result["X_ori"]
    registry = result["registry"]
    profile = result["profile"]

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
    save_dict_into_h5(data_dict, output_path)
    if hasattr(registry, "prediction_binding"):
        import h5py

        with h5py.File(output_path, "a") as handle:
            handle.attrs["pypots_binding"] = json.dumps(registry.prediction_binding())
            handle.attrs["split_role"] = set_type
            if ingestion_plan is not None:
                handle.attrs["ingestion_plan_sha256"] = ingestion_plan["sha256"]
                if ingestion_plan.get("execution_identity"):
                    handle.attrs["ingestion_execution_sha256"] = ingestion_plan["execution_identity"]["sha256"]
            if "feature_semantics" in result:
                handle.attrs["feature_semantics"] = json.dumps(result["feature_semantics"], allow_nan=False)
                with open(os.path.splitext(output_path)[0] + "_units.json", "w") as stream:
                    json.dump(result["feature_semantics"], stream, indent=2, allow_nan=False)
            if "task_state" in result:
                handle.attrs["task_state"] = json.dumps(result["task_state"], allow_nan=False)
                with open(os.path.splitext(output_path)[0] + "_task_state.json", "w") as stream:
                    json.dump(result["task_state"], stream, indent=2, allow_nan=False)
            if "scaler_state" in result:
                from ai4ts.data_protocols.preprocessing import save_scaler

                handle.attrs["scaler_state"] = json.dumps(result["scaler_state"], allow_nan=False)
                save_scaler(result["scaler_state"], os.path.splitext(output_path)[0] + "_scaler.json")

    # Save registry alongside the H5 file
    registry_path = os.path.splitext(output_path)[0] + "_registry.json"
    registry.to_json(registry_path)
    logger.info(f"  Registry saved: {registry_path}")

    valid = np.asarray(result.get("valid_mask", np.ones_like(X_ori, dtype=bool)), dtype=bool)
    natural_missing_rate = np.isnan(X_ori)[valid].mean()
    actual_missing_rate = np.isnan(X)[valid].mean()

    return {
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


def _save_bound_predictions(predictions, output_path, input_path):
    """Save predictions with the source, split registry and exact input binding."""
    import h5py
    from ..data.saving.h5 import save_dict_into_h5
    from .evaluate import load_imputation_ground_truth

    load_imputation_ground_truth(input_path)

    if os.path.abspath(output_path) == os.path.abspath(input_path) or (
        os.path.exists(output_path) and os.path.samefile(output_path, input_path)
    ):
        raise ValueError("Prediction output must not overwrite its input dataset")

    save_dict_into_h5(predictions, str(output_path))
    with h5py.File(input_path, "r") as source, h5py.File(output_path, "a") as target:
        if "pypots_binding" in source.attrs:
            target.attrs["pypots_binding"] = source.attrs["pypots_binding"]
            target.attrs["split_role"] = source.attrs["split_role"]
        if "scaler_state" in source.attrs:
            target.attrs["scaler_state"] = source.attrs["scaler_state"]
        if "task_state" in source.attrs:
            target.attrs["task_state"] = source.attrs["task_state"]
        if "feature_semantics" in source.attrs:
            target.attrs["feature_semantics"] = source.attrs["feature_semantics"]
    with h5py.File(output_path, "a") as target:
        target.attrs["input_sha256"] = _file_sha256(input_path)


def _file_sha256(path):
    """Hash a local input for prediction provenance."""
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_bound_predictions(prediction_path, input_path):
    """Reject bound predictions evaluated against different source/split data."""
    import h5py
    from .evaluate import load_imputation_ground_truth

    load_imputation_ground_truth(input_path)
    load_imputation_ground_truth(prediction_path)

    with h5py.File(prediction_path) as predicted, h5py.File(input_path) as inputs:
        if "input_sha256" in predicted.attrs and predicted.attrs["input_sha256"] != _file_sha256(input_path):
            raise ValueError("Prediction input fingerprint mismatch")
        if "pypots_binding" in predicted.attrs and predicted.attrs["pypots_binding"] != inputs.attrs.get(
            "pypots_binding"
        ):
            raise ValueError("Prediction/source/registry binding mismatch")


@data.command(
    name="reconstruct",
    help="Reassemble prediction windows or restore an imputation CSV with --source_csv.",
)
@click.option(
    "--predictions",
    required=True,
    type=click.Path(exists=True),
    help="Predictions H5 with a task output key (e.g. imputation) or legacy X",
)
@click.option(
    "--registry",
    "registry_path",
    required=True,
    type=click.Path(exists=True),
    help="Path to window registry JSON file (generated by 'data prepare')",
)
@click.option("--output", "output_path", required=True, type=str, help="Output CSV file path for reconstructed data")
@click.option("--key", default=None, type=str, help="Prediction key (default: declared task key, then legacy X)")
@click.option(
    "--source_csv",
    type=click.Path(exists=True),
    help="Original CSV for bound imputation export. Without it, write generic feature columns.",
)
def data_reconstruct(predictions, registry_path, output_path, key, source_csv):
    """Use the window registry to reassemble prediction arrays.

    With --source_csv, verify the source binding and fill natural gaps in the
    original CSV. Otherwise, reassemble arrays into generic feature columns.
    """
    import pandas as pd

    from ..utils.logging import logger

    try:
        from ai4ts.data_protocols.registry import WindowRegistry
        from ai4ts.data_protocols.pipeline import reconstruct_from_predictions
    except ImportError:
        raise click.ClickException(
            "The 'ai4ts' package is required for data reconstruction. Install it with: pip install ai4ts"
        )

    from ..data.saving.h5 import load_dict_from_h5

    logger.info(f"Loading predictions from: {predictions}")
    loaded = load_dict_from_h5(predictions)
    registry = WindowRegistry.from_json(registry_path)
    if os.path.lexists(output_path):
        raise click.ClickException("Output already exists; choose a new file to preserve source and previous results.")
    if key is None:
        if registry.task_type in loaded:
            key = registry.task_type
        elif "X" in loaded:
            key = "X"
        else:
            candidates = [k for k in loaded if k in ("imputation", "forecasting")]
            if len(candidates) != 1:
                raise click.ClickException("Cannot uniquely determine prediction key; specify --key.")
            key = candidates[0]
    if key not in loaded:
        raise click.ClickException(f"Key '{key}' not found in {predictions}. Available keys: {list(loaded.keys())}")
    pred_array = loaded[key]
    logger.info(f"Predictions shape: {pred_array.shape}")

    logger.info(f"Loading registry from: {registry_path}")
    logger.info(f"Registry: {registry.n_windows} windows, strategy={registry.strategy}")

    if source_csv:
        _require_source_bridge()
        import h5py
        import tempfile
        from ai4ts.data_protocols.pipeline import reconstruct_semantic_csv
        from .evaluate import load_imputation_ground_truth

        load_imputation_ground_truth(predictions)
        with h5py.File(predictions) as handle:
            binding = json.loads(handle.attrs.get("pypots_binding", "{}"))
            scaler_state = json.loads(handle.attrs["scaler_state"]) if "scaler_state" in handle.attrs else None
        try:
            options = {"scaler_state": scaler_state} if scaler_state is not None else {}
            output_df = reconstruct_semantic_csv(pred_array, registry, source_csv, binding, **options)
        except ValueError as error:
            raise click.ClickException(str(error)) from error
        parent = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(parent, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=parent, delete=False) as stream:
                temporary = stream.name
                output_df.to_csv(stream, index=False)
            os.link(temporary, output_path)
        finally:
            if temporary:
                os.unlink(temporary)
        logger.info(f"Semantic imputation CSV saved: {output_path}")
        return
    logger.warning(
        "Array reconstruction only: original CSV columns/timestamps are not restored. "
        "Use --source_csv for semantic export."
    )

    # Reconstruct
    reconstructed = reconstruct_from_predictions(pred_array, registry)
    logger.info(f"Reconstructed {len(reconstructed)} samples")

    # Convert to CSV with SAMPLE_ID
    frames = []
    for sample_id in sorted(reconstructed.keys()):
        arr = reconstructed[sample_id]
        n_features = arr.shape[1]
        feature_names = [f"feat_{i}" for i in range(n_features)]
        sample_df = pd.DataFrame(arr, columns=feature_names)
        sample_df.insert(0, "SAMPLE_ID", sample_id)
        frames.append(sample_df)

    output_df = pd.concat(frames, ignore_index=True)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    output_df.to_csv(output_path, index=False)

    print(f"\n{'=' * 65}")
    print("Reconstruction Complete")
    print(f"{'=' * 65}")
    print(f"  Samples:    {len(reconstructed)}")
    total_steps = sum(arr.shape[0] for arr in reconstructed.values())
    print(f"  Total rows: {total_steps}")
    print(f"  Features:   {n_features}")
    print(f"  Output:     {output_path}")
    print(f"{'=' * 65}\n")


@data.command(name="convert", help="Pack arrays into H5 or convert legacy PKL files")
@click.option("--input", "input_path", required=True, type=click.Path(exists=True), help="Input file path")
@click.option("--output", "output_path", required=True, type=str, help="Output file path")
def data_convert(input_path, output_path):
    """Pack CSV, NPY, NPZ or PKL into H5 and support legacy PKL conversions."""
    import numpy as np

    from ..utils.logging import logger

    input_ext = os.path.splitext(input_path)[1].lower()
    output_ext = os.path.splitext(output_path)[1].lower()

    if output_ext == ".npy" and input_ext != ".pkl":
        if input_ext == ".csv":
            raise click.UsageError("Use ai4ts-cli data convert INPUT --mode table --output OUTPUT.")
        if input_ext == ".npz":
            raise click.UsageError("Use ai4ts-cli data convert INPUT --key KEY --output OUTPUT.")
        if input_ext == ".npy":
            raise click.UsageError("Use a file copy for NPY to NPY.")

    logger.info(f"Converting {input_path} ({input_ext}) -> {output_path} ({output_ext})")

    # load input data
    if input_ext == ".csv":
        import pandas as pd

        df = pd.read_csv(input_path)
        data = {"X": df.values}
        logger.info(f"Loaded CSV with shape {df.shape}")
    elif input_ext == ".npy":
        data = {"X": np.load(input_path)}
        logger.info(f"Loaded NumPy array with shape {data['X'].shape}")
    elif input_ext == ".npz":
        data = dict(np.load(input_path))
        logger.info(f"Loaded NumPy archive with keys: {list(data.keys())}")
    elif input_ext == ".pkl":
        from ..data.saving.pickle import pickle_load

        data = pickle_load(input_path)
        if not isinstance(data, dict):
            data = {"X": data}
        logger.info(f"Loaded Pickle data with keys: {list(data.keys())}")
    else:
        raise ValueError(f"Unsupported input format: {input_ext}. Supported: .csv, .npy, .npz, .pkl")

    # save output data
    if output_ext == ".h5":
        from ..data.saving.h5 import save_dict_into_h5

        save_dict_into_h5(data, output_path)
    elif output_ext == ".npy":
        np.save(output_path, data["X"])
    elif output_ext == ".pkl":
        from ..data.saving.pickle import pickle_dump

        pickle_dump(data, output_path)
    else:
        raise ValueError(f"Unsupported output format: {output_ext}. Use .h5 or .pkl, or .npy with PKL input.")

    logger.info(f"Successfully converted and saved to {output_path}")


@data.command(name="split", help="Randomly split unbound H5 samples into train/val/test sets")
@click.option("--input", "input_path", required=True, type=click.Path(exists=True), help="Input H5 file path")
@click.option("--output_dir", required=True, type=str, help="Output directory for saving splits")
@click.option("--train_ratio", default=0.7, type=float, help="Training set ratio (default: 0.7)")
@click.option("--val_ratio", default=0.1, type=float, help="Validation set ratio (default: 0.1)")
@click.option("--test_ratio", default=0.2, type=float, help="Test set ratio (default: 0.2)")
@click.option("--seed", default=2024, type=int, help="Random seed for reproducible splitting (default: 2024)")
def data_split(input_path, output_dir, train_ratio, val_ratio, test_ratio, seed):
    """Shuffle existing H5 samples along X's first axis."""
    import h5py
    import numpy as np

    from ..data.saving.h5 import load_dict_from_h5, save_dict_into_h5
    from ..utils.logging import logger

    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise click.BadParameter(
            f"Train/val/test ratios must sum to 1.0, but got {ratio_sum:.6f} "
            f"({train_ratio} + {val_ratio} + {test_ratio})."
        )

    binding_attrs = {"pypots_binding", "ingestion_plan_sha256", "ingestion_execution_sha256", "input_sha256"}
    with h5py.File(input_path, "r") as handle:
        if binding_attrs.intersection(handle.attrs):
            raise click.UsageError(
                "Cannot randomly split a source-bound H5 file. "
                "Use ai4ts-cli data plan on the original CSV to define the split."
            )

    logger.info(
        f"Splitting {input_path} with ratios train={train_ratio}, val={val_ratio}, test={test_ratio}, seed={seed}"
    )

    loaded = load_dict_from_h5(input_path)

    # determine number of samples from the "X" key
    if "X" not in loaded:
        raise ValueError("The input H5 file must contain an 'X' key to determine the number of samples.")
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
    save_dict_into_h5(train_data, os.path.join(output_dir, "train.h5"))
    save_dict_into_h5(val_data, os.path.join(output_dir, "val.h5"))
    save_dict_into_h5(test_data, os.path.join(output_dir, "test.h5"))

    logger.info(f"Successfully saved splits to {output_dir}/{{train,val,test}}.h5")


@data.command(name="describe", help="Inspect and describe H5 dataset statistics")
@click.option("--input", "input_path", required=True, type=click.Path(exists=True), help="Input H5 file path")
@click.option(
    "--json", "json_output", is_flag=True, default=False, help="Output in JSON format (for machine consumption)"
)
def data_describe(input_path, json_output):
    """Inspect and describe model datasets stored as H5."""
    from ..utils.logging import logger

    input_ext = os.path.splitext(input_path)[1].lower()
    if input_ext == ".csv":
        raise click.BadParameter("For CSV files, use ai4ts-cli data profile --input CSV.")
    if input_ext not in (".h5", ".hdf5"):
        raise click.BadParameter(f"Unsupported file format '{input_ext}'. Supported: .h5, .hdf5")
    _describe_h5(input_path, json_output, logger)


def _describe_h5(input_path, json_output, logger):
    """Describe an H5 file."""
    import json as json_mod

    import numpy as np

    from ..data.saving.h5 import load_dict_from_h5

    logger.info(f"Describing H5 dataset: {input_path}")

    loaded = load_dict_from_h5(input_path)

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
                info["min"] = float(np.nanmin(value))
                info["max"] = float(np.nanmax(value))
                info["mean"] = float(np.nanmean(value))
                info["std"] = float(np.nanstd(value))

            if key == "X":
                n_samples = value.shape[0]
                if value.ndim >= 3:
                    seq_length = value.shape[1]
                    n_features = value.shape[2]
                elif value.ndim == 2:
                    n_features = value.shape[1]

            keys_info[key] = info
        else:
            keys_info[key] = {"type": type(value).__name__, "value": str(value)}

    result = {
        "file": input_path,
        "format": "h5",
        "n_keys": len(loaded),
        "keys": keys_info,
        "n_samples": n_samples,
        "n_steps": seq_length,
        "n_features": n_features,
    }

    if json_output:
        print(json_mod.dumps(result, indent=2))
    else:
        print(f"\n{'=' * 60}")
        print(f"Dataset: {input_path}")
        print(f"{'=' * 60}")
        print(f"Number of keys: {len(loaded)}")
        print(f"{'-' * 60}")

        for key, value in loaded.items():
            if isinstance(value, np.ndarray):
                print(f"\n  Key: '{key}'")
                print(f"    dtype: {value.dtype}")
                print(f"    shape: {value.shape}")

                if np.issubdtype(value.dtype, np.number):
                    total_elements = value.size
                    nan_count = np.isnan(value).sum() if np.issubdtype(value.dtype, np.floating) else 0
                    missing_rate = nan_count / total_elements if total_elements > 0 else 0.0

                    print(f"    min: {np.nanmin(value):.6g}")
                    print(f"    max: {np.nanmax(value):.6g}")
                    print(f"    mean: {np.nanmean(value):.6g}")
                    print(f"    std: {np.nanstd(value):.6g}")
                    print(f"    missing rate: {missing_rate:.4%} ({nan_count}/{total_elements})")
            else:
                print(f"\n  Key: '{key}'")
                print(f"    type: {type(value).__name__}")
                print(f"    value: {value}")

        print(f"\n{'-' * 60}")
        print("Summary:")
        if n_samples is not None:
            print(f"  Total samples: {n_samples}")
        if seq_length is not None:
            print(f"  Sequence length: {seq_length}")
        if n_features is not None:
            print(f"  Number of features: {n_features}")
        print(f"{'=' * 60}\n")


_BENCHMARK_PROCESSORS = {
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


def _benchmark_processor(dataset, processors):
    name = "preprocess_ucr_uea_datasets" if dataset.startswith("ucr_uea_") else _BENCHMARK_PROCESSORS.get(dataset)
    return getattr(processors, name, None) if name else None


@data.command(name="list", help="List benchmark datasets and indicate which have a PyPOTS H5 loader")
def data_list():
    """Show the TSDB catalog and PyPOTS H5 loader availability."""
    import tsdb
    from benchpots import datasets as processors

    click.echo("Benchmark datasets")
    for dataset in sorted(set(tsdb.list()) | _BENCHMARK_PROCESSORS.keys()):
        availability = "H5 loader" if callable(_benchmark_processor(dataset, processors)) else "catalog only"
        click.echo(f"  {dataset} [{availability}]")
    click.echo("Use 'pypots-cli data load --dataset NAME --output_dir DIR' for entries marked H5 loader.")


@data.command(name="load", help="Load a benchmark dataset and save as train/val/test H5 files")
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
    import numpy as np

    from ..utils.logging import logger

    try:
        import benchpots.datasets as bpd
    except ImportError:
        raise ImportError(
            "The 'benchpots' package is required for loading benchmark datasets. Install it with: pip install benchpots"
        )

    dataset_name = dataset
    if preprocessing:
        if dataset != "beijing_air_quality" or pattern != "point" or not 0 <= rate < 1:
            raise click.UsageError("standard-v1 benchmark supports Beijing imputation with point masking only")
        if os.path.lexists(output_dir):
            raise click.UsageError("Standard benchmark output already exists; choose a new directory")
        n_steps = n_steps or 24
    logger.info(f"Loading benchmark dataset: {dataset_name}")

    preprocess_func = _benchmark_processor(dataset_name, bpd)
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
        from ai4ts.data_protocols.preprocessing import scaler_state, state_sha256, training_sha256
        from importlib.metadata import version

        rng_state = np.random.get_state()
        try:
            np.random.seed(seed)
            result = preprocess_func(**kwargs)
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
        state = scaler_state(scaler, features, training_sha256(training, features))
        reference["scaler_sha256"] = state_sha256(state)
        reference["prepared_source_sha256"] = training_sha256(
            np.concatenate([result.get(f"{role}_X_ori", result[f"{role}_X"]) for role in ("train", "val", "test")]),
            features,
        )
    else:
        result = preprocess_func(**kwargs)

    # save as H5 files
    from ..data.saving.h5 import save_dict_into_h5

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
        from ai4ts.data_protocols.preprocessing import save_scaler
        import h5py

        save_scaler(state, os.path.join(output_dir, "scaler.json"))
        with open(os.path.join(output_dir, "benchmark.json"), "w") as stream:
            json.dump(reference, stream, indent=2, allow_nan=False)
        for role, split_data in (("train", train_data), ("val", val_data), ("test", test_data)):
            split_data.setdefault("X_ori", split_data["X"].copy())
            split_data["valid_mask"] = np.ones_like(split_data["X"], dtype=bool)
            split_data["indicating_mask"] = np.isfinite(split_data["X_ori"]) & np.isnan(split_data["X"])

    # save splits
    if train_data:
        save_dict_into_h5(train_data, os.path.join(output_dir, "train.h5"))
        logger.info(f"Saved training set with keys: {list(train_data.keys())}")
    if val_data:
        save_dict_into_h5(val_data, os.path.join(output_dir, "val.h5"))
        logger.info(f"Saved validation set with keys: {list(val_data.keys())}")
    if test_data:
        save_dict_into_h5(test_data, os.path.join(output_dir, "test.h5"))
        logger.info(f"Saved test set with keys: {list(test_data.keys())}")
    if preprocessing:
        for role in ("train", "val", "test"):
            with h5py.File(os.path.join(output_dir, role + ".h5"), "a") as handle:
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

    # print dataset summary
    print(f"\n{'=' * 60}")
    print(f"Benchmark Dataset: {dataset_name}")
    print(f"{'=' * 60}")
    if metadata:
        for k, v in metadata.items():
            print(f"  {k}: {v}")
    if train_data and "X" in train_data:
        print(f"  Train samples: {train_data['X'].shape[0]}")
    if val_data and "X" in val_data:
        print(f"  Val samples: {val_data['X'].shape[0]}")
    if test_data and "X" in test_data:
        print(f"  Test samples: {test_data['X'].shape[0]}")
    print(f"\n  Saved to: {output_dir}/")
    print("    train.h5  val.h5  test.h5")
    print(f"{'=' * 60}\n")
