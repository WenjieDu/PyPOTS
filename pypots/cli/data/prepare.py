"""Prepare model-ready datasets from CSV."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os
import shlex
from contextlib import contextmanager
from pathlib import Path

import click

from pypots.utils.refusals import refusal

from ..agent_contract import publish
from ..backtest.payloads import path as public_path
from ..base import safe_print
from ..data_payloads import check_scaler, invalid, read
from ..workflows.data_operations.preparation import prepare_files, require_source_bridge


@contextmanager
def _supplied(field):
    try:
        yield
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError) as error:
        if getattr(error, "category", None):
            name = (getattr(error, "details", None) or {}).get("field", field)
            raise click.ClickException(f"Invalid {field} ({name}): {error}") from error
        invalid(field, message=f"Invalid {field}: {error}")


def _declaration(path, role):
    """Decode a supplied JSON declaration; AI4TS types bad JSON, a non-object root and non-finite values."""
    from ai4ts.data_protocols.temporal.sources import declaration

    # declaration() refuses a link itself, so pass the file that the named path resolves to.
    read(path, role)
    with _supplied(role):
        return declaration(Path(path).resolve())


def _refuse_saved_results(*paths):
    """Refuse every saved result among the inputs before any output exists: its arrays need a plan bound to it."""
    try:
        from ai4ts.derived_sources import refuse_saved_result
    except ImportError:
        return  # an AI4TS without result detection reads every input as raw data, as before
    for path in paths:
        if path is None:
            continue
        try:
            refuse_saved_result(path, "prepare_plan")
        except (OSError, ValueError) as error:
            if getattr(error, "reason", None) is None:
                raise
            # The AI4TS refusal stays the cause; human mode prints it and its fix without a traceback.
            fix = getattr(error, "fix", None)
            clicked = click.ClickException(f"{str(error).rstrip('. ')}. {fix}" if fix else str(error))
            clicked.diagnostic_message = str(error)
            raise clicked from error


@click.command(
    name="prepare", help="Convert CSV data to PyPOTS H5 format with proper data structure for model training"
)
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
    from ...utils.logging import logger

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
        require_source_bridge()
    if task_state:
        task_state = _declaration(task_state, "task_state")
        if "version" in task_state and type(task_state["version"]) is not int:
            invalid("task_state.version")
        if task_state.get("scaler_state") is not None:
            check_scaler(task_state["scaler_state"])
    if feature_units is not None:
        feature_units = _declaration(feature_units, "units")
    if unit_state is not None:
        unit_state = _declaration(unit_state, "units")
    if target_features is not None:
        target_features = [c.strip() for c in target_features.split(",")]
    scaler_state = None
    if scaler:
        from ai4ts.data_protocols.preparation.scaling import load_scaler

        read(scaler, "scaler")
        with _supplied("scaler"):
            scaler_state = load_scaler(scaler)
        check_scaler(scaler_state)
    if preprocessing and batch_mode and not train_path and scaler_state is None:
        raise click.UsageError("standard-v1 requires training input or --scaler")
    if schema_mapping:
        schema_mapping = _declaration(schema_mapping, "schema_mapping")
    if require_pipeline and batch_mode and not train_path:
        raise click.UsageError("Source-aware batch preparation requires --train to fix feature/window configuration.")

    if ingestion_plan is not None:
        if batch_mode:
            raise refusal(
                click.UsageError("A source-bound plan uses one original --input and an explicit --set_type"),
                "PLAN_INPUT_MISMATCH",
                variant="syntax",
                message="Batch input cannot be used with a source-bound plan.",
                details={"options": ["--plan", "--train/--val/--test"], "options_total": 2},
            )
        try:
            from ai4ts.data_protocols.preparation.ingestion_plans import validate_ingestion_plan
            from ai4ts.data_protocols.preparation.plan_files import read_ingestion_plan

            # A plan has its own reader: AI4TS writes indented plans that can exceed the generic declaration size cap.
            read(ingestion_plan, "plan")
            with _supplied("plan"):
                ingestion_plan = read_ingestion_plan(Path(ingestion_plan))
                validate_ingestion_plan(ingestion_plan, input_path)
        except ImportError as error:
            raise click.ClickException("Installed AI4TS lacks ingestion plans; install matching packages") from error
        if task is not None and task != ingestion_plan["request"]["task"]:
            raise refusal(
                click.UsageError(
                    f"Plan/task override conflict. Drop --task or set --task {ingestion_plan['request']['task']}."
                ),
                "PLAN_OVERRIDE_MISMATCH",
                variant="inherit",
                details={"field": "task", "option": "--task"},
            )
        task = ingestion_plan["request"]["task"]
        preprocessing = preprocessing or "standard-v1"
    if task is None:
        raise click.UsageError("Provide --task or a ready --plan")

    if click.get_current_context().get_parameter_source("missing_rate") == click.core.ParameterSource.COMMANDLINE:
        from ai4ts.data_protocols.preparation.source_splits import split_option_problem

        if split_option_problem(set_type or "train", missing_rate):
            raise refusal(
                click.UsageError("Invalid split role or artificial missing rate"),
                "SPLIT_OPTIONS_INVALID",
                variant="rerun",
                details={"option": "--missing_rate", "minimum": 0, "maximum": 1},
            )

    if ingestion_plan is None:
        _refuse_saved_results(input_path, train_path, val_path, test_path)
    publish({"task": task, **({"output_dir": public_path(output_dir)} if batch_mode else {})})
    with _supplied("input"):
        all_summaries = prepare_files(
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
        )

    safe_print(f"Data preparation complete — {task}")
    for s in all_summaries:
        n_windows = s.get("n_windows", s["n_samples"])
        safe_print(
            f"[{s['set_type'].upper()}] {s['n_samples']} samples, {n_windows} windows, "
            f"{s['n_steps']} steps × {s['n_features']} features, {s.get('strategy', 'direct')}"
        )
        labels = f", {s['n_classes']} classes" if s["has_labels"] else ""
        safe_print(f"  Missing: {s['natural_missing_rate']:.2%} natural, {s['actual_missing_rate']:.2%} actual{labels}")
        if s.get("registry_path"):
            safe_print(f"  Registry: {s['registry_path']}")

    if batch_mode:
        safe_print(f"\n  Output directory: {output_dir}/")

    role = all_summaries[0]["set_type"]
    desc_target = shlex.quote(os.path.join(output_dir, f"{role}.h5") if batch_mode else output_path)
    safe_print(f"  pypots-cli data describe --input {desc_target}")
    if role == "train":
        safe_print(f"  pypots-cli recommend --task {task} --data {desc_target}")
