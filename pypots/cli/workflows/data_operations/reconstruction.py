"""Reconstruct prediction windows and optionally restore a bound source CSV."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import os
import secrets
import shutil

import click

from pypots.utils.refusals import refusal

from ...agent_contract import publish
from ...data_payloads import check_scaler, invalid, load_h5, read, verify_source, writer
from .preparation import require_source_bridge


def _registry(cls, file):
    try:
        registry = cls.from_json(file)
    except (ValueError, TypeError, AttributeError, KeyError) as error:
        if getattr(error, "reason", None):
            field = error.details.get("check", "structure")
            raise click.ClickException(f"Invalid registry {field}: {error}") from error
        invalid("registry", message=f"Invalid registry: {error}")
    for name in ("format_version", "source_row_count", "n_pred_steps", "window_stride"):
        value = getattr(registry, name)
        if type(value) is not int or value < 0:
            invalid("registry." + name)
    for name in (
        "task_type",
        "strategy",
        "source_sha256",
        "ordering",
        "window_phase",
        "scaler_sha256",
        "task_state_sha256",
    ):
        if not isinstance(getattr(registry, name), str):
            invalid("registry." + name)
    for name in ("feature_columns", "target_features", "columns"):
        values = getattr(registry, name)
        if len(set(values)) != len(values):
            invalid("registry." + name)
    if not isinstance(registry.split_info, dict):
        invalid("registry.split_info")
    return registry


def reconstruct_data(predictions, registry_path, output_path, key, source_csv):
    """Export a source-bound or generic reconstruction."""
    import pandas as pd

    from ....utils.logging import logger

    try:
        from ai4ts.data_protocols.preparation.reconstruction import reconstruct_from_predictions
        from ai4ts.data_protocols.preparation.registry import WindowRegistry
    except ImportError:
        raise click.ClickException(
            "The 'ai4ts' package is required for data reconstruction. Install it with: pip install ai4ts"
        )

    import numpy as np

    logger.info(f"Loading predictions from: {predictions}")
    loaded = load_h5(predictions)
    read(registry_path, "registry")
    registry = _registry(WindowRegistry, registry_path)
    if os.path.lexists(output_path):
        raise refusal(
            click.ClickException(
                f"{output_path} already exists. Set --output to a new file to preserve existing data."
            ),
            "OUTPUT_OCCUPIED",
            variant="rerun",
            message="The requested reconstruction output file already exists.",
        )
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
        raise click.ClickException(f"Key '{key}' not found in {predictions}. Set --key to one of {list(loaded)}.")
    pred_array = loaded[key]
    if not isinstance(pred_array, np.ndarray) or pred_array.shape != (
        registry.n_windows,
        registry.window_size,
        registry.n_features,
    ):
        invalid(key, "rank")
    if pred_array.dtype.kind not in "iuf":
        invalid(key, "dtype")
    publish({"mode": "source_csv" if source_csv else "array", "key": key})
    logger.info(f"Predictions shape: {pred_array.shape}")

    logger.info(f"Loading registry from: {registry_path}")
    logger.info(f"Registry: {registry.n_windows} windows, strategy={registry.strategy}")

    if source_csv:
        require_source_bridge()

        import h5py
        from ai4ts.data_protocols.preparation.reconstruction import reconstruct_semantic_csv

        from ..evaluation.ground_truth import load_imputation_ground_truth

        read_source = read(source_csv)
        try:
            with h5py.File(predictions) as handle:
                field = "pypots_binding"
                binding = json.loads(handle.attrs.get(field, "{}"))
                if not isinstance(binding, dict):
                    invalid(field)
                field = "scaler_state"
                scaler_state = None
                if field in handle.attrs:
                    scaler_state = json.loads(handle.attrs[field])
                    check_scaler(scaler_state)
        except (ValueError, TypeError):
            invalid(field)
        try:
            load_imputation_ground_truth(predictions)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            field = (getattr(error, "details", None) or {}).get("field", "pypots_binding")
            raise click.ClickException(f"Invalid {field} binding: {error}") from error
        try:
            options = {"scaler_state": scaler_state} if scaler_state is not None else {}
            output_df = reconstruct_semantic_csv(pred_array, registry, source_csv, binding, **options)
        except ValueError as error:
            raise click.ClickException(str(error)) from error
        verify_source(source_csv, read_source, registry.source_sha256)
        parent = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(parent, exist_ok=True)
        # Not `tempfile`, which would make the table readable for its owner only.
        temporary = os.path.join(parent, f".pypots-{secrets.token_hex(8)}")
        try:
            with open(temporary, "x", encoding="utf-8", newline="") as stream:
                output_df.to_csv(stream, index=False)
            try:
                os.link(temporary, output_path)
            except FileExistsError:
                raise
            except OSError:  # A file system without hard links, such as exFAT.
                with open(temporary, "rb") as source, open(output_path, "xb") as target:
                    try:
                        shutil.copyfileobj(source, target)
                    except BaseException:
                        target.close()
                        os.unlink(output_path)
                        raise
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        with writer(open(output_path, "rb"), output_path):
            pass  # Recorded once it is published: Windows does not remove an open file.
        logger.info(f"Semantic imputation CSV saved: {output_path}")
        return
    logger.warning(
        "Array reconstruction only: original CSV columns/timestamps are not restored. "
        "Use --source_csv for semantic export."
    )

    # Reconstruct
    try:
        reconstructed = reconstruct_from_predictions(pred_array, registry)
    except ValueError as error:
        raise click.ClickException(f"Invalid registry or predictions: {error}") from error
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
    from pandas.io.common import infer_compression

    with writer(open(output_path, "wb"), output_path) as stream:
        output_df.to_csv(stream, index=False, compression=infer_compression(output_path, "infer"))

    return reconstructed, n_features
