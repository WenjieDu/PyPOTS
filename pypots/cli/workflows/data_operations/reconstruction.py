"""Reconstruct prediction windows and optionally restore a bound source CSV."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import os

import click

from pypots.utils.refusals import refusal

from .preparation import require_source_bridge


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

    from ....data.saving.h5 import load_dict_from_h5

    logger.info(f"Loading predictions from: {predictions}")
    loaded = load_dict_from_h5(predictions)
    registry = WindowRegistry.from_json(registry_path)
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
    logger.info(f"Predictions shape: {pred_array.shape}")

    logger.info(f"Loading registry from: {registry_path}")
    logger.info(f"Registry: {registry.n_windows} windows, strategy={registry.strategy}")

    if source_csv:
        require_source_bridge()
        import tempfile

        import h5py
        from ai4ts.data_protocols.preparation.reconstruction import reconstruct_semantic_csv

        from ..evaluation.ground_truth import load_imputation_ground_truth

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

    return reconstructed, n_features
