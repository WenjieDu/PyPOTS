"""
Data saving utilities with HDF5.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import os
from datetime import datetime
from pathlib import Path

import h5py

from pypots.utils.refusals import refusal

from ...utils.file import create_dir_if_not_exist, extract_parent_dir
from ...utils.logging import logger


def save_dict_into_h5(
    data_dict: dict,
    saving_path: str,
    file_name: str | None = None,
) -> None:
    """Save the given data (in a dictionary) into the given h5 file.

    Parameters
    ----------
    data_dict : dict,
        The data to be saved, should be a Python dictionary.

    saving_path : str,
        If `file_name` is not given, the given path should be a path to a file with ".h5" suffix.
        If `file_name` is given, the given path should be a path to a directory.
        If parent directories don't exist, they will be created.

    file_name : str, optional (default=None)
        The name of the H5 file to be saved and should be with ".h5" suffix.
        It's optional. If not set, `saving_path` should be a path to a file with ".h5" suffix.

    """

    def save_set(handle, name, data):
        if isinstance(data, dict):
            single_set_handle = handle.create_group(name)
            for key, value in data.items():
                save_set(single_set_handle, key, value)
        else:
            handle.create_dataset(name, data=data)

    # check typing
    assert isinstance(data_dict, dict), f"`data_dict` should be a Python dictionary, but got {type(data_dict)}"
    assert isinstance(saving_path, str), f"`saving_path` should be a string, but got {type(saving_path)}"

    if file_name is None:  # if file_name is not given
        # check suffix
        if not saving_path.endswith(".h5") or saving_path.endswith(".hdf5"):
            logger.warning(
                f"‼️ `saving_path` should end with '.h5' or '.hdf5', but got {saving_path} ."
                f"PyPOTS will automatically append '.h5' to the given `saving_path`."
            )
    else:  # if file_name is given
        # check typing
        assert isinstance(file_name, str), f"`file_name` should be a string, but got {type(file_name)}."
        # check suffix
        if not file_name.endswith(".h5") or file_name.endswith(".hdf5"):
            logger.warning(
                f"‼️ `file_name` should end with '.h5' or '.hdf5', but got {file_name}. "
                f"PyPOTS will automatically append '.h5' to the given `file_name`."
            )
        # organize the saving path
        saving_path = os.path.join(saving_path, file_name)

    # create the parent folders if not exist
    create_dir_if_not_exist(extract_parent_dir(saving_path))

    # create the h5 file handle and save the data
    with h5py.File(saving_path, "w") as hf:
        for k, v in data_dict.items():
            save_set(hf, k, v)

    logger.info(f"Successfully saved the given data into {saving_path}")


def load_dict_from_h5(
    file_path: str,
) -> dict:
    """Load the data from the given h5 file and return as a Python dictionary.

    Notes
    -----
    This implementation was inspired by https://github.com/SiggiGue/hdfdict/blob/master/hdfdict/hdfdict.py#L93

    Parameters
    ----------
    file_path : str,
        The path to the h5 file.

    Returns
    -------
    data : dict,
        The data loaded from the given h5 file.

    """
    assert isinstance(file_path, str), f"`file_path` should be a string, but got {type(file_path)}."
    assert os.path.exists(file_path), f"file_path {file_path} does not exist."

    def load_set(handle, datadict):
        for key, item in handle.items():
            if isinstance(item, h5py.Group):
                datadict[key] = {}
                datadict[key] = load_set(item, datadict[key])
            elif isinstance(item, h5py.Dataset):
                value = item[()]
                # in case that datetime type of data was saved as timestamps
                if "_type_" in item.attrs and item.attrs["_type_"].astype(str) == "datetime":
                    if hasattr(value, "__iter__"):
                        value = [datetime.fromtimestamp(ts) for ts in value]
                    else:
                        value = datetime.fromtimestamp(value)
                datadict[key] = value

        return datadict

    data = {}
    with h5py.File(file_path, "r") as hf:
        data = load_set(hf, data)

    return data


def _recorded_registry(handle, data_path):
    """Establish ownership by a matching producer registry, not a file name or task-state attribute."""
    try:
        from ai4ts.data_protocols.preparation.registry import WindowRegistry

        binding = json.loads(handle.attrs.get("pypots_binding", "{}"))
        registry = WindowRegistry.from_json(
            Path(data_path).with_suffix("").with_name(Path(data_path).stem + "_registry.json")
        )
        if binding.get("task_state_sha256") and binding == registry.prediction_binding():
            return registry
    except (ImportError, OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    return None


def _binding_refusal(error, message, field, registry):
    """Reject inconsistent binding metadata without guessing who produced the file."""
    if registry is not None:
        raise refusal(
            error, "PREDICTION_BINDING_MISMATCH", variant="recover", message=message, details={"field": field}
        )
    raise refusal(
        error,
        "DATASET_INVALID",
        variant="matching_dataset",
        message=message,
        details={"check": "binding", "field": field},
    )


def _prediction_registry(predicted, inputs, input_path):
    """A prediction is recorded only if it carries the proven input binding."""
    registry = _recorded_registry(inputs, input_path)
    if registry is not None and predicted.attrs.get("pypots_binding") == inputs.attrs.get("pypots_binding"):
        return registry
    return None


def load_bound_h5(path):
    """Load HDF5 arrays and validate recorded semantic and preprocessing metadata.

    Parameters
    ----------
    path : str or os.PathLike
        Prepared input or prediction HDF5 file.

    Returns
    -------
    dict
        Datasets with any validated feature semantics, scaler, and task state.
    """
    data = load_dict_from_h5(str(path))
    with h5py.File(path) as handle:
        binding = json.loads(handle.attrs.get("pypots_binding", "{}"))
        inputs = sources = binding.get("feature_columns")
        if binding.get("task") == "forecasting" and binding.get("task_state_sha256"):
            # AI4TS binds forecast inputs in model layout (targets first, lead columns), while the scaler and units
            # keep the source order recorded in the task state; that state is hash-checked below.
            saved = json.loads(handle.attrs.get("task_state", "null"))
            sources = ((saved if isinstance(saved, dict) else {}).get("roles") or {}).get("feature_cols") or inputs
        if "feature_semantics" in handle.attrs or "feature_semantics_sha256" in binding:
            from ai4ts.data_protocols.metadata.feature_semantics import validate_semantic_binding

            semantics = json.loads(handle.attrs.get("feature_semantics", "null"))
            if semantics is None or not binding.get("feature_semantics_sha256"):
                _binding_refusal(
                    ValueError("Incomplete feature semantics/input binding"),
                    "Incomplete feature semantics/input binding",
                    "feature_semantics",
                    _recorded_registry(handle, path),
                )
            data["feature_semantics"] = validate_semantic_binding(
                semantics,
                binding["feature_semantics_sha256"],
                sources,
                binding.get("source_sha256"),
            )
        if binding.get("preprocessing"):
            from ai4ts.data_protocols.preparation.scaling import state_sha256, validate_scaler

            state = json.loads(handle.attrs.get("scaler_state", "null"))
            validate_scaler(state, sources)
            if state_sha256(state) != binding.get("scaler_sha256"):
                _binding_refusal(
                    ValueError("Scaler/input binding mismatch"),
                    "The scaler differs from the input binding.",
                    "scaler",
                    _recorded_registry(handle, path),
                )
            data["scaler_state"] = state
        if binding.get("task_state_sha256"):
            from ai4ts.data_protocols.preparation.scaling import state_sha256
            from ai4ts.data_protocols.preparation.task_state import validate_task_state

            state = json.loads(handle.attrs.get("task_state", "null"))
            validate_task_state(state, binding.get("task"))
            if (
                state_sha256(state) != binding["task_state_sha256"]
                or state["roles"]["feature_cols"] != sources
                or state.get("input_features", state["roles"]["feature_cols"]) != inputs
                or state.get("scaler_state") != data.get("scaler_state")
            ):
                _binding_refusal(
                    ValueError("Task state/input binding mismatch"),
                    "The task state differs from the input binding.",
                    "task_state",
                    _recorded_registry(handle, path),
                )
            data["task_state"] = state
            if state.get("feature_semantics") is not None:
                from ai4ts.data_protocols.metadata.feature_semantics import prepare_feature_semantics

                semantics = data.get("feature_semantics")
                if semantics is None:
                    _binding_refusal(
                        ValueError("Missing input units declared by training state"),
                        "Missing input units declared by training state",
                        "feature_semantics",
                        _recorded_registry(handle, path),
                    )
                prepare_feature_semantics(
                    semantics["units"], sources, binding["source_sha256"], state["feature_semantics"]
                )
            if state["task"] == "forecasting":
                if state["target_features"] != binding.get("target_features") or state["n_pred_steps"] != binding.get(
                    "n_pred_steps"
                ):
                    _binding_refusal(
                        ValueError("Forecast state/target binding mismatch"),
                        "The forecast target or horizon differs from the input binding.",
                        "target",
                        _recorded_registry(handle, path),
                    )
                data["target_features"] = state["target_features"]
    return data


def save_bound_predictions(predictions, output_path, input_path):
    """Save prediction arrays with their prepared HDF5 input binding.

    Parameters
    ----------
    predictions : dict
        Prediction arrays keyed by task output name.
    output_path : str or os.PathLike
        Destination HDF5 file. It must differ from the input file.
    input_path : str or os.PathLike
        Prepared HDF5 dataset used to produce the predictions.
    """
    load_bound_h5(input_path)

    if os.path.abspath(output_path) == os.path.abspath(input_path) or (
        os.path.exists(output_path) and os.path.samefile(output_path, input_path)
    ):
        raise refusal(
            ValueError("Prediction output must not overwrite its input dataset. Set --output to a separate H5 file."),
            "OUTPUT_PATH_UNSAFE",
            variant="fresh",
            message="The prediction output refers to its input dataset.",
        )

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


def validate_bound_predictions(prediction_path, input_path):
    """Check optional prediction provenance against the supplied HDF5 input.

    Parameters
    ----------
    prediction_path : str or os.PathLike
        HDF5 file holding the predicted values.
    input_path : str or os.PathLike
        Expected prepared HDF5 dataset.

    Raises
    ------
    ValueError
        If recorded provenance differs or a bound file has invalid metadata.
        Legacy files without bindings are accepted. Task metrics and holdout
        scoring are evaluated separately.
    """
    load_bound_h5(input_path)
    load_bound_h5(prediction_path)

    with h5py.File(prediction_path) as predicted, h5py.File(input_path) as inputs:
        if "input_sha256" in predicted.attrs and predicted.attrs["input_sha256"] != _file_sha256(input_path):
            _binding_refusal(
                ValueError(
                    "Prediction input fingerprint mismatch. Set --ground_truth to the exact H5 used for prediction."
                ),
                "The input fingerprint differs from the prediction binding.",
                "input_sha256",
                _prediction_registry(predicted, inputs, input_path),
            )
        if "pypots_binding" in predicted.attrs and predicted.attrs["pypots_binding"] != inputs.attrs.get(
            "pypots_binding"
        ):
            _binding_refusal(
                ValueError(
                    "Prediction/source/registry binding mismatch. Use --predictions and --ground_truth from the same prepared H5."
                ),
                "The prepared inputs and predictions have different bindings.",
                "registry",
                None,
            )
