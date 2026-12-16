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


def h5_read_refusal(problem, path, error):
    """Classify the actual HDF5 failure, retaining the caller's exception type and message."""
    if error.errno is not None:
        return refusal(problem, "FILE_INACCESSIBLE", variant="restore_access", details={"path": Path(path).name})
    return refusal(problem, "DATASET_INVALID", variant="matching_dataset", details={"check": "format"})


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

    _save_dict_into_h5(data_dict, saving_path, file_name, h5py.File)


def _save_dict_into_h5(data_dict, saving_path, file_name, opener):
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
    with opener(saving_path, "w") as hf:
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

    with h5py.File(file_path, "r") as hf:
        return _load_h5(hf)


def _load_h5(hf, validate=None):
    def load_set(handle, datadict):
        for key, item in handle.items():
            if validate is not None:
                validate(key, item)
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

    return load_set(hf, {})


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


def _binding_refusal(error, message, field, registry, *, cause=None):
    """Reject inconsistent binding metadata without guessing who produced the file."""
    if registry is not None:
        raise refusal(
            error, "PREDICTION_BINDING_MISMATCH", variant="recover", message=message, details={"field": field}
        ) from cause
    raise refusal(
        error,
        "DATASET_INVALID",
        variant="matching_dataset",
        message=message,
        details={"check": "binding", "field": field},
    ) from cause


def _prediction_registry(predicted, inputs, input_path):
    """A prediction is recorded only if it carries the proven input binding."""
    registry = _recorded_registry(inputs, input_path)
    if registry is not None and predicted.attrs.get("pypots_binding") == inputs.attrs.get("pypots_binding"):
        return registry
    return None


def _component_attribute(handle, attribute, field, registry, default="null"):
    """Decode a bound attribute at the reader boundary."""
    try:
        return json.loads(handle.attrs.get(attribute, default))
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as error:
        _binding_refusal(error, str(error), field, registry)


def _component_digest(state, digest, field, registry, mismatch, message):
    """Check content identity before interpreting a changed component."""
    from ai4ts.data_protocols.preparation.scaling import state_sha256

    try:
        actual = state_sha256(state)
    except ValueError as error:
        _binding_refusal(error, str(error), field, registry)
    if actual != digest:
        _binding_refusal(ValueError(mismatch), message, field, registry)


def _validate_component(validator, field, registry, *args):
    """Translate a validator refusal only at a proven binding, retaining its diagnostic."""
    try:
        return validator(*args)
    except ValueError as error:
        if getattr(error, "reason", None) == "FEATURE_SEMANTICS_MISMATCH":
            _binding_refusal(ValueError(str(error)), str(error), field, registry, cause=error)
        if registry is None or getattr(error, "category", None) != "INPUT":
            raise
        _binding_refusal(ValueError(str(error)), str(error), field, registry, cause=error)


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
    data.update(bound_metadata(path))
    return data


def bound_metadata(path):
    """Validate an HDF5 file's recorded binding without loading its arrays.

    Parameters
    ----------
    path : str or os.PathLike
        Prepared input or prediction HDF5 file.

    Returns
    -------
    dict
        The validated feature semantics, scaler, task state and forecast targets, where recorded.
    """
    data = {}
    try:
        handle = h5py.File(path, "r")
    except OSError as error:
        raise h5_read_refusal(error, path, error)
    with handle:
        registry = _recorded_registry(handle, path)
        binding = _component_attribute(handle, "pypots_binding", "binding", None, "{}")
        if not isinstance(binding, dict):
            _binding_refusal(ValueError("Invalid input binding"), "Invalid input binding", "binding", None)
        inputs = sources = binding.get("feature_columns")
        state = scaler = None
        if binding.get("task_state_sha256"):
            state = _component_attribute(handle, "task_state", "task_state", registry)
            _component_digest(
                state,
                binding["task_state_sha256"],
                "task_state",
                registry,
                "Task state/input binding mismatch",
                "The task state differs from the input binding.",
            )
        if binding.get("preprocessing"):
            scaler = _component_attribute(handle, "scaler_state", "scaler", registry)
            _component_digest(
                scaler,
                binding.get("scaler_sha256"),
                "scaler",
                registry,
                "Scaler/input binding mismatch",
                "The scaler differs from the input binding.",
            )
        if binding.get("task_state_sha256"):
            from ai4ts.data_protocols.preparation.task_state import validate_task_state

            _validate_component(validate_task_state, "task_state", registry, state, binding.get("task"))
            if binding.get("task") == "forecasting":
                # Forecast model inputs are routed, while scaler and units retain source order.
                sources = state["roles"]["feature_cols"] or inputs
        if "feature_semantics" in handle.attrs or "feature_semantics_sha256" in binding:
            from ai4ts.data_protocols.metadata.feature_semantics import validate_semantic_binding

            semantics = _component_attribute(handle, "feature_semantics", "feature_semantics", registry)
            if semantics is None or not binding.get("feature_semantics_sha256"):
                _binding_refusal(
                    ValueError("Incomplete feature semantics/input binding"),
                    "Incomplete feature semantics/input binding",
                    "feature_semantics",
                    registry,
                )
            data["feature_semantics"] = _validate_component(
                validate_semantic_binding,
                "feature_semantics",
                registry,
                semantics,
                binding["feature_semantics_sha256"],
                sources,
                binding.get("source_sha256"),
            )
        if binding.get("preprocessing"):
            from ai4ts.data_protocols.preparation.scaling import validate_scaler

            _validate_component(validate_scaler, "scaler", registry, scaler, sources)
            data["scaler_state"] = scaler
        if binding.get("task_state_sha256"):
            if (
                state["roles"]["feature_cols"] != sources
                or state.get("input_features", state["roles"]["feature_cols"]) != inputs
                or state.get("scaler_state") != data.get("scaler_state")
            ):
                _binding_refusal(
                    ValueError("Task state/input binding mismatch"),
                    "The task state differs from the input binding.",
                    "task_state",
                    registry,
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
                        registry,
                    )
                _validate_component(
                    prepare_feature_semantics,
                    "feature_semantics",
                    registry,
                    semantics["units"],
                    sources,
                    binding["source_sha256"],
                    state["feature_semantics"],
                )
            if state["task"] == "forecasting":
                if state["target_features"] != binding.get("target_features") or state["n_pred_steps"] != binding.get(
                    "n_pred_steps"
                ):
                    _binding_refusal(
                        ValueError("Forecast state/target binding mismatch"),
                        "The forecast target or horizon differs from the input binding.",
                        "target",
                        registry,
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
    _save_bound_predictions(predictions, output_path, input_path, h5py.File)


def _save_bound_predictions(predictions, output_path, input_path, opener):
    bound_metadata(input_path)

    if os.path.abspath(output_path) == os.path.abspath(input_path) or (
        os.path.exists(output_path) and os.path.samefile(output_path, input_path)
    ):
        raise refusal(
            ValueError("Prediction output must not overwrite its input dataset. Set --output to a separate H5 file."),
            "OUTPUT_PATH_UNSAFE",
            variant="fresh",
            message="The prediction output refers to its input dataset.",
        )

    _save_dict_into_h5(predictions, str(output_path), None, opener)
    with h5py.File(input_path, "r") as source, opener(output_path, "a") as target:
        if "pypots_binding" in source.attrs:
            target.attrs["pypots_binding"] = source.attrs["pypots_binding"]
            target.attrs["split_role"] = source.attrs["split_role"]
        if "scaler_state" in source.attrs:
            target.attrs["scaler_state"] = source.attrs["scaler_state"]
        if "task_state" in source.attrs:
            target.attrs["task_state"] = source.attrs["task_state"]
        if "feature_semantics" in source.attrs:
            target.attrs["feature_semantics"] = source.attrs["feature_semantics"]
    with opener(output_path, "a") as target:
        digest = _file_sha256(input_path)
        target.attrs["input_sha256"] = digest
    return digest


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
