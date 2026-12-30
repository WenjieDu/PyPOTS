"""File events for data commands, in invocation order."""

import json
import os
import stat
from contextlib import contextmanager
from functools import partial

import click

from ..utils.refusals import refusal
from .agent_contract import _active, diagnostic, machine_requested
from .model_payloads import matches_file, observed


def invalid(field, check="format", message=None):
    raise refusal(
        click.ClickException(message or f"Invalid dataset field: {field} ({check})."),
        "DATASET_INVALID",
        variant="matching_dataset",
        details={"field": str(field), "check": check},
    )


def check_scaler(state):
    # The numerical validator accepts coercions such as true or "1" in a numeric vector.
    if not isinstance(state, dict):
        invalid("scaler_state")
    if type(state.get("version")) is not int:
        invalid("scaler_state.version")
    for key in ("mean", "scale", "variance", "n_samples_seen"):
        values = state.get(key)
        if not isinstance(values, list) or any(type(v) not in (int, float) for v in values):
            invalid("scaler_state." + key)
    columns = state.get("feature_columns")
    if not isinstance(columns, list) or any(type(c) not in (str, int) for c in columns):
        invalid("scaler_state.feature_columns")


def read(file, role="input", **fields):
    if (response := _active.get()) is not None:
        row = observed(file, role, **fields)
        response.data_files.append((file, row, os.stat(file)))
        return row


def verify_source(file, row, expected):
    if row is not None and expected:
        from ..data.saving.h5 import _file_sha256

        if _file_sha256(file) != expected:
            invalid(file, "binding")
        row.update(sha256=expected, bytes=os.stat(file).st_size)


def artifacts(response):
    failed = any(item["severity"] == "error" for item in response.diagnostics)
    rows = []
    for file, row, info in response.data_files:
        if stat.S_ISREG(info.st_mode) and matches_file(file, info):
            if not row.pop("hidden", False):
                rows.append(row)
        elif not failed:
            response.diagnostics.append(diagnostic(click.ClickException(f"File changed during processing: {file}")))
            failed = True
    if failed:
        rows = [row for row in rows if row["access"] in ("written", "left")]
        for row in rows:
            row.update(access="left", usable=False)
            row.pop("n_samples", None)
    if rows or not failed:
        response.data["artifacts"] = rows
    else:
        response.data.pop("artifacts", None)  # a writer may have published an empty list before it wrote


@contextmanager
def writer(stream, file, role="data", *, append=False, **fields):
    """Keep the descriptor through close, including HDF5's final metadata writes."""
    response = _active.get()
    fd = None
    try:
        with stream:
            if response is not None:
                fd = os.dup(stream.id.get_vfd_handle() if hasattr(stream, "id") else stream.fileno())
                if append:
                    index, (_, row, info) = prior_write(file)
                    if not os.path.samestat(info, os.fstat(fd)):
                        os.close(fd)
                        fd = None
                        invalid(file, "binding")
                else:
                    row = observed(file, role, **fields)
                    row.update(access="written", usable=role not in ("worker_log", "failure"))
                    index = len(response.data_files)
            yield stream
    finally:
        if fd is not None:
            try:
                event = (file, row, os.fstat(fd))
                if append:
                    response.data_files[index] = event
                else:
                    response.data_files.insert(index, event)
            finally:
                os.close(fd)


def prior_write(file):
    return next(
        (i, item)
        for i, item in enumerate(_active.get().data_files)
        if item[0] == file and item[1]["access"] == "written"
    )


def h5_writer(file, mode="a", **fields):
    import h5py

    if mode == "a" and machine_requested():
        _, (_, _, info) = prior_write(file)
        if not matches_file(file, info):
            invalid(file, "binding")
        mode = "r+"
    return writer(h5py.File(file, mode), file, append=mode == "r+", **fields)


def save_h5(data, file, **fields):
    from ..data.saving.h5 import _save_dict_into_h5

    _save_dict_into_h5(data, file, None, partial(h5_writer, **fields))


def save_state(value, file, role, **fields):
    if role == "scaler":
        from ai4ts.data_protocols.preparation.scaling import save_scaler, validate_scaler

        if not machine_requested():
            return save_scaler(value, file)
        validate_scaler(value)
        text = json.dumps(value, indent=2, allow_nan=False) + "\n"
        with writer(open(file, "w", encoding="utf-8"), file, role, **fields) as stream:
            stream.write(text)
    elif role == "registry":
        if not machine_requested():
            return value.to_json(file)
        from ai4ts.data_protocols.preparation.registry import _json_serializer

        with writer(open(file, "w"), file, role, **fields) as stream:
            json.dump(value.to_dict(), stream, indent=2, default=_json_serializer)
    else:
        with writer(open(file, "w"), file, role, **fields) as stream:
            json.dump(value, stream, indent=2, allow_nan=False)


def load_h5(file, check=None):
    import h5py

    from ..data.saving.h5 import _load_h5, h5_read_refusal

    def validate(key, item):
        if not isinstance(key, str) or not isinstance(item, (h5py.Dataset, h5py.Group)):
            invalid(str(key))
        if isinstance(item, h5py.Dataset) and "_type_" in item.attrs:
            kind = item.attrs["_type_"]
            if getattr(kind, "ndim", None) != 0 or kind.dtype.kind not in "SU":
                invalid(key + "._type_")

    try:
        read(file)  # an input gone since the option check is a read refusal too
        with h5py.File(file, "r") as handle:
            if check is not None:
                check(handle)
            return _load_h5(handle, validate)
    except OSError as error:
        raise h5_read_refusal(click.ClickException(f"Cannot read H5 input {file}: {error}"), file, error) from error
    except (AttributeError, IndexError, TypeError, ValueError, OverflowError, RecursionError):
        invalid("H5 input")
