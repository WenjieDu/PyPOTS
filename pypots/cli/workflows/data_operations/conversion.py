"""Pack arrays into H5 and convert supported legacy formats."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os
import shlex
from zipfile import BadZipFile

import click

from ...agent_contract import CommandError, machine_requested, publish
from ...data_payloads import invalid, read, save_h5, writer


def convert_data(input_path, output_path):
    """Convert an array or dictionary between the supported file formats."""
    import numpy as np

    from ....utils.logging import logger

    input_ext = os.path.splitext(input_path)[1].lower()
    output_ext = os.path.splitext(output_path)[1].lower()

    if output_ext == ".npy" and input_ext != ".pkl":
        if input_ext == ".csv":
            raise click.UsageError("Use ai4ts-cli data convert INPUT --mode table --output OUTPUT.")
        if input_ext == ".npz":
            raise click.UsageError("Use ai4ts-cli data convert INPUT --key KEY --output OUTPUT.")
        if input_ext == ".npy":
            copy = shlex.join(["cp", "-n", input_path, output_path])
            raise click.UsageError(f"Use {copy} for NPY to NPY.")

    logger.info(f"Converting {input_path} ({input_ext}) -> {output_path} ({output_ext})")

    read(input_path)
    # load input data
    if input_ext in (".csv", ".npy", ".npz"):
        try:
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
        except (ValueError, EOFError, BadZipFile) as error:
            invalid(input_ext[1:], message=f"Cannot read {input_ext} input: {error}")
    elif input_ext == ".pkl":
        from ....data.saving.pickle import _load, pickle_load

        if machine_requested():
            try:
                data = _load(input_path)
            except Exception as error:  # noqa: BLE001 - pickle can raise arbitrary loader exceptions
                invalid("pickle", message=f"Cannot read pickle input: {error}")
        else:
            data = pickle_load(input_path)
        if not isinstance(data, dict):
            data = {"X": data}
        logger.info(f"Loaded Pickle data with keys: {list(data.keys())}")
    else:
        raise ValueError(f"Unsupported input format: {input_ext}. Supported: .csv, .npy, .npz, .pkl")

    if machine_requested() and not all(isinstance(key, str) for key in data):
        invalid("pickle.keys")
    # save output data
    if output_ext == ".h5":
        save_h5(data, output_path)
    elif output_ext == ".npy" and not machine_requested():
        np.save(output_path, data["X"])
    elif output_ext == ".npy":
        if "X" not in data or data["X"] is None or isinstance(data["X"], dict):
            invalid("X")
        file = output_path if output_path.endswith(".npy") else output_path + ".npy"
        with writer(open(file, "wb"), file) as stream:
            np.save(stream, data["X"])
    elif output_ext == ".pkl":
        from ....data.saving.pickle import _dump, pickle_dump

        if machine_requested():
            try:
                _dump(data, output_path, writer)
            except Exception as error:
                raise CommandError(f"Cannot write pickle output: {error}", category="ENVIRONMENT") from error
        else:
            pickle_dump(data, output_path)
    else:
        raise ValueError(f"Unsupported output format: {output_ext}. Use .h5 or .pkl, or .npy with PKL input.")

    publish({"format": output_ext[1:]})
    logger.info(f"Successfully converted and saved to {output_path}")
