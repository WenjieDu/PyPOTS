"""Pack arrays into H5 and convert supported legacy formats."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os
import shlex

import click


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
        from ....data.saving.pickle import pickle_load

        data = pickle_load(input_path)
        if not isinstance(data, dict):
            data = {"X": data}
        logger.info(f"Loaded Pickle data with keys: {list(data.keys())}")
    else:
        raise ValueError(f"Unsupported input format: {input_ext}. Supported: .csv, .npy, .npz, .pkl")

    # save output data
    if output_ext == ".h5":
        from ....data.saving.h5 import save_dict_into_h5

        save_dict_into_h5(data, output_path)
    elif output_ext == ".npy":
        np.save(output_path, data["X"])
    elif output_ext == ".pkl":
        from ....data.saving.pickle import pickle_dump

        pickle_dump(data, output_path)
    else:
        raise ValueError(f"Unsupported output format: {output_ext}. Use .h5 or .pkl, or .npy with PKL input.")

    logger.info(f"Successfully converted and saved to {output_path}")
