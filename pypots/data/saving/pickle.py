"""
Data saving utilities with pickle.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import pickle
from contextlib import nullcontext

import pandas as pd

from ...utils.file import create_dir_if_not_exist, extract_parent_dir
from ...utils.logging import logger


def pickle_dump(data: object, path: str) -> None:
    """Pickle the given object.

    Parameters
    ----------
    data:
        The object to be pickled.

    path:
        Saving path.

    Returns
    -------
    `path` if succeed else None

    """
    try:
        _dump(data, path)
        logger.info(f"Successfully saved to {path}")
    except Exception as e:  # noqa: BLE001 - preserve the existing cache I/O failure contract
        logger.error(f"❌ Pickling failed. No cache data saved. Investigate the error below:\n{e}")


def pickle_load(path: str) -> object:
    """Load pickled object from file.

    Parameters
    ----------
    path :
        Local path of the pickled object.

    Returns
    -------
    Object
        Pickled object.

    """
    try:
        data = _load(path)
    except Exception as e:  # noqa: BLE001 - preserve the existing cache I/O failure contract
        logger.error(f"❌ Loading data failed. Operation aborted. Investigate the error below:\n{e}")
        return None

    return data


def _dump(data, path, track=None):
    create_dir_if_not_exist(extract_parent_dir(path))
    with open(path, "wb") as stream, track(stream, path) if track else nullcontext():
        pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)


def _load(path):
    with open(path, "rb") as stream:
        return pd.read_pickle(stream) if pd.__version__ >= "2.0.0" else pickle.load(stream)
