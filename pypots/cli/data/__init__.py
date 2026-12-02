"""Register data commands and retain the data CLI import paths."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import click

from ..data_operations.benchmarks import _BENCHMARK_PROCESSORS, _benchmark_processor
from ..data_operations.preparation import (
    _prepare_with_pipeline,
    _require_source_bridge,
    _save_bound_predictions,
    _validate_bound_predictions,
)
from .convert import data_convert
from .describe import _describe_h5, data_describe
from .list import data_list
from .load import data_load
from .prepare import data_prepare
from .reconstruct import data_reconstruct
from .split import data_split

__all__ = [
    "_BENCHMARK_PROCESSORS",
    "_benchmark_processor",
    "_describe_h5",
    "_prepare_with_pipeline",
    "_require_source_bridge",
    "_save_bound_predictions",
    "_validate_bound_predictions",
    "data",
]


@click.group(
    name="data",
    help="Data management: prepare, reconstruct, convert, split, describe, load, list",
)
def data():
    """Data management operations: prepare, reconstruct, convert, split, describe, load, list."""


data.add_command(data_prepare)
data.add_command(data_reconstruct)
data.add_command(data_convert)
data.add_command(data_split)
data.add_command(data_describe)
data.add_command(data_list)
data.add_command(data_load)
