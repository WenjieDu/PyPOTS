"""Register data commands and retain the data CLI import paths."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import click

from ..workflows.data_operations.benchmarks import BENCHMARK_PROCESSORS, benchmark_processor
from ..workflows.data_operations.preparation import (
    prepare_with_pipeline,
    require_source_bridge,
    save_bound_predictions,
    validate_bound_predictions,
)
from .convert import data_convert
from .describe import data_describe, render_h5_description
from .list import data_list
from .load import data_load
from .prepare import data_prepare
from .reconstruct import data_reconstruct
from .split import data_split

# Retain the original helper imports for existing callers.
_BENCHMARK_PROCESSORS = BENCHMARK_PROCESSORS
_benchmark_processor = benchmark_processor
_prepare_with_pipeline = prepare_with_pipeline
_require_source_bridge = require_source_bridge
_save_bound_predictions = save_bound_predictions
_validate_bound_predictions = validate_bound_predictions
_describe_h5 = render_h5_description

__all__ = [
    "BENCHMARK_PROCESSORS",
    "_BENCHMARK_PROCESSORS",
    "_benchmark_processor",
    "_describe_h5",
    "_prepare_with_pipeline",
    "_require_source_bridge",
    "_save_bound_predictions",
    "_validate_bound_predictions",
    "benchmark_processor",
    "data",
    "prepare_with_pipeline",
    "render_h5_description",
    "require_source_bridge",
    "save_bound_predictions",
    "validate_bound_predictions",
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
