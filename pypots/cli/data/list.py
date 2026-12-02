"""List available benchmark datasets."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import click

from ..base import safe_print
from ..data_operations.benchmarks import _BENCHMARK_PROCESSORS, _benchmark_processor


@click.command(name="list", help="List benchmark datasets and indicate which have a PyPOTS H5 loader")
def data_list():
    """Show the TSDB catalog and PyPOTS H5 loader availability."""
    import tsdb
    from benchpots import datasets as processors

    safe_print("Benchmark datasets")
    for dataset in sorted(set(tsdb.list()) | _BENCHMARK_PROCESSORS.keys()):
        availability = "H5 loader" if callable(_benchmark_processor(dataset, processors)) else "catalog only"
        safe_print(f"  {dataset} [{availability}]")
    safe_print("Use 'pypots-cli data load --dataset NAME --output_dir DIR' for entries marked H5 loader.")
