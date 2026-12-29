"""List available benchmark datasets."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import click

from ..agent_contract import publish
from ..base import safe_print
from ..data_payloads import invalid
from ..workflows.data_operations.benchmarks import BENCHMARK_PROCESSORS, benchmark_processor


@click.command(name="list", help="List benchmark datasets and indicate which have a PyPOTS H5 loader")
def data_list():
    """Show the TSDB catalog and PyPOTS H5 loader availability."""
    import tsdb
    from benchpots import datasets as processors

    safe_print("Benchmark datasets")
    catalog = tsdb.list()
    if isinstance(catalog, (str, bytes)) or not hasattr(catalog, "__iter__"):
        invalid("datasets")
    names = list(catalog) + list(BENCHMARK_PROCESSORS)
    if not all(isinstance(name, str) for name in names):
        invalid("dataset")
    datasets = []
    for dataset in sorted(set(names)):
        available = callable(benchmark_processor(dataset, processors))
        datasets.append({"dataset": dataset, "h5_loader": available})
        availability = "H5 loader" if available else "catalog only"
        safe_print(f"  {dataset} [{availability}]")
    safe_print("Use 'pypots-cli data load --dataset NAME --output_dir DIR' for entries marked H5 loader.")
    publish({"datasets": datasets})
