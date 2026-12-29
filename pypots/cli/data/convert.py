"""Convert data files to model-ready formats."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import click

from ..workflows.data_operations.conversion import convert_data


@click.command(name="convert", help="Pack arrays into H5 or convert legacy PKL files")
@click.option("--input", "input_path", required=True, type=click.Path(exists=True), help="Input file path")
@click.option("--output", "output_path", required=True, type=str, help="Output file path")
def data_convert(input_path, output_path):
    """Pack CSV, NPY, NPZ or PKL into H5 and support legacy PKL conversions."""
    convert_data(input_path, output_path)
