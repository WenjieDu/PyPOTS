"""
CLI tools to help initialize environments for running and developing PyPOTS.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import shutil

import click

from .base import check_if_under_root_dir, execute_command


@click.command(
    name="env",
    help="CLI tools helping users and developer setup python environments for running and developing PyPOTS",
)
@click.option(
    "--install",
    required=True,
    type=click.Choice(["dev", "full", "doc", "test", "optional"]),
    help="Install specified dependencies in the current python environment",
)
@click.option(
    "--tool",
    required=True,
    type=click.Choice(["conda", "pip"]),
    help="Setup the environment with pip or conda, have to be specific",
)
def env(install, tool):
    """Execute the env command."""
    import torch

    from ..utils.logging import logger

    # run checks
    check_if_under_root_dir(strict=True)

    logger.info(f"Installing the dependencies in scope `{install}` for you...")

    if tool == "conda":
        assert shutil.which("conda") is not None, (
            "Conda was not found on PATH. Re-run with --tool pip or activate an environment with Conda."
        )

        execute_command("conda install pyg pytorch-scatter pytorch-sparse -c pyg")

    else:  # tool == "pip"
        torch_version = torch.__version__

        # only append the +cpu local tag when neither CUDA nor NPU is available
        from ..utils.devices import cuda_is_available, npu_is_available

        if not (cuda_is_available() or npu_is_available()) and "cpu" not in torch_version:
            torch_version = torch_version + "+cpu"

        execute_command(
            f"python -m pip install -e '.[optional]' -f https://data.pyg.org/whl/torch-{torch_version}.html"
        )

        if install != "optional":
            execute_command(f"pip install -e '.[{install}]'")
    logger.info("Installation finished. Enjoy your play with PyPOTS! Bye ;-)")
