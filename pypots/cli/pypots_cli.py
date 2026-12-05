"""
PyPOTS CLI (Command Line Interface) tool, built with Click.

Commands are lazy-loaded so that ``pypots-cli --help`` stays fast even when
heavy dependencies (torch, numpy, transformers …) are installed.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import importlib
import warnings

import click

from .agent_contract import ContractGroup, add_json_options

# Mapping from command name to the module attribute that holds the Click
# command/group object.  Format: "cmd_name": ("module_path", "attr_name")
_COMMAND_MAP = {
    "backtest": ("pypots.cli.backtest", "backtest"),
    "benchmark": ("pypots.cli.benchmark", "benchmark"),
    "block": ("pypots.cli.block", "block"),
    "compose": ("pypots.cli.compose", "compose"),
    "data": ("pypots.cli.data", "data"),
    "dev": ("pypots.cli.dev", "dev"),
    "doc": ("pypots.cli.doc", "doc"),
    "env": ("pypots.cli.env", "env"),
    "evaluate": ("pypots.cli.evaluate", "evaluate"),
    "hpo": ("pypots.cli.hpo", "hpo"),
    "info": ("pypots.cli.info", "info"),
    "model": ("pypots.cli.model", "model"),
    "predict": ("pypots.cli.predict", "predict"),
    "recommend": ("pypots.cli.recommend", "recommend"),
    "train": ("pypots.cli.train", "train"),
    "tune": ("pypots.cli.tune", "tune"),
}


class LazyGroup(ContractGroup):
    """A Click Group that lazily imports command modules on first use.

    This avoids importing heavyweight libraries (torch, numpy, …) just to
    display ``--help`` for the top-level CLI.
    """

    def list_commands(self, ctx):
        return sorted(_COMMAND_MAP.keys())

    def get_command(self, ctx, cmd_name):
        if cmd_name not in _COMMAND_MAP:
            return None
        module_path, attr_name = _COMMAND_MAP[cmd_name]
        mod = importlib.import_module(module_path)
        return add_json_options(getattr(mod, attr_name))

    def format_commands(self, ctx, formatter):
        # Click shortens each command's help to about 45 characters; agents read this list, so keep it whole.
        rows = []
        for name in self.list_commands(ctx):
            command = self.get_command(ctx, name)
            if command is not None and not command.hidden:
                rows.append((name, command.get_short_help_str(limit=100)))
        if rows:
            with formatter.section("Commands"):
                formatter.write_dl(rows)


_HELP = """PyPOTS: machine learning for partially observed time series.

Imputation, forecasting, classification, clustering, anomaly detection and
representation learning, with native support for missing values. Model facts
come from the installed version, so prefer these commands over web docs.
"""

_EPILOG = """\b
Choose a model (agents: start here):
  pypots-cli model list --json                          models by task, with summaries
  pypots-cli model describe --task T --name M --json    parameters, references, data keys
  pypots-cli model profile --task T --name M --json     alias for model describe capabilities

\b
Prepare data, train and evaluate:
  pypots-cli data prepare ...       CSV to model-ready H5 (with ai4ts-cli plans)
  pypots-cli recommend ...          hyperparameters from data properties
  pypots-cli train / predict / evaluate / backtest / benchmark / tune
  pypots-cli backtest select ...    compare forecasts and baselines on validation

\b
Assemble a network from blocks (forecasting, imputation):
  pypots-cli block list --json            catalogued blocks and their contracts
  pypots-cli compose schema --json        spec format
  pypots-cli compose validate SPEC --json / compose profile SPEC --json
  pypots-cli train --model-spec SPEC ...

Run "pypots-cli COMMAND --help" for details. Docs: https://docs.pypots.com
"""


@click.group(
    cls=LazyGroup,
    name="pypots-cli",
    help=_HELP,
    epilog=_EPILOG,
    context_settings={"max_content_width": 110},
)
def cli():
    """PyPOTS CLI — a command-line tool for managing PyPOTS models, data, training, and more."""


add_json_options(cli)


def main():
    with warnings.catch_warnings():
        # The alias already writes the deprecation notice to the console.
        warnings.filterwarnings("ignore", message="'pypots-cli tune' is deprecated", category=FutureWarning)
        cli()


if __name__ == "__main__":
    main()
