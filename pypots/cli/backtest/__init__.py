"""Register forecasting and task backtest commands."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import click

from .anomaly import anomaly
from .imputation import imputation
from .report import report
from .samples import sample_backtest
from .select import select
from .show import show
from .status import status
from .test import test
from .verify import verify


class _BacktestGroup(click.Group):
    def parse_args(self, ctx, args):
        ctx.meta["backtest_command"] = ["backtest", *args]
        return super().parse_args(ctx, args)


@click.group(cls=_BacktestGroup, help="Compare forecasts and baselines on held-out time series")
def backtest():
    """Run the forecasting backtest protocol."""


backtest.add_command(imputation)
backtest.add_command(anomaly)
backtest.add_command(sample_backtest("classification"))
backtest.add_command(sample_backtest("clustering"))


backtest.add_command(select)
backtest.add_command(test)
backtest.add_command(verify)
backtest.add_command(show)
backtest.add_command(report)
backtest.add_command(status)
