"""Keep CLI and backtest imports on the public AI4TS API."""

# License: BSD-3-Clause

import subprocess
import sys


def test_pypots_imports_do_not_trigger_ai4ts_deprecations():
    script = """
from importlib import import_module
from pkgutil import walk_packages
from warnings import filterwarnings

filterwarnings("error", message=r"^ai4ts\\.", category=DeprecationWarning)
import_module("pypots.cli.pypots_cli")
import_module("pypots.cli.backtest")
for package_name in (
    "pypots.forecasting.backtest",
    "pypots.imputation.backtest",
    "pypots.anomaly_detection.backtest",
    "pypots.sample_backtest",
):
    package = import_module(package_name)
    for info in walk_packages(package.__path__, package_name + "."):
        import_module(info.name)
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_importing_every_model_does_not_load_transformers():
    # It takes about 1.5 seconds, which every backtest command would pay.
    script = "import sys, pypots.forecasting, pypots.imputation; assert 'transformers' not in sys.modules"
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
