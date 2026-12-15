"""Test configuration: the tsa-cli/1 conformance hooks (round 8)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tsa_cli_conformance import (  # noqa: F401 - pytest hooks
    pytest_configure,
    pytest_runtest_setup,
    pytest_sessionfinish,
)
