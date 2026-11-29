"""
Seed every classification test module and test so results do not depend on test order.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import pytest

from pypots.utils.random import set_random_seed
from tests.global_test_config import RANDOM_SEED


def pytest_collectstart(collector):
    # models are built in class bodies, i.e. when the module is imported during collection
    if isinstance(collector, pytest.Module):
        set_random_seed(RANDOM_SEED)


@pytest.fixture(autouse=True)
def _seed_each_test():
    set_random_seed(RANDOM_SEED)
