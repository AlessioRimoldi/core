import os

import pytest
import warp as wp

wp.config.log_level = wp.LOG_WARNING


@pytest.fixture(scope="session")
def device():
    """Warp device for the tests. Set SNOOKER_TEST_DEVICE=cuda:0 to run them on the GPU."""
    return os.environ.get("SNOOKER_TEST_DEVICE", "cpu")
