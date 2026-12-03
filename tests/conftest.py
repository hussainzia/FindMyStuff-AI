import tempfile

import pytest

from findmystuff.config import load_config


@pytest.fixture
def sim_cfg(tmp_path):
    return load_config(overrides={"data_dir": str(tmp_path), "mode": "simulation"})


@pytest.fixture
def tmpdir_path():
    return tempfile.mkdtemp(prefix="fms-test-")
