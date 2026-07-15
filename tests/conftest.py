from pathlib import Path

import pytest

from mrad.paper_v5.config import load_config


@pytest.fixture(scope="session")
def config():
    return load_config(Path(__file__).resolve().parents[1] / "configs" / "paper_v5.yaml")
