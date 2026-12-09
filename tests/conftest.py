from pathlib import Path

import pytest
import torch

from inference_lab.backend import Router

ASSETS = Path(__file__).resolve().parents[1] / "assets"

@pytest.fixture(scope="session")
def assets():
    torch.set_num_threads(1)
    return ASSETS

@pytest.fixture(scope="session")
def router(assets):
    return Router(assets)

@pytest.fixture(scope="session")
def quantized(assets):
    return Router(assets, "int8")
