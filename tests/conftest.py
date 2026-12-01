import numpy as np
import pytest

from capcov.grid import Grid

WEIGHTS = {"A": 0.5, "B": 0.5}


@pytest.fixture(scope="session")
def grid():
    return Grid(100)


@pytest.fixture(scope="session")
def coarse():
    return Grid(50)


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
