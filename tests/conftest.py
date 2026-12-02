"""Shared pytest fixtures."""

import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from coastmind.config import load_all_configs  # noqa: E402
from coastmind.physics.grid import Grid  # noqa: E402


@pytest.fixture(scope="session")
def cfgs():
    return load_all_configs()


@pytest.fixture
def small_grid():
    return Grid(nx=20, ny=16, dx=10.0, dy=10.0)


@pytest.fixture
def rng():
    return np.random.default_rng(1234)
