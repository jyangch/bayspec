"""Top-level pytest configuration, runtime cache isolation, and shared fixtures."""

import os
from pathlib import Path

import pytest

from _test_support import EXAMPLE_DIR, example_triplet

_CACHE_ROOT = Path(__file__).resolve().parent / '.pytest_cache_runtime'
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('NUMBA_CACHE_DIR', str(_CACHE_ROOT / 'numba'))
os.environ.setdefault('MPLCONFIGDIR', str(_CACHE_ROOT / 'matplotlib'))


@pytest.fixture
def example_dir():

    return EXAMPLE_DIR


@pytest.fixture
def me_files():

    return example_triplet('data/quickstart', 'me')


@pytest.fixture
def he_files():

    return example_triplet('data/quickstart', 'he')


@pytest.fixture
def workdir(tmp_path):

    return tmp_path / 'fit'
