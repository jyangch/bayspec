"""Shared fixtures for session layer tests."""

import os
import shutil

import pytest

from bayspec.session import Session


@pytest.fixture
def session(workdir):
    """Open an empty session under ``workdir`` and close it on teardown."""

    s = Session.open(str(workdir))
    yield s
    s.close()


@pytest.fixture
def me_cpl_session(workdir, me_files):
    """Open a session with quickstart ME data, a ``cpl`` model, and inference ``fit1``."""

    s = Session.open(str(workdir))
    s.add_data_unit('me', **me_files, notc=[8, 900])
    s.build_data('d', ['me'])
    s.build_model('m1', 'cpl')
    s.setup_infer('fit1', [['d', 'm1']])
    yield s
    s.close()


@pytest.fixture
def me_he_cpl_session(workdir, me_files, he_files):
    """Open a session with quickstart ME + HE data, a ``cpl`` model, and inference ``fit1``."""

    s = Session.open(str(workdir))
    s.add_data_unit('me', **me_files, notc=[8, 900])
    s.add_data_unit('he', **he_files, notc=[300, 38000])
    s.build_data('gecam', ['me', 'he'])
    s.build_model('m1', 'cpl')
    s.setup_infer('fit1', [['gecam', 'm1']])
    yield s
    s.close()


@pytest.fixture
def me_copy(tmp_path, me_files):
    """Copy quickstart ME files into a writable temp folder for move/delete tests."""

    folder = tmp_path / 'data'
    folder.mkdir()
    for path in me_files.values():
        shutil.copy(path, folder / os.path.basename(path))

    return {key: str(folder / os.path.basename(path)) for key, path in me_files.items()}
