"""Regression test: worker pools default to ``spawn`` on every platform."""

import sys

import pytest

from bayspec.infer.samplers import _pool


@pytest.mark.parametrize('platform', ['linux', 'darwin', 'win32'])
def test_pools_default_to_spawn_on_every_platform(monkeypatch, platform):
    monkeypatch.setattr(sys, 'platform', platform)

    assert _pool.get_mp_context().get_start_method() == 'spawn'


def test_explicit_start_method_is_kept():
    assert _pool.get_mp_context('spawn').get_start_method() == 'spawn'
