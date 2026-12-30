"""Regression tests for the macOS ``slogdet`` underflow guard in the UltraNest driver."""

import json
import sys

import numpy as np
import pytest

from _test_support import example_path
from bayspec import BayesInfer, Data, DataUnit
from bayspec.infer.samplers import ultranest as ultranest_mod
from bayspec.model.local import cpl

QUICKSTART_DIR = example_path('quickstart')


def _record_underflow_mode(monkeypatch):

    seen = []

    def fake_slogdet(a):

        seen.append(np.geterr()['under'])
        return 1.0, 0.0

    monkeypatch.setattr(np.linalg, 'slogdet', fake_slogdet)

    return fake_slogdet, seen


def test_guard_ignores_underflow_on_macos_until_the_last_run_exits(monkeypatch):
    fake_slogdet, seen = _record_underflow_mode(monkeypatch)
    monkeypatch.setattr(sys, 'platform', 'darwin')

    with ultranest_mod._ignore_slogdet_underflow():
        with ultranest_mod._ignore_slogdet_underflow():
            pass
        with np.errstate(all='raise'):
            np.linalg.slogdet(np.eye(3))

    assert seen == ['ignore']
    assert np.linalg.slogdet is fake_slogdet
    assert ultranest_mod._SLOGDET_COUNT == 0


def test_guard_leaves_other_platforms_untouched(monkeypatch):
    fake_slogdet, seen = _record_underflow_mode(monkeypatch)
    monkeypatch.setattr(sys, 'platform', 'linux')

    with ultranest_mod._ignore_slogdet_underflow(), np.errstate(all='raise'):
        assert np.linalg.slogdet is fake_slogdet
        np.linalg.slogdet(np.eye(3))

    assert seen == ['raise']


@pytest.mark.sampler
def test_default_region_sampling_converges_on_real_data(tmp_path):
    pytest.importorskip('ultranest')
    unit = DataUnit(
        src=f'{QUICKSTART_DIR}/me.src',
        bkg=f'{QUICKSTART_DIR}/me.bkg',
        rsp=f'{QUICKSTART_DIR}/me.rsp',
        notc=[8, 900],
        stat='pgstat',
        rebn={'min_sigma': 2, 'max_bin': 10},
    )
    infer = BayesInfer([(Data([('me', unit)]), cpl())])
    max_ncalls = 200000

    infer.ultranest(
        nlive=100,
        savepath=str(tmp_path),
        random_seed=42,
        run_kwargs={'max_ncalls': max_ncalls},
    )

    with open(tmp_path / '1-ultranest' / 'info' / 'results.json') as f:
        ncall = json.load(f)['ncall']
    assert ncall < max_ncalls
