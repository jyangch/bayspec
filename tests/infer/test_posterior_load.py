"""Rebuild a Posterior from each sampler's files on disk."""

import importlib
import json

import numpy as np
import pytest

from _test_support import example_path, has_multinest
from bayspec import BayesInfer, Data, DataUnit
from bayspec.infer.analyzer import Posterior
from bayspec.model.local import cpl, pl

ME = example_path('quickstart', 'me')

TINY = {
    'multinest': ('pymultinest', {'nlive': 50}),
    'nautilus': ('nautilus', {'nlive': 100, 'neff': 300}),
    'ultranest': ('ultranest', {'nlive': 50, 'dlogz': 5}),
    'dynesty': ('dynesty', {'nlive': 50, 'dlogz': 5}),
    'emcee': ('emcee', {'nstep': 300, 'discard': 100}),
}


SAMPLER_PARAMS = [
    pytest.param('multinest', marks=pytest.mark.multinest),
    pytest.param('nautilus', marks=pytest.mark.sampler),
    pytest.param('ultranest', marks=pytest.mark.sampler),
    pytest.param('dynesty', marks=pytest.mark.sampler),
    'emcee',
]


def build_infer(model_cls=cpl):

    unit = DataUnit(src=ME + '.src', bkg=ME + '.bkg', rsp=ME + '.rsp', notc=[8, 900], stat='pgstat')

    return BayesInfer([(Data([('me', unit)]), model_cls())])


def _is_installed(module):
    """Return whether ``module`` imports; pymultinest also needs its compiled library."""

    if module == 'pymultinest':
        return has_multinest()
    try:
        importlib.import_module(module)
    except (ImportError, OSError, SystemExit):
        return False

    return True


@pytest.fixture(scope='module')
def get_run(tmp_path_factory):
    """Lazily run and cache each requested sampler once per module."""

    cache = {}

    def _get(sampler):
        if sampler in cache:
            return cache[sampler]
        module, settings = TINY[sampler]
        if not _is_installed(module):
            pytest.skip(f'{sampler} not installed')
        savepath = str(tmp_path_factory.mktemp(sampler))
        infer = build_infer()
        post = getattr(infer, sampler)(**settings, savepath=savepath, random_seed=42)
        cache[sampler] = (post, savepath)

        return cache[sampler]

    return _get


@pytest.mark.parametrize('sampler', SAMPLER_PARAMS)
def test_load_matches_run(get_run, sampler):
    post, savepath = get_run(sampler)
    loaded = Posterior.load(build_infer(), savepath, sampler)
    np.testing.assert_allclose(loaded.posterior_sample, post.posterior_sample, rtol=1e-12)
    assert loaded.sampler_type == post.sampler_type
    if post.lnZ is None:
        assert loaded.lnZ is None
    else:
        np.testing.assert_allclose([loaded.lnZ, loaded.lnZ_err], [post.lnZ, post.lnZ_err])
    np.testing.assert_allclose(loaded.par_median, post.par_median, rtol=1e-12)
    waic = loaded.ic_criteria['criteria']['WAIC']['value']
    np.testing.assert_allclose(waic, post.ic_criteria['criteria']['WAIC']['value'], rtol=1e-10)


def test_load_emcee_rebuilds_chain(get_run):
    _, savepath = get_run('emcee')
    loaded = Posterior.load(build_infer(), savepath, 'emcee')
    assert loaded.mcmc_chain.shape == (300, 32, 3)
    loaded.to_arviz()


def test_load_rejects_dimension_mismatch(get_run):
    _, savepath = get_run('emcee')
    with pytest.raises(ValueError, match='free parameters'):
        Posterior.load(build_infer(pl), savepath, 'emcee')


def test_load_reports_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match=r'1-posterior_sample\.txt'):
        Posterior.load(build_infer(), str(tmp_path), 'ultranest')


def test_load_rejects_unknown_sampler(tmp_path):
    with pytest.raises(ValueError, match='sampler'):
        Posterior.load(build_infer(), str(tmp_path), 'mcmc')


def test_load_one_free_param(tmp_path):
    infer = build_infer(pl)
    infer.par[1].frozen = True
    infer.emcee(nstep=100, discard=20, savepath=str(tmp_path), random_seed=42)
    fresh = build_infer(pl)
    fresh.par[1].frozen = True
    loaded = Posterior.load(fresh, str(tmp_path), 'emcee')
    assert loaded.posterior_sample.shape[1] == 1


def test_load_rejects_bad_emcee_files(tmp_path):
    np.savetxt(tmp_path / '1-posterior_sample.txt', np.zeros((10, 3)))
    np.savez(tmp_path / '1-.npz', chain=np.zeros((10, 3)))
    with open(tmp_path / '1-discard.json', 'w') as f:
        json.dump(2, f)
    with pytest.raises(ValueError, match='chain'):
        Posterior.load(build_infer(), str(tmp_path), 'emcee')
    np.savez(tmp_path / '1-.npz', chain=np.zeros((10, 32, 3)))
    with open(tmp_path / '1-discard.json', 'w') as f:
        json.dump(10, f)
    with pytest.raises(ValueError, match='discard'):
        Posterior.load(build_infer(), str(tmp_path), 'emcee')


def test_load_rejects_an_infer_of_another_type(tmp_path):
    with pytest.raises(TypeError, match='BayesInfer'):
        Posterior.load(object(), str(tmp_path), 'emcee')
