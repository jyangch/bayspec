"""Tests for MultiNest, emcee, dynesty, Nautilus, and UltraNest sampler drivers."""

import builtins
import importlib.util
import inspect
import json
import logging
import os
import subprocess
import sys
import threading
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

from _test_support import REPO_ROOT, example_path, require_multinest, subprocess_env
from bayspec import BayesInfer, Data, DataUnit
from bayspec.infer import analyzer as analyzer_module
from bayspec.infer.samplers import (
    _pool,
    dynesty as dynesty_mod,
    emcee as emcee_mod,
    multinest as multinest_mod,
    nautilus as nautilus_mod,
    ultranest as ultranest_mod,
)
from bayspec.model.local import cpl
from bayspec.util.prior import unif


def _make_real_cpl_infer():
    me = DataUnit(
        src=example_path('quickstart', 'me.src'),
        bkg=example_path('quickstart', 'me.bkg'),
        rsp=example_path('quickstart', 'me.rsp'),
        notc=[8, 900],
        stat='pgstat',
        grpg={'min_evt': 20},
    )

    return BayesInfer([(Data([('me', me)]), cpl())])


def _make_stub_infer(ndim=2):
    infer = object.__new__(BayesInfer)
    infer._free_nparams = ndim
    infer._free_par = {i + 1: SimpleNamespace(val=0.0) for i in range(ndim)}
    infer._rebuild_free_caches = lambda: None
    infer.prior_transform = lambda u: 4.0 * np.asarray(u, dtype=float) - 2.0
    infer.calc_loglike = lambda th: -0.5 * float(np.sum(np.asarray(th, dtype=float) ** 2))
    infer.calc_logprob = infer.calc_loglike

    return infer


class _ShiftedBayesInfer(BayesInfer):
    """BayesInfer subclass overriding calc_pointwise_loglike and calc_logprior directly."""

    def calc_pointwise_loglike(self, theta):
        return super().calc_pointwise_loglike(theta) + 0.125

    def calc_logprior(self, theta):
        return super().calc_logprior(theta) - 2.5


class _MethodOverrideInfer(BayesInfer):
    """BayesInfer subclass overriding calc_logprior and prior_transform without Par.prior."""

    def calc_logprior(self, theta):
        self.at_par(theta)
        if not (0.5 <= float(theta[-1]) <= 1.5):
            return -np.inf

        return 0.0

    def prior_transform(self, cube):
        u = np.asarray(cube, dtype=float)
        out_th = np.empty_like(u)
        for idx in range(len(u) - 1):
            out_th[idx] = self.free_par[idx + 1].prior.ppf(u[idx])
        out_th[-1] = 0.5 + u[-1]

        return out_th


def _make_method_override_infer():
    me = DataUnit(
        src=example_path('quickstart', 'me.src'),
        bkg=example_path('quickstart', 'me.bkg'),
        rsp=example_path('quickstart', 'me.rsp'),
        notc=[8, 900],
        stat='pgstat',
        grpg={'min_evt': 20},
    )
    me.params['rf'].frozen = False
    assert me.params['rf'].prior is None
    sub_inf = _MethodOverrideInfer([(Data([('me', me)]), cpl())])
    sub_inf.Model[0].params[r'$\alpha$'].frozen_at(-1.0)
    sub_inf.Model[0].params['log$E_p$'].frozen_at(2.0)

    return sub_inf


@pytest.mark.parametrize('method_name', ['multinest', 'nautilus', 'ultranest', 'dynesty', 'emcee'])
def test_samplers_reject_invalid_random_seed_before_side_effects(tmp_path, method_name):
    infer = _make_stub_infer(ndim=2)
    infer.posterior_sample = np.zeros((3, 2))
    out_dir = tmp_path / 'out'
    # MultiNest passes the seed to Fortran as a C int
    too_large = 2**31 if method_name == 'multinest' else 2**32
    for bad_seed in ('abc', 1.5, -5, True, too_large):
        with pytest.raises(ValueError, match='random_seed'):
            getattr(infer, method_name)(random_seed=bad_seed, resume=False, savepath=str(out_dir))
    assert infer.posterior_sample.shape == (3, 2)
    assert not out_dir.exists()


def test_sampler_methods_share_one_argument_order():
    """Sampler-specific arguments come first, then the shared tail in one fixed order."""

    shared_order = [
        'n_workers',
        'resume',
        'verbose',
        'savepath',
        'random_seed',
        'sampler_kwargs',
        'run_kwargs',
    ]
    for method_name in ('multinest', 'nautilus', 'ultranest', 'dynesty', 'emcee'):
        names = list(inspect.signature(getattr(BayesInfer, method_name)).parameters)[1:]
        shared = [name for name in names if name in shared_order]
        assert shared == [name for name in shared_order if name in shared], method_name
    emcee_names = list(inspect.signature(BayesInfer.emcee).parameters)[1:]
    assert emcee_names[:3] == ['nstep', 'discard', 'n_workers']
    multinest_names = list(inspect.signature(BayesInfer.multinest).parameters)[1:]
    assert multinest_names[:4] == ['nlive', 'max_iter', 'ins', 'resume']

    # positional calls written for the legacy order now fail instead of binding silently
    with pytest.raises(ValueError, match='n_workers'):
        _make_stub_infer(ndim=2).emcee(10, 1, False)
    with pytest.raises(ValueError, match='max_iter'):
        _make_stub_infer(ndim=2).multinest(20, False, False)


def test_every_sampler_documents_advantages():
    for method_name in ('multinest', 'nautilus', 'ultranest', 'dynesty', 'emcee'):
        doc = getattr(BayesInfer, method_name).__doc__ or ''
        assert 'Excels' in doc, f'BayesInfer.{method_name} missing guidance'

    for mod in (multinest_mod, nautilus_mod, ultranest_mod, dynesty_mod, emcee_mod):
        doc = mod.__doc__ or ''
        assert 'Best for' in doc, f'{mod.__name__} missing module-level guidance'


def test_infer_class_split_import_orders_and_star_reexports():
    snippets = [
        'from bayspec.infer.bayes import BayesInfer; assert BayesInfer.__module__ == "bayspec.infer.bayes"',
        'from bayspec.infer.maxlike import MaxLikeFit; assert MaxLikeFit.__module__ == "bayspec.infer.maxlike"',
        'from bayspec.infer.infer import Infer, BayesInfer, MaxLikeFit; assert issubclass(BayesInfer, Infer) and issubclass(MaxLikeFit, Infer)',
        'from bayspec import Infer, BayesInfer, MaxLikeFit; from bayspec.infer.infer import BayesInfer as B2, MaxLikeFit as M2; assert BayesInfer is B2 and MaxLikeFit is M2',
        'ns = {}; exec("from bayspec.infer.infer import *", ns); assert {"Infer", "BayesInfer", "MaxLikeFit"} <= set(ns)',
    ]
    env = subprocess_env()
    for code in snippets:
        subprocess.run([sys.executable, '-c', code], check=True, timeout=120, env=env)


def test_setup_pins_arviz_below_v1():
    with open(os.path.join(REPO_ROOT, 'setup.py'), encoding='utf-8') as f:
        setup_text = f.read()

    assert "'arviz>=0.18,<1'" in setup_text


def test_bayesinfer_missing_prior_and_emcee_discard_validation(tmp_path):
    # unfreezing DataUnit rf without setting a prior fails loudly on every BayesInfer sampler
    infer = _make_real_cpl_infer()
    rf = infer.Data[0]['me'].params['rf']
    rf.frozen = False
    assert rf.prior is None

    for method_name, kwargs in (
        ('multinest', {'nlive': 10, 'savepath': str(tmp_path / 'mn')}),
        ('nautilus', {'nlive': 20, 'savepath': None}),
        ('ultranest', {'nlive': 20, 'savepath': None}),
        ('dynesty', {'nlive': 20, 'savepath': None}),
        ('emcee', {'nstep': 4, 'discard': 1, 'savepath': str(tmp_path / 'mc')}),
    ):
        with pytest.raises(ValueError, match=r'missing prior.*rf'):
            getattr(infer, method_name)(**kwargs)

    # assigning a prior or custom logprior_func unblocks sampling cleanly
    infer_custom = _make_real_cpl_infer()
    infer_custom.Data[0]['me'].params['rf'].frozen = False
    infer_custom.logprior_func = lambda inf, theta: 0.0
    post_custom = infer_custom.emcee(
        nstep=4, discard=1, resume=False, savepath=str(tmp_path / 'mc_custom'), random_seed=3
    )
    assert post_custom.param_sample.shape[1] == 4

    rf.prior = unif(0.5, 2.0)
    post_rf = infer.emcee(
        nstep=4, discard=1, resume=False, savepath=str(tmp_path / 'mc_rf'), random_seed=5
    )
    assert post_rf.param_sample.shape[1] == 4

    # run_emcee rejects invalid nstep/discard before running or touching disk
    infer_mc = _make_real_cpl_infer()
    bad_dir = tmp_path / 'mc_bad'
    for bad_kw in (
        {'nstep': 0, 'discard': 0},
        {'nstep': False, 'discard': 0},
        {'nstep': 5, 'discard': -1},
        {'nstep': 5, 'discard': True},
        {'nstep': 5, 'discard': 5},
        {'nstep': 5, 'discard': 10},
    ):
        with pytest.raises(ValueError, match=r'nstep|discard'):
            infer_mc.emcee(resume=False, savepath=str(bad_dir), **bad_kw)
    assert not bad_dir.exists()

    # resuming with discard >= saved chain length fails before overwriting posterior_sample.txt
    ok_dir = tmp_path / 'mc_resume_guard'
    infer_mc.emcee(nstep=4, discard=1, resume=False, savepath=str(ok_dir), random_seed=11)
    saved_before = (ok_dir / '1-posterior_sample.txt').read_text()
    with pytest.raises(ValueError, match='resumed chain length'):
        infer_mc.emcee(nstep=10, discard=4, resume=True, savepath=str(ok_dir), random_seed=11)
    assert (ok_dir / '1-posterior_sample.txt').read_text() == saved_before

    # nested samplers reject invalid integer hyperparameters before mutating infer or disk
    prev_sample = infer_mc.posterior_sample.copy()
    guard_dir = tmp_path / 'nested_bad'
    for method_name, bad_kw in (
        ('multinest', {'nlive': 0}),
        ('multinest', {'nlive': 10, 'max_iter': True}),
        ('nautilus', {'nlive': 10, 'sampler_kwargs': {'n_batch': 0}}),
        ('nautilus', {'nlive': True}),
        ('ultranest', {'nlive': 10, 'run_kwargs': {'min_ess': 0}}),
        ('ultranest', {'nlive': 10, 'random_seed': -1}),
        ('ultranest', {'nlive': 10, 'random_seed': 1.5}),
        ('ultranest', {'nlive': 10, 'step_sampler': 'typo'}),
        ('dynesty', {'nlive': 0}),
        ('emcee', {'nstep': 4, 'discard': 1, 'resume': False, 'random_seed': 1.5}),
    ):
        with pytest.raises(ValueError):
            getattr(infer_mc, method_name)(savepath=str(guard_dir), **bad_kw)
    assert not guard_dir.exists()
    np.testing.assert_array_equal(infer_mc.posterior_sample, prev_sample)

    # emcee random_seed is reproducible without mutating global np.random state
    inf_s1 = _make_real_cpl_infer()
    inf_s2 = _make_real_cpl_infer()
    global_before = np.random.get_state()[1].copy()
    p1 = inf_s1.emcee(
        nstep=3, discard=1, resume=False, savepath=str(tmp_path / 'mc_s1'), random_seed=7
    )
    global_after = np.random.get_state()[1].copy()
    p2 = inf_s2.emcee(
        nstep=3, discard=1, resume=False, savepath=str(tmp_path / 'mc_s2'), random_seed=7
    )
    np.testing.assert_array_equal(global_before, global_after)
    np.testing.assert_array_equal(p1.posterior_sample, p2.posterior_sample)


def test_multinest_ins_fallback_overwrites_stale_stats_and_max_iter_zero_is_unlimited(
    tmp_path, monkeypatch
):
    (tmp_path / '1-posterior_stats.json').write_text(
        json.dumps({'nested importance sampling global log-evidence': -209.36})
    )
    (tmp_path / '1-stats.dat').write_text(
        'Nested Sampling Global Log-Evidence : -0.286212E+05 +/- 0.123000E+01\n'
    )
    (tmp_path / '1-ev.dat').write_text('0.0\n' * 15)

    class FakeAnalyzer:
        def __init__(self, **kwargs):
            pass

        def get_stats(self):
            raise ValueError('could not convert subnormal INS string')

        def get_equal_weighted_posterior(self):
            return np.array([[0.1, 0.2, -5.0], [0.3, 0.4, -6.0]])

    monkeypatch.setitem(
        sys.modules,
        'pymultinest',
        SimpleNamespace(run=lambda **kwargs: None, Analyzer=FakeAnalyzer),
    )
    monkeypatch.setattr(analyzer_module, 'Posterior', lambda inf: inf)

    infer = _make_stub_infer(ndim=2)
    with pytest.warns(UserWarning, match='falling back to the plain nested-sampling'):
        res = infer.multinest(nlive=20, max_iter=0, resume=False, savepath=str(tmp_path))

    assert res.logevidence == pytest.approx(-28621.2)
    assert not (tmp_path / '1-max_iter_warning.txt').exists()
    persisted = json.loads((tmp_path / '1-posterior_stats.json').read_text())
    assert persisted['ins_fallback'] is True
    assert persisted['nested sampling global log-evidence'] == pytest.approx(-28621.2)
    assert 'nested importance sampling global log-evidence' not in persisted

    with pytest.raises(ValueError, match="'max_iter' must be >= 0"):
        infer.multinest(nlive=20, max_iter=-1, resume=False, savepath=str(tmp_path))
    with pytest.raises(ValueError, match="'max_iter' must be an integer"):
        infer.multinest(nlive=20, max_iter=1.5, resume=False, savepath=str(tmp_path))


@pytest.mark.parametrize(
    'ins_val,ins_err',
    [(np.nan, 0.2), (-209.0, np.nan)],
)
def test_multinest_nonfinite_parseable_ins_falls_back_cleanly_in_object_and_json(
    tmp_path, monkeypatch, ins_val, ins_err
):
    stats = {
        'nested sampling global log-evidence': -209.5,
        'nested sampling global log-evidence error': 0.32,
        'nested importance sampling global log-evidence': ins_val,
        'nested importance sampling global log-evidence error': ins_err,
    }

    class FakeAnalyzer:
        def __init__(self, **kwargs):
            pass

        def get_stats(self):
            return stats

        def get_equal_weighted_posterior(self):
            return np.array([[0.1, 0.2, -5.0], [0.3, 0.4, -6.0]])

    monkeypatch.setitem(
        sys.modules,
        'pymultinest',
        SimpleNamespace(run=lambda **kwargs: None, Analyzer=FakeAnalyzer),
    )
    monkeypatch.setattr(analyzer_module, 'Posterior', lambda inf: inf)

    infer = _make_stub_infer(ndim=2)
    res = infer.multinest(nlive=20, resume=False, savepath=str(tmp_path))
    assert res.logevidence == pytest.approx(-209.5)
    assert res.logevidence_err == pytest.approx(0.32)
    raw = (tmp_path / '1-posterior_stats.json').read_text()
    assert 'NaN' not in raw
    persisted = json.loads(raw)
    assert persisted['ins_fallback'] is True
    assert persisted['nested sampling global log-evidence'] == pytest.approx(-209.5)


def test_multinest_rejects_double_nonfinite_ins_and_plain_evidence(tmp_path, monkeypatch):
    stats = {
        'nested sampling global log-evidence': np.nan,
        'nested sampling global log-evidence error': 0.3,
        'nested importance sampling global log-evidence': np.nan,
        'nested importance sampling global log-evidence error': 0.2,
    }

    class FakeAnalyzer:
        def __init__(self, **kwargs):
            pass

        def get_stats(self):
            return stats

        def get_equal_weighted_posterior(self):
            return np.array([[0.1, 0.2, -5.0]])

    monkeypatch.setitem(
        sys.modules,
        'pymultinest',
        SimpleNamespace(run=lambda **kwargs: None, Analyzer=FakeAnalyzer),
    )

    infer = _make_stub_infer(ndim=2)
    with pytest.raises(RuntimeError, match='non-finite log-evidence'):
        infer.multinest(nlive=20, resume=False, savepath=str(tmp_path))
    assert not (tmp_path / '1-posterior_sample.txt').exists()
    assert not (tmp_path / '1-posterior_stats.json').exists()


@pytest.mark.parametrize('saved_ndim', [1, 3])
def test_multinest_resume_rejects_changed_ndim_before_touching_outputs(
    tmp_path, monkeypatch, saved_ndim
):
    live_row = '  '.join(['0.5'] * saved_ndim + ['-10.0', '1'])
    (tmp_path / '1-phys_live.points').write_text(live_row + '\n')
    (tmp_path / '1-max_iter_warning.txt').write_text('previous cap\n')

    def run(**kwargs):
        raise AssertionError('MultiNest must not start on a mismatched resume')

    monkeypatch.setitem(sys.modules, 'pymultinest', SimpleNamespace(run=run, Analyzer=None))
    infer = _make_stub_infer(ndim=2)
    infer.posterior_sample = np.zeros((3, 2))
    with pytest.raises(ValueError, match=rf'dimension \({saved_ndim}\) does not match .* \(2\)'):
        infer.multinest(nlive=20, savepath=str(tmp_path))

    assert infer.posterior_sample.shape == (3, 2)
    assert (tmp_path / '1-max_iter_warning.txt').read_text() == 'previous cap\n'


def test_multinest_resume_rejects_changed_nlive_before_touching_outputs(tmp_path, monkeypatch):
    live_rows = ['  '.join(['0.5', '0.5', '-10.0', '1'])] * 3
    (tmp_path / '1-phys_live.points').write_text('\n'.join(live_rows) + '\n')

    def run(**kwargs):
        raise AssertionError('MultiNest must not start on a mismatched resume')

    monkeypatch.setitem(sys.modules, 'pymultinest', SimpleNamespace(run=run, Analyzer=None))
    infer = _make_stub_infer(ndim=2)
    infer.posterior_sample = np.zeros((3, 2))
    with pytest.raises(ValueError, match=r'live points \(3\) do not match nlive \(20\)'):
        infer.multinest(nlive=20, savepath=str(tmp_path))

    assert infer.posterior_sample.shape == (3, 2)


def test_multinest_warnings_point_at_the_user_call(tmp_path, monkeypatch):
    def run(**kwargs):
        (tmp_path / '1-ev.dat').write_text('0.0\n' * kwargs['max_iter'])

    class FakeAnalyzer:
        def __init__(self, **kwargs):
            pass

        def get_stats(self):
            raise ValueError('could not convert subnormal INS string')

        def get_equal_weighted_posterior(self):
            return np.array([[0.1, 0.2, -5.0], [0.3, 0.4, -6.0]])

    (tmp_path / '1-stats.dat').write_text(
        'Nested Sampling Global Log-Evidence : -0.286212E+05 +/- 0.123000E+01\n'
    )
    monkeypatch.setitem(sys.modules, 'pymultinest', SimpleNamespace(run=run, Analyzer=FakeAnalyzer))
    monkeypatch.setattr(analyzer_module, 'Posterior', lambda inf: inf)
    infer = _make_stub_infer(ndim=2)

    for resume, cap_text in ((False, 'stopped at the max_iter cap'), (True, 'hit max_iter')):
        with pytest.warns(UserWarning) as caught:
            infer.multinest(nlive=20, max_iter=5, resume=resume, savepath=str(tmp_path))
        texts = [str(w.message) for w in caught]
        assert any(cap_text in text for text in texts)
        assert any('falling back to the plain' in text for text in texts)
        assert {w.filename for w in caught} == {__file__}


def test_multinest_run_kwargs_fill_defaults_and_forward_extras(tmp_path, monkeypatch):
    """Verify sampling_efficiency and multimodal defaults can be overridden via run_kwargs."""

    captured = []

    def run(**kwargs):
        captured.append(kwargs)

    class FakeAnalyzer:
        def __init__(self, **kwargs):
            pass

        def get_stats(self):
            return {
                'nested importance sampling global log-evidence': -1.0,
                'nested importance sampling global log-evidence error': 0.1,
                'global evidence': -1.0,
                'global evidence error': 0.1,
            }

        def get_equal_weighted_posterior(self):
            return np.array([[0.1, 0.2, -5.0], [0.3, 0.4, -6.0]])

    (tmp_path / '1-stats.dat').write_text(
        'Nested Sampling Global Log-Evidence : -0.100000E+01 +/- 0.100000E+00\n'
    )
    monkeypatch.setitem(sys.modules, 'pymultinest', SimpleNamespace(run=run, Analyzer=FakeAnalyzer))
    monkeypatch.setattr(analyzer_module, 'Posterior', lambda inf: inf)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        _make_stub_infer(ndim=2).multinest(nlive=20, resume=False, savepath=str(tmp_path))
        _make_stub_infer(ndim=2).multinest(
            nlive=20,
            resume=False,
            savepath=str(tmp_path),
            run_kwargs={'sampling_efficiency': 0.8, 'evidence_tolerance': 0.1},
        )

    assert captured[0]['sampling_efficiency'] == pytest.approx(0.3)
    assert captured[0]['multimodal'] is False
    assert 'evidence_tolerance' not in captured[0]
    assert captured[1]['sampling_efficiency'] == pytest.approx(0.8)
    assert captured[1]['evidence_tolerance'] == pytest.approx(0.1)
    assert captured[1]['multimodal'] is False

    with pytest.raises(TypeError):
        _make_stub_infer(ndim=2).multinest(
            nlive=20, resume=False, savepath=str(tmp_path), run_kwargs={'n_dims': 3}
        )


def test_emcee_forwards_sampler_and_run_kwargs(tmp_path):
    emcee = pytest.importorskip('emcee')
    infer = _make_real_cpl_infer()
    post = infer.emcee(
        nstep=4,
        discard=1,
        resume=False,
        savepath=str(tmp_path),
        random_seed=3,
        sampler_kwargs={'moves': emcee.moves.DEMove()},
        run_kwargs={'thin_by': 2, 'progress': False},
    )
    assert post.mcmc_chain.shape == (4, 32, 3)
    assert post.posterior_sample.shape == (3 * 32, 3)


def test_emcee_multiworker_runs_and_returns_valid_posterior(tmp_path):
    infer = _make_real_cpl_infer()
    post = infer.emcee(
        nstep=6,
        discard=2,
        resume=False,
        savepath=str(tmp_path),
        random_seed=11,
        n_workers=2,
    )
    assert post.sampler_type == 'mcmc'
    assert post.mcmc_chain.shape == (6, 32, 3)
    assert post.posterior_sample.shape == (4 * 32, 3)
    assert (tmp_path / '1-posterior_sample.txt').exists()
    assert (tmp_path / '1-.npz').exists()


def test_emcee_rejects_posinf_consistently_in_single_and_multi_worker(tmp_path):
    def loglike_with_posinf(infer, theta):
        vals = np.full(infer.npoint, -0.01 * float(np.sum(np.asarray(theta) ** 2)))
        if theta[0] > -1.0:
            vals[0] = np.inf

        return vals

    for workers in (1, 2):
        infer = _make_real_cpl_infer()
        infer.free_par[1].val = -1.5
        infer.loglike_func = loglike_with_posinf
        post = infer.emcee(
            nstep=12,
            discard=4,
            resume=False,
            savepath=str(tmp_path / f'w{workers}'),
            random_seed=13,
            n_workers=workers,
        )
        assert not np.any(np.isposinf(post.loglike_sample))


def test_emcee_resume_multiworker_does_not_serialize_chain_into_worker_blob(tmp_path, monkeypatch):
    infer = _make_real_cpl_infer()
    post1 = infer.emcee(
        nstep=5,
        discard=2,
        resume=False,
        savepath=str(tmp_path),
        random_seed=29,
        n_workers=1,
    )

    seen_attrs = {}
    orig_serialize = _pool._serialize_infer

    def spy_serialize(obj):
        seen_attrs['has_mcmc_chain'] = 'mcmc_chain' in obj.__dict__
        seen_attrs['has_posterior_sample'] = 'posterior_sample' in obj.__dict__

        return orig_serialize(obj)

    monkeypatch.setattr(_pool, '_serialize_infer', spy_serialize)

    post2 = infer.emcee(
        nstep=5,
        discard=2,
        resume=True,
        savepath=str(tmp_path),
        random_seed=29,
        n_workers=2,
    )

    assert seen_attrs == {'has_mcmc_chain': False, 'has_posterior_sample': False}
    assert hasattr(infer, 'mcmc_chain') and hasattr(infer, 'posterior_sample')
    np.testing.assert_array_equal(post2.pointwise_loglike_sample, post1.pointwise_loglike_sample)
    np.testing.assert_array_equal(post2.logprior_sample, post1.logprior_sample)


def test_emcee_resume_checks_ndim(tmp_path):
    inf_mc = _make_real_cpl_infer()
    mc_dir = tmp_path / 'mc_dim'
    inf_mc.emcee(nstep=4, discard=1, resume=False, savepath=str(mc_dir), random_seed=13)
    saved_txt = (mc_dir / '1-posterior_sample.txt').read_text()

    inf_mc.Model[0].params[r'$\alpha$'].frozen_at(-1.0)
    with pytest.raises(ValueError, match='dimension'):
        inf_mc.emcee(nstep=8, discard=1, resume=True, savepath=str(mc_dir), random_seed=13)
    assert (mc_dir / '1-posterior_sample.txt').read_text() == saved_txt


def test_emcee_resume_records_the_reused_chain_length(tmp_path):
    infer = _make_real_cpl_infer()
    infer.emcee(nstep=4, discard=1, resume=False, savepath=str(tmp_path), random_seed=11)

    with pytest.warns(UserWarning, match='resumed chain has 4 steps, not the requested 1000'):
        infer.emcee(nstep=1000, discard=1, resume=True, savepath=str(tmp_path), random_seed=11)

    assert json.loads((tmp_path / '1-nstep.json').read_text()) == 4


def test_emcee_verbose_controls_progress_and_stays_silent_by_default(tmp_path, capfd, monkeypatch):
    import emcee

    sig = inspect.signature(BayesInfer.emcee)
    assert list(sig.parameters)[1:] == [
        'nstep',
        'discard',
        'n_workers',
        'resume',
        'verbose',
        'savepath',
        'random_seed',
        'sampler_kwargs',
        'run_kwargs',
    ]
    assert sig.parameters['verbose'].default is False

    # default verbose=False produces neither stdout nor stderr progress bar
    capfd.readouterr()
    infer = _make_real_cpl_infer()
    infer.emcee(nstep=3, discard=1, resume=False, savepath=str(tmp_path / 'quiet'), random_seed=5)
    captured = capfd.readouterr()
    assert captured.out == ''
    assert captured.err == ''

    # verbose=True forwards progress=True, while explicit run_kwargs['progress'] takes precedence
    seen_progress = []
    orig_run_mcmc = emcee.EnsembleSampler.run_mcmc

    def spy_run_mcmc(self, *args, **kwargs):
        seen_progress.append(kwargs.get('progress'))
        kwargs['progress'] = False

        return orig_run_mcmc(self, *args, **kwargs)

    monkeypatch.setattr(emcee.EnsembleSampler, 'run_mcmc', spy_run_mcmc)
    infer.emcee(
        nstep=3,
        discard=1,
        resume=False,
        verbose=True,
        savepath=str(tmp_path / 'loud'),
        random_seed=5,
    )
    infer.emcee(
        nstep=3,
        discard=1,
        resume=False,
        verbose=True,
        savepath=str(tmp_path / 'override_false'),
        random_seed=5,
        run_kwargs={'progress': False},
    )
    infer.emcee(
        nstep=3,
        discard=1,
        resume=False,
        verbose=False,
        savepath=str(tmp_path / 'override_true'),
        random_seed=5,
        run_kwargs={'progress': True},
    )
    assert seen_progress == [True, False, True]


def test_emcee_resume_notice_and_silent_default(tmp_path, capfd):
    infer = _make_real_cpl_infer()
    mc_dir = tmp_path / 'mc'
    capfd.readouterr()
    infer.emcee(nstep=4, discard=1, resume=True, savepath=str(mc_dir), random_seed=3)
    assert capfd.readouterr().out == ''

    infer.emcee(nstep=4, discard=1, resume=True, savepath=str(mc_dir), random_seed=3)
    assert capfd.readouterr().out.strip().splitlines() == [
        f'[emcee] analysing data from {mc_dir / "1-.npz"}'
    ]

    infer.emcee(nstep=4, discard=1, resume=False, savepath=str(mc_dir), random_seed=3)
    assert capfd.readouterr().out == ''


def test_bayesinfer_prior_subclass_overrides_skip_par_prior_check_in_emcee(tmp_path):
    sub_inf = _make_method_override_infer()
    post_sub_mc = sub_inf.emcee(
        nstep=4, discard=1, resume=False, savepath=str(tmp_path / 'sub_mc'), random_seed=5
    )

    assert post_sub_mc.param_sample.shape[1] == 2


def test_multiworker_emcee_and_mocked_nested_precompute_posterior_bit_for_bit(
    tmp_path, monkeypatch
):
    # real emcee n_workers=2 (fresh and resumed) matches serial Posterior bit-for-bit
    infer_mc = _make_real_cpl_infer()
    post_mc = infer_mc.emcee(
        nstep=5,
        discard=2,
        resume=False,
        savepath=str(tmp_path / 'mc'),
        random_seed=23,
        n_workers=2,
    )
    post_mc_resumed = infer_mc.emcee(
        nstep=5,
        discard=2,
        resume=True,
        savepath=str(tmp_path / 'mc'),
        random_seed=23,
        n_workers=2,
    )
    infer_mc_ref = _make_real_cpl_infer()
    infer_mc_ref.sampler_type = 'mcmc'
    infer_mc_ref.mcmc_chain = post_mc.mcmc_chain.copy()
    infer_mc_ref.posterior_sample = post_mc.posterior_sample.copy()
    post_mc_ref = analyzer_module.Posterior(infer_mc_ref)
    for post in (post_mc, post_mc_resumed):
        assert '_precomputed_posterior_eval' not in post.__dict__
        np.testing.assert_array_equal(
            post.pointwise_loglike_sample, post_mc_ref.pointwise_loglike_sample
        )
        np.testing.assert_array_equal(post.logprior_sample, post_mc_ref.logprior_sample)

    # mocked nautilus and ultranest with n_workers=2 bypass serial Posterior evaluation
    fixed_samples = np.array(
        [
            [-1.1, 2.0, -0.2],
            [-0.9, 2.2, 0.1],
            [-1.2, 1.9, -0.4],
            [-0.8, 2.3, 0.0],
            [-1.0, 2.1, -0.1],
            [-1.05, 2.05, -0.15],
        ],
        dtype=float,
    )
    infer_ref = _make_real_cpl_infer()
    infer_ref.sampler_type = 'nested'
    infer_ref.posterior_sample = fixed_samples.copy()
    post_fixed_ref = analyzer_module.Posterior(infer_ref)

    def _forbid_serial(self):
        raise AssertionError('Expected parallel precomputation instead of serial Posterior eval')

    monkeypatch.setattr(
        analyzer_module.SampleAnalyzer, '_calc_pointwise_loglike_sample', _forbid_serial
    )
    monkeypatch.setattr(analyzer_module.SampleAnalyzer, '_calc_logprior_sample', _forbid_serial)

    class FakeNautilusSampler:
        def __init__(self, prior, likelihood, n_dim, **kwargs):
            self.n_eff = float(len(fixed_samples))
            self.log_z = -12.3

        def run(self, **kwargs):
            return np.bool_(True)

        def posterior(self):
            return fixed_samples.copy(), np.zeros(len(fixed_samples)), np.zeros(len(fixed_samples))

    monkeypatch.setitem(sys.modules, 'nautilus', SimpleNamespace(Sampler=FakeNautilusSampler))
    infer_naut = _make_real_cpl_infer()
    post_naut = infer_naut.nautilus(
        nlive=20,
        neff=len(fixed_samples),
        n_workers=2,
        savepath=None,
        random_seed=7,
    )
    assert '_precomputed_posterior_eval' not in infer_naut.__dict__
    assert '_precomputed_posterior_eval' not in post_naut.__dict__
    expected_pw = np.vstack(
        [infer_ref.calc_pointwise_loglike(r) for r in post_naut.posterior_sample]
    )
    np.testing.assert_array_equal(post_naut.pointwise_loglike_sample, expected_pw)

    class FakeUltraNestSampler:
        def __init__(self, param_names, loglike, transform=None, **kwargs):
            self.stepsampler = None

        def run(self, **kwargs):
            return {
                'logz': -12.3,
                'logzerr': 0.2,
                'ncall': 42,
                'ess': float(len(fixed_samples)),
                'samples': fixed_samples.copy(),
            }

    monkeypatch.setitem(
        sys.modules, 'ultranest', SimpleNamespace(ReactiveNestedSampler=FakeUltraNestSampler)
    )
    infer_un = _make_real_cpl_infer()
    post_un = infer_un.ultranest(nlive=20, n_workers=2, savepath=None, random_seed=7)
    assert '_precomputed_posterior_eval' not in infer_un.__dict__
    assert '_precomputed_posterior_eval' not in post_un.__dict__
    np.testing.assert_array_equal(
        post_un.pointwise_loglike_sample, post_fixed_ref.pointwise_loglike_sample
    )
    np.testing.assert_array_equal(post_un.logprior_sample, post_fixed_ref.logprior_sample)


def test_dynesty_static_rejects_repeated_dlogz_before_touching_state(monkeypatch):
    monkeypatch.setitem(sys.modules, 'dynesty', SimpleNamespace())
    infer = _make_stub_infer(ndim=2)
    infer.logevidence = -1.0

    with pytest.raises(TypeError, match="must not repeat 'dlogz'"):
        infer.dynesty(nlive=40, savepath=None, run_kwargs={'dlogz': 0.1})

    assert infer.logevidence == -1.0


def test_ultranest_and_dynesty_no_longer_take_advanced_options():
    infer = _make_stub_infer(ndim=2)
    for method_name, removed_kw in (
        ('ultranest', {'frac_remain': 0.1}),
        ('ultranest', {'min_ess': 100}),
        ('dynesty', {'bound': 'single'}),
    ):
        with pytest.raises(TypeError):
            getattr(infer, method_name)(savepath=None, **removed_kw)


def test_dynesty3_actual_config_extracts_sampling_object_names():
    class UniformBoundSampler:
        pass

    class UnitCubeSampler:
        pass

    class RWalkSampler:
        pass

    class SliceSampler:
        pass

    class RSliceSampler:
        pass

    class HSliceSampler:
        pass

    class CustomMySampler:
        pass

    # dynesty 3.x static: no .method attribute, uses .sampling instance
    for cls, expected in (
        (UniformBoundSampler, 'unif'),
        (UnitCubeSampler, 'unif'),
        (RWalkSampler, 'rwalk'),
        (SliceSampler, 'slice'),
        (RSliceSampler, 'rslice'),
        (HSliceSampler, 'hslice'),
        (CustomMySampler, 'CustomMySampler'),
    ):
        static_sampler = SimpleNamespace(nlive=64, bounding='multi', sampling=cls())
        nlive, bound, sample = dynesty_mod._inspect_dynesty_config(
            static_sampler, SimpleNamespace(), False, 10, 'single', 'auto'
        )
        assert (nlive, bound, sample) == (64, 'multi', expected)

    # dynesty 3.x dynamic: .sampling on inner sampler, batch_nlive on results
    inner = SimpleNamespace(bounding='balls', sampling=RSliceSampler())
    dyn_sampler = SimpleNamespace(nlive0=40, bounding=None, sampler=inner)
    dyn_results = SimpleNamespace(batch_nlive=np.array([48, 24]))
    assert dynesty_mod._inspect_dynesty_config(
        dyn_sampler, dyn_results, True, 10, 'single', 'auto'
    ) == (
        48,
        'balls',
        'rslice',
    )

    # dynesty 3.x bound object instance (e.g. Ellipsoid) must not emit memory address
    class Ellipsoid:
        pass

    bound_obj = Ellipsoid()
    obj_static = SimpleNamespace(nlive=32, bounding=bound_obj, sampling=UniformBoundSampler())
    _, bound_str_static, _ = dynesty_mod._inspect_dynesty_config(
        obj_static, SimpleNamespace(), False, 10, bound_obj, 'auto'
    )
    assert bound_str_static == 'Ellipsoid'
    assert '0x' not in bound_str_static

    obj_dyn = SimpleNamespace(
        nlive0=32,
        bounding=None,
        sampler=SimpleNamespace(bounding=bound_obj, sampling=UniformBoundSampler()),
    )
    _, bound_str_dyn, _ = dynesty_mod._inspect_dynesty_config(
        obj_dyn, SimpleNamespace(batch_nlive=np.array([32])), True, 10, bound_obj, 'auto'
    )
    assert bound_str_dyn == 'Ellipsoid'
    assert '0x' not in bound_str_dyn

    # dynesty 2.x .method still wins when present
    v2_sampler = SimpleNamespace(nlive=50, bounding='multi', method='rwalk')
    assert dynesty_mod._inspect_dynesty_config(
        v2_sampler, SimpleNamespace(), False, 10, 'single', 'auto'
    ) == (
        50,
        'multi',
        'rwalk',
    )


def test_nautilus_missing_dependency_message(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'nautilus':
            raise ImportError('No module named nautilus')

        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', fake_import)
    infer = _make_stub_infer()
    with pytest.raises(ImportError, match='pip install nautilus-sampler'):
        infer.nautilus(savepath=None)


@pytest.mark.parametrize('run_return', [False, np.bool_(False)])
def test_nautilus_rejects_1d_and_unconverged_run(tmp_path, monkeypatch, run_return):
    class UnconvergedNautilus:
        def __init__(self, prior, likelihood, **kwargs):
            self.log_z = -16562.0
            self.n_eff = 1.0

        def run(self, **kwargs):
            return run_return

        def posterior(self):
            return np.zeros((1, 2)), np.zeros(1), np.zeros(1)

    monkeypatch.setitem(sys.modules, 'nautilus', SimpleNamespace(Sampler=UnconvergedNautilus))

    infer_1d = _make_stub_infer(ndim=1)
    with pytest.raises(ValueError, match='at least 2 free parameters'):
        infer_1d.nautilus(savepath=None)

    infer_2d = _make_stub_infer(ndim=2)
    with pytest.raises(RuntimeError, match='before reaching convergence'):
        infer_2d.nautilus(savepath=str(tmp_path))
    assert not hasattr(infer_2d, 'posterior_sample')
    assert not (tmp_path / '1-posterior_sample.txt').exists()


def test_nautilus_advanced_options_override_through_kwargs(tmp_path, monkeypatch):
    """Verify n_batch, f_live, and discard_exploration defaults override via kwargs dicts."""

    captured = {}

    class FakeNautilusSampler:
        def __init__(self, prior, likelihood, **kwargs):
            captured['init_kwargs'] = kwargs
            self.log_z = -1.0
            self.n_eff = 100.0

        def run(self, **kwargs):
            captured['run_kwargs'] = kwargs

            return True

        def posterior(self):
            pts = np.random.default_rng(0).normal(size=(40, 2))

            return pts, np.zeros(40), np.zeros(40)

    monkeypatch.setitem(sys.modules, 'nautilus', SimpleNamespace(Sampler=FakeNautilusSampler))
    monkeypatch.setattr(analyzer_module, 'Posterior', lambda inf: inf)
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        'find_spec',
        lambda name, *a, **kw: object() if name == 'h5py' else orig_find_spec(name, *a, **kw),
    )

    _make_stub_infer(ndim=2).nautilus(nlive=50, resume=False, savepath=None, n_workers=1)
    assert captured['init_kwargs']['n_batch'] == 100
    assert captured['run_kwargs']['f_live'] == pytest.approx(0.01)
    assert captured['run_kwargs']['discard_exploration'] is True

    _make_stub_infer(ndim=2).nautilus(
        nlive=50,
        resume=False,
        savepath=str(tmp_path),
        sampler_kwargs={'n_batch': 32},
        run_kwargs={'f_live': 0.05, 'discard_exploration': False},
    )
    assert captured['init_kwargs']['n_batch'] == 32
    assert captured['run_kwargs']['f_live'] == pytest.approx(0.05)
    assert captured['run_kwargs']['discard_exploration'] is False
    stats = json.loads((tmp_path / '1-nautilus_stats.json').read_text())
    assert stats['f_live'] == pytest.approx(0.05)
    assert stats['discard_exploration'] is False

    for removed_kw in ({'nbatch': 64}, {'f_live': 0.1}, {'discard_exploration': False}):
        with pytest.raises(TypeError):
            _make_stub_infer(ndim=2).nautilus(savepath=None, **removed_kw)


def test_nautilus_driver_wiring_and_nonfinite_mapping(tmp_path, monkeypatch):
    captured = {}

    class FakeNautilusSampler:
        def __init__(self, prior, likelihood, **kwargs):
            captured['init_kwargs'] = kwargs
            u = np.array([[0.25, 0.75], [0.5, 0.5]])
            pts = prior(u)
            assert pts.shape == (2, 2)
            vals = likelihood(np.array([[0.0, 0.0], [np.nan, 0.0]]))
            captured['ll_vals'] = vals
            self.log_z = -4.25
            self.n_eff = 25.0

        def run(self, **kwargs):
            captured['run_kwargs'] = kwargs

            return True

        def posterior(self):
            rng = np.random.default_rng(0)
            pts = rng.normal(size=(60, 2))
            log_w = np.zeros(60)

            return pts, log_w, np.zeros(60)

    monkeypatch.setitem(sys.modules, 'nautilus', SimpleNamespace(Sampler=FakeNautilusSampler))
    monkeypatch.setattr(analyzer_module, 'Posterior', lambda inf: inf)
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        'find_spec',
        lambda name, *a, **kw: object() if name == 'h5py' else orig_find_spec(name, *a, **kw),
    )

    infer = _make_stub_infer(ndim=2)
    orig_ll = infer.calc_loglike
    infer.calc_loglike = lambda th: np.nan if np.any(np.isnan(th)) else orig_ll(th)

    res = infer.nautilus(
        nlive=120,
        neff=200,
        resume=False,
        sampler_kwargs={'n_batch': 64},
        savepath=str(tmp_path),
        random_seed=42,
    )

    assert captured['init_kwargs']['vectorized'] is True
    assert captured['init_kwargs']['pass_dict'] is False
    assert captured['init_kwargs']['pool'] is None
    assert captured['init_kwargs']['n_batch'] == 64
    assert captured['init_kwargs']['filepath'] == str(tmp_path / '1-nautilus.hdf5')
    assert captured['run_kwargs']['discard_exploration'] is True
    assert captured['run_kwargs']['f_live'] == pytest.approx(0.01)
    assert captured['ll_vals'][0] == pytest.approx(0.0)
    assert captured['ll_vals'][1] == -np.inf
    assert res.sampler_type == 'nested'
    assert res.logevidence == pytest.approx(-4.25)
    assert res.logevidence_err == pytest.approx(1.0 / np.sqrt(25.0))
    assert (tmp_path / '1-posterior_sample.txt').exists()
    stats = json.loads((tmp_path / '1-nautilus_stats.json').read_text())
    assert stats['sampler'] == 'nautilus'
    assert stats['converged'] is True
    assert stats['target_neff'] == pytest.approx(200.0)
    assert 'neff' not in stats


def test_nautilus_multiworker_shares_pool_and_handles_missing_h5py(tmp_path, monkeypatch):
    captured = {}

    class FakeNautilusSampler:
        def __init__(self, prior, likelihood, **kwargs):
            captured['pool'] = kwargs['pool']
            captured['filepath'] = kwargs['filepath']
            captured['ll_batch'] = likelihood(np.array([[-1.5, 2.3, 2.2], [-1.4, 2.2, 2.1]]))
            self.log_z = -210.0
            self.n_eff = 16.0

        def run(self, **kwargs):
            return True

        def posterior(self):
            return np.zeros((20, 3)), np.zeros(20), np.zeros(20)

    monkeypatch.setitem(sys.modules, 'nautilus', SimpleNamespace(Sampler=FakeNautilusSampler))
    monkeypatch.setattr(analyzer_module, 'Posterior', lambda inf: inf)
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        'find_spec',
        lambda name, *a, **kw: None if name == 'h5py' else orig_find_spec(name, *a, **kw),
    )

    infer = _make_real_cpl_infer()
    with pytest.warns(UserWarning, match='h5py is not installed'):
        res = infer.nautilus(n_workers=2, savepath=str(tmp_path), random_seed=1)

    assert isinstance(captured['pool'], tuple)
    assert captured['pool'][0] is None and captured['pool'][1] is not None
    assert captured['filepath'] is None
    assert captured['ll_batch'].shape == (2,)
    assert np.all(np.isfinite(captured['ll_batch']))
    assert res.posterior_sample.shape == (20, 3)


def test_ultranest_missing_dependency_message(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'ultranest':
            raise ImportError('No module named ultranest')

        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', fake_import)
    infer = _make_stub_infer()
    with pytest.raises(ImportError, match='pip install ultranest'):
        infer.ultranest(savepath=None)


def test_ultranest_driver_wiring_step_sampler_and_finite_guard(tmp_path, monkeypatch):
    captured = {}

    class FakeSliceSampler:
        def __init__(self, nsteps, generate_direction):
            self.nsteps = nsteps
            self.generate_direction = generate_direction

    class FakeReactiveNestedSampler:
        def __init__(self, param_names, loglike, transform=None, **kwargs):
            captured['param_names'] = param_names
            captured['init_kwargs'] = kwargs
            pts = transform(np.array([[0.5, 0.5], [0.25, 0.75]]))
            assert pts.shape == (2, 2)
            vals = loglike(np.array([[0.0, 0.0], [np.inf, 0.0]]))
            assert np.all(np.isfinite(vals))
            captured['ll_vals'] = vals
            self.stepsampler = None

        def run(self, **kwargs):
            captured['run_kwargs'] = kwargs
            captured['stepsampler'] = self.stepsampler

            return {
                'logz': -7.5,
                'logzerr': 0.15,
                'ncall': 1234,
                'ess': 50.0,
                'samples': np.ones((50, 2)),
            }

    fake_stepsampler_mod = SimpleNamespace(
        SliceSampler=FakeSliceSampler,
        generate_mixture_random_direction='mixture',
    )
    monkeypatch.setitem(
        sys.modules,
        'ultranest',
        SimpleNamespace(
            ReactiveNestedSampler=FakeReactiveNestedSampler,
            stepsampler=fake_stepsampler_mod,
        ),
    )
    monkeypatch.setitem(sys.modules, 'ultranest.stepsampler', fake_stepsampler_mod)
    monkeypatch.setattr(analyzer_module, 'Posterior', lambda inf: inf)

    infer = _make_stub_infer(ndim=2)
    orig_ll = infer.calc_loglike
    infer.calc_loglike = lambda th: -np.inf if np.any(np.isinf(th)) else orig_ll(th)

    res = infer.ultranest(
        nlive=100,
        step_sampler='slice',
        resume=False,
        savepath=str(tmp_path),
        random_seed=17,
    )

    assert captured['init_kwargs']['vectorized'] is True
    assert captured['init_kwargs']['resume'] == 'overwrite'
    assert captured['init_kwargs']['log_dir'] == str(tmp_path / '1-ultranest')
    assert captured['ll_vals'][1] == ultranest_mod._ULTRANEST_NONFINITE
    assert isinstance(captured['stepsampler'], FakeSliceSampler)
    assert res.sampler_type == 'nested'
    assert res.logevidence == pytest.approx(-7.5)
    assert res.logevidence_err == pytest.approx(0.15)
    assert res.posterior_sample.shape == (50, 2)
    assert (tmp_path / '1-posterior_sample.txt').exists()
    stats = json.loads((tmp_path / '1-ultranest_stats.json').read_text())
    assert stats['ncall'] == 1234

    with pytest.raises(ValueError, match='Unsupported step_sampler'):
        infer.ultranest(step_sampler='bogus', savepath=None)


def test_ultranest_seeds_and_restores_the_global_rng(monkeypatch):
    drawn = []

    class SeededSampler:
        def __init__(self, param_names, loglike, transform=None, **kwargs):
            pass

        def run(self, **kwargs):
            drawn.append(np.random.random())

            return {'logz': -1.0, 'logzerr': 0.1, 'samples': np.zeros((5, 2))}

    monkeypatch.setitem(
        sys.modules, 'ultranest', SimpleNamespace(ReactiveNestedSampler=SeededSampler)
    )
    monkeypatch.setattr(analyzer_module, 'Posterior', lambda inf: inf)

    saved_outer_state = np.random.get_state()
    try:
        np.random.seed(123)
        state_before = np.random.get_state()
        expected_next = np.random.random()
        np.random.set_state(state_before)

        _make_stub_infer(ndim=2).ultranest(savepath=None, random_seed=9)

        assert np.random.random() == expected_next
        np.random.seed(9)
        assert drawn == [np.random.random()]
    finally:
        np.random.set_state(saved_outer_state)


@pytest.mark.sampler
def test_dynesty_static_resume_preserves_provenance_and_updates_queue_size(tmp_path):
    dynesty = pytest.importorskip('dynesty')
    infer = _make_real_cpl_infer()
    p1 = infer.dynesty(
        nlive=50,
        sample='auto',
        dlogz=2.0,
        resume=False,
        savepath=str(tmp_path),
        random_seed=7,
    )
    assert p1.sampler_type == 'nested'
    assert np.isfinite(p1.logevidence)
    assert np.isfinite(p1.logevidence_err) and p1.logevidence_err > 0
    assert (tmp_path / '1-dynesty.save').exists()
    stats1 = json.loads((tmp_path / '1-dynesty_stats.json').read_text())
    assert stats1['nlive'] == 50
    assert stats1['bound'] == 'multi'
    assert stats1['dlogz'] == pytest.approx(2.0)

    # re-opening completed checkpoint with different kwargs preserves original provenance
    p2 = infer.dynesty(
        nlive=13,
        sample='rwalk',
        sampler_kwargs={'bound': 'single'},
        dlogz=0.001,
        resume=True,
        savepath=str(tmp_path),
        random_seed=7,
    )
    assert p2.logevidence == pytest.approx(p1.logevidence)
    np.testing.assert_allclose(p2.posterior_sample, p1.posterior_sample)
    stats2 = json.loads((tmp_path / '1-dynesty_stats.json').read_text())
    assert stats2['nlive'] == 50
    assert stats2['bound'] == 'multi'
    assert stats2['sample'] == stats1['sample']
    assert stats2['dlogz'] == pytest.approx(2.0)

    # restoring from 1 worker to 2 workers updates queue_size to 2
    with _pool.InferPool(infer, n_workers=2) as infer_pool:
        restored = dynesty.NestedSampler.restore(
            str(tmp_path / '1-dynesty.save'), pool=infer_pool.pool
        )
        dynesty_mod._sync_restored_queue_size(restored, infer_pool.pool, 2)
        assert restored.queue_size == 2
        dynesty_mod._sync_restored_queue_size(restored, None, None)
        assert restored.queue_size == 1


@pytest.mark.sampler
def test_dynesty_resume_rejects_changed_ndim_before_touching_state(tmp_path):
    pytest.importorskip('dynesty')
    infer = _make_real_cpl_infer()
    infer.par[1].frozen = True
    infer.dynesty(nlive=40, dlogz=3.0, savepath=str(tmp_path), random_seed=3)
    saved_sample = (tmp_path / '1-posterior_sample.txt').read_text()

    infer = _make_real_cpl_infer()
    with pytest.raises(ValueError, match=r'dimension \(2\) does not match .* \(3\)'):
        infer.dynesty(nlive=40, dlogz=3.0, savepath=str(tmp_path), random_seed=3)

    assert not hasattr(infer, 'posterior_sample')
    assert not hasattr(infer, 'logevidence')
    assert (tmp_path / '1-posterior_sample.txt').read_text() == saved_sample


@pytest.mark.sampler
def test_dynesty_dynamic_and_in_memory_mode(tmp_path):
    pytest.importorskip('dynesty')
    infer = _make_real_cpl_infer()
    p_static = infer.dynesty(
        nlive=35,
        dlogz=2.5,
        resume=False,
        savepath=str(tmp_path),
        random_seed=5,
    )
    post = infer.dynesty(
        nlive=40,
        dynamic=True,
        dlogz=2.5,
        resume=False,
        savepath=str(tmp_path),
        random_seed=5,
        run_kwargs={'maxbatch': 1, 'dlogz_init': 1.5},
    )
    assert post.sampler_type == 'nested'
    assert np.isfinite(post.logevidence)
    assert (tmp_path / '1-dynesty_dynamic.save').exists()
    dyn_stats = json.loads((tmp_path / '1-dynesty_dynamic_stats.json').read_text())
    assert dyn_stats['dynamic'] is True
    assert dyn_stats['nlive'] == 40
    assert dyn_stats['dlogz'] == pytest.approx(1.5)

    p_static_resumed = infer.dynesty(
        nlive=13,
        dlogz=0.01,
        resume=True,
        savepath=str(tmp_path),
        random_seed=5,
    )
    assert p_static_resumed.logevidence == pytest.approx(p_static.logevidence)
    stat_stats = json.loads((tmp_path / '1-dynesty_stats.json').read_text())
    assert stat_stats['nlive'] == 35
    assert stat_stats['dlogz'] == pytest.approx(2.5)

    post_mem = infer.dynesty(
        nlive=40,
        dlogz=3.0,
        resume=False,
        savepath=None,
        random_seed=5,
    )
    assert np.isfinite(post_mem.logevidence)


@pytest.mark.sampler
def test_dynesty_multiworker_on_real_cpl(tmp_path):
    pytest.importorskip('dynesty')
    infer = _make_real_cpl_infer()
    post = infer.dynesty(
        nlive=50,
        dlogz=2.5,
        n_workers=2,
        resume=False,
        savepath=str(tmp_path),
        random_seed=9,
    )
    assert post.sampler_type == 'nested'
    assert np.isfinite(post.logevidence)
    assert post.posterior_sample.shape[1] == 3


@pytest.mark.sampler
def test_dynesty_switch_to_emcee_clears_stale_evidence(tmp_path):
    pytest.importorskip('dynesty')
    infer = _make_real_cpl_infer()
    p_ns = infer.dynesty(nlive=40, dlogz=3.0, savepath=None, random_seed=3)
    assert np.isfinite(p_ns.logevidence)

    p_mc = infer.emcee(nstep=4, discard=1, resume=False, savepath=str(tmp_path), random_seed=3)
    assert p_mc.sampler_type == 'mcmc'
    assert not hasattr(infer, 'logevidence')
    assert not hasattr(p_mc, 'logevidence')


@pytest.mark.sampler
def test_multiworker_dynesty_precomputes_posterior_bit_for_bit(tmp_path):
    pytest.importorskip('dynesty')
    infer_dyn = _make_real_cpl_infer()
    post_dyn = infer_dyn.dynesty(
        nlive=40,
        dlogz=3.0,
        n_workers=2,
        resume=False,
        savepath=str(tmp_path / 'dyn'),
        random_seed=19,
    )
    assert '_precomputed_posterior_eval' not in infer_dyn.__dict__
    assert '_precomputed_posterior_eval' not in post_dyn.__dict__

    infer_dyn_ref = _make_real_cpl_infer()
    infer_dyn_ref.sampler_type = 'nested'
    infer_dyn_ref.posterior_sample = post_dyn.posterior_sample.copy()
    post_dyn_ref = analyzer_module.Posterior(infer_dyn_ref)
    np.testing.assert_array_equal(
        post_dyn.pointwise_loglike_sample, post_dyn_ref.pointwise_loglike_sample
    )
    np.testing.assert_array_equal(post_dyn.logprior_sample, post_dyn_ref.logprior_sample)


@pytest.mark.sampler
def test_posterior_serial_reconstruction_preserves_bayesinfer_subclass_overrides(tmp_path):
    pytest.importorskip('dynesty')
    me = DataUnit(
        src=example_path('quickstart', 'me.src'),
        bkg=example_path('quickstart', 'me.bkg'),
        rsp=example_path('quickstart', 'me.rsp'),
        notc=[8, 900],
        stat='pgstat',
        grpg={'min_evt': 20},
    )
    infer = _ShiftedBayesInfer([(Data([('me', me)]), cpl())])
    post_parallel = infer.dynesty(
        nlive=40,
        dlogz=3.0,
        n_workers=2,
        resume=False,
        savepath=str(tmp_path),
        random_seed=17,
    )
    post_serial = analyzer_module.Posterior(infer)
    np.testing.assert_array_equal(
        post_serial.pointwise_loglike_sample, post_parallel.pointwise_loglike_sample
    )
    np.testing.assert_array_equal(post_serial.logprior_sample, post_parallel.logprior_sample)
    np.testing.assert_array_equal(post_serial.loglike_sample, post_parallel.loglike_sample)
    assert post_serial.waic()['elpd_waic'] == pytest.approx(post_parallel.waic()['elpd_waic'])


@pytest.mark.sampler
def test_concurrent_dynesty_threads_do_not_cross_bind_worker_infer():
    pytest.importorskip('dynesty')

    def make_thread_infer(offset, owner, wrong_calls):
        inf = _make_real_cpl_infer()
        inf.Model[0].params[r'$\alpha$'].frozen_at(-1.0)
        inf.Model[0].params['log$E_p$'].frozen_at(2.0)
        tid_holder = []

        def loglike(_self, theta):
            if tid_holder and threading.get_ident() != tid_holder[0]:
                wrong_calls.append(owner)

            return np.full(inf.npoint, offset - 0.5 * float(theta[0] ** 2))

        inf.loglike_func = loglike

        return inf, tid_holder

    wrong = []
    inf_a, tid_a = make_thread_infer(-1.0, 'A', wrong)
    inf_b, tid_b = make_thread_infer(-5.0, 'B', wrong)
    barrier = threading.Barrier(2)
    out = {}

    def worker(tag, inf, holder):
        holder.append(threading.get_ident())
        barrier.wait()
        out[tag] = inf.dynesty(
            nlive=25, dlogz=0.5, savepath=None, resume=False, random_seed=7, n_workers=1
        )

    t1 = threading.Thread(target=worker, args=('A', inf_a, tid_a))
    t2 = threading.Thread(target=worker, args=('B', inf_b, tid_b))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert wrong == []
    assert out['A'].lnZ - out['B'].lnZ == pytest.approx(4.0 * inf_a.npoint, abs=0.5)


@pytest.mark.sampler
def test_bayesinfer_prior_subclass_overrides_skip_par_prior_check_in_dynesty():
    pytest.importorskip('dynesty')
    sub_inf = _make_method_override_infer()
    post_sub_ns = sub_inf.dynesty(
        nlive=20, dlogz=2.0, savepath=None, resume=False, random_seed=5, n_workers=1
    )

    assert post_sub_ns.param_sample.shape[1] == 2


@pytest.mark.sampler
def test_prior_buffer_reuse_in_dynesty():
    pytest.importorskip('dynesty')

    def run_dynesty(copy_buf):
        inf = _make_real_cpl_infer()
        inf.Model[0].params[r'$\alpha$'].frozen_at(-1.0)
        buf = np.empty(2, dtype=float)

        def transform(_self, cube):
            u_arr = np.asarray(cube, dtype=float)
            vals = np.array([1.5 + u_arr[0], -1.0 + 2.0 * u_arr[1]], dtype=float)
            if copy_buf:
                return vals
            buf[:] = vals

            return buf

        inf.prior_transform_func = transform

        return inf.dynesty(
            nlive=25, dlogz=1.5, savepath=None, resume=False, random_seed=19, n_workers=1
        )

    post_copy = run_dynesty(True)
    post_reuse = run_dynesty(False)
    assert np.unique(post_reuse.param_sample, axis=0).shape[0] > 15
    np.testing.assert_allclose(post_reuse.param_sample, post_copy.param_sample, rtol=1e-12)
    assert post_reuse.lnZ == pytest.approx(post_copy.lnZ, rel=1e-12)


@pytest.mark.sampler
def test_dynesty_resume_ndim_mismatch_keeps_previous_results(tmp_path):
    pytest.importorskip('dynesty')
    infer = _make_real_cpl_infer()
    infer.par[1].frozen = True
    infer.dynesty(nlive=40, dlogz=3.0, savepath=str(tmp_path), random_seed=3)
    logz_before = infer.logevidence

    infer.par[1].frozen = False
    with pytest.raises(ValueError, match=r'dimension \(2\) does not match .* \(3\)'):
        infer.dynesty(nlive=40, dlogz=3.0, savepath=str(tmp_path), random_seed=3)

    assert infer.logevidence == logz_before


@pytest.mark.sampler
def test_dynesty_resume_notice_and_silent_default(tmp_path, capfd):
    pytest.importorskip('dynesty')
    infer = _make_real_cpl_infer()
    dy_dir = tmp_path / 'dy'
    capfd.readouterr()
    infer.dynesty(nlive=40, dlogz=3.0, resume=True, savepath=str(dy_dir), random_seed=3)
    assert capfd.readouterr().out == ''

    infer.dynesty(nlive=40, dlogz=3.0, resume=True, savepath=str(dy_dir), random_seed=3)
    assert capfd.readouterr().out.strip().splitlines() == [
        f'[dynesty] analysing data from {dy_dir / "1-dynesty.save"}'
    ]

    infer.dynesty(nlive=40, dlogz=3.0, resume=False, savepath=str(dy_dir), random_seed=3)
    assert capfd.readouterr().out == ''


@pytest.mark.sampler
def test_nautilus_resume_notice_and_silent_default(tmp_path, capfd):
    pytest.importorskip('nautilus')
    pytest.importorskip('h5py')
    infer = _make_real_cpl_infer()
    na_dir = tmp_path / 'na'
    capfd.readouterr()
    infer.nautilus(nlive=50, neff=50, resume=True, savepath=str(na_dir), random_seed=3)
    assert capfd.readouterr().out == ''

    infer.nautilus(nlive=50, neff=50, resume=True, savepath=str(na_dir), random_seed=3)
    assert capfd.readouterr().out.strip().splitlines() == [
        f'[nautilus] resuming from {na_dir / "1-nautilus.hdf5"}'
    ]

    infer.nautilus(nlive=50, neff=50, resume=False, savepath=str(na_dir), random_seed=3)
    assert capfd.readouterr().out == ''


@pytest.mark.sampler
def test_ultranest_silent_when_verbose_false_and_notifies_resume(tmp_path, capfd):
    pytest.importorskip('ultranest')
    infer = _make_real_cpl_infer()
    u_dir = tmp_path / 'u_run'

    # reset UltraNest's process-global logger so first-call handler creation is always exercised
    logger = logging.getLogger('ultranest')
    saved_handlers = list(logger.handlers)
    saved_level = logger.level
    logger.handlers.clear()
    try:
        capfd.readouterr()
        infer.ultranest(
            nlive=40,
            dlogz=5.0,
            resume=True,
            verbose=False,
            savepath=str(u_dir),
            random_seed=7,
            run_kwargs={'min_ess': 40},
        )
        first = capfd.readouterr()
        assert first.out == ''
        debug_log = u_dir / '1-ultranest' / 'debug.log'
        assert debug_log.exists() and debug_log.stat().st_size > 0

        infer.ultranest(
            nlive=40,
            dlogz=5.0,
            resume=True,
            verbose=False,
            savepath=str(u_dir),
            random_seed=7,
            run_kwargs={'min_ess': 40},
        )
        resumed = capfd.readouterr()
        assert resumed.out.strip().splitlines() == [
            f'[ultranest] resuming from {u_dir / "1-ultranest"}'
        ]

        infer.ultranest(
            nlive=40,
            dlogz=5.0,
            resume=False,
            verbose=False,
            savepath=str(u_dir),
            random_seed=7,
            run_kwargs={'min_ess': 40},
        )
        assert capfd.readouterr().out == ''

        infer.ultranest(
            nlive=40,
            dlogz=5.0,
            verbose=True,
            savepath=None,
            random_seed=7,
            run_kwargs={'min_ess': 40},
        )
        loud = capfd.readouterr()
        assert '[ultranest]' in loud.out
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            if isinstance(handler, logging.FileHandler):
                handler.close()
        for handler in saved_handlers:
            logger.addHandler(handler)
        logger.setLevel(saved_level)


@pytest.mark.multinest
def test_multinest_silent_when_verbose_false_and_notifies_resume(tmp_path, capfd):
    require_multinest()
    infer = _make_real_cpl_infer()

    mn_dir = tmp_path / 'mn_converged'
    capfd.readouterr()
    infer.multinest(
        nlive=30,
        max_iter=0,
        resume=True,
        verbose=False,
        savepath=str(mn_dir),
        random_seed=7,
    )
    assert capfd.readouterr().out == ''

    infer.multinest(
        nlive=30,
        max_iter=0,
        resume=True,
        verbose=False,
        savepath=str(mn_dir),
        random_seed=7,
    )
    assert capfd.readouterr().out.strip().splitlines() == [f'[multinest] resuming from {mn_dir}']

    infer.multinest(
        nlive=30,
        max_iter=0,
        resume=False,
        verbose=False,
        savepath=str(mn_dir),
        random_seed=7,
    )
    assert capfd.readouterr().out == ''

    cap_dir = tmp_path / 'mn_capped'
    with pytest.warns(UserWarning, match='max_iter cap'):
        infer.multinest(
            nlive=30,
            max_iter=15,
            resume=False,
            verbose=False,
            savepath=str(cap_dir),
            random_seed=7,
        )
    assert capfd.readouterr().out == ''

    with pytest.warns(UserWarning, match='reusing saved outputs'):
        infer.multinest(
            nlive=30,
            max_iter=15,
            resume=True,
            verbose=False,
            savepath=str(cap_dir),
            random_seed=7,
        )
    assert capfd.readouterr().out.strip().splitlines() == [
        f'[multinest] analysing data from {cap_dir}'
    ]

    loud_dir = tmp_path / 'mn_loud'
    infer.multinest(
        nlive=30,
        max_iter=0,
        resume=False,
        verbose=True,
        savepath=str(loud_dir),
        random_seed=7,
    )
    loud = capfd.readouterr()
    assert 'MultiNest' in loud.out
    assert 'analysing data from' in loud.out
