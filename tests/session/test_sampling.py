"""Tests for sampling plan creation, sampler recommendation, and planning guards."""

import ctypes
import ctypes.util
from importlib.metadata import version
import json
import os
import shutil
import subprocess
import sys
import time

import pytest

from bayspec.session import Session, infer as fitting, job
from bayspec.session.snapshot import fit_hash

ALL = dict.fromkeys(fitting.SAMPLERS, True)
NARROW_ALPHA = {
    'address': 'm1/cpl/alpha',
    'prior': {'name': 'unif', 'args': [-0.5, 0]},
    'value': -0.25,
}


def _codes(env):
    return [c['code'] for c in env['checks']]


def _wait_phase(job_dir, phase, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = job.read_status(job_dir)
        if status['state'] == 'running' and status.get('phase') == phase:
            return status
        time.sleep(0.2)
    raise AssertionError(f'job never reached phase {phase!r}: {job.read_status(job_dir)}')


def _plan_and_finish(s, name='r1'):
    """Plan an emcee run and mark it finished without sampling."""

    s.plan_sampling('fit1', sampler='emcee', settings={'nstep': 300, 'discard': 100}, name=name)
    job_dir = job.job_dir_of(s.workdir, name)
    job.write_json(os.path.join(job_dir, 'summary.json'), {'summary': {}, 'checks': []})
    job.update_status(job_dir, state='done')

    return job_dir


@pytest.mark.parametrize(
    ('nfree', 'ms', 'installed', 'expected'),
    [
        (3, 1.0, ALL, 'ultranest'),
        (3, 10.0, ALL, 'nautilus'),
        (6, 1.0, ALL, 'nautilus'),
        (1, 10.0, ALL, 'ultranest'),
        (3, 1.0, {**ALL, 'ultranest': False}, 'dynesty'),
        (6, 1.0, {**ALL, 'nautilus': False}, 'ultranest'),
    ],
)
def test_recommend_sampler(nfree, ms, installed, expected):
    sampler, reason = fitting.recommend_sampler(nfree, ms, installed)
    assert sampler == expected
    assert reason


def test_check_sampler_settings_merges_defaults():
    merged = fitting.check_sampler_settings('emcee', {'nstep': 200})
    assert merged['nstep'] == 200 and merged['discard'] == 500
    assert 'savepath' not in merged and 'random_seed' not in merged
    with pytest.raises(ValueError, match='nlive'):
        fitting.check_sampler_settings('emcee', {'nlive': 10})
    with pytest.raises(ValueError, match='verbose'):
        fitting.check_sampler_settings('ultranest', {'verbose': True})


def test_plan_writes_job_dir(me_cpl_session):
    env = me_cpl_session.plan_sampling('fit1', sampler='emcee', settings={'nstep': 200})
    result = env['result']
    assert result['plan_id'] == 'fit1_emcee'
    job_dir = os.path.join(me_cpl_session.workdir, 'jobs', 'fit1_emcee')
    with open(os.path.join(job_dir, 'plan.json')) as f:
        plan = json.load(f)
    keys = {
        'format',
        'version',
        'job_id',
        'infer',
        'sampler',
        'settings',
        'seed',
        'init_values',
        'savepath',
        'free_params',
        'loglike_ms',
        'recommended',
        'reason',
        'fit_hash',
        'spec',
        'versions',
        'created',
    }
    assert keys <= set(plan)
    assert plan['fit_hash'] == fit_hash(me_cpl_session._spec)
    assert plan['seed'] == 42 and plan['settings']['nstep'] == 200
    assert plan['free_params'] == ['m1/cpl/$\\alpha$', 'm1/cpl/log$E_p$', 'm1/cpl/log$A$']
    with open(os.path.join(job_dir, 'status.json')) as f:
        assert json.load(f)['state'] == 'planned'
    assert 'fit1_emcee' not in me_cpl_session._spec['results']


def test_plan_rejects_unknown_setting(me_cpl_session):
    with pytest.raises(ValueError, match='nlive'):
        me_cpl_session.plan_sampling('fit1', sampler='emcee', settings={'nlive': 10})


def test_plan_uses_maxlike_init_values(me_cpl_session):
    best = me_cpl_session.run_maxlike('fit1')['result']['best']
    env = me_cpl_session.plan_sampling('fit1', sampler='emcee')
    assert env['result']['init_values'] == best
    assert 'heuristic:no_maxlike_prefit' not in _codes(env)


def test_plan_warns_without_maxlike(me_cpl_session):
    env = me_cpl_session.plan_sampling('fit1', sampler='emcee')
    assert env['result']['init_values'] is None
    assert 'heuristic:no_maxlike_prefit' in _codes(env)


def test_plan_blocks_missing_sampler(me_cpl_session, monkeypatch):
    monkeypatch.setattr(fitting, 'installed_samplers', lambda: {**ALL, 'dynesty': False})
    with pytest.raises(ValueError, match='not installed'):
        me_cpl_session.plan_sampling('fit1', sampler='dynesty')


def test_plan_blocks_nautilus_with_one_param(me_cpl_session, monkeypatch):
    monkeypatch.setattr(fitting, 'installed_samplers', lambda: {**ALL, 'nautilus': True})
    me_cpl_session.update_params(
        [
            {'address': 'm1/cpl/alpha', 'frozen': True},
            {'address': 'm1/cpl/logEp', 'frozen': True},
        ]
    )
    with pytest.raises(ValueError, match='two'):
        me_cpl_session.plan_sampling('fit1', sampler='nautilus')


def test_plan_recommends_when_no_sampler_given(me_cpl_session):
    result = me_cpl_session.plan_sampling('fit1')['result']
    assert result['sampler'] == result['recommended']
    assert result['loglike_ms'] > 0


def test_replanning_same_name_replaces_unstarted_plan(me_cpl_session):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings={'nstep': 200})
    env = me_cpl_session.plan_sampling('fit1', sampler='emcee', settings={'nstep': 300})
    assert env['result']['settings']['nstep'] == 300


def test_capabilities_use_sampler_names():
    assert set(Session.capabilities()['samplers']) == set(fitting.SAMPLERS)


def test_installed_samplers_silent_when_linux_multinest_library_missing(monkeypatch, capfd):
    for name in [k for k in sys.modules if k == 'pymultinest' or k.startswith('pymultinest.')]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, 'platform', 'linux')

    def _missing_lib(libname):
        raise OSError(f'{libname}: cannot open shared object file: No such file or directory')

    monkeypatch.setattr(ctypes.cdll, 'LoadLibrary', _missing_lib)

    installed = fitting.installed_samplers()
    captured = capfd.readouterr()

    assert installed['multinest'] is False
    assert captured.out == ''
    assert captured.err == ''


def test_installed_samplers_rejects_macos_null_multinest_handle(monkeypatch, capfd):
    for name in [k for k in sys.modules if k == 'pymultinest' or k.startswith('pymultinest.')]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, 'platform', 'darwin')
    monkeypatch.setattr(ctypes.util, 'find_library', lambda _name: None)

    installed = fitting.installed_samplers()
    captured = capfd.readouterr()

    assert installed['multinest'] is False
    assert captured.out == ''
    assert captured.err == ''


def test_recommend_reason_matches_choice():
    every = dict.fromkeys(fitting.SAMPLERS, True)
    sampler, why = fitting.recommend_sampler(1, 6.0, every)
    assert sampler == 'ultranest' and 'nautilus pays off' not in why
    only_emcee = {**dict.fromkeys(fitting.SAMPLERS, False), 'emcee': True}
    sampler, why = fitting.recommend_sampler(3, 0.05, only_emcee)
    assert sampler == 'emcee' and 'nested sampler is fastest' not in why


def test_sampler_version_uses_distribution_names():
    for sampler, ok in fitting.installed_samplers().items():
        if ok and sampler == 'nautilus':
            assert fitting.sampler_version(sampler) == version('nautilus-sampler')
    assert fitting.sampler_version('emcee') == version('emcee')


def test_replan_after_delete_refuses_leftover_sampler_files(me_cpl_session):
    me_cpl_session.plan_sampling(
        'fit1', sampler='emcee', settings={'nstep': 300, 'discard': 100}, name='p'
    )
    assert me_cpl_session.start_sampling('p', wait=True)['result']['state'] == 'done'
    me_cpl_session.check_job('p')
    me_cpl_session.delete_object('p')
    me_cpl_session.update_params([NARROW_ALPHA])
    with pytest.raises(ValueError, match='different run'):
        me_cpl_session.plan_sampling(
            'fit1', sampler='emcee', settings={'nstep': 300, 'discard': 100}, name='p'
        )


def test_replan_with_new_settings_refuses_checkpoint(me_cpl_session):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings={'nstep': 200000}, name='long')
    job_dir = job.job_dir_of(me_cpl_session.workdir, 'long')
    me_cpl_session.start_sampling('long')
    try:
        _wait_phase(job_dir, 'sampling')
    finally:
        me_cpl_session.cancel_job('long')
    with pytest.raises(ValueError, match='different run'):
        me_cpl_session.plan_sampling(
            'fit1', sampler='emcee', settings={'nstep': 300, 'discard': 100}, name='long'
        )
    env = me_cpl_session.plan_sampling(
        'fit1', sampler='emcee', settings={'nstep': 200000}, name='long'
    )
    assert env['result']['plan_id'] == 'long'


def test_plan_refuses_foreign_files_in_result_folder(me_cpl_session):
    savepath = os.path.join(me_cpl_session.workdir, 'results', 'p')
    os.makedirs(savepath)
    with open(os.path.join(savepath, '1-chain.npz'), 'w') as f:
        f.write('old')
    with pytest.raises(ValueError, match='different run'):
        me_cpl_session.plan_sampling('fit1', sampler='emcee', name='p')


def test_plan_skips_maxlike_start_outside_prior(me_cpl_session):
    me_cpl_session.run_maxlike('fit1')
    me_cpl_session.update_params([NARROW_ALPHA])
    env = me_cpl_session.plan_sampling('fit1', sampler='emcee', name='p')
    assert env['result']['init_values'] is None
    assert 'heuristic:no_maxlike_prefit' in _codes(env)


def test_worker_refuses_emcee_start_outside_prior(me_cpl_session):
    me_cpl_session.update_params([NARROW_ALPHA])
    me_cpl_session.plan_sampling(
        'fit1', sampler='emcee', settings={'nstep': 300, 'discard': 100}, name='p'
    )
    job_dir = job.job_dir_of(me_cpl_session.workdir, 'p')
    plan = job.read_plan(job_dir)
    plan['init_values'] = {'m1/cpl/$\\alpha$': -1.5, 'm1/cpl/log$E_p$': 2.3, 'm1/cpl/log$A$': 0.0}
    job.write_json(os.path.join(job_dir, 'plan.json'), plan)
    env = me_cpl_session.start_sampling('p', wait=True)
    assert env['result']['state'] == 'failed'
    assert 'outside the prior' in env['result']['error']


def test_plan_refuses_maxlike_result_name(me_cpl_session):
    me_cpl_session.run_maxlike('fit1', name='ml')
    with pytest.raises(ValueError, match='ml'):
        me_cpl_session.plan_sampling('fit1', sampler='emcee', name='ml')


def test_plan_reuses_the_name_of_a_job_whose_worker_died(me_cpl_session):
    me_cpl_session.plan_sampling(
        'fit1', sampler='emcee', settings={'nstep': 300, 'discard': 100}, name='r1'
    )
    gone = subprocess.Popen([sys.executable, '-c', 'pass'])
    gone.wait()
    job_dir = job.job_dir_of(me_cpl_session.workdir, 'r1')
    job.update_status(job_dir, state='running', pid=gone.pid, started='2026-01-01T00:00:00+00:00')
    me_cpl_session.plan_sampling(
        'fit1', sampler='emcee', settings={'nstep': 400, 'discard': 100}, name='r1'
    )
    assert job.read_plan(job_dir)['settings']['nstep'] == 400


def test_run_maxlike_refuses_the_name_of_a_planned_job(me_cpl_session):
    me_cpl_session.plan_sampling(
        'fit1', sampler='emcee', settings={'nstep': 300, 'discard': 100}, name='r1'
    )
    with pytest.raises(ValueError, match='job'):
        me_cpl_session.run_maxlike('fit1', name='r1')


def test_run_maxlike_refuses_the_name_of_a_posterior_result(me_cpl_session):
    job_dir = _plan_and_finish(me_cpl_session)
    me_cpl_session.list_jobs()
    assert me_cpl_session._spec['results']['r1']['kind'] == 'posterior'
    shutil.rmtree(job_dir)
    with pytest.raises(ValueError, match='posterior'):
        me_cpl_session.run_maxlike('fit1', name='r1')
    assert me_cpl_session._spec['results']['r1']['kind'] == 'posterior'
