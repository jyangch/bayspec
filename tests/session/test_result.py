"""Tests for posterior summaries, sampler diagnostics, and diagnostic checks."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from _test_support import example_path
from bayspec.session import Session, job, result
from bayspec.session.check import (
    _check_boundaries,
    _check_fit_quality,
    check_posterior,
    check_sampler_output,
    find_sign_runs,
    read_sampler_diagnostics,
)
from bayspec.session.result import write_result_table
from bayspec.util.prior import unif

ME_FILES = {
    'src': example_path('quickstart', 'me.src'),
    'bkg': example_path('quickstart', 'me.bkg'),
    'rsp': example_path('quickstart', 'me.rsp'),
}
SUMMARY_KEYS = {
    'params',
    'interval',
    'lnZ',
    'lnZ_err',
    'WAIC',
    'WAIC_err',
    'LOO',
    'LOO_err',
    'AIC',
    'AICc',
    'BIC',
    'stat',
    'dof',
    'nsample',
    'ess',
    'ncall',
    'max_tau',
}


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    """Build a session with small dynesty runs and a short emcee run."""

    pytest.importorskip('dynesty')
    workdir = str(tmp_path_factory.mktemp('analysis') / 'fit')
    s = Session.open(workdir)
    s.add_data_unit('me', **ME_FILES, notc=[8, 900])
    s.build_data('d', ['me'])
    s.build_model('m1', 'cpl')
    s.build_model('m2', 'cpl')
    s.build_model('m3', 'pl')
    s.update_params([{'address': 'm2/cpl/alpha', 'prior': {'name': 'unif', 'args': [-0.98, 2]}}])
    s.setup_infer('fit1', [['d', 'm1']])
    s.setup_infer('fit2', [['d', 'm2']])
    s.setup_infer('fit3', [['d', 'm3']])
    nested = {'nlive': 20, 'dlogz': 5}
    for infer, sampler, settings, name in [
        ('fit1', 'dynesty', nested, 'dyn'),
        ('fit2', 'dynesty', nested, 'edge'),
        ('fit3', 'dynesty', nested, 'bad'),
        ('fit1', 'emcee', {'nstep': 60, 'discard': 10}, 'mc'),
    ]:
        s.plan_sampling(infer, sampler=sampler, settings=settings, name=name, seed=7)
        assert s.start_sampling(name, wait=True)['result']['state'] == 'done', name
    yield s
    s.close()


def _codes(env):
    return [c['code'] for c in env['checks']]


def _fake_ic(warning):
    """Return a stand-in for ``Posterior.waic`` or ``loo`` reporting ``warning``."""

    return lambda **kwargs: SimpleNamespace(warning=warning)


def _summary_with_undefined_row():
    rows = {
        'm/cpl/alpha': {'median': -1.5, 'low': -1.6, 'high': -1.4},
        'm/cpl/logEp': {'median': None, 'low': None, 'high': None},
    }

    return {'params': rows, 'interval': 0.6827}


def _write_outputs(folder, **outputs):
    os.makedirs(folder, exist_ok=True)
    for name, value in outputs.items():
        with open(os.path.join(folder, f'1-{name}'), 'w') as f:
            json.dump(value, f)


@pytest.mark.sampler
def test_summary_keys_and_medians_inside_intervals(runs):
    summary = runs.summarize_posterior('dyn')['result']['summary']
    assert set(summary) >= SUMMARY_KEYS
    assert summary['interval'] == 0.6827
    assert list(summary['params']) == ['m1/cpl/$\\alpha$', 'm1/cpl/log$E_p$', 'm1/cpl/log$A$']
    for row in summary['params'].values():
        assert row['low'] <= row['median'] <= row['high']
    assert summary['dof'] == 116 and summary['nsample'] > 0


@pytest.mark.sampler
def test_nested_checks(runs):
    codes = _codes(runs.summarize_posterior('dyn'))
    assert 'low_ess' in codes
    assert 'heuristic:large_lnz_err' in codes
    assert 'heuristic:stat_per_dof' not in codes
    assert 'heuristic:boundary_hit' not in codes
    assert 'heuristic:residual_run' not in codes
    bad_codes = _codes(runs.summarize_posterior('bad'))
    assert 'heuristic:stat_per_dof' in bad_codes
    assert 'heuristic:residual_run' in bad_codes


@pytest.mark.sampler
def test_summary_reports_sampler_diagnostics(runs):
    dyn = runs.summarize_posterior('dyn')['result']['summary']
    assert isinstance(dyn['ess'], float) and dyn['ess'] > 0
    assert isinstance(dyn['ncall'], int) and not isinstance(dyn['ncall'], bool) and dyn['ncall'] > 0
    assert dyn['max_tau'] is None

    mc = runs.summarize_posterior('mc')['result']['summary']
    assert mc['ess'] is None and mc['ncall'] is None and mc['max_tau'] is None


@pytest.mark.sampler
def test_ic_reliability_checks_follow_the_warnings(runs, monkeypatch):
    runs.summarize_posterior('dyn')
    post = runs._results['dyn']['analyzer']
    entry = runs._spec['results']['dyn']
    for waic_warns, loo_warns in ((True, False), (False, True), (False, False)):
        monkeypatch.setattr(post, 'waic', _fake_ic(waic_warns))
        monkeypatch.setattr(post, 'loo', _fake_ic(loo_warns))
        codes = _codes(
            {'checks': check_posterior(post, entry['summary'], 'dynesty', entry['savepath'])}
        )
        assert ('waic_unreliable' in codes) == waic_warns
        assert ('loo_unreliable' in codes) == loo_warns


@pytest.mark.sampler
def test_boundary_hit_warns(runs):
    env = runs.summarize_posterior('edge')
    hits = [c for c in env['checks'] if c['code'] == 'heuristic:boundary_hit']
    assert hits and 'm2/cpl/$\\alpha$' in hits[0]['message']


@pytest.mark.sampler
def test_emcee_short_chain_warns(runs):
    assert 'emcee_short_chain' in _codes(runs.summarize_posterior('mc'))


@pytest.mark.sampler
def test_summary_never_reports_rhat(runs):
    env = runs.summarize_posterior('mc')
    assert 'rhat' not in json.dumps(env).lower().replace('-', '')
    assert 'r_hat' not in json.dumps(env).lower()


@pytest.mark.sampler
def test_registered_entry_stores_summary_and_checks(runs):
    entry = runs._spec['results']['dyn']
    assert set(entry['summary']) >= SUMMARY_KEYS
    assert 'low_ess' in [c['code'] for c in entry['checks']]


@pytest.mark.sampler
def test_corner_plot_written(runs):
    env = runs.summarize_posterior('dyn')
    corner = [f for f in env['files'] if 'corner' in os.path.basename(f)]
    assert sorted(os.path.splitext(f)[1] for f in corner) == ['.html', '.json', '.pdf', '.png']
    assert all(os.path.getsize(f) > 0 for f in corner)
    plotted = runs.plot('dyn', kind='corner', style='default')
    assert plotted['result']['png'].endswith('dyn_corner_default.png')


@pytest.mark.sampler
def test_spectrum_and_model_plots_accept_posterior(runs):
    for kind, style in [('spectrum', 'CE'), ('model', 'vFv')]:
        env = runs.plot('mc', kind=kind, style=style)
        assert os.path.getsize(env['result']['png']) > 0


def test_check_sampler_output_reads_stats(tmp_path):
    savepath = str(tmp_path)
    _write_outputs(savepath, **{'nautilus_stats.json': {'converged': False, 'ess': 5000.0}})
    codes = [c['code'] for c in check_sampler_output('nautilus', savepath, 0.1)]
    assert codes == ['nested_not_converged']

    _write_outputs(
        savepath,
        **{'autocorr_time.json': [10.0, 40.0], 'nstep.json': 1000, 'discard.json': 50},
    )
    codes = [c['code'] for c in check_sampler_output('emcee', savepath, None)]
    assert codes == ['emcee_short_chain', 'heuristic:emcee_burnin']

    _write_outputs(savepath, **{'nstep.json': 5000, 'discard.json': 100})
    assert check_sampler_output('emcee', savepath, None) == []


def test_emcee_check_warns_on_a_non_finite_autocorrelation_time(tmp_path):
    _write_outputs(
        str(tmp_path),
        **{'autocorr_time.json': [float('nan'), 5.0], 'nstep.json': 1000, 'discard.json': 100},
    )
    codes = [c['code'] for c in check_sampler_output('emcee', str(tmp_path), None)]
    assert 'emcee_short_chain' in codes


def test_nested_check_warns_on_a_non_finite_ess(tmp_path):
    _write_outputs(str(tmp_path), **{'ultranest_stats.json': {'ess': float('nan')}})
    codes = [c['code'] for c in check_sampler_output('ultranest', str(tmp_path), None)]
    assert 'low_ess' in codes


def test_multinest_max_iter_warning_is_not_converged(tmp_path):
    (tmp_path / '1-max_iter_warning.txt').write_text('stopped at max_iter')
    codes = [c['code'] for c in check_sampler_output('multinest', str(tmp_path), None)]
    assert 'nested_not_converged' in codes


def test_load_posterior_passes_multinest_ins(me_cpl_session, monkeypatch):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', name='p')
    job_dir = job.job_dir_of(me_cpl_session.workdir, 'p')
    os.makedirs(os.path.join(me_cpl_session.workdir, 'results', 'p'))
    seen = {}

    def fake_load(infer, savepath, sampler, ins=True):
        seen['ins'] = ins

        return 'post'

    monkeypatch.setattr(result.Posterior, 'load', fake_load)
    entry = {
        'savepath': os.path.join(me_cpl_session.workdir, 'results', 'p'),
        'sampler': 'multinest',
        'settings': {'ins': False},
    }
    result.load_posterior(job_dir, entry)
    assert seen['ins'] is False


def test_find_sign_runs():
    values = np.array([1, -1, 2, 3, 1, 1, 4, 2, 2, -3, 0.5])
    assert find_sign_runs(values, 7) == [(2, 7)]
    assert find_sign_runs(values, 8) == []


def test_residual_run_requires_combined_significance():
    def run_check(residuals):
        pair = SimpleNamespace(data=SimpleNamespace(stats=['pgstat'], data={'me': object()}))
        post = SimpleNamespace(
            Pair=[pair],
            par_median=[0.0],
            par_best=[0.0],
            at_par=lambda theta: None,
            residual=[np.asarray(residuals, dtype=float)],
        )

        return _check_fit_quality(post, {'stat': 10.0, 'dof': 10})

    weak_pos = [0.83, 0.19, 0.66, 0.15, 0.22, 0.29, 0.33]
    weak_neg = [-0.13, -0.33, -0.06, -0.17, -0.37, -2.12, -0.69, -1.31]
    assert run_check(weak_pos) == []
    assert run_check(weak_neg) == []
    assert run_check([5.0] * 6) == []

    # 7-channel run with combined significance >= 3.5 sigma warns neutrally
    checks = run_check([1.5] * 7)
    assert [c['code'] for c in checks] == ['heuristic:residual_run']
    msg = checks[0]['message']
    assert 'check the residual plot' in msg and 'misses a feature' not in msg
    assert '4.0 sigma' in msg


def test_read_sampler_diagnostics_covers_all_samplers(tmp_path):
    un = str(tmp_path / 'ultranest')
    _write_outputs(un, **{'ultranest_stats.json': {'ess': 1832.9, 'ncall': 22733}})
    assert read_sampler_diagnostics('ultranest', un) == {
        'ess': 1832.9,
        'ncall': 22733,
        'max_tau': None,
    }

    dyn = str(tmp_path / 'dynesty_dyn')
    _write_outputs(dyn, **{'dynesty_dynamic_stats.json': {'ess': 950.5, 'ncall': 14200}})
    assert read_sampler_diagnostics('dynesty', dyn) == {
        'ess': 950.5,
        'ncall': 14200,
        'max_tau': None,
    }

    nau = str(tmp_path / 'nautilus')
    _write_outputs(nau, **{'nautilus_stats.json': {'ess': 3012.4, 'converged': True}})
    assert read_sampler_diagnostics('nautilus', nau) == {
        'ess': 3012.4,
        'ncall': None,
        'max_tau': None,
    }

    mn = str(tmp_path / 'multinest')
    _write_outputs(mn, **{'posterior_stats.json': {'global evidence': -100.0}})
    assert read_sampler_diagnostics('multinest', mn) == {
        'ess': None,
        'ncall': None,
        'max_tau': None,
    }

    mc = str(tmp_path / 'emcee')
    _write_outputs(mc, **{'autocorr_time.json': [12.5, 45.2]})
    assert read_sampler_diagnostics('emcee', mc) == {
        'ess': None,
        'ncall': None,
        'max_tau': 45.2,
    }

    bad = str(tmp_path / 'nonfinite')
    _write_outputs(bad, **{'ultranest_stats.json': {'ess': float('nan'), 'ncall': True}})
    assert read_sampler_diagnostics('ultranest', bad) == {
        'ess': None,
        'ncall': None,
        'max_tau': None,
    }
    _write_outputs(bad, **{'autocorr_time.json': [float('nan'), 10.0]})
    assert read_sampler_diagnostics('emcee', bad) == {
        'ess': None,
        'ncall': None,
        'max_tau': None,
    }


def test_old_posterior_ignores_later_edits(tmp_path):
    s = Session.open(str(tmp_path / 'fit'))
    try:
        s.add_data_unit('me', **ME_FILES, notc=[8, 900])
        s.build_data('d', ['me'])
        s.build_model('m1', 'cpl')
        s.setup_infer('fit1', [['d', 'm1']])
        s.plan_sampling('fit1', sampler='emcee', settings={'nstep': 300, 'discard': 100}, name='mc')
        assert s.start_sampling('mc', wait=True)['result']['state'] == 'done'
        before = s.summarize_posterior('mc')['result']['summary']
        s.add_data_unit('me', **ME_FILES, notc=[20, 600])
        s.update_params([{'address': 'm1/cpl/alpha', 'prior': {'name': 'unif', 'args': [-1.7, 1]}}])
        workdir = s.workdir
    finally:
        s.close()

    fresh = Session.open(workdir)
    try:
        after = fresh.summarize_posterior('mc')['result']['summary']
    finally:
        fresh.close()
    assert after == before


@pytest.mark.parametrize('fmt', ['csv', 'latex'])
def test_result_table_tolerates_undefined_quantiles(tmp_path, fmt):
    target = str(tmp_path / f'table.{fmt}')
    write_result_table('p1', _summary_with_undefined_row(), fmt, target)
    with open(target) as f:
        text = f.read()
    assert '-1.5' in text or '-1.50' in text


def test_boundary_check_skips_undefined_quantiles():
    pars = [SimpleNamespace(prior=unif(-2, 2)), SimpleNamespace(prior=unif(0, 4))]
    post = SimpleNamespace(free_par={'a': pars[0], 'b': pars[1]})
    assert _check_boundaries(post, _summary_with_undefined_row()) == []


def test_boundary_check_avoids_false_positives_on_wide_priors():
    def run_check(prior, low_q, high_q):
        par = SimpleNamespace(prior=prior)
        post = SimpleNamespace(free_par={'p': par})
        summary = {
            'params': {
                'm/tbabs/$N_H$': {'median': 0.5 * (low_q + high_q), 'low': low_q, 'high': high_q}
            }
        }

        return [c['code'] for c in _check_boundaries(post, summary)]

    wide = unif(0.0001, 50)
    assert run_check(wide, 0.873, 1.047) == []
    assert run_check(wide, 0.31, 0.47) == []
    assert run_check(unif(0, 1), 0.16, 0.84) == []
    assert run_check(wide, 0.015, 0.15) == ['heuristic:boundary_hit']
    assert run_check(wide, 0.0001, 0.0001) == ['heuristic:boundary_hit']
    assert run_check(wide, 49.85, 49.985) == ['heuristic:boundary_hit']
