"""Tests for model comparison, data fingerprints, fluxes, upper limits, and result export."""

import json
import os
import time

import numpy as np
import pytest

from _test_support import example_path
from bayspec import DataUnit
from bayspec.session import Session, job, result as result_ops
from bayspec.session.result import _collect_comparison_checks, build_ic_bundle
from bayspec.util.tools import _describe_ic_diagnostics

ME_FILES = {
    'src': example_path('quickstart', 'me.src'),
    'bkg': example_path('quickstart', 'me.bkg'),
    'rsp': example_path('quickstart', 'me.rsp'),
}
QUICK = {'nstep': 300, 'discard': 100}


def _codes(env):
    return [c['code'] for c in env['checks']]


def _finish(session, name, timeout=120):
    job_dir = job.job_dir_of(session.workdir, name)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = job.read_status(job_dir)
        if status['state'] != 'running':
            return status
        time.sleep(0.5)
    raise AssertionError(f'job {name} still running after {timeout} s')


def _sample(session, name, infer='fit1', **settings):
    session.plan_sampling(infer, sampler='emcee', settings={**QUICK, **settings}, name=name)
    session.start_sampling(name)
    assert _finish(session, name)['state'] == 'done'

    return session.check_job(name)


def _plan_and_finish(s, name='r1', infer='fit1'):
    s.plan_sampling(infer, sampler='emcee', settings=QUICK, name=name)
    job_dir = job.job_dir_of(s.workdir, name)
    job.write_json(os.path.join(job_dir, 'summary.json'), {'summary': {}, 'checks': []})
    job.update_status(job_dir, state='done')

    return job_dir


@pytest.fixture(scope='module')
def fits(tmp_path_factory):
    """Build posteriors of cpl and band on the same data plus comparison-guard variants."""

    pytest.importorskip('dynesty')
    workdir = str(tmp_path_factory.mktemp('compare') / 'fit')
    s = Session.open(workdir)
    s.add_data_unit('me', **ME_FILES, notc=[8, 900])
    s.add_data_unit('me_hi', **ME_FILES, notc=[20, 600])
    s.build_data('d', ['me'])
    s.build_data('d_hi', ['me_hi'])
    s.build_model('c', 'cpl')
    s.build_model('b', 'band')
    s.setup_infer('fc', [['d', 'c']])
    s.setup_infer('fb', [['d', 'b']])
    s.setup_infer('fc_hi', [['d_hi', 'c']])
    s.setup_infer('joint', [['d', 'c'], ['d_hi', 'b']])
    nested = {'nlive': 30, 'dlogz': 5}
    for infer, sampler, settings, name in [
        ('fc', 'dynesty', nested, 'rc'),
        ('fb', 'dynesty', nested, 'rb'),
        ('fc', 'emcee', QUICK, 'mc'),
        ('fc_hi', 'dynesty', nested, 'rc_hi'),
        ('joint', 'emcee', QUICK, 'both'),
    ]:
        s.plan_sampling(infer, sampler=sampler, settings=settings, name=name, seed=3)
        assert s.start_sampling(name, wait=True)['result']['state'] == 'done', name
    yield s
    s.close()


@pytest.mark.sampler
def test_compare_cpl_and_band(fits):
    env = fits.compare_models(['rc', 'rb'])
    rows = {row['criterion']: row for row in env['result']['table']}
    assert {'lnZ', 'BIC', 'AICc', 'WAIC', 'LOOIC'} <= set(rows)
    for row in rows.values():
        assert set(row['models']) == {'rc', 'rb'}
        best = row['models'][row['best']]
        assert best['delta'] == 0 and best['grade']
    assert rows['lnZ']['scale'] == '2 delta lnZ'
    assert env['result']['criterion'] == 'WAIC'
    assert env['result']['best_model'] in ('rc', 'rb')


@pytest.mark.sampler
def test_compare_blocks_different_data(fits):
    with pytest.raises(ValueError, match='same data'):
        fits.compare_models(['rc', 'rc_hi'])


@pytest.mark.sampler
def test_compare_loo_row(fits):
    rows = {r['criterion']: r for r in fits.compare_models(['rc', 'rb'])['result']['table']}
    loo = rows['LOOIC']
    assert loo['scale'] == 'deviance'
    post = fits._get_posterior('rc')['analyzer']
    expected = float(post.loo(scale='deviance').elpd_loo)
    assert loo['models']['rc']['value'] == pytest.approx(expected)


@pytest.mark.sampler
def test_compare_skips_missing_lnz(fits):
    env = fits.compare_models(['rc', 'mc'], criterion='BIC')
    criteria = [row['criterion'] for row in env['result']['table']]
    assert 'lnZ' not in criteria
    skipped = [c for c in env['checks'] if c['code'] == 'criterion_unavailable']
    assert skipped and 'lnZ' in skipped[0]['message'] and 'mc' in skipped[0]['message']
    with pytest.raises(ValueError, match='lnZ'):
        fits.compare_models(['rc', 'mc'], criterion='lnZ')


@pytest.mark.sampler
def test_compare_warns_large_lnz_error(fits):
    entry = fits._spec['results']['rb']
    assert entry['summary']['lnZ_err'] > 0.5
    env = fits.compare_models(['rc', 'rb'], criterion='lnZ')
    row = next(r for r in env['result']['table'] if r['criterion'] == 'lnZ')
    assert set(row['models']) == {'rc', 'rb'}
    non_best = next(name for name in ('rc', 'rb') if name != row['best'])
    delta = row['models'][non_best]['delta']
    delta_err = row['models'][non_best]['delta_error']
    assert np.isfinite(delta_err) and delta_err > 0
    if abs(delta) < 2.0 * delta_err:
        assert 'lnz_difference_within_error' in _codes(env)

    def codes_for(delta_val, error_val):
        models = {
            'a': {'delta': 0.0, 'delta_error': None},
            'b': {'delta': delta_val, 'delta_error': error_val},
        }

        return [
            c['code'] for c in _collect_comparison_checks('lnZ', {'best': 'a', 'models': models})
        ]

    assert codes_for(-1.0, 1.0) == ['lnz_difference_within_error']
    assert codes_for(-5.0, 1.0) == []


@pytest.mark.sampler
def test_calc_flux_units_and_interval(fits):
    result = fits.calc_flux('rc', 10, 1000)['result']
    assert result['unit'] == 'erg cm^-2 s^-1'
    assert 0 < result['low'] < result['median'] < result['high']
    photons = fits.calc_flux('rc', 10, 1000, kind='pht')['result']
    assert photons['unit'] == 'photons cm^-2 s^-1' and photons['median'] > 0


@pytest.mark.sampler
def test_calc_flux_needs_model_when_ambiguous(fits):
    with pytest.raises(ValueError, match='model'):
        fits.calc_flux('both', 10, 1000)
    assert fits.calc_flux('both', 10, 1000, model='b')['result']['median'] > 0
    with pytest.raises(ValueError, match='kind'):
        fits.calc_flux('rc', 10, 1000, kind='energy')


@pytest.mark.sampler
def test_calc_flux_uses_frozen_model(fits):
    before = fits.calc_flux('rc', 10, 1000)['result']
    value = fits._objects['models']['c'].pdicts['cpl']['$\\alpha$'].val
    fits.update_params([{'address': 'c/cpl/alpha', 'value': 0.5, 'frozen': True}])
    try:
        assert fits.calc_flux('rc', 10, 1000)['result'] == before
    finally:
        fits.update_params([{'address': 'c/cpl/alpha', 'value': value, 'frozen': False}])


def test_upperlimit_matches_core(me_cpl_session):
    result = me_cpl_session.calc_upperlimit('me', cl=0.9)['result']
    unit = DataUnit(**ME_FILES, notc=[8, 900])
    assert result['net_counts'] == pytest.approx(unit.net_counts_upperlimit(0.9))
    assert result['net_ctsrate'] == pytest.approx(unit.net_ctsrate_upperlimit(0.9))


@pytest.mark.sampler
def test_export_results_formats(fits, tmp_path):
    csv_path = fits.export_results('rc')['result']['path']
    assert csv_path.endswith(os.path.join('exports', 'rc.csv'))
    with open(csv_path) as f:
        lines = f.read().splitlines()
    assert lines[0].startswith('address,median,low,high') and len(lines) == 4

    json_path = fits.export_results('rc', format='json')['result']['path']
    with open(json_path) as f:
        assert set(json.load(f)['params']) == {'c/cpl/$\\alpha$', 'c/cpl/log$E_p$', 'c/cpl/log$A$'}

    tex_path = fits.export_results('rc', format='latex')['result']['path']
    with open(tex_path) as f:
        row = f.read().splitlines()[-1]
    assert row.count(' & ') == 3 and row.endswith(r' \\') and '^{+' in row

    victim = tmp_path / 'table.csv'
    victim.write_text('keep')
    with pytest.raises(ValueError, match='exists'):
        fits.export_results('rc', path=str(victim))
    with pytest.raises(ValueError, match='format'):
        fits.export_results('rc', format='xlsx')


def test_compare_uses_frozen_data(tmp_path):
    s = Session.open(str(tmp_path / 'fit'))
    try:
        s.add_data_unit('me', **ME_FILES, notc=[8, 900])
        s.build_data('d', ['me'])
        s.build_model('c', 'cpl')
        s.build_model('b', 'band')
        s.setup_infer('fc', [['d', 'c']])
        s.setup_infer('fb', [['d', 'b']])
        s.plan_sampling('fc', sampler='emcee', settings=QUICK, name='rc', seed=3)
        assert s.start_sampling('rc', wait=True)['result']['state'] == 'done'
        s.add_data_unit('me', **ME_FILES, notc=[15, 800])
        s.plan_sampling('fb', sampler='emcee', settings=QUICK, name='rb2', seed=3)
        assert s.start_sampling('rb2', wait=True)['result']['state'] == 'done'
        with pytest.raises(ValueError, match='same data'):
            s.compare_models(['rc', 'rb2'])
    finally:
        s.close()


def test_compare_blocks_different_time_tags(tmp_path):
    s = Session.open(str(tmp_path / 'fit'))
    try:
        s.add_data_unit('me', **ME_FILES, notc=[8, 900])
        s.build_data('d', ['me'])
        s.build_model('c', 'cpl')
        s.setup_infer('fc', [['d', 'c']])
        s.plan_sampling('fc', sampler='emcee', settings=QUICK, name='untimed', seed=3)
        assert s.start_sampling('untimed', wait=True)['result']['state'] == 'done'
        s.add_data_unit('me', **ME_FILES, notc=[8, 900], time=5.0)
        s.plan_sampling('fc', sampler='emcee', settings=QUICK, name='timed', seed=3)
        assert s.start_sampling('timed', wait=True)['result']['state'] == 'done'
        s.list_jobs()
        assert 'time' not in s._spec['results']['untimed']['data_fingerprint']['me']
        with pytest.raises(ValueError, match='same data'):
            s.compare_models(['untimed', 'timed'])
    finally:
        s.close()


@pytest.mark.sampler
def test_compare_skips_a_criterion_that_select_model_refuses(fits, monkeypatch):
    real_select = result_ops.select_model

    def select(bundles, criterion, threshold):
        if criterion == 'WAIC':
            raise ValueError('WAIC selection requires at least two data points')

        return real_select(bundles, criterion=criterion, threshold=threshold)

    monkeypatch.setattr(result_ops, 'select_model', select)
    env = fits.compare_models(['rc', 'rb'], criterion='BIC')
    assert 'WAIC' not in {row['criterion'] for row in env['result']['table']}
    assert 'criterion_unavailable' in _codes(env)
    with pytest.raises(ValueError, match='two data points'):
        fits.compare_models(['rc', 'rb'], criterion='WAIC')


def test_fingerprint_keeps_a_unit_used_twice(me_cpl_session):
    me_cpl_session.build_model('m2', 'band')
    me_cpl_session.setup_infer('twice', [['d', 'm1'], ['d', 'm2']])
    _plan_and_finish(me_cpl_session, 'r1', infer='fit1')
    _plan_and_finish(me_cpl_session, 'r2', infer='twice')
    me_cpl_session.list_jobs()
    once = me_cpl_session._spec['results']['r1']['data_fingerprint']
    twice = me_cpl_session._spec['results']['r2']['data_fingerprint']
    assert 'positions' not in once['me'] and twice['me']['positions'] == [0, 1]
    with pytest.raises(ValueError, match='same data'):
        me_cpl_session.compare_models(['r1', 'r2'])


def test_compare_refuses_reordered_units(workdir, me_files, he_files):
    s = Session.open(str(workdir))
    try:
        s.add_data_unit('me', **me_files, notc=[8, 900])
        s.add_data_unit('he', **he_files, notc=[30, 1000])
        s.build_data('d1', ['me', 'he'])
        s.build_data('d2', ['he', 'me'])
        s.build_model('m1', 'cpl')
        s.build_model('m2', 'cpl')
        s.setup_infer('f1', [['d1', 'm1']])
        s.setup_infer('f2', [['d2', 'm2']])
        for infer, name in (('f1', 'r1'), ('f2', 'r2')):
            s.plan_sampling(infer, sampler='emcee', settings=QUICK, name=name)
            assert s.start_sampling(name, wait=True)['result']['state'] == 'done'
            s.check_job(name)
        with pytest.raises(ValueError, match='same data'):
            s.compare_models(['r1', 'r2'])
    finally:
        s.close()


def test_fingerprint_records_pha2_rows_only_when_present():
    plain = Session._build_fingerprint({'src': '/a/me.src', 'rsp': '/a/me.rsp', 'hashes': {}})
    assert 'rows' not in plain
    typed = Session._build_fingerprint(
        {'src': '/a/me.src2:3', 'bkg': '/a/me.bkg2:3', 'rsp': '/a/me.rsp2:1', 'hashes': {}}
    )
    assert typed['rows'] == {'src': 3, 'bkg': 3, 'rsp': 1}


def test_compare_accepts_aic_and_diagnoses_looic(me_cpl_session):
    me_cpl_session.build_model('m2', 'pl')
    me_cpl_session.setup_infer('fit2', [['d', 'm2']])
    _sample(me_cpl_session, 'a')
    _sample(me_cpl_session, 'b', infer='fit2')
    result = me_cpl_session.compare_models(['a', 'b'], criterion='AIC')['result']
    assert result['criterion'] == 'AIC'
    assert 'AIC' in [row['criterion'] for row in result['table']]

    bundle = build_ic_bundle(me_cpl_session._get_posterior('a')['analyzer'])
    looic = bundle['criteria']['LOOIC']
    npoint = bundle['n_data_points']
    reasons = _describe_ic_diagnostics(looic, 'LOOIC', npoint)['reasons']
    assert not [r for r in reasons if 'missing or invalid' in r or 'are invalid' in r]


def test_weighted_units_warn_about_power_likelihood(workdir, me_files):
    s = Session.open(str(workdir))
    try:
        s.add_data_unit('me', **me_files, notc=[8, 900], weight=0.5)
        s.build_data('d', ['me'])
        s.build_model('m1', 'cpl')
        s.build_model('m2', 'pl')
        s.setup_infer('fit1', [['d', 'm1']])
        s.setup_infer('fit2', [['d', 'm2']])
        _sample(s, 'a')
        _sample(s, 'b', infer='fit2')
        summary = s.summarize_posterior('a')
        assert 'power_likelihood' in _codes(summary)
        compared = s.compare_models(['a', 'b'])
        assert 'power_likelihood' in _codes(compared)
    finally:
        s.close()


def test_calc_flux_refuses_infinite_energy(me_cpl_session):
    _sample(me_cpl_session, 'p')
    with pytest.raises(ValueError, match='emax should be a finite positive energy'):
        me_cpl_session.calc_flux('p', 10, float('inf'))
