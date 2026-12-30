"""Tests for preview, maximum-likelihood fits, joint scaling, and plot rendering."""

import copy
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pytest

from bayspec.session import Session, job
from bayspec.session.plot import render
from bayspec.session.snapshot import validate_spec
from bayspec.util.plot import Figure


def _finish(session, name, timeout=120):
    """Wait until a job leaves ``running`` without registering it."""

    job_dir = job.job_dir_of(session.workdir, name)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = job.read_status(job_dir)
        if status['state'] != 'running':
            return status
        time.sleep(0.5)
    raise AssertionError(f'job {name} still running after {timeout} s')


def test_preview_fit_reports_stat_and_dof(me_he_cpl_session):
    out = me_he_cpl_session.preview_fit('fit1')['result']
    assert out['dof'] > 0 and out['stat'] > 0
    assert out['stat_per_dof'] == pytest.approx(out['stat'] / out['dof'])
    assert out['free_params'][0]['address'] == 'm1/cpl/$\\alpha$'


def test_run_maxlike_does_not_change_params(me_he_cpl_session):
    before = me_he_cpl_session._build_infer('fit1').pvalues
    preview = me_he_cpl_session.preview_fit('fit1')['result']['stat']
    env = me_he_cpl_session.run_maxlike('fit1')
    assert me_he_cpl_session._build_infer('fit1').pvalues == before
    assert env['result']['stat'] < preview
    assert set(env['result']['best']) == {
        'm1/cpl/$\\alpha$',
        'm1/cpl/log$E_p$',
        'm1/cpl/log$A$',
    }
    assert me_he_cpl_session._spec['results']['fit1_maxlike']['kind'] == 'maxlike'


def test_run_maxlike_rejects_unknown_method(me_he_cpl_session):
    with pytest.raises(ValueError, match='method'):
        me_he_cpl_session.run_maxlike('fit1', method='newton')


def test_plot_writes_pdf_png_html(me_he_cpl_session):
    me_he_cpl_session.run_maxlike('fit1')
    env = me_he_cpl_session.plot('fit1_maxlike', style='vFv')
    assert {os.path.splitext(f)[1] for f in env['files']} >= {'.pdf', '.png', '.html', '.json'}
    assert all(os.path.exists(f) for f in env['files'])
    assert env['result']['png'].endswith('.png')


def test_plot_model_and_data_kinds(me_he_cpl_session):
    assert me_he_cpl_session.plot('m1', kind='model', style='vFv')['files']
    assert me_he_cpl_session.plot('gecam', kind='data', style='CE')['files']
    assert me_he_cpl_session.plot('fit1', kind='model', style='NE')['files']


def test_plot_rejects_style_for_kind(me_he_cpl_session):
    with pytest.raises(ValueError, match='style'):
        me_he_cpl_session.plot('gecam', kind='data', style='vFv')
    with pytest.raises(ValueError, match='kind should be one of'):
        me_he_cpl_session.plot('fit1', kind='posterior')
    with pytest.raises(ValueError, match="style for kind 'corner'"):
        me_he_cpl_session.plot('fit1', kind='corner', style='CE')
    with pytest.raises(ValueError, match='corner plot needs a posterior'):
        me_he_cpl_session.plot('fit1', kind='corner', style='default')


def test_describe_data_has_figure(me_he_cpl_session):
    env = me_he_cpl_session.describe_data('gecam')
    assert env['result']['me']['channels_noticed'] == 119
    assert any(f.endswith('.png') for f in env['files'])


def test_maxlike_result_after_reopen(workdir, me_he_cpl_session):
    me_he_cpl_session.run_maxlike('fit1')
    me_he_cpl_session.close()
    s2 = Session.open(str(workdir))
    try:
        assert s2._spec['results']['fit1_maxlike']['summary']['stat'] > 0
        with pytest.raises(ValueError, match='re-run'):
            s2.plot('fit1_maxlike')
    finally:
        s2.close()


def test_maxlike_reports_errors(me_he_cpl_session):
    out = me_he_cpl_session.run_maxlike('fit1')['result']
    assert list(out['errors']) == list(out['best'])
    assert all(0 < e < 1 for e in out['errors'].values())
    for low, high in out['minos_errors'].values():
        assert low < 0 < high
    saved = me_he_cpl_session._spec['results']['fit1_maxlike']['summary']
    assert saved['errors'] == out['errors']


def test_lmfit_reports_errors_without_minos(me_he_cpl_session):
    out = me_he_cpl_session.run_maxlike('fit1', method='lmfit')['result']
    assert list(out['errors']) == list(out['best'])
    assert out['minos_errors'] is None


def test_plot_model_of_maxlike_result_uses_best_fit(me_he_cpl_session):
    best = me_he_cpl_session.run_maxlike('fit1')['result']['best']
    files = me_he_cpl_session.plot('fit1_maxlike', kind='model', style='vFv')['files']
    with open(next(f for f in files if f.endswith('.json'))) as f:
        curve = json.load(f)['cpl']
    peak = np.asarray(curve['x'])[np.argmax(curve['y'])]
    expected = 10 ** best['m1/cpl/log$E_p$']
    assert abs(np.log10(peak / expected)) < 0.02, (peak, expected)


def test_degenerate_corner_skips_the_html(tmp_path):
    def build_figure(ploter):
        fig = plt.figure()

        return Figure(fig, {}, 'matplotlib')

    files = render(build_figure, str(tmp_path / 'corner'))
    assert sorted(os.path.basename(f) for f in files) == ['corner.pdf', 'corner.png']
    assert not plt.get_fignums()


def test_unknown_names_read_well(me_cpl_session):
    with pytest.raises(ValueError, match='unknown data container'):
        me_cpl_session.setup_infer('fit2', [['nope', 'm1']])
    with pytest.raises(ValueError, match='unknown inference'):
        me_cpl_session.preview_fit('nope')
    spec = copy.deepcopy(me_cpl_session._spec)
    spec['infers']['fit2'] = {'pairs': [['nope', 'm1']]}
    with pytest.raises(ValueError, match='unknown data container'):
        validate_spec(spec)


def test_free_parameter_without_prior_still_opens_but_cannot_fit(me_cpl_session, tmp_path):
    spec = copy.deepcopy(me_cpl_session._spec)
    spec['params']['me/sf'] = {'frozen': False}
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    me_cpl_session.import_spec(str(path))
    workdir = me_cpl_session.workdir
    me_cpl_session.close()
    s = Session.open(workdir)
    try:
        for call in (
            lambda: s.preview_fit('fit1'),
            lambda: s.run_maxlike('fit1'),
            lambda: s.plan_sampling(
                'fit1', sampler='emcee', settings={'nstep': 300, 'discard': 100}, name='p'
            ),
        ):
            with pytest.raises(ValueError, match='me/sf has no prior'):
                call()
    finally:
        s.close()


def test_joint_fit_with_a_free_scale_factor(workdir, me_files, he_files):
    s = Session.open(str(workdir))
    try:
        s.add_data_unit('me', **me_files, notc=[8, 900])
        s.add_data_unit('he', **he_files, notc=[300, 38000])
        s.build_data('d', ['me', 'he'])
        s.build_model('m1', 'cpl')
        prior = {'name': 'unif', 'args': [0.5, 1.5]}
        s.update_params([{'address': 'he/sf', 'frozen': False, 'prior': prior}])
        env = s.setup_infer('joint', [['d', 'm1']])
        addresses = [row['address'] for row in env['result']['free_params']]
        assert 'he/sf' in addresses and 'me/sf' not in addresses
        best = s.run_maxlike('joint')['result']['best']
        assert 0.5 < best['he/sf'] < 1.5 and best['he/sf'] != 1.0
        plan = s.plan_sampling(
            'joint', sampler='emcee', settings={'nstep': 300, 'discard': 100}, name='pj'
        )
        assert plan['result']['free_params'] == addresses
        s.start_sampling('pj')
        assert _finish(s, 'pj')['state'] == 'done'
        summary = s.check_job('pj')['result']['summary']
        assert 'he/sf' in summary['params']
    finally:
        s.close()
