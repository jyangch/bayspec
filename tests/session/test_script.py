"""Tests for exporting a session as a standalone bayspec script."""

import json
import os
import subprocess
import sys

import pytest

from _test_support import require_ruff, subprocess_env
from bayspec.session import Session
from bayspec.session.script import SAVEPATH_TOKEN, spec_to_script
from bayspec.session.snapshot import new_spec


def _run(code, cwd):
    """Run ``code`` in a fresh interpreter importing the active ``bayspec`` distribution."""

    proc = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        text=True,
        cwd=cwd,
        timeout=120,
        env=subprocess_env(),
    )
    assert proc.returncode == 0, proc.stderr[-2000:]


def _sample_bytes(path):
    with open(path, 'rb') as f:
        return f.read()


def test_exported_script_reproduces_maxlike(me_he_cpl_session, tmp_path):
    me_he_cpl_session.update_params(
        [{'address': 'm1/cpl/alpha', 'prior': {'name': 'unif', 'args': [-2, 1]}}]
    )
    best = me_he_cpl_session.run_maxlike('fit1')['result']['best']
    path = me_he_cpl_session.export_script()['files'][0]
    out = tmp_path / 'run'
    with open(path) as f:
        code = f.read().replace(repr(SAVEPATH_TOKEN), repr(str(out)))
    _run(code, tmp_path)
    with open(out / 'fit1_maxlike' / '1-maxlike_res.json') as f:
        saved = json.load(f)
    assert saved['values'] == pytest.approx(list(best.values()), rel=1e-6)


def test_exported_script_is_ruff_clean(me_he_cpl_session, tmp_path):
    ruff_exe = require_ruff()
    path = me_he_cpl_session.export_script(str(tmp_path / 'fit_script.py'))['files'][0]
    proc = subprocess.run(
        [ruff_exe, 'check', '--no-cache', path],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout


def test_script_covers_cfg_links_frozen_and_shared_models(session, me_files, tmp_path):
    session.add_data_unit('me', **me_files, notc=[8, 900])
    session.build_data('d', ['me'])
    session.build_model('base', 'cpl')
    session.build_model('m2', 'base+cpl')
    session.update_params(
        [
            {'address': 'm2/cpl_2/alpha', 'value': -1.2, 'frozen': True},
            {'address': 'me/sf', 'frozen': False, 'prior': {'name': 'unif', 'args': [0.5, 1.5]}},
            {'address': 'm2/cpl/redshift', 'cfg': 0.5},
            {'address': 'm2/cpl_2/pivot_energy', 'cfg': 50.0},
        ],
        links=[['m2/cpl/logEp', 'm2/cpl_2/logEp']],
    )
    session.setup_infer('fit2', [['d', 'm2']])
    stat = session.preview_fit('fit2')['result']['stat']
    code = spec_to_script(session._spec)
    check = (
        '\nassert m2 is not None and m2.mdicts["cpl"] is base.mdicts["cpl"]'
        '\nassert m2.pdicts["cpl_2"]["$\\\\alpha$"].frozen'
        '\nassert me.params["sf"].frozen is False'
        '\nassert base.mdicts["cpl"].config["redshift"].val == 0.5'
        '\nassert m2.mdicts["cpl_2"].config["pivot_energy"].val == 50.0'
        '\nfrom bayspec import Infer'
        f'\nassert abs(Infer([(d, m2)]).stat - {stat!r}) < 1e-9 * abs({stat!r})'
    )
    _run(code + check, tmp_path)


def test_variable_names_do_not_shadow_imports(session, me_files, tmp_path):
    session.add_data_unit('unif', **me_files, notc=[8, 900])
    session.update_params([{'address': 'unif/sf', 'prior': {'name': 'unif', 'args': [0.5, 1.5]}}])
    code = spec_to_script(session._spec)
    assert 'unif_ = DataUnit(' in code
    _run(code, tmp_path)


def test_spec_to_script_validates_its_input(me_he_cpl_session):
    spec = json.loads(json.dumps(me_he_cpl_session._spec))
    spec['models']['bad name; import os'] = {'expr': 'cpl'}
    with pytest.raises(ValueError, match='name'):
        spec_to_script(spec)


@pytest.mark.parametrize(
    'expr', ['().__class__.__base__.__subclasses__()', '__import__("os")', 'cpl.x', 'cpl ** 2']
)
def test_spec_to_script_rejects_expressions_outside_the_whitelist(expr):
    spec = new_spec()
    spec['models']['m1'] = {'expr': expr}
    with pytest.raises(ValueError):
        spec_to_script(spec)


def test_script_never_rebinds_its_own_loop_names(me_cpl_session):
    for name in ('par', 'value', 'print'):
        me_cpl_session.build_model(name, 'cpl')
    me_cpl_session.run_maxlike('fit1', name='ml1')
    me_cpl_session.run_maxlike('fit1', name='ml2')
    code = spec_to_script(me_cpl_session._spec)
    for name in ('par', 'value', 'print'):
        assert f'\n{name} = ' not in code
    compile(code, 'fit_script.py', 'exec')


def test_exported_script_reproduces_emcee_posterior(workdir, me_files, tmp_path):
    ruff_exe = require_ruff()
    s = Session.open(str(workdir))
    try:
        s.add_data_unit('me', **me_files, notc=[8, 900])
        s.build_data('d', ['me'])
        s.build_model('m1', 'cpl')
        s.setup_infer('fit1', [['d', 'm1']])
        s.run_maxlike('fit1')
        s.plan_sampling('fit1', sampler='emcee', settings={'nstep': 200, 'discard': 50}, name='mc')
        assert s.start_sampling('mc', wait=True)['result']['state'] == 'done'
        path = s.export_script(str(tmp_path / 'fit_script.py'))['files'][0]
        session_sample = os.path.join(
            s._spec['results']['mc']['savepath'], '1-posterior_sample.txt'
        )
    finally:
        s.close()

    proc = subprocess.run(
        [ruff_exe, 'check', '--no-cache', path],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout
    out = tmp_path / 'run'
    with open(path) as f:
        code = f.read()
    assert 'BayesInfer' in code and '.emcee(' in code and 'random_seed=42' in code
    _run(code.replace(repr(SAVEPATH_TOKEN), repr(str(out))), tmp_path)
    assert _sample_bytes(out / 'mc' / '1-posterior_sample.txt') == _sample_bytes(session_sample)


def test_parallel_sampling_script_has_main_guard(me_cpl_session):
    me_cpl_session.plan_sampling(
        'fit1',
        sampler='emcee',
        settings={'nstep': 100, 'discard': 20, 'n_workers': 2},
        name='mc',
    )
    spec = json.loads(json.dumps(me_cpl_session._spec))
    spec['results']['mc'] = {
        'kind': 'posterior',
        'infer': 'fit1',
        'sampler': 'emcee',
        'settings': {'nstep': 100, 'discard': 10, 'n_workers': 2},
        'seed': 1,
        'init_values': None,
        'savepath': '/unused',
        'job': 'mc',
        'summary': {},
        'data_fingerprint': {},
    }
    code = spec_to_script(spec)
    assert "if __name__ == '__main__':" in code
    compile(code, 'fit_script.py', 'exec')


def test_script_warns_when_session_changed_after_posterior(me_cpl_session, tmp_path):
    me_cpl_session.plan_sampling(
        'fit1', sampler='emcee', settings={'nstep': 200, 'discard': 50}, name='mc'
    )
    me_cpl_session.start_sampling('mc', wait=True)
    assert me_cpl_session.export_script(str(tmp_path / 'a.py'))['checks'] == []
    me_cpl_session.update_params(
        [{'address': 'm1/cpl/alpha', 'prior': {'name': 'unif', 'args': [-3, 1]}}]
    )
    env = me_cpl_session.export_script(str(tmp_path / 'b.py'))
    assert [c['code'] for c in env['checks']] == ['script_differs_from_posterior']


def test_script_skips_start_values_of_removed_params(me_he_cpl_session):
    me_he_cpl_session.run_maxlike('fit1')
    me_he_cpl_session.plan_sampling(
        'fit1', sampler='emcee', settings={'nstep': 300, 'discard': 100}, name='quick'
    )
    assert me_he_cpl_session.start_sampling('quick', wait=True)['result']['state'] == 'done'
    me_he_cpl_session.check_job('quick')
    assert 'm1/cpl/log$E_p$' in me_he_cpl_session._spec['results']['quick']['init_values']
    me_he_cpl_session.update_params([{'address': 'm1/cpl/vfv_peak', 'cfg': False}])
    path = me_he_cpl_session.export_script()['files'][0]
    with open(path) as f:
        text = f.read()
    assert "pdicts['cpl']['log$E_p$'].val" not in text
    assert '# start value of m1/cpl/log$E_p$ skipped' in text
    compile(text, path, 'exec')
