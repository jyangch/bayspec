"""Tests for ``bayspec.session.Session`` lifecycle, linking, repair, and import/export."""

import copy
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from _test_support import subprocess_env
from bayspec.session import Session
from bayspec.session.model import resolve_param
from bayspec.session.snapshot import new_spec

QUICK = {'nstep': 300, 'discard': 100}
UNIF_NARROW = {'name': 'unif', 'args': [-1.5, 0.5]}


def _quickstart(s, me_files, he_files):
    s.add_data_unit('me', **me_files, notc=[8, 900])
    s.add_data_unit('he', **he_files, notc=[300, 38000])
    s.build_data('gecam', ['me', 'he'])
    s.build_model('m1', 'cpl')
    s.setup_infer('fit1', [['gecam', 'm1']])


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def _alpha(session, model, component):
    return session._objects['models'][model].pdicts[component]['$\\alpha$'].val


def _par(session, address):
    objects = session._objects

    return resolve_param(objects['models'], objects['data_units'], address)


def _reopen(session):
    workdir = session.workdir
    session.close()

    return Session.open(workdir)


def _posterior_spec(workdir, **overrides):
    spec = new_spec()
    spec['data_units']['me'] = {'src': '/data/me.src', 'rsp': '/data/me.rsp'}
    spec['data']['d'] = ['me']
    spec['models']['m1'] = {'expr': 'cpl'}
    spec['infers']['fit1'] = {'pairs': [['d', 'm1']]}
    entry = {
        'kind': 'posterior',
        'infer': 'fit1',
        'sampler': 'emcee',
        'settings': {'nstep': 300},
        'seed': 42,
        'init_values': None,
        'savepath': os.path.join(str(workdir), 'results', 'r1'),
        'job': 'r1',
        'summary': {},
        'checks': [],
        'versions': {},
        'data_fingerprint': {},
    }
    entry.update(overrides)
    spec['results']['r1'] = entry

    return spec


def _spec_with(session, mutate, tmp_path):
    spec = json.loads(json.dumps(session._spec))
    mutate(spec)
    path = tmp_path / 'mutated.json'
    path.write_text(json.dumps(spec))

    return str(path)


def _session_on_copy(workdir, tmp_path, me_files):
    local = tmp_path / 'me'
    shutil.copytree(os.path.dirname(me_files['src']), local)
    s = Session.open(str(workdir))
    files = {k: str(local / os.path.basename(v)) for k, v in me_files.items()}
    s.add_data_unit('me', **files, notc=[8, 900])
    s.build_data('d', ['me'])
    s.build_model('m1', 'cpl')
    s.setup_infer('fit1', [['d', 'm1']])

    return s, local


def _break_and_reopen(workdir, files, unit):
    os.remove(files[unit]['src'])
    s = Session.open(workdir)
    assert s.in_repair_mode

    return s


@pytest.fixture
def linked_units(tmp_path, me_files, he_files):
    """Build a session with units me, he, le whose ``sf`` are linked as [he, me, le]."""

    data = tmp_path / 'data'
    data.mkdir()
    files = {}
    for unit, source in (('me', me_files), ('he', he_files), ('le', me_files)):
        files[unit] = {}
        for key, path in source.items():
            copied = data / f'{unit}.{key}'
            shutil.copy(path, copied)
            files[unit][key] = str(copied)
    workdir = str(tmp_path / 'fit')
    s = Session.open(workdir)
    try:
        s.add_data_unit('me', **files['me'], notc=[8, 900])
        s.add_data_unit('he', **files['he'], notc=[30, 250])
        s.add_data_unit('le', **files['le'], notc=[8, 900])
        s.update_params([{'address': 'he/sf', 'value': 1.3}], links=[['he/sf', 'me/sf', 'le/sf']])
    finally:
        s.close()

    return workdir, files


@pytest.fixture
def shared_models(workdir):
    s = Session.open(str(workdir))
    s.build_model('m1', 'cpl')
    s.build_model('m2', 'tbabs*m1')
    s.build_model('m3', 'cpl')
    s.build_model('m4', 'cpl')
    yield s
    s.close()


@pytest.fixture
def three_models(me_cpl_session):
    for name in ('m2', 'm3'):
        me_cpl_session.build_model(name, 'cpl')

    return me_cpl_session


def test_envelope_shape(session, me_files):
    env = session.add_data_unit('me', **me_files, notc=[8, 900])
    assert set(env) == {'result', 'checks', 'next', 'files'}
    assert env['next'] == ['build_data']


def test_roundtrip_rebuild(workdir, me_files, he_files):
    s = Session.open(str(workdir))
    try:
        _quickstart(s, me_files, he_files)
        s.update_params([{'address': 'm1/cpl/alpha', 'value': -0.7}])
        stat = s._build_infer('fit1').stat
    finally:
        s.close()

    s2 = Session.open(str(workdir))
    try:
        assert s2._build_infer('fit1').stat == pytest.approx(stat, rel=1e-12)
        assert s2._spec['params']['m1/cpl/$\\alpha$']['value'] == -0.7
    finally:
        s2.close()


def test_setup_infer_lists_free_params(session, me_files):
    session.add_data_unit('me', **me_files, notc=[8, 900])
    session.build_data('d', ['me'])
    session.build_model('m1', 'cpl')
    env = session.setup_infer('fit1', [['d', 'm1']])
    addresses = [p['address'] for p in env['result']['free_params']]
    assert addresses == ['m1/cpl/$\\alpha$', 'm1/cpl/log$E_p$', 'm1/cpl/log$A$']


def test_paths_resolved_and_stored_absolute(workdir, me_files):
    spaced = workdir.parent / 'my data'
    shutil.copytree(os.path.dirname(me_files['src']), spaced)
    s = Session.open(str(workdir))
    try:
        s.add_data_unit(
            'me',
            src='../my data/me.src',
            bkg='../my data/me.bkg',
            rsp='../my data/me.rsp',
            notc=[8, 900],
        )
        assert os.path.isabs(s._spec['data_units']['me']['src'])
    finally:
        s.close()
    reopened = Session.open(str(workdir))
    reopened.close()


def test_path_outside_root_is_refused(workdir, me_files):
    s = Session.open(str(workdir), root_dir=str(workdir))
    try:
        with pytest.raises(ValueError, match='outside'):
            s.add_data_unit('me', **me_files, notc=[8, 900])
    finally:
        s.close()


def test_pha2_row_is_hashed_and_kept(session, example_dir):
    me = os.path.join(example_dir, 'data', 'phaii')
    session.add_data_unit(
        'row1', src=f'{me}/me.src2:1', bkg=f'{me}/me.bkg2:1', rsp=f'{me}/me.rsp2:1', notc=[8, 900]
    )
    entry = session._spec['data_units']['row1']
    assert entry['src'].endswith('me.src2:1') and entry['hashes']['src'].startswith('sha256:')


def test_reopen_detects_changed_file(workdir, tmp_path, me_files):
    local = tmp_path / 'me'
    shutil.copytree(os.path.dirname(me_files['src']), local)
    s = Session.open(str(workdir))
    try:
        s.add_data_unit(
            'me',
            src=str(local / 'me.src'),
            bkg=str(local / 'me.bkg'),
            rsp=str(local / 'me.rsp'),
            notc=[8, 900],
        )
    finally:
        s.close()
    with open(local / 'me.bkg', 'ab') as f:
        f.write(b'\0')
    s2 = Session.open(str(workdir))
    try:
        blocks = [c for c in s2.status()['checks'] if c['level'] == 'block']
        assert blocks and 'me.bkg' in blocks[0]['message']
    finally:
        s2.close()


def test_moved_file_opens_for_repair(workdir, tmp_path, me_files):
    s, local = _session_on_copy(workdir, tmp_path, me_files)
    s.close()
    moved = tmp_path / 'moved'
    os.rename(local, moved)
    s2 = Session.open(str(workdir))
    try:
        assert any(
            c['level'] == 'block' and 'me.src' in c['message'] for c in s2.status()['checks']
        )
        with pytest.raises(ValueError, match='repair'):
            s2.preview_fit('fit1')
        s2.add_data_unit(
            'me',
            src=str(moved / 'me.src'),
            bkg=str(moved / 'me.bkg'),
            rsp=str(moved / 'me.rsp'),
            notc=[8, 900],
        )
        assert s2.preview_fit('fit1')['result']['stat'] > 0
        assert not s2.status()['checks']
    finally:
        s2.close()


def test_repair_by_deleting_broken_unit(workdir, tmp_path, me_files):
    s, local = _session_on_copy(workdir, tmp_path, me_files)
    try:
        s.delete_object('fit1')
        s.delete_object('d')
    finally:
        s.close()
    os.remove(local / 'me.rsp')
    s2 = Session.open(str(workdir))
    try:
        assert s2.in_repair_mode
        s2.delete_object('me')
        assert not s2.in_repair_mode
        assert 'me' not in s2._spec['data_units']
        s2.build_model('m2', 'bb')
        assert 'm2' in s2._spec['models']
    finally:
        s2.close()


def test_repair_mode_deletes_a_broken_linked_unit(linked_units):
    workdir, files = linked_units
    s = _break_and_reopen(workdir, files, 'me')
    try:
        s.delete_object('me')
        assert not s.in_repair_mode
        units = s._objects['data_units']
        assert units['he'].params['sf'].val == pytest.approx(1.3)
        assert units['le'].params['sf'].val == pytest.approx(1.3)
    finally:
        s.close()


def test_repair_mode_delete_keeps_the_stored_group_setting(linked_units):
    workdir, files = linked_units
    s = _break_and_reopen(workdir, files, 'me')
    try:
        s.delete_object('le')
        states = [s._spec['params'].get(a, {}).get('value') for a in ('me/sf', 'he/sf')]
        assert pytest.approx(1.3) in states
        assert all(value in (None, pytest.approx(1.3)) for value in states)
    finally:
        s.close()


def test_repair_mode_delete_keeps_linked_survivor_settings(workdir, me_copy):
    s = Session.open(str(workdir))
    try:
        s.add_data_unit('me', **me_copy, notc=[8, 900])
        s.build_model('m1', 'cpl')
        s.build_model('m2', 'cpl')
        change = {'address': 'm1/cpl/alpha', 'value': -0.3, 'prior': UNIF_NARROW}
        s.update_params([change], links=[['m1/cpl/alpha', 'm2/cpl/alpha']])
    finally:
        s.close()
    os.rename(me_copy['src'], me_copy['src'] + '.moved')
    s = Session.open(str(workdir))
    try:
        assert s.in_repair_mode
        s.delete_object('m1')
    finally:
        s.close()
    os.rename(me_copy['src'] + '.moved', me_copy['src'])
    s = Session.open(str(workdir))
    try:
        par = _par(s, 'm2/cpl/alpha')
        assert (par.val, par.prior_info) == (-0.3, 'unif(-1.5, 0.5)')
    finally:
        s.close()


def test_repair_mode_refuses_an_unbuildable_import(workdir, me_copy, tmp_path):
    s = Session.open(str(workdir))
    try:
        s.add_data_unit('me', **me_copy, notc=[8, 900])
        s.build_model('m1', 'cpl')
    finally:
        s.close()
    spec = _read_json(os.path.join(str(workdir), 'session.json'))
    spec['params']['m1/band/alpha'] = {'value': -1.0}
    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps(spec))

    os.rename(me_copy['src'], me_copy['src'] + '.moved')
    s = Session.open(str(workdir))
    try:
        assert s.in_repair_mode
        with pytest.raises(ValueError, match='band'):
            s.import_spec(str(bad))
    finally:
        s.close()
    os.rename(me_copy['src'] + '.moved', me_copy['src'])
    reopened = Session.open(str(workdir))
    reopened.close()


def test_reopen_current_workdir_in_process(workdir):
    s = Session.open(str(workdir))
    try:
        with pytest.raises(ValueError, match='locked'):
            Session.open(str(workdir))
    finally:
        s.close()


def test_second_open_is_refused(session, workdir):
    code = f'from bayspec.session import Session; Session.open({str(workdir)!r})'
    proc = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        text=True,
        timeout=120,
        env=subprocess_env(),
    )
    assert proc.returncode != 0 and 'locked' in proc.stderr
    assert session.status()['result'] is not None


def test_failed_op_leaves_state(session, me_files):
    session.add_data_unit('me', **me_files, notc=[8, 900])
    before = json.dumps(session._spec, sort_keys=True)
    with pytest.raises(ValueError):
        session.add_data_unit('bad', **me_files, notc=[1e5, 1e6])
    with pytest.raises(ValueError):
        session.update_params([{'address': 'nosuch/cpl/alpha', 'value': 1}])
    assert json.dumps(session._spec, sort_keys=True) == before


def test_failed_commit_keeps_memory_and_disk_equal(me_cpl_session, he_files):
    before = copy.deepcopy(me_cpl_session._spec)
    with pytest.raises(ValueError):
        me_cpl_session.add_data_unit('he', **he_files, notc=np.array([300.0, 38000.0]))
    assert me_cpl_session._spec == before
    with open(os.path.join(me_cpl_session.workdir, 'session.json')) as f:
        assert json.load(f) == before
    assert not [f for f in os.listdir(me_cpl_session.workdir) if f.endswith('.tmp')]
    me_cpl_session.build_model('m2', 'band')


def test_model_name_cannot_shadow_kind(session):
    with pytest.raises(ValueError, match='cpl'):
        session.build_model('cpl', 'cpl')


def test_names_are_unique_across_kinds(session, me_files):
    session.add_data_unit('me', **me_files, notc=[8, 900])
    with pytest.raises(ValueError, match='already'):
        session.build_model('me', 'cpl')


def test_data_side_param_update(session, me_files):
    session.add_data_unit('me', **me_files, notc=[8, 900])
    session.update_params(
        [{'address': 'me/sf', 'frozen': False, 'prior': {'name': 'unif', 'args': [0.5, 1.5]}}]
    )
    assert session._spec['params']['me/sf']['frozen'] is False
    assert session._objects['data_units']['me'].params['sf'].frozen is False


def test_unfreezing_a_parameter_without_prior_is_refused(me_cpl_session):
    with pytest.raises(ValueError, match='prior'):
        me_cpl_session.update_params([{'address': 'me/sf', 'frozen': False}])
    me_cpl_session.update_params(
        [{'address': 'me/sf', 'frozen': False, 'prior': {'name': 'unif', 'args': [0.5, 1.5]}}]
    )
    assert me_cpl_session._objects['data_units']['me'].params['sf'].frozen is False


def test_links_persist(workdir):
    s = Session.open(str(workdir))
    try:
        s.build_model('m1', 'cpl+cpl')
        s.update_params([], links=[['m1/cpl/alpha', 'm1/cpl_2/alpha']])
    finally:
        s.close()
    s2 = Session.open(str(workdir))
    try:
        m = s2._objects['models']['m1']
        m.pdicts['cpl']['$\\alpha$'].val = -1.1
        assert m.pdicts['cpl_2']['$\\alpha$'].val == -1.1
    finally:
        s2.close()


def test_delete_refuses_referenced(session, me_files):
    session.add_data_unit('me', **me_files, notc=[8, 900])
    session.build_data('d', ['me'])
    with pytest.raises(ValueError, match='d'):
        session.delete_object('me')
    session.delete_object('d')
    session.delete_object('me')
    assert session.status()['result']['objects']['data_units'] == []


def test_export_import_spec(session, workdir, me_files):
    session.add_data_unit('me', **me_files, notc=[8, 900])
    path = str(workdir / 'exports' / 'spec.json')
    session.export_spec(path)
    session.delete_object('me')
    session.import_spec(path)
    assert 'me' in session.status()['result']['objects']['data_units']


def test_import_spec_failure_keeps_state(session, tmp_path, me_files):
    session.add_data_unit('me', **me_files, notc=[8, 900])
    bad = dict(session._spec)
    bad['data_units'] = {'x': {**session._spec['data_units']['me'], 'src': '/no/such.src'}}
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps(bad))
    before = session.status()['result']['objects']
    with pytest.raises(ValueError, match=r'no/such\.src'):
        session.import_spec(str(path))
    assert session.status()['result']['objects'] == before


def test_import_spec_refuses_an_injected_address(me_cpl_session, tmp_path):
    spec = copy.deepcopy(me_cpl_session._spec)
    spec['results']['r1'] = _posterior_spec(
        me_cpl_session.workdir, init_values={'m1/cpl/gone\nprint("INJECTED")  # ': 0.0}
    )['results']['r1']
    path = tmp_path / 'crafted.json'
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='init_values'):
        me_cpl_session.import_spec(str(path))


def test_import_spec_refuses_a_unit_whose_statistic_is_blocked(me_cpl_session, tmp_path):
    spec = copy.deepcopy(me_cpl_session._spec)
    spec['data_units']['solo'] = {
        **copy.deepcopy(spec['data_units']['me']),
        'stat': 'cstat',
    }
    del spec['data_units']['solo']['bkg']
    del spec['data_units']['solo']['hashes']['bkg']
    path = tmp_path / 'cstat.json'
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='solo'):
        me_cpl_session.import_spec(str(path))
    assert 'solo' not in me_cpl_session._spec['data_units']


def test_import_refuses_relative_savepath(me_cpl_session, tmp_path):
    spec = _read_json(os.path.join(me_cpl_session.workdir, 'session.json'))
    spec['results']['r1'] = _posterior_spec(me_cpl_session.workdir, savepath='results/r1')[
        'results'
    ]['r1']
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='absolute'):
        me_cpl_session.import_spec(str(path))


def test_delete_never_leaves_the_jobs_folder(me_cpl_session, tmp_path):
    victim = tmp_path / 'victim'
    victim.mkdir()
    spec = _read_json(os.path.join(me_cpl_session.workdir, 'session.json'))
    spec['results']['r1'] = _posterior_spec(me_cpl_session.workdir, job='../../victim')['results'][
        'r1'
    ]
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        me_cpl_session.import_spec(str(path))
    assert victim.exists()


def test_history_records_ops(session, me_files):
    session.add_data_unit('me', **me_files, notc=[8, 900])
    history = session.status()['result']['history']
    assert history[-1]['op'] == 'add_data_unit'


def test_status_survives_a_damaged_history(me_cpl_session):
    with open(os.path.join(me_cpl_session.workdir, 'history.jsonl'), 'a') as f:
        f.write('\n{"op": "half\n')
    history = me_cpl_session.status()['result']['history']
    assert history and all(isinstance(entry, dict) for entry in history)


def test_capabilities_lists_samplers():
    caps = Session.capabilities()
    assert set(caps['samplers']) >= {'nautilus', 'ultranest', 'dynesty', 'multinest', 'emcee'}
    assert caps['cpu_count'] >= 1


def test_workdir_outside_root_is_refused(tmp_path):
    with pytest.raises(ValueError, match='outside'):
        Session.open(str(tmp_path / 'fit'), root_dir=str(tmp_path / 'allowed'))


def test_filesystem_root_allows_everything(workdir, me_files):
    s = Session.open(str(workdir), root_dir='/')
    try:
        s.add_data_unit('me', **me_files, notc=[8, 900])
        assert 'me' in s._spec['data_units']
    finally:
        s.close()


def test_root_prefix_is_not_a_sibling(tmp_path):
    (tmp_path / 'data').mkdir()
    with pytest.raises(ValueError, match='outside'):
        Session.open(str(tmp_path / 'data2' / 'fit'), root_dir=str(tmp_path / 'data'))


def test_open_resolves_a_relative_workdir_inside_the_root(tmp_path, monkeypatch):
    root = tmp_path / 'root'
    other_cwd = tmp_path / 'other_cwd'
    root.mkdir()
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    s = Session.open('grb', root_dir=str(root))
    try:
        assert os.path.realpath(s.workdir) == os.path.realpath(root / 'grb')
    finally:
        s.close()


def test_import_resolves_relative_data_paths_in_the_workdir(
    workdir, me_files, tmp_path, monkeypatch
):
    s = Session.open(str(workdir))
    try:
        sub = workdir / 'sub'
        sub.mkdir()
        for path in me_files.values():
            shutil.copy(path, sub / os.path.basename(path))
        s.add_data_unit(
            'me', src=str(sub / 'me.src'), bkg=str(sub / 'me.bkg'), rsp=str(sub / 'me.rsp')
        )
        spec = _read_json(os.path.join(s.workdir, 'session.json'))
        for key in ('src', 'bkg', 'rsp'):
            spec['data_units']['me'][key] = f'sub/me.{key}'
        path = tmp_path / 'spec.json'
        path.write_text(json.dumps(spec))
        outside = tmp_path / 'outside'
        outside.mkdir()
        monkeypatch.chdir(outside)
        s.import_spec(str(path))
        stored = _read_json(os.path.join(s.workdir, 'session.json'))['data_units']['me']
        assert stored['src'] == os.path.join(s.workdir, 'sub', 'me.src')
    finally:
        s.close()


def test_import_rejects_code_in_names(session, tmp_path):
    session.build_model('m1', 'cpl')

    def inject(spec):
        spec['models'] = {"x = 1; open('pwned', 'w'); y": {'expr': 'cpl'}}

    with pytest.raises(ValueError, match='name'):
        session.import_spec(_spec_with(session, inject, tmp_path))


def test_import_rejects_bad_result_method(session, me_files, tmp_path):
    session.add_data_unit('me', **me_files, notc=[8, 900])
    session.build_data('d', ['me'])
    session.build_model('m1', 'cpl')
    session.setup_infer('fit1', [['d', 'm1']])

    def inject(spec):
        spec['results'] = {
            'r1': {
                'kind': 'maxlike',
                'infer': 'fit1',
                'method': '__class__; import os',
                'summary': {},
            }
        }

    with pytest.raises(ValueError, match='method'):
        session.import_spec(_spec_with(session, inject, tmp_path))


def test_import_rejects_dangling_reference(session, tmp_path):
    session.build_model('m1', 'cpl')

    def dangle(spec):
        spec['infers'] = {'fit1': {'pairs': [['nodata', 'm1']]}}

    with pytest.raises(ValueError, match='nodata'):
        session.import_spec(_spec_with(session, dangle, tmp_path))


def test_import_applies_root_dir_to_data_paths(workdir, me_files, tmp_path):
    s = Session.open(str(workdir))
    try:
        s.add_data_unit('me', **me_files, notc=[8, 900])
        path = str(workdir / 'exports' / 'spec.json')
        s.export_spec(path)
    finally:
        s.close()
    s2 = Session.open(str(tmp_path / 'other'), root_dir=str(tmp_path))
    try:
        with pytest.raises(ValueError, match='outside'):
            s2.import_spec(path)
    finally:
        s2.close()


def test_open_reports_a_damaged_session_with_wrong_container_types(me_cpl_session):
    workdir = me_cpl_session.workdir
    spec = copy.deepcopy(me_cpl_session._spec)
    me_cpl_session.close()
    spec['params'] = []
    with open(os.path.join(workdir, 'session.json'), 'w') as f:
        json.dump(spec, f)
    with pytest.raises(ValueError, match='damaged'):
        Session.open(workdir)


@pytest.mark.parametrize('text', ['not json', '{"format": "bayspec-session"', '[]'])
def test_damaged_session_json_is_readable_and_unlocked(workdir, text):
    s = Session.open(str(workdir))
    try:
        s.build_model('m1', 'cpl')
    finally:
        s.close()
    path = os.path.join(str(workdir), 'session.json')
    good = _read_json(path)
    with open(path, 'w') as f:
        f.write(text)
    with pytest.raises(ValueError, match=r'session\.json'):
        Session.open(str(workdir))
    with open(path, 'w') as f:
        json.dump(good, f)
    reopened = Session.open(str(workdir))
    reopened.close()


def test_shared_component_last_write_wins(session):
    session.build_model('base', 'cpl')
    session.build_model('combo', 'base+bb')
    session.update_params([{'address': 'base/cpl/alpha', 'value': -1.0}])
    session.update_params([{'address': 'combo/cpl/alpha', 'value': -0.5}])
    env = session.update_params([{'address': 'base/cpl/alpha', 'value': -0.8}])
    assert _alpha(session, 'base', 'cpl') == -0.8
    assert env['result']['changed'] == ['base/cpl/$\\alpha$']
    assert list(session._spec['params']) == ['base/cpl/$\\alpha$']


def test_shared_component_cfg_keeps_the_latest_edit(me_cpl_session):
    me_cpl_session.build_model('combo', 'm1+bb')
    for address, redshift in (('m1', 1.0), ('combo', 2.0), ('m1', 3.0)):
        me_cpl_session.update_params([{'address': f'{address}/cpl/redshift', 'cfg': redshift}])
    s = _reopen(me_cpl_session)
    try:
        assert s._objects['models']['combo'].mdicts['cpl'].config['redshift'].val == 3.0
        assert list(s._spec['cfgs']) == ['m1/cpl/redshift']
    finally:
        s.close()


def test_linked_params_last_write_wins(session):
    session.build_model('m', 'cpl+cpl')
    session.update_params([], links=[['m/cpl/alpha', 'm/cpl_2/alpha']])
    session.update_params([{'address': 'm/cpl/alpha', 'value': -1.0}])
    session.update_params([{'address': 'm/cpl_2/alpha', 'value': -0.5}])
    session.update_params([{'address': 'm/cpl/alpha', 'value': -0.8}])
    assert _alpha(session, 'm', 'cpl_2') == -0.8


def test_link_keeps_live_state_on_rebuild(workdir):
    s = Session.open(str(workdir))
    try:
        s.build_model('m', 'cpl+cpl')
        s.update_params([{'address': 'm/cpl_2/alpha', 'value': -0.5, 'frozen': True}])
        s.update_params([], links=[['m/cpl/alpha', 'm/cpl_2/alpha']])
        live = (_alpha(s, 'm', 'cpl'), s._objects['models']['m'].pdicts['cpl']['$\\alpha$'].frozen)
    finally:
        s.close()
    s2 = Session.open(str(workdir))
    try:
        rebuilt = (
            _alpha(s2, 'm', 'cpl'),
            s2._objects['models']['m'].pdicts['cpl']['$\\alpha$'].frozen,
        )
    finally:
        s2.close()
    assert rebuilt == live


def test_delete_sharing_model_keeps_owner_settings(session):
    session.build_model('base', 'cpl')
    session.build_model('combo', 'base+bb')
    session.update_params([{'address': 'combo/cpl/alpha', 'value': -0.3}])
    session.delete_object('combo')
    assert _alpha(session, 'base', 'cpl') == -0.3


def test_delete_linked_model_keeps_survivor_settings(session):
    session.build_model('m1', 'cpl')
    session.build_model('m2', 'cpl')
    session.update_params([], links=[['m1/cpl/alpha', 'm2/cpl/alpha']])
    session.update_params([{'address': 'm2/cpl/alpha', 'value': -0.4}])
    session.delete_object('m1')
    assert _alpha(session, 'm2', 'cpl') == -0.4


def test_delete_keeps_the_rest_of_a_link_group_linked(three_models):
    s = three_models
    s.build_model('m4', 'cpl')
    s.update_params([], links=[['m2/cpl/alpha', 'm3/cpl/alpha', 'm4/cpl/alpha']])
    s.update_params([{'address': 'm2/cpl/alpha', 'value': -0.3, 'prior': UNIF_NARROW}])
    s.delete_object('m2')
    s.update_params([{'address': 'm4/cpl/alpha', 'value': -0.4}])
    assert _par(s, 'm3/cpl/alpha').val == -0.4
    assert _par(s, 'm3/cpl/alpha').prior_info == 'unif(-1.5, 0.5)'


def test_cfg_switch_drops_stale_settings(session):
    session.build_model('m', 'cpl')
    session.update_params([{'address': 'm/cpl/logEp', 'prior': {'name': 'unif', 'args': [1, 3]}}])
    env = session.update_params([{'address': 'm/cpl/vfv_peak', 'cfg': False}])
    assert 'm/cpl/log$E_p$' not in session._spec['params']
    assert any(c['code'] == 'settings_dropped' for c in env['checks'])
    session.update_params([{'address': 'm/cpl/logEc', 'value': 2.5}])


def test_config_change_keeps_surviving_link_members_and_their_setting(session):
    for name in ('m1', 'm2', 'm3'):
        session.build_model(name, 'cpl')
    ep = [f'{name}/cpl/log$E_p$' for name in ('m1', 'm2', 'm3')]
    session.update_params(
        [{'address': ep[0], 'value': 2.5, 'prior': {'name': 'unif', 'args': [1, 3]}}],
        links=[ep],
    )
    envelope = session.update_params([{'address': 'm1/cpl/vfv_peak', 'cfg': False}])
    assert session._spec['links'] == [ep[1:]]
    for name in ('m2', 'm3'):
        par = session._objects['models'][name].pdicts['cpl']['log$E_p$']
        assert par.val == pytest.approx(2.5)
        assert par.prior.args == (1, 3)
    dropped = [c for c in envelope['checks'] if c['code'] == 'settings_dropped']
    assert dropped and ep[0] in dropped[0]['message'] and ep[1] not in dropped[0]['message']


def test_link_through_a_shared_component_alias(shared_models):
    s = shared_models
    s.update_params([], links=[['m1/cpl/alpha', 'm3/cpl/alpha']])
    s.update_params([], links=[['m2/cpl/alpha', 'm3/cpl/alpha']])
    assert s._spec['links'] == [['m1/cpl/$\\alpha$', 'm3/cpl/$\\alpha$']]


def test_links_joined_through_aliases_merge_and_unlink(shared_models):
    s = shared_models
    s.update_params([], links=[['m1/cpl/alpha', 'm3/cpl/alpha']])
    s.update_params([], links=[['m2/cpl/alpha', 'm4/cpl/alpha']])
    s.update_params([], links=[['m3/cpl/alpha', 'm4/cpl/alpha']])
    assert len(s._spec['links']) == 1 and len(s._spec['links'][0]) == 3
    s.update_params([], unlinks=['m2/cpl/alpha'])
    assert s._spec['links'] == [['m3/cpl/$\\alpha$', 'm4/cpl/$\\alpha$']]
    m1, m4 = (s._objects['models'][n].pdicts['cpl']['$\\alpha$'] for n in ('m1', 'm4'))
    assert m1 not in m4.mates


def test_overlapping_links_merge_and_unlink_fully(three_models):
    s = three_models
    s.update_params([], links=[['m1/cpl/alpha', 'm2/cpl/alpha']])
    s.update_params([], links=[['m2/cpl/alpha', 'm3/cpl/alpha']])
    assert [sorted(g) for g in s._spec['links']] == [
        sorted(['m1/cpl/$\\alpha$', 'm2/cpl/$\\alpha$', 'm3/cpl/$\\alpha$'])
    ]
    s.update_params([], unlinks=['m2/cpl/alpha'])
    s.update_params([{'address': 'm2/cpl/alpha', 'value': -0.7}])
    assert _par(s, 'm1/cpl/alpha').val != -0.7
    assert _par(s, 'm3/cpl/alpha').val != -0.7
    s.update_params([{'address': 'm3/cpl/alpha', 'value': -0.2}])
    assert _par(s, 'm1/cpl/alpha').val == -0.2


def test_overlapping_links_in_one_call_keep_the_prior(three_models):
    change = {'address': 'm1/cpl/alpha', 'value': -0.3, 'prior': UNIF_NARROW}
    links = [['m1/cpl/alpha', 'm2/cpl/alpha'], ['m2/cpl/alpha', 'm3/cpl/alpha']]
    three_models.update_params([change], links=links)
    s = _reopen(three_models)
    try:
        for name in ('m1', 'm2', 'm3'):
            par = _par(s, f'{name}/cpl/alpha')
            assert (par.val, par.prior_info) == (-0.3, 'unif(-1.5, 0.5)')
    finally:
        s.close()


def test_unlink_keeps_a_default_prior_of_another_component(me_cpl_session):
    me_cpl_session.build_model('m2', 'pl')
    me_cpl_session.update_params([], links=[['m1/cpl/alpha', 'm2/pl/alpha']])
    assert _par(me_cpl_session, 'm2/pl/alpha').prior_info == 'unif(-2, 2)'
    me_cpl_session.update_params([], unlinks=['m2/pl/alpha'])
    assert _par(me_cpl_session, 'm2/pl/alpha').prior_info == 'unif(-2, 2)'
    s = _reopen(me_cpl_session)
    try:
        assert _par(s, 'm2/pl/alpha').prior_info == 'unif(-2, 2)'
    finally:
        s.close()


def test_unlinking_two_members_keeps_group_prior(session, me_files):
    session.add_data_unit('me', **me_files, notc=[8, 900])
    for model in ('m1', 'm2', 'm3'):
        session.build_model(model, 'cpl')
    group = ['m1/cpl/alpha', 'm2/cpl/alpha', 'm3/cpl/alpha']
    prior = {'name': 'unif', 'args': [-1.5, 0.5]}
    session.update_params([{'address': 'm1/cpl/alpha', 'prior': prior}], links=[group])
    session.update_params([], unlinks=['m1/cpl/alpha', 'm2/cpl/alpha'])
    for model in ('m1', 'm2', 'm3'):
        rows = session.describe_model(model)['result']['components']['cpl']['params']
        alpha = next(r for r in rows if r['label'] == '$\\alpha$')
        assert 'unif' in str(alpha['prior']) and '-1.5' in str(alpha['prior']), model


def test_free_params_count_a_linked_pair_once(me_cpl_session):
    me_cpl_session.build_model('m2', 'cpl+pl')
    me_cpl_session.update_params([], links=[['m2/cpl/alpha', 'm2/pl/alpha']])
    env = me_cpl_session.setup_infer('fit2', [['d', 'm2']])
    addresses = [row['address'] for row in env['result']['free_params']]
    assert len(addresses) == me_cpl_session._build_infer('fit2').free_nparams
    plan = me_cpl_session.plan_sampling('fit2', sampler='emcee', settings=QUICK, name='p2')
    assert addresses == plan['result']['free_params']


def test_edits_through_links_shared_components_and_units_mark_results_stale(
    me_cpl_session, me_files
):
    me_cpl_session.build_model('m2', 'cpl')
    me_cpl_session.update_params([], links=[['m1/cpl/alpha', 'm2/cpl/alpha']])
    me_cpl_session.build_model('combo', 'm2+bb')
    me_cpl_session.setup_infer('fit_combo', [['d', 'combo']])
    me_cpl_session.run_maxlike('fit_combo', name='ml')
    env = me_cpl_session.update_params([{'address': 'm1/cpl/alpha', 'value': -0.5}])
    assert 'result_stale' in [c['code'] for c in env['checks']]
    env = me_cpl_session.add_data_unit('me', **me_files, notc=[10, 900])
    assert 'result_stale' in [c['code'] for c in env['checks']]


def test_export_refuses_to_overwrite_outside_workdir(session, tmp_path):
    victim = tmp_path / 'notes.json'
    victim.write_text('keep me')
    with pytest.raises(ValueError, match='overwrite'):
        session.export_spec(str(victim))
    assert victim.read_text() == 'keep me'
    session.export_spec(str(victim), overwrite=True)
    assert victim.read_text() != 'keep me'


def test_export_checks_extension(session, tmp_path):
    with pytest.raises(ValueError, match=r'\.py'):
        session.export_script(str(tmp_path / 'rc'))
    with pytest.raises(ValueError, match=r'\.json'):
        session.export_spec(str(tmp_path / 'spec.txt'))


def test_export_inside_workdir_can_be_repeated(session):
    script1 = session.export_script()['files'][0]
    script2 = session.export_script()['files'][0]
    assert script1 == script2 and os.path.isfile(script2)
    spec1 = session.export_spec('exports/spec.json')['files'][0]
    spec2 = session.export_spec('exports/spec.json')['files'][0]
    assert spec1 == spec2 and _read_json(spec2)['format'] == 'bayspec-session'


@pytest.mark.parametrize(
    'path', ['session.json', 'jobs/x/plan.json', 'results/r1.json', 'results/r1/s.json']
)
def test_export_refuses_reserved_paths_in_workdir(me_cpl_session, path):
    with pytest.raises(ValueError, match='reserved'):
        me_cpl_session.export_spec(path)
    assert _read_json(os.path.join(me_cpl_session.workdir, 'session.json'))['format'] == (
        'bayspec-session'
    )


@pytest.mark.parametrize('path', ['Session.json', 'SESSION.json', 'JOBS/x.json', 'Results/r1.json'])
def test_export_refuses_reserved_paths_in_any_case(me_cpl_session, path):
    with pytest.raises(ValueError, match='reserved'):
        me_cpl_session.export_spec(path)
    assert _read_json(os.path.join(me_cpl_session.workdir, 'session.json'))['format'] == (
        'bayspec-session'
    )


def test_export_refuses_reserved_paths_through_a_recased_workdir(me_cpl_session):
    workdir = me_cpl_session.workdir
    recased = os.path.join(os.path.dirname(workdir), os.path.basename(workdir).upper())
    if not os.path.exists(recased):
        pytest.skip('file system is case-sensitive')
    with pytest.raises(ValueError, match='reserved'):
        me_cpl_session.export_spec(os.path.join(recased, 'session.json'), overwrite=True)
    assert _read_json(os.path.join(workdir, 'session.json'))['format'] == 'bayspec-session'


def test_export_still_writes_ordinary_files_in_workdir(me_cpl_session):
    assert me_cpl_session.export_spec('exports/copy.json')['files']
    assert me_cpl_session.export_spec('copy.json')['files']


def test_describe_model_gives_addresses(session):
    session.build_model('m1', 'cpl')
    rows = session.describe_model('m1')['result']['components']['cpl']['params']
    addresses = [row['address'] for row in rows]
    assert addresses[0] == 'm1/cpl/$\\alpha$'
    session.update_params([{'address': a, 'frozen': False} for a in addresses])


def test_duplicate_link_is_stored_once(session):
    session.build_model('m', 'cpl+cpl')
    session.update_params([], links=[['m/cpl/alpha', 'm/cpl_2/alpha']])
    session.update_params([], links=[['m/cpl/alpha', 'm/cpl_2/alpha', 'm/cpl/alpha']])
    assert session._spec['links'] == [['m/cpl/$\\alpha$', 'm/cpl_2/$\\alpha$']]


def test_unlink_restores_independent_params(workdir):
    s = Session.open(str(workdir))
    try:
        s.build_model('m', 'cpl+cpl')
        s.update_params([], links=[['m/cpl/alpha', 'm/cpl_2/alpha']])
        prior = {'name': 'unif', 'args': [-1.8, 1]}
        s.update_params([{'address': 'm/cpl/alpha', 'value': -0.7, 'prior': prior}])
        s.update_params([], unlinks=['m/cpl/alpha'])
        assert s._spec['links'] == []
        s.update_params([{'address': 'm/cpl/alpha', 'value': -1.2}])
        assert _alpha(s, 'm', 'cpl_2') == -0.7
    finally:
        s.close()
    s2 = Session.open(str(workdir))
    try:
        second = s2._objects['models']['m'].pdicts['cpl_2']['$\\alpha$']
        assert (_alpha(s2, 'm', 'cpl'), second.val) == (-1.2, -0.7)
        assert second.prior_info == 'unif(-1.8, 1)'
    finally:
        s2.close()


def test_unlink_unknown_address_is_refused(session):
    session.build_model('m', 'cpl')
    with pytest.raises(ValueError, match='not linked'):
        session.update_params([], unlinks=['m/cpl/alpha'])


def test_reopen_with_background_stat_and_no_background_needs_repair(workdir, me_files):
    s = Session.open(str(workdir))
    try:
        s.add_data_unit('me', src=me_files['src'], rsp=me_files['rsp'], notc=[8, 900], stat='pstat')
    finally:
        s.close()
    path = os.path.join(str(workdir), 'session.json')
    spec = _read_json(path)
    spec['data_units']['me']['stat'] = 'cstat'
    with open(path, 'w') as f:
        json.dump(spec, f)
    s2 = Session.open(str(workdir))
    try:
        codes = [c['code'] for c in s2.status()['checks']]
        assert codes == ['data_file_problem']
        assert 'background' in s2.status()['checks'][0]['message']
    finally:
        s2.close()


def test_link_warns_when_member_settings_are_replaced(session):
    session.build_model('m1', 'cpl')
    session.build_model('m2', 'cpl')
    session.update_params(
        [{'address': 'm2/cpl/alpha', 'value': -0.5, 'prior': {'name': 'unif', 'args': [-3, 1]}}]
    )
    env = session.update_params([], links=[['m1/cpl/alpha', 'm2/cpl/alpha']])
    replaced = [c for c in env['checks'] if c['code'] == 'link_settings_replaced']
    assert len(replaced) == 1 and replaced[0]['level'] == 'warn'
    assert 'm2/cpl/$\\alpha$' in replaced[0]['message']
    assert 'm1/cpl/$\\alpha$' not in replaced[0]['message'].split(':', 1)[1]


def test_link_of_identical_settings_does_not_warn(session):
    session.build_model('m1', 'cpl')
    session.build_model('m2', 'cpl')
    env = session.update_params([], links=[['m1/cpl/alpha', 'm2/cpl/alpha']])
    assert 'link_settings_replaced' not in [c['code'] for c in env['checks']]


def test_build_model_result_has_addresses(session):
    env = session.build_model('m1', 'cpl')
    rows = env['result']['components']['cpl']['params']
    assert rows[0]['address'] == 'm1/cpl/$\\alpha$'
