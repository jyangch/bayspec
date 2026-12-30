"""Tests for ``bayspec.session.data`` and data-stage diagnostic checks."""

import gzip
import os
import shutil
from types import SimpleNamespace

from astropy.io import fits
import numpy as np
import pytest

from bayspec.session import Session
from bayspec.session.check import THRESHOLDS, check_data_unit, check_signal, has_block
from bayspec.session.data import (
    build_data_unit,
    describe_data_unit,
    inspect_files,
    read_poisserr,
    split_row_suffix,
)


def _codes(env):
    return [c['code'] for c in env['checks']]


def _le(example_dir):
    base = os.path.join(example_dir, 'data', 'advanced', 'le')

    return {'src': base + '.src', 'bkg': base + '.bkg', 'rmf': base + '.rmf', 'arf': base + '.arf'}


def _copy(src, dst):
    shutil.copy(src, dst)

    return str(dst)


@pytest.fixture
def xrt_dir(tmp_path, example_dir):
    """Build a Swift-like folder whose spectrum headers name an RMF, ARF, and background."""

    folder = tmp_path / 'xrt'
    folder.mkdir()
    le = os.path.join(example_dir, 'data', 'advanced')
    for source, target in [
        ('le.src', 'obs.pha'),
        ('le.bkg', 'obs_bk.pha'),
        ('le.rmf', 'swxpc.rmf'),
        ('le.arf', 'obs.arf'),
    ]:
        shutil.copy(os.path.join(le, source), folder / target)
    with fits.open(folder / 'obs.pha', mode='update') as hdul:
        header = hdul['SPECTRUM'].header
        header['BACKFILE'], header['RESPFILE'], header['ANCRFILE'] = (
            'obs_bk.pha',
            'swxpc.rmf',
            'obs.arf',
        )

    return folder


@pytest.fixture
def rooted(tmp_path, me_files):
    """Build a rooted session with an observation subfolder and files outside the root."""

    root, outside = tmp_path / 'root', tmp_path / 'outside'
    (root / 'obs').mkdir(parents=True)
    outside.mkdir()
    for key, path in me_files.items():
        shutil.copy(path, outside / f'secret.{key}')
    s = Session.open(str(root / 'fit'), root_dir=str(root))
    yield s, root, outside
    s.close()


def test_inspect_dir_pairs_by_stem(example_dir):
    out = inspect_files(os.path.join(example_dir, 'data', 'quickstart'))
    group = next(g for g in out['groups'] if g['src'].endswith('me.src'))
    assert group['basis'] == 'stem'
    assert group['bkg'].endswith('me.bkg') and group['rsp'].endswith('me.rsp')


def test_inspect_reports_spectrum_metadata(me_files):
    row = inspect_files(me_files['src'])['files'][0]
    assert row['role'] == 'src' and row['channels'] == 128
    assert abs(row['exposure'] - 9.8495) < 1e-6 and row['counts'] > 0


def test_inspect_reports_response_range(me_files):
    row = inspect_files(me_files['rsp'])['files'][0]
    assert row['role'] == 'rsp'
    assert row['energy_range'] == pytest.approx([3.6683204, 2000.0])


def test_inspect_pha2_rows(example_dir):
    phaii = os.path.join(example_dir, 'data', 'phaii')
    src_row = inspect_files(os.path.join(phaii, 'me.src2'))['files'][0]
    assert src_row['role'] == 'src' and src_row['rows'] == 10
    assert len(src_row['row_summary']) == 10
    assert src_row['row_summary'][1]['row'] == 1
    assert src_row['row_summary'][1]['exposure'] == pytest.approx(5.98, rel=1e-3)
    assert src_row['row_summary'][1]['counts'] > 0

    bkg_row = inspect_files(os.path.join(phaii, 'me.bkg2'))['files'][0]
    assert bkg_row['role'] == 'bkg' and len(bkg_row['row_summary']) == 10
    assert bkg_row['row_summary'][1]['counts'] > 0


def test_inspect_missing_path():
    with pytest.raises(FileNotFoundError):
        inspect_files('/no/such/dir')


def test_build_data_unit_matches_quickstart(me_files):
    unit = build_data_unit({**me_files, 'notc': [8, 900], 'stat': 'pgstat'})
    info = describe_data_unit(unit)
    assert info['channels_noticed'] == 119 and info['stat'] == 'pgstat'
    assert info['response_range'] == pytest.approx([3.6683204, 2000.0])


def test_build_data_unit_pha2_row(example_dir):
    me = os.path.join(example_dir, 'data', 'phaii')
    unit = build_data_unit(
        {
            'src': f'{me}/me.src2:1',
            'bkg': f'{me}/me.bkg2:1',
            'rsp': f'{me}/me.rsp2:1',
            'notc': [8, 900],
            'stat': 'pgstat',
        }
    )
    assert describe_data_unit(unit)['channels_noticed'] > 0


def test_split_row_suffix():
    assert split_row_suffix('/a:b/me.src2:3') == ('/a:b/me.src2', 3)
    assert split_row_suffix('/a:b/me.src') == ('/a:b/me.src', None)
    assert split_row_suffix('/a:7/me.src') == ('/a:7/me.src', None)


def test_notc_outside_response_blocks(me_files):
    unit = build_data_unit({**me_files, 'notc': [8, 900], 'stat': 'pgstat'})
    checks = check_data_unit(unit, {**me_files, 'notc': [1e5, 1e6], 'stat': 'pgstat'})
    assert has_block(checks)


def test_notc_partly_outside_warns(me_files):
    unit = build_data_unit({**me_files, 'notc': [8, 3000], 'stat': 'pgstat'})
    checks = check_data_unit(unit, {**me_files, 'notc': [8, 3000], 'stat': 'pgstat'})
    assert not has_block(checks) and any(c['level'] == 'warn' for c in checks)


def test_ogip_respfile_with_ancrfile_is_rmf(xrt_dir):
    out = inspect_files(str(xrt_dir))
    assert len(out['groups']) == 1
    group = out['groups'][0]
    assert group['basis'] == 'ogip' and group['rsp'] is None
    assert group['rmf'].endswith('swxpc.rmf') and group['arf'].endswith('obs.arf')
    roles = {os.path.basename(r['path']): r['role'] for r in out['files']}
    assert roles['obs_bk.pha'] == 'bkg'


def test_rsp_with_arf_is_blocked(session, xrt_dir):
    with pytest.raises(ValueError, match='arf'):
        session.add_data_unit(
            'x',
            src=str(xrt_dir / 'obs.pha'),
            bkg=str(xrt_dir / 'obs_bk.pha'),
            rsp=str(xrt_dir / 'swxpc.rmf'),
            arf=str(xrt_dir / 'obs.arf'),
            notc=[0.5, 8],
        )


def test_add_data_unit_refuses_rmf_without_arf(session, example_dir):
    le = os.path.join(example_dir, 'data', 'advanced', 'le')
    with pytest.raises(ValueError, match='arf'):
        session.add_data_unit('le', src=le + '.src', bkg=le + '.bkg', rmf=le + '.rmf')
    assert 'le' not in session._spec['data_units']


def test_build_data_unit_refuses_rmf_without_arf(example_dir):
    le = os.path.join(example_dir, 'data', 'advanced', 'le')
    with pytest.raises(ValueError, match='arf'):
        build_data_unit({'src': le + '.src', 'rmf': le + '.rmf'})


def test_add_data_unit_needs_one_response(session, me_files):
    with pytest.raises(ValueError, match='rsp or rmf'):
        session.add_data_unit('me', src=me_files['src'], bkg=me_files['bkg'])
    with pytest.raises(ValueError, match='rsp'):
        session.add_data_unit('me', **me_files, rmf=me_files['rsp'])


def test_pha2_rows_and_rsp2_extvers(session, example_dir):
    me = os.path.join(example_dir, 'data', 'phaii')
    env = session.add_data_unit(
        'u', src=f'{me}/me.src2:0', bkg=f'{me}/me.bkg2:0', rsp=f'{me}/me.rsp2:1', notc=[8, 900]
    )
    assert env['result']['channels_noticed'] > 0
    with pytest.raises(ValueError, match=r'EXTVER.*\[1\]'):
        session.add_data_unit(
            'v', src=f'{me}/me.src2:0', bkg=f'{me}/me.bkg2:0', rsp=f'{me}/me.rsp2:0'
        )
    fingerprint = Session._build_fingerprint(session._spec['data_units']['u'])
    assert fingerprint['rows'] == {'src': 0, 'bkg': 0, 'rsp': 1}


@pytest.mark.parametrize('stat', ['cstat', 'ppstat'])
def test_background_statistic_without_background_is_blocked(session, me_files, stat):
    with pytest.raises(ValueError, match='no background'):
        session.add_data_unit(
            'me', src=me_files['src'], rsp=me_files['rsp'], notc=[8, 900], stat=stat
        )
    assert 'me' not in session._spec['data_units']


def test_pstat_with_background_warns(session, me_files):
    env = session.add_data_unit('me', **me_files, notc=[8, 900], stat='pstat')
    assert _codes(env) == ['pstat_ignores_background']
    assert env['checks'][0]['level'] == 'warn'


def test_pstat_without_background_passes(session, me_files):
    env = session.add_data_unit(
        'me', src=me_files['src'], rsp=me_files['rsp'], notc=[8, 900], stat='pstat'
    )
    assert env['checks'] == []


def test_read_poisserr(me_files, example_dir):
    assert read_poisserr(me_files['bkg']) is False
    assert read_poisserr(_le(example_dir)['bkg']) is True
    assert read_poisserr(me_files['rsp']) is None


def test_clean_unit_has_no_data_warnings(session, me_files):
    assert _codes(session.add_data_unit('me', **me_files, notc=[8, 900])) == []


def test_gaussian_background_with_cstat_warns(session, me_files):
    env = session.add_data_unit('me', **me_files, notc=[8, 900], stat='cstat')
    assert 'bkg_gaussian_with_cstat' in _codes(env)


def test_sparse_poisson_background_with_pgstat_warns(session, example_dir):
    env = session.add_data_unit('le', **_le(example_dir), notc=[1.5, 10], stat='pgstat')
    assert 'bkg_poisson_with_pgstat' in _codes(env)


def test_low_counts_with_chi2_warns(session, he_files):
    env = session.add_data_unit('he', **he_files, notc=[300, 38000], stat='chi2')
    assert 'low_counts_with_chi2' in _codes(env)


def test_low_snr_warns(session, me_files):
    env = session.add_data_unit('me', **me_files, notc=[850, 900])
    low = [c for c in env['checks'] if c['code'] == 'heuristic:low_snr']
    assert low and low[0]['level'] == 'warn' and '1.9' in low[0]['message']


def test_high_background_fraction_warns(session, he_files):
    env = session.add_data_unit('he', **he_files, notc=[10000, 38000])
    assert 'heuristic:high_bkg_fraction' in _codes(env)


def test_thresholds_name_their_source():
    for code, (value, source) in THRESHOLDS.items():
        assert source, code
        assert isinstance(value, (int, float))


def test_inspect_files_skips_links_that_leave_the_root(rooted):
    s, root, outside = rooted
    os.symlink(outside / 'secret.src', root / 'obs' / 'leak.src')
    files = s.inspect_files(str(root / 'obs'))['result']['files']
    assert files == []


def test_inspect_files_ignores_ogip_links_that_leave_the_root(rooted, me_files):
    s, root, outside = rooted
    src = root / 'obs' / 'obs.src'
    shutil.copy(me_files['src'], src)
    fits.setval(str(src), 'BACKFILE', value=str(outside / 'secret.bkg'), extname='SPECTRUM')
    fits.setval(str(src), 'RESPFILE', value='../../outside/secret.rsp', extname='SPECTRUM')
    group = s.inspect_files(str(root / 'obs'))['result']['groups'][0]
    assert group['basis'] == 'stem'
    linked = [group[key] for key in ('bkg', 'rsp', 'rmf', 'arf') if group[key]]
    assert all(str(outside) not in path for path in linked)


def test_inspect_reports_matrix_counts(example_dir):
    qs_files = inspect_files(os.path.join(example_dir, 'data', 'quickstart'))['files']
    phaii_files = inspect_files(os.path.join(example_dir, 'data', 'phaii'))['files']
    counts = {os.path.basename(f['path']): f.get('matrices') for f in qs_files + phaii_files}
    assert counts['me.rsp'] == 1
    assert counts['me.rsp2'] >= 1
    assert counts['me.src'] is None


def test_inspect_pairs_le2_background(example_dir):
    report = inspect_files(os.path.join(example_dir, 'data', 'intermediate'))
    roles = {os.path.basename(f['path']): f['role'] for f in report['files']}
    assert roles['le.bkg'] == 'bkg'
    group = next(g for g in report['groups'] if g['src'].endswith('le.src'))
    assert os.path.basename(group['bkg']) == 'le.bkg'
    assert (group['rsp'], os.path.basename(group['rmf'])) == (None, 'le.rmf')


def test_inspect_handles_gzip_and_stem_pairs(tmp_path, me_files, example_dir):
    for key in ('src', 'bkg'):
        with open(me_files[key], 'rb') as f, gzip.open(tmp_path / f'obs.{key}.gz', 'wb') as g:
            g.write(f.read())
    _copy(me_files['rsp'], tmp_path / 'obs.rsp')
    _copy(os.path.join(example_dir, 'data', 'advanced', 'le.arf'), tmp_path / 'obs.arf')
    report = inspect_files(str(tmp_path))
    roles = {os.path.basename(f['path']): f['role'] for f in report['files']}
    assert roles['obs.bkg.gz'] == 'bkg'
    (group,) = report['groups']
    assert os.path.basename(group['bkg']) == 'obs.bkg.gz'
    assert os.path.basename(group['rsp']) == 'obs.rsp'
    assert group['arf'] is None


def test_inspect_follows_dotted_backfile_and_remote_rmf(tmp_path, example_dir):
    le = os.path.join(example_dir, 'data', 'advanced')
    data = tmp_path / 'data'
    resp = tmp_path / 'resp'
    data.mkdir()
    resp.mkdir()
    src = _copy(os.path.join(le, 'le.src'), data / 'obs.pha')
    _copy(os.path.join(le, 'le.bkg'), data / 'sky.pha')
    _copy(os.path.join(le, 'le.rmf'), resp / 'obs.rmf')
    with fits.open(src, mode='update') as hdul:
        header = hdul['SPECTRUM'].header
        header['BACKFILE'] = './sky.pha'
        header['RESPFILE'] = '../resp/obs.rmf'
        header['ANCRFILE'] = 'none'
    report = inspect_files(src)
    (group,) = report['groups']
    assert group['basis'] == 'ogip'
    assert group['rmf'] == str(resp / 'obs.rmf')
    assert group['rsp'] is None
    roles = {os.path.basename(f['path']): f['role'] for f in inspect_files(str(data))['files']}
    assert roles == {'obs.pha': 'src', 'sky.pha': 'bkg'}


def test_check_signal_accepts_a_gaussian_spectrum_with_negative_net_counts():
    unit = SimpleNamespace(
        corr_alpha=1.0,
        src_counts=np.array([-5.0, -3.0, 2.0]),
        src_errors=np.array([2.0, 2.0, 2.0]),
        bkg_counts=np.array([1.0, 1.0, 1.0]),
        bkg_errors=np.array([1.0, 1.0, 1.0]),
    )
    for stat in ('chi2', 'gstat'):
        codes = [c['code'] for c in check_signal(unit, {'stat': stat, 'bkg': 'b.pha'})]
        assert 'heuristic:low_snr' in codes


def test_signal_check_survives_zero_background_error():
    unit = SimpleNamespace(
        corr_alpha=1.0,
        src_counts=np.array([30.0, 40.0]),
        bkg_counts=np.array([10.0, 12.0]),
        bkg_errors=np.zeros(2),
    )
    checks = check_signal(unit, {'bkg': 'b.pha', 'stat': 'pgstat'})
    assert 'heuristic:low_snr' not in [c['code'] for c in checks]


def test_energy_grid_skips_a_zero_channel_edge():
    unit = SimpleNamespace(rsp_chbin=np.array([[0.0, 1.0], [1.0, 10.0]]))
    grid = Session._build_energy_grid([unit])
    assert np.all(np.isfinite(grid)) and grid[0] == 1.0
    zero = SimpleNamespace(rsp_chbin=np.array([[0.0, 0.0]]))
    assert np.all(np.isfinite(Session._build_energy_grid([zero])))
