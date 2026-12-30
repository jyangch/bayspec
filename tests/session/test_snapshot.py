"""Tests for ``bayspec.session.snapshot`` and path resolution helpers."""

import os

import pytest

from bayspec.session.session import resolve_path
from bayspec.session.snapshot import (
    hash_file,
    match_label,
    new_spec,
    normalize_label,
    parse_address,
    validate_spec,
)


def _posterior_spec(workdir, **overrides):
    """Return a valid snapshot with one posterior result entry, updated by ``overrides``."""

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


def test_new_spec_validates():
    spec = new_spec()
    validate_spec(spec)
    assert spec['format'] == 'bayspec-session' and spec['version'] == 1
    for key in ('data_units', 'data', 'models', 'infers', 'params', 'cfgs', 'links', 'results'):
        assert key in spec


def test_validate_rejects_foreign_format():
    with pytest.raises(ValueError, match='bayspec-session'):
        validate_spec({'format': 'other', 'version': 1})


def test_validate_rejects_future_version():
    spec = new_spec()
    spec['version'] = 99
    with pytest.raises(ValueError, match='version'):
        validate_spec(spec)


def test_normalize_label():
    assert normalize_label('log$E_{p}$') == 'logep'
    assert normalize_label('$\\alpha$') == 'alpha'
    assert normalize_label('$N_H$') == 'nh'


@pytest.mark.parametrize('query', ['log$E_p$', 'logEp', 'logep', 'LOGEP'])
def test_match_label_variants(query):
    assert match_label(query, ['$\\alpha$', 'log$E_p$', 'log$A$']) == 'log$E_p$'


def test_match_label_unknown_lists_choices():
    with pytest.raises(ValueError, match=r'log\$A\$'):
        match_label('Ep', ['$\\alpha$', 'log$E_p$', 'log$A$'])


def test_parse_address():
    assert parse_address('m1/cpl_2/alpha') == ('model', 'm1', 'cpl_2', 'alpha')
    assert parse_address('me/sf') == ('data', 'me', None, 'sf')
    with pytest.raises(ValueError):
        parse_address('a/b/c/d')
    with pytest.raises(ValueError):
        parse_address('a//c')


@pytest.mark.parametrize('label', ['x\nprint(1)', 'x\rprint(1)', 'x\u2028print(1)', 'x\tb'])
def test_parse_address_rejects_control_characters(label):
    with pytest.raises(ValueError, match='address'):
        parse_address(f'm1/cpl/{label}')


def test_hash_file_changes_with_content(tmp_path):
    path = tmp_path / 'x.txt'
    path.write_text('a')
    first = hash_file(str(path))
    path.write_text('b')
    assert hash_file(str(path)) != first and first.startswith('sha256:')


def test_validate_spec_rejects_a_newline_in_init_values(workdir):
    payload = 'm1/cpl/gone\nprint("INJECTED")  # '
    with pytest.raises(ValueError, match='init_values'):
        validate_spec(_posterior_spec(workdir, init_values={payload: 0.0}))


def test_validate_spec_rejects_init_values_of_an_unknown_object(workdir):
    with pytest.raises(ValueError, match='unknown object'):
        validate_spec(_posterior_spec(workdir, init_values={'m9/cpl/alpha': 0.0}))


@pytest.mark.parametrize(
    'settings, match',
    [
        ({'nstep': 300, 'savepath': '/tmp/x'}, 'savepath'),
        ({'nstep': 300, 'random_seed': 1}, 'random_seed'),
        ({'nstep': 300, 'n_workers': '2'}, 'n_workers'),
        ({'nstep': True}, 'nstep'),
        ({'nstep': 300.5}, 'nstep'),
    ],
)
def test_validate_spec_rejects_bad_sampler_settings(workdir, settings, match):
    with pytest.raises(ValueError, match=match):
        validate_spec(_posterior_spec(workdir, settings=settings))


def test_validate_spec_rejects_results_without_a_summary(workdir):
    spec = _posterior_spec(workdir)
    del spec['results']['r1']['summary']
    with pytest.raises(ValueError, match='summary'):
        validate_spec(spec)

    spec = _posterior_spec(workdir)
    spec['results']['r1'] = {'kind': 'maxlike', 'infer': 'fit1', 'method': 'iminuit'}
    with pytest.raises(ValueError, match='summary'):
        validate_spec(spec)

    spec['results']['r1']['summary'] = {'best': {'m1/cpl/alpha': 'x'}}
    with pytest.raises(ValueError, match='best'):
        validate_spec(spec)


@pytest.mark.parametrize(
    'section, value', [('params', []), ('cfgs', None), ('links', {}), ('hashes', None)]
)
def test_validate_spec_rejects_wrong_container_types(workdir, section, value):
    spec = _posterior_spec(workdir)
    if section == 'hashes':
        spec['data_units']['me']['hashes'] = value
    else:
        spec[section] = value
    with pytest.raises(ValueError, match=section):
        validate_spec(spec)


@pytest.mark.parametrize(
    'overrides, match',
    [
        ({'job': '../../victim'}, 'job'),
        ({'job': 'other'}, 'job'),
        ({'savepath': 3}, 'savepath'),
        ({'data_fingerprint': []}, 'data_fingerprint'),
        ({'settings': {"nstep=1);__import__('os').system('x');dict(x": 1}}, 'setting'),
        ({'settings': {'class': 1}}, 'setting'),
        ({'settings': []}, 'setting'),
        ({'seed': True}, 'seed'),
        ({'seed': 1.5}, 'seed'),
        ({'init_values': {'not an address': 1.0}}, 'init_values'),
        ({'init_values': {'m1/cpl/alpha': 'x'}}, 'init_values'),
    ],
)
def test_validate_spec_rejects_bad_posterior_entries(workdir, overrides, match):
    with pytest.raises(ValueError, match=match):
        validate_spec(_posterior_spec(workdir, **overrides))


def test_validate_spec_accepts_a_good_posterior_entry(workdir):
    spec = _posterior_spec(workdir, init_values={'m1/cpl/alpha': -1.0})
    validate_spec(spec)
    assert spec['results']['r1']['init_values'] == {'m1/cpl/alpha': -1.0}


def test_resolve_path_keeps_a_colon_in_a_plain_path(tmp_path):
    assert resolve_path('/x/run:00', str(tmp_path), must_exist=False) == '/x/run:00'
    assert resolve_path('/x/me.pha:3', str(tmp_path), must_exist=False, allow_row=True) == (
        '/x/me.pha:3'
    )


def test_resolve_path_takes_the_real_path_of_the_root(tmp_path):
    real = tmp_path / 'real'
    real.mkdir()
    (real / 'f.txt').write_text('x')
    link = tmp_path / 'link'
    link.symlink_to(real)
    assert resolve_path(str(real / 'f.txt'), str(tmp_path), root_dir=str(link)).endswith('f.txt')
