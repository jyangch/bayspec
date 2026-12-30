"""Tests for ``bayspec.session.model`` and parameter/prior/config validation."""

import pytest

from bayspec.model.local import cpl, local_models
from bayspec.session.check import check_prior, has_block, make_check, prior_bounds
from bayspec.session.model import (
    apply_changes,
    apply_links,
    build_model_from_expr,
    build_prior,
    describe_model,
    list_local_models,
    list_prior_names,
    resolve_cfg,
    resolve_param,
)


def test_list_models_filters():
    rows = list_local_models(kind='mul')
    assert {'tbabs', 'phabs', 'wabs'} <= {r['name'] for r in rows}
    assert all(r['kind'] == 'mul' for r in rows)
    names = {r['name'] for r in list_local_models(keyword='CPL')}
    assert {'cpl', 'hlecpl'} <= names and 'band' not in names


def test_list_models_skips_models_with_missing_external_assets(monkeypatch, tmp_path):
    class _MissingConfigModel:
        def __init__(self):
            raise FileNotFoundError(str(tmp_path / 'prompt.toml'))

    class _MissingBinaryModel:
        type = 'add'

        def __init__(self):
            self.pdicts = {}
            self.mo_dir = str(tmp_path / 'missing_kernel.o')

    monkeypatch.setitem(local_models, 'missing_cfg', _MissingConfigModel)
    monkeypatch.setitem(local_models, 'missing_bin', _MissingBinaryModel)
    names = {row['name'] for row in list_local_models()}
    assert 'cpl' in names
    assert 'missing_cfg' not in names
    assert 'missing_bin' not in names


def test_list_prior_names():
    assert 'unif' in list_prior_names() and 'norm' in list_prior_names()


def test_build_prior_validates():
    assert build_prior({'name': 'unif', 'args': [-2, 2]}).info == 'unif(-2, 2)'
    with pytest.raises(ValueError, match='nosuch'):
        build_prior({'name': 'nosuch', 'args': []})
    with pytest.raises(ValueError, match='unif'):
        build_prior({'name': 'unif', 'args': [1]})


def test_build_model_component_keys():
    model = build_model_from_expr('tbabs*(cpl+bb+cpl)', {})
    assert list(model.mdicts) == ['tbabs', 'cpl', 'bb', 'cpl_2']


def test_build_model_shares_existing_instance():
    base = build_model_from_expr('cpl', {})
    combo = build_model_from_expr('base+bb', {'base': base})
    assert combo.mdicts['cpl'] is base


def test_build_model_refuses_renaming_existing():
    base = build_model_from_expr('cpl', {})
    with pytest.raises(ValueError, match='left'):
        build_model_from_expr('cpl+base', {'base': base})
    assert list(base.mdicts) == ['cpl']


@pytest.mark.parametrize(
    'expr', ["__import__('os')", 'cpl.func', 'cpl()', 'cpl ** 2', 'nosuch+cpl', 'True*cpl', '']
)
def test_build_model_rejects_unsafe_expr(expr):
    with pytest.raises(ValueError):
        build_model_from_expr(expr, {})


def test_describe_model_lists_params_and_cfgs():
    model = build_model_from_expr('cpl', {})
    standalone = describe_model(model)
    comp = standalone['components']['cpl']
    assert [p['label'] for p in comp['params']] == ['$\\alpha$', 'log$E_p$', 'log$A$']
    assert all('address' not in p for p in comp['params'])
    assert 'vfv_peak' in [c['label'] for c in comp['cfgs']]
    assert all('address' not in c for c in comp['cfgs'])

    named = describe_model(model, name='m1')
    named_comp = named['components']['cpl']
    assert [p['address'] for p in named_comp['params']] == [
        'm1/cpl/$\\alpha$',
        'm1/cpl/log$E_p$',
        'm1/cpl/log$A$',
    ]
    cfg_addresses = {c['label']: c['address'] for c in named_comp['cfgs']}
    assert cfg_addresses['pivot_energy'] == 'm1/cpl/pivot_energy'
    assert cfg_addresses['vfv_peak'] == 'm1/cpl/vfv_peak'


def test_describe_model_keeps_a_local_model_constructor_error(session, monkeypatch):
    class _FaultyModel:
        def __init__(self):
            raise ValueError('broken constructor')

    monkeypatch.setitem(local_models, 'faulty', _FaultyModel)
    with pytest.raises(ValueError, match='broken constructor'):
        session.describe_model('faulty')
    with pytest.raises(ValueError, match='not a session model nor a local model'):
        session.describe_model('nosuchmodel')


def test_apply_changes_cfg_then_params():
    models = {'m': build_model_from_expr('cpl', {})}
    apply_changes(
        models,
        {},
        [
            {'address': 'm/cpl/alpha', 'prior': {'name': 'unif', 'args': [-3, 1]}, 'value': -0.5},
            {'address': 'm/cpl/vfv_peak', 'cfg': False},
        ],
    )
    par = resolve_param(models, {}, 'm/cpl/alpha')
    assert par.val == -0.5 and par.prior_info == 'unif(-3, 1)'
    assert resolve_cfg(models, 'm/cpl/vfv_peak').val is False


def test_apply_changes_rolls_back_on_error():
    models = {'m': build_model_from_expr('cpl', {})}
    before = resolve_param(models, {}, 'm/cpl/alpha').val
    with pytest.raises(ValueError):
        apply_changes(
            models,
            {},
            [
                {'address': 'm/cpl/alpha', 'value': 0.3},
                {'address': 'm/cpl/nosuch', 'value': 1.0},
            ],
        )
    assert resolve_param(models, {}, 'm/cpl/alpha').val == before


def test_apply_changes_rolls_back_cfg():
    models = {'m': build_model_from_expr('cpl', {})}
    with pytest.raises(ValueError):
        apply_changes(
            models,
            {},
            [
                {'address': 'm/cpl/vfv_peak', 'cfg': False},
                {'address': 'm/cpl/nosuch', 'value': 1.0},
            ],
        )
    assert resolve_cfg(models, 'm/cpl/vfv_peak').val is True
    assert 'log$E_p$' in models['m'].pdicts['cpl']


def test_apply_changes_rejects_unknown_key():
    models = {'m': build_model_from_expr('cpl', {})}
    with pytest.raises(ValueError, match='valu'):
        apply_changes(models, {}, [{'address': 'm/cpl/alpha', 'valu': 1}])


@pytest.mark.parametrize(
    'label, value',
    [
        ('redshift', 'abc'),
        ('redshift', None),
        ('redshift', -1),
        ('redshift', True),
        ('redshift', float('inf')),
        ('pivot_energy', 0),
        ('pivot_energy', -3),
        ('vfv_peak', 1),
    ],
)
def test_bad_cfg_values_are_refused(me_cpl_session, label, value):
    with pytest.raises(ValueError, match=label):
        me_cpl_session.update_params([{'address': f'm1/cpl/{label}', 'cfg': value}])


def test_good_cfg_values_are_taken(me_cpl_session):
    me_cpl_session.update_params([{'address': 'm1/cpl/redshift', 'cfg': 1}])
    me_cpl_session.update_params([{'address': 'm1/cpl/vfv_peak', 'cfg': False}])
    comp = me_cpl_session._objects['models']['m1'].mdicts['cpl']
    assert comp.config['redshift'].val == 1
    assert comp.config['vfv_peak'].val is False
    assert 'log$E_c$' in comp.params


def test_nonnegative_prior_blocks():
    models = {'m': build_model_from_expr('tbabs*cpl', {})}
    with pytest.raises(ValueError, match='negative'):
        apply_changes(
            models, {}, [{'address': 'm/tbabs/NH', 'prior': {'name': 'unif', 'args': [-1, 10]}}]
        )


def test_log_scale_prior_not_blocked():
    models = {'m': build_model_from_expr('cpl', {})}
    checks = apply_changes(
        models, {}, [{'address': 'm/cpl/logA', 'prior': {'name': 'unif', 'args': [-10, 10]}}]
    )
    assert not has_block(checks)


def test_heuristic_range_uses_linear_space():
    checks = check_prior('log$E_p$', {'name': 'unif', 'args': [-3, 8]})
    assert checks and all(
        c['level'] == 'warn' and c['code'].startswith('heuristic:') for c in checks
    )
    assert check_prior('log$E_p$', {'name': 'unif', 'args': [1, 3]}) == []


def test_positive_data_param_blocks():
    checks = check_prior('sf', {'name': 'unif', 'args': [0, 2]})
    assert has_block(checks)


def test_make_check_validates_level():
    with pytest.raises(ValueError):
        make_check('fatal', 'x', 'y')


def test_apply_links_shares_value():
    models = {'m': build_model_from_expr('cpl+cpl', {})}
    apply_links(models, {}, [['m/cpl/alpha', 'm/cpl_2/alpha']])
    resolve_param(models, {}, 'm/cpl/alpha').val = -1.2
    assert resolve_param(models, {}, 'm/cpl_2/alpha').val == -1.2


@pytest.mark.parametrize('bad', ['abc', None, float('nan'), float('inf'), True])
def test_apply_changes_rejects_non_numeric_value(bad):
    models = {'m': cpl()}
    with pytest.raises(ValueError, match='finite number'):
        apply_changes(models, {}, [{'address': 'm/cpl/alpha', 'value': bad}])
    assert models['m'].pdicts['cpl']['$\\alpha$'].val != bad


def test_value_outside_prior_warns():
    models = {'m': cpl()}
    checks = apply_changes(
        models,
        {},
        [{'address': 'm/cpl/alpha', 'prior': {'name': 'unif', 'args': [-2, 2]}, 'value': 50}],
    )
    assert any(c['code'] == 'value_outside_prior' for c in checks)
    assert not has_block(checks)


def test_prior_args_must_be_numbers():
    with pytest.raises(ValueError, match='finite numbers'):
        apply_changes(
            {'m': cpl()},
            {},
            [{'address': 'm/cpl/alpha', 'prior': {'name': 'unif', 'args': ['a', 2]}}],
        )


def test_check_prior_survives_huge_log_bounds():
    checks = check_prior('log$E_p$', {'name': 'unif', 'args': [0, 500]})
    assert any(c['code'] == 'heuristic:range_ep' for c in checks)


@pytest.mark.parametrize(
    'args, bounds',
    [
        ([1, 10], (1, 10)),
        ([1, 10, 0, 1], (1, 10)),
        ([1, 10, -5, 1], (-4, 5)),
        ([1, 10, 2], (3, 12)),
    ],
)
def test_prior_bounds_of_logunif_with_loc_and_scale(args, bounds):
    assert prior_bounds({'name': 'logunif', 'args': args}) == pytest.approx(bounds)


def test_check_prior_blocks_a_shifted_logunif_reaching_negative_values():
    checks = check_prior('sf', {'name': 'logunif', 'args': [1, 10, -5, 1]})
    assert any(c['level'] == 'block' for c in checks)
