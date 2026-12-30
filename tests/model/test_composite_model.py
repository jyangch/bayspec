from collections import OrderedDict
import warnings

import numpy as np
import pytest

from bayspec.data.data import DataUnit
from bayspec.data.response import Response
from bayspec.data.spectrum import Source
from bayspec.model.local import hecut, pl
from bayspec.model.local.additive import bb
from bayspec.model.model import Additive, CompositeModel, Model
from bayspec.util.info import Info
from bayspec.util.param import Par
from bayspec.util.prior import unif
from bayspec.util.tools import parse_negrid, parse_ntgrid, sample_statistic


@pytest.mark.parametrize(
    ('build', 'names'),
    [
        (lambda: bb() + bb() + bb(), ['bb', 'bb_2', 'bb_3']),
        (lambda: pl() + (pl() + pl()), ['pl', 'pl_3', 'pl_2']),
        (lambda: pl() + pl() + pl() + pl(), ['pl', 'pl_2', 'pl_3', 'pl_4']),
    ],
)
def test_same_name_components_get_distinct_suffixes(build, names):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        model = build()

    assert list(model.mdicts) == names
    assert len(model.par) == 2 * len(names)


class _PowerAdd(Additive):
    def __init__(self, expr='padd'):
        self.expr = expr
        self.config = OrderedDict()
        self.params = OrderedDict(
            [('A', Par(1.0, unif(0.0, 2.0))), ('B', Par(-1.0, unif(-3.0, 0.0)))]
        )

    def func(self, E, T=None, O=None):  # noqa: E741
        return self.params['A'].value * np.asarray(E, dtype=float) ** self.params['B'].value


class _Plain(Model):
    def __init__(self, expr):
        super().__init__()
        self.expr = expr


def test_at_par_writes_in_order_and_rejects_length_mismatch_before_writing():
    model = _PowerAdd('a') + _PowerAdd('b')
    model.at_par([0.1, -0.2, 0.3, -0.4])
    assert model.pvalues == (0.1, -0.2, 0.3, -0.4)

    for theta in ([0.5, -0.6, 0.7], [0.5, -0.6, 0.7, -0.8, 0.9]):
        with pytest.raises(ValueError, match='theta should have 4 values'):
            model.at_par(theta)
        assert model.pvalues == (0.1, -0.2, 0.3, -0.4)


def test_composite_type_rejects_unknown_operand_type_with_type_error():
    m1, m2 = _Plain('m1'), _Plain('m2')
    composite = m1 + m2
    assert composite.type == 'add'

    m2.type = 'tinv'
    with pytest.raises(TypeError, match=r'unsupported model\.type: tinv'):
        _ = composite.type

    m2.type = 'mul'
    with pytest.raises(ValueError, match=r"unsupported model\.type \('add', 'mul'\) for \+"):
        _ = composite.type


# legal combinations of the v0.4.6 lookup table (``tdict``); its other 48 entries were illegal
_V046_LEGAL_TYPES = {
    'conv(add)': 'add', 'conv(mul)': 'mul', 'conv(conv)': 'conv', 'conv(math)': 'math',
    'add+add': 'add', 'add+math': 'add', 'mul+mul': 'mul', 'mul+math': 'mul',
    'math+add': 'add', 'math+mul': 'mul', 'math+math': 'math',
    'add-add': 'add', 'add-math': 'add', 'mul-mul': 'mul', 'mul-math': 'mul',
    'math-add': 'add', 'math-mul': 'mul', 'math-math': 'math',
    'add*mul': 'add', 'add*math': 'add', 'mul*add': 'add', 'mul*mul': 'mul',
    'mul*math': 'mul', 'math*add': 'add', 'math*mul': 'mul', 'math*math': 'math',
    'add/mul': 'add', 'add/math': 'add', 'mul/mul': 'mul', 'mul/math': 'mul',
    'math/mul': 'mul', 'math/math': 'math',
}  # fmt: skip


def test_composite_type_rules_reproduce_the_v046_lookup_table():
    types = ('add', 'mul', 'conv', 'math')
    for op in ('()', '+', '-', '*', '/'):
        for type1 in types:
            for type2 in types:
                key = f'{type1}({type2})' if op == '()' else f'{type1}{op}{type2}'
                expected = _V046_LEGAL_TYPES.get(key)
                assert CompositeModel._resolve_type(type1, op, type2) == expected, key

    assert CompositeModel._resolve_type('add', '%', 'add') is None
    assert not hasattr(CompositeModel, 'tdict')


def test_convolve_response_matches_dataunit_grid_and_negrid_validation():
    bins = np.column_stack((np.arange(1.0, 5.0), np.arange(2.0, 6.0)))
    rsp = Response(bins, bins, np.eye(4) * 3.0)
    src = Source(np.full(4, 50.0), np.full(4, 7.0), 10.0)
    model = _PowerAdd()

    for time in (None, 2.0, (1.0, 3.0)):
        unit = DataUnit(src, rsp=rsp, stat='pstat', time=time, negrid=4, ntgrid=3)
        expected = model.convolve_dataunit(unit)
        actual = model.convolve_response(rsp, time=time, negrid=4, ntgrid=3)
        for exp, act in zip(expected, actual, strict=True):
            assert exp.tobytes() == act.tobytes()

    for bad in (1, 2.5, True, np.int64(1)):
        with pytest.raises(ValueError) as model_err:
            model.convolve_response(rsp, negrid=bad)
        with pytest.raises(ValueError) as parse_err:
            parse_negrid(bad)
        assert str(model_err.value) == str(parse_err.value)
    for bad in (0, 1.5, True):
        with pytest.raises(ValueError) as model_err:
            model.convolve_response(rsp, time=(0.0, 1.0), ntgrid=bad)
        with pytest.raises(ValueError) as parse_err:
            parse_ntgrid(bad)
        assert str(model_err.value) == str(parse_err.value)


def test_flux_integration_rejects_too_few_energy_points():
    model = pl()
    assert np.isfinite(model.phtflux(10, 100, 2))
    for bad in (1, 0, 2.5, True):
        with pytest.raises(ValueError, match="'negrid'"):
            model.phtflux(10, 100, bad)
        with pytest.raises(ValueError, match="'negrid'"):
            model.ergflux(10, 100, bad)
    for bad in (0, 1.5, True):
        with pytest.raises(ValueError, match="'ntgrid'"):
            model.phtflux(10, 100, 2, time=(0.0, 1.0), ntgrid=bad)


def test_model_sample_statistic_wraps_tools_with_unchanged_numbers():
    sample = np.random.default_rng(42).normal(size=(500, 3))
    stat = _PowerAdd().sample_statistic(sample)
    assert list(stat) == ['mean', 'median', 'Isigma', 'IIsigma', 'IIIsigma', '90%']

    expected = {'mean': np.mean(sample, axis=0), 'median': np.median(sample, axis=0)}
    for key, q in (
        ('Isigma', 68.27 / 100),
        ('IIsigma', 95.45 / 100),
        ('IIIsigma', 99.73 / 100),
        ('90%', 90 / 100),
    ):
        expected[key] = np.quantile(sample, [0.5 - q / 2, 0.5 + q / 2], axis=0)
    for key, value in sample_statistic(sample).items():
        assert value.tobytes() == expected[key].tobytes() == stat[key].tobytes()


def test_composite_rejects_illegal_type_at_construction_without_renaming():

    left, right = pl(), pl()

    with pytest.raises(ValueError, match='unsupported model'):
        CompositeModel(left, '*', right)
    assert right.expr == 'pl'


def test_shared_leaf_renamed_by_a_later_composite_fails_loudly():

    first, second = pl(), pl()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        earlier = first + second
        later = pl() + first

    assert len(later.mdicts) == 2
    with pytest.raises(ValueError, match="share the name 'pl_2'"):
        _ = earlier.mdicts


@pytest.mark.parametrize('scalar', [np.float32(2.0), np.int64(2), 2, 2.0])
def test_numeric_operands_wrap_the_same_on_either_side(scalar):

    energy = np.array([10.0, 100.0])
    left, right = scalar * pl(), pl() * scalar
    left_const, right_const = left.m2.params['$C$'].value, right.m2.params['$C$'].value

    assert type(right_const) is type(left_const)
    np.testing.assert_allclose(right.func(energy), left.func(energy))


@pytest.mark.parametrize('flag', [True, np.bool_(False)])
def test_boolean_operands_are_rejected_on_either_side(flag):

    for build in (lambda: pl() + flag, lambda: flag * pl()):
        with pytest.raises(ValueError, match='unsupported model type'):
            build()


def test_spec_at_rsp_rejects_non_additive_models_before_evaluating():

    calls = []

    def record_call(E, T):
        calls.append(E)

        return E

    with pytest.raises(TypeError, match='record_call is invalid for mul type model'):
        hecut()._eval_spec_at_rsp(record_call, None)
    assert calls == []


def test_zero_parameter_model_displays_and_reports_one_posterior_draw():

    class _ZeroParamModel(Model):
        def __init__(self):
            super().__init__()
            self.expr = 'zero_param'
            self.type = 'mul'
            self.params = OrderedDict()
            self.config = OrderedDict()

        def func(self, E, T=None, O=None):  # noqa: E741
            return np.ones_like(np.asarray(E, dtype=float))

    model = _ZeroParamModel()

    assert model.posterior_nsample == 1
    assert model.posterior_sample.shape == (1, 0)
    assert isinstance(model.par_info, Info)
    assert 'zero_param' in str(model)
