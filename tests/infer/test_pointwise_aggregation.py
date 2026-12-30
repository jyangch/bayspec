from types import SimpleNamespace

import numpy as np
import pytest

from bayspec.infer.infer import Infer
from bayspec.infer.pair import Pair
from bayspec.infer.statistic import StatisticResult
from bayspec.util.tools import SuperDict


def make_pair(stats=('pstat', 'pstat'), weights=(2.0, 0.5)):
    pair = object.__new__(Pair)
    pair._data = SimpleNamespace(
        src_counts_f64=[np.array([0.0, 2.0]), np.array([1.0])],
        bkg_counts_f64=[np.zeros(2), np.zeros(1)],
        corr_src_efficiency_f64=[1.0, 1.0],
        corr_bkg_efficiency_f64=[1.0, 1.0],
        src_errors_f64=[np.ones(2), np.ones(1)],
        bkg_errors_f64=[np.ones(2), np.ones(1)],
        stats=list(stats),
        weights=np.array(weights),
        npoints=np.array([2, 1]),
    )
    pair._convolve_f64 = lambda: [np.array([1.0, 1.0]), np.array([2.0])]
    return pair


def test_pair_pointwise_loglike_preserves_unit_order_and_applies_weights():
    pair = make_pair()

    assert all(isinstance(result, StatisticResult) for result in pair.statistic_list)
    np.testing.assert_allclose(
        pair.pointwise_loglike,
        [-2.0, -0.7725887222397811, -0.15342640972002736],
    )
    assert pair.pointwise_loglike.shape == (pair.npoint,)
    assert pair.pointwise_loglike.sum() == pytest.approx(pair.loglike)
    assert pair.stat == pytest.approx(-2.0 * pair.loglike)


def test_non_unit_weights_are_detectable_for_predictive_warning():
    pair = make_pair()

    assert pair.has_nonunit_weights


class Value:
    def __init__(self, val):
        self.val = val


class ToyInfer(Infer):
    def __init__(self):
        self._free_par = SuperDict([('1', Value(7.0))])
        self._free_nparams = 1
        self._loglike_func = None

    @property
    def npoint(self):
        return 2

    @property
    def pointwise_loglike(self):
        theta = self.free_par[1].val
        return np.array([-theta, -2.0 * theta])

    @property
    def loglike(self):
        return self.pointwise_loglike.sum()


def test_calc_pointwise_loglike_keeps_requested_parameter_state():
    infer = ToyInfer()

    actual = infer.calc_pointwise_loglike([2.0])

    np.testing.assert_allclose(actual, [-2.0, -4.0])
    assert infer.free_par[1].val == 2.0


def test_loglike_func_returns_pointwise_contributions():
    infer = ToyInfer()
    infer.loglike_func = lambda cls, theta: np.array([-theta[0], -2.0 * theta[0]])

    np.testing.assert_allclose(infer.calc_pointwise_loglike([2.0]), [-2.0, -4.0])
    assert infer.calc_loglike([3.0]) == pytest.approx(-9.0)


def test_loglike_func_rejects_scalar_output():
    infer = ToyInfer()
    infer.loglike_func = lambda cls, theta: -6.0

    with pytest.raises(ValueError, match='must return 2 values'):
        infer.calc_pointwise_loglike([2.0])
