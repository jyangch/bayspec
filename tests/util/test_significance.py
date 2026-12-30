import warnings

import numpy as np
import pytest

import bayspec.util.significance as significance_module
from bayspec.util.significance import pgsig, ppsig


def test_li_and_ma_is_zero_not_nan_at_the_null_point():
    rng = np.random.default_rng(42)
    b = rng.integers(1, 1000, 2000).astype(float)
    alpha = rng.uniform(0.01, 2.0, 2000)

    significance = ppsig(alpha * b, b, alpha)

    assert np.all(np.isfinite(significance))
    np.testing.assert_allclose(significance, 0.0, atol=1e-5)
    assert np.isfinite(ppsig(10.0 * (1 - 1e-9), 100.0, 0.1))


def test_eq9_is_zero_not_nan_at_the_null_point():
    rng = np.random.default_rng(42)
    b = rng.uniform(1.0, 500.0, 100)
    alpha = rng.uniform(0.1, 2.0, 100)

    significance = ppsig(alpha * b, b, alpha, sigma=0.1)

    assert np.all(np.isfinite(significance))
    np.testing.assert_allclose(significance, 0.0, atol=1e-10)


def test_eq9_without_counts_is_not_significant():
    assert ppsig(0.0, 0.0, 1.0, sigma=0.1) == 0.0


def test_ppsig_rejects_simultaneous_k_and_sigma():
    with pytest.raises(ValueError, match='cannot specify both k > 0 and sigma > 0'):
        ppsig([20.0, 20.0], [10.0, 10.0], 1.0, sigma=0.1, k=[0.0, 0.5])


def test_ppsig_eq9_cubic_precision_and_eq7_symmetric_deadband():
    z1 = float(ppsig(1, 1, 100.0, sigma=0.5))
    z0 = float(ppsig(0, 1, 100.0, sigma=0.5))
    assert z1 == pytest.approx(-1.9791380398, rel=1e-6)
    assert z0 == pytest.approx(-2.0, rel=1e-9)
    assert z1 > z0

    assert float(ppsig(1e8, 1e8, 1.0, sigma=0.1)) == pytest.approx(0.0, abs=1e-12)
    assert float(ppsig(105, 100, 1.0, k=0.5)) == 0.0
    assert float(ppsig(80, 100, 1.0, k=0.5)) == 0.0
    assert float(ppsig(200, 100, 1.0, k=0.5)) > 0.0
    assert float(ppsig(20, 100, 1.0, k=0.5)) < 0.0


@pytest.mark.parametrize(
    'kwargs, message',
    [
        (dict(n=5.0, b=3.0, sigma=0.0), 'sigma must be positive'),
        (dict(n=5.0, b=3.0, sigma=-1.0), 'sigma must be positive'),
        (dict(n=-1.0, b=3.0, sigma=1.0), 'n must be non-negative'),
        (dict(n=np.nan, b=3.0, sigma=1.0), 'inputs must be finite'),
        (dict(n=5.0, b=np.inf, sigma=1.0), 'inputs must be finite'),
    ],
)
def test_pgsig_rejects_inputs_it_cannot_evaluate(kwargs, message):
    with pytest.raises(ValueError, match=message):
        pgsig(**kwargs)


def test_pgsig_accepts_a_negative_fitted_background():
    assert pgsig(5.0, -3.0, 1.0) == pytest.approx(4.908602563290392)


def test_pgsig_is_finite_without_source_counts():
    significance = pgsig([0.0, 0.0], [0.5, 4.0], 1.0)

    assert np.all(np.isfinite(significance))
    assert np.all(significance < 0)


def test_parameters_must_match_the_counts_size():
    with pytest.raises(ValueError, match='alpha must have size 1 or 1, got 2'):
        ppsig(5.0, 3.0, [1.0, 2.0])


@pytest.mark.parametrize(
    'kwargs, message',
    [
        (dict(n=20.0, b=10.0, alpha=1.0, sigma=-0.1), 'sigma must be non-negative'),
        (dict(n=20.0, b=10.0, alpha=1.0, k=-0.5), 'k must be non-negative'),
        (dict(n=20.0, b=10.0, alpha=1.0, sigma=np.nan), 'inputs must be finite'),
        (dict(n=20.0, b=10.0, alpha=1.0, k=np.nan), 'inputs must be finite'),
        (dict(n=-1.0, b=10.0, alpha=1.0), 'n must be non-negative'),
        (dict(n=10.0, b=-1.0, alpha=1.0), 'b must be non-negative'),
        (dict(n=10.0, b=10.0, alpha=0.0), 'alpha must be positive'),
        (dict(n=10.0, b=10.0, alpha=-1.0), 'alpha must be positive'),
    ],
)
def test_ppsig_rejects_inputs_it_cannot_evaluate(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ppsig(**kwargs)


def test_module_exports_only_the_significance_functions():
    assert significance_module.__all__ == ['pgsig', 'pgsig_inv', 'ppsig', 'ppsig_inv']
    assert not hasattr(significance_module, 'xlogyv')
    assert not hasattr(significance_module, 'size_one_or_n')


@pytest.mark.parametrize('func, args', [(pgsig, (2.0,)), (ppsig, (1.0,))])
def test_scalar_background_broadcasts_to_the_counts_size(func, args):
    counts = np.array([10.0, 20.0, 30.0])

    significance = func(counts, 5.0, *args)
    expected = func(counts, np.full(3, 5.0), *args)

    np.testing.assert_allclose(significance, expected)


@pytest.mark.parametrize('func, args', [(pgsig, (2.0,)), (ppsig, (1.0,))])
def test_background_must_match_the_counts_size(func, args):
    with pytest.raises(ValueError, match='b must have size 1 or 3, got 2'):
        func([10.0, 20.0, 30.0], [5.0, 6.0], *args)


def test_pgsig_stays_finite_when_background_equals_its_variance():
    sigma = np.linspace(1.0, 100.0, 2000)

    significance = pgsig(np.zeros_like(sigma), sigma**2, sigma)

    assert np.all(np.isfinite(significance))
    np.testing.assert_allclose(significance, -sigma, rtol=1e-12)


def test_significance_extreme_mu_ratio_and_large_n_no_overflow_or_warning():

    with warnings.catch_warnings():
        warnings.simplefilter('error')

        expected_kl = 10.0 * (np.log(10.0) - np.log(1e-15)) + (1e-15 - 10.0)
        assert significance_module._poisson_kl_scalar(10.0, 1e-15) == pytest.approx(
            expected_kl, rel=1e-14
        )
        assert float(pgsig(10.0, -10.0, 1e-9)) == pytest.approx(1e10, rel=1e-9)
        assert float(pgsig(10.0, 0.0, 1e-17)) == pytest.approx(28.211784, rel=1e-5)
        assert float(pgsig(100.0, 1e-15, 1e-16)) == pytest.approx(87.010020, rel=1e-5)
        assert float(ppsig(10.0, 10.0, 1e-18, sigma=0.1)) == pytest.approx(28.289413, rel=1e-4)
        assert float(ppsig(10.0, 10.0, 1e18, sigma=0.1)) == pytest.approx(-10.0, rel=1e-6)

        big_sig = float(ppsig(1e160, 20.0, 0.5, sigma=0.5))
        assert np.isfinite(big_sig)
        assert big_sig > 0.0


def test_significance_broadcasts_scalar_inputs_against_2d_counts():
    counts = np.array([[3.0, 5.0], [7.0, 9.0]])

    np.testing.assert_allclose(
        pgsig(counts, 2.0, 1.0), pgsig(counts.ravel(), 2.0, 1.0).reshape(2, 2)
    )
    np.testing.assert_allclose(
        ppsig(counts, 2.0, 1.0), ppsig(counts.ravel(), 2.0, 1.0).reshape(2, 2)
    )


def test_significance_reports_full_shapes_for_a_2d_mismatch():
    with pytest.raises(ValueError, match=r'b must broadcast to shape \(2, 3\), got shape \(2, 4\)'):
        pgsig(np.ones((2, 3)), np.ones((2, 4)), 1.0)


def test_significance_matches_asymptotic_and_high_count_limits():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert float(ppsig(0.0, 1000.0, 1.0, sigma=0.9)) == pytest.approx(-1.0 / 0.9, rel=1e-6)
        assert float(ppsig(0.1, 1e9, 1.0, sigma=0.9)) == pytest.approx(-1.0 / 0.9, rel=1e-6)
        assert float(pgsig(10.0, 5.0, 1e9)) == pytest.approx(5e-9, rel=1e-5)
        assert float(pgsig(5.0, 4.999999999995, 0.1)) >= 0.0
        assert float(pgsig(0.0, 0.0, 1.0)) == 0.0
        assert float(ppsig(1e8, 1e8, 1.0)) == pytest.approx(0.0, abs=1e-10)
