import numpy as np
import pytest

import bayspec.util.significance as significance_module

pgsig = significance_module.pgsig
ppsig = significance_module.ppsig


@pytest.mark.parametrize('counts', [5.0, 10.0, 25.0])
def test_pgsig_inv_recovers_continuous_counts(counts):
    significance = pgsig(counts, b=10.0, sigma=2.0)

    actual = significance_module.pgsig_inv(significance, b=10.0, sigma=2.0)

    assert actual == pytest.approx(counts)


def test_pgsig_inv_broadcasts_inputs():
    counts = np.array([5.0, 10.0, 25.0])
    significance = pgsig(counts, b=10.0, sigma=2.0)

    actual = significance_module.pgsig_inv(significance, b=10.0, sigma=2.0)

    np.testing.assert_allclose(actual, counts)


def test_pgsig_inv_positive_target_with_zero_background_rounds_up():
    actual = significance_module.pgsig_inv(0.01, b=0.0, sigma=2.0, integer=True)

    assert actual == 1


@pytest.mark.parametrize(
    ('counts', 'kwargs'),
    [
        (30.0, {}),
        (5.0, {}),
        (30.0, {'k': 0.2}),
        (5.0, {'k': 0.2}),
        (30.0, {'sigma': 0.1}),
        (5.0, {'sigma': 0.1}),
    ],
)
def test_ppsig_inv_recovers_counts_on_the_selected_branch(counts, kwargs):
    significance = ppsig(counts, b=20.0, alpha=0.5, **kwargs)

    actual = significance_module.ppsig_inv(significance, b=20.0, alpha=0.5, **kwargs)

    assert actual == pytest.approx(counts, abs=1e-6)


def test_ppsig_inv_broadcasts_inputs():
    counts = np.array([5.0, 30.0])
    background = np.array([20.0, 25.0])
    significance = ppsig(counts, b=background, alpha=0.5)

    actual = significance_module.ppsig_inv(significance, b=background, alpha=0.5)

    np.testing.assert_allclose(actual, counts)


def test_ppsig_inv_recovers_low_count_when_null_endpoint_is_nan():
    significance = ppsig(1.0, b=10.0, alpha=0.2)

    actual = significance_module.ppsig_inv(significance, b=10.0, alpha=0.2)

    assert actual == pytest.approx(1.0)


def test_ppsig_inv_uses_the_high_count_root_for_bounded_systematics():
    actual = significance_module.ppsig_inv(0.2, b=20.0, alpha=0.5, k=0.2)

    assert actual > 12.0
    assert ppsig(actual, b=20.0, alpha=0.5, k=0.2) == pytest.approx(0.2)


def test_ppsig_inv_returns_effective_zero_point_for_bounded_systematics():
    assert significance_module.ppsig_inv(0.0, b=20.0, alpha=0.5, k=0.2) == pytest.approx(12.0)


def test_ppsig_inv_handles_symmetric_low_count_branch_and_rejects_unreachable():
    low_count = significance_module.ppsig_inv(-0.2, b=20.0, alpha=0.5, k=0.2)
    assert 0.0 < low_count < 8.0
    assert ppsig(low_count, b=20.0, alpha=0.5, k=0.2) == pytest.approx(-0.2)

    with pytest.raises(ValueError, match='not reachable'):
        significance_module.ppsig_inv(-10.0, b=20.0, alpha=0.5, k=0.2)

    with pytest.raises(ValueError, match='not reachable'):
        significance_module.ppsig_inv(-0.2, b=20.0, alpha=0.5, k=1.0)

    with pytest.raises(ValueError, match='cannot specify both'):
        significance_module.ppsig_inv(2.0, b=20.0, alpha=0.5, k=0.2, sigma=0.1)


def test_integer_result_is_the_first_count_reaching_the_target():
    significance = pgsig(25.2, b=10.0, sigma=2.0)

    actual = significance_module.pgsig_inv(significance, b=10.0, sigma=2.0, integer=True)

    assert actual == 26
    assert pgsig(actual - 1, b=10.0, sigma=2.0) < significance
    assert pgsig(actual, b=10.0, sigma=2.0) >= significance


@pytest.mark.parametrize(
    ('name', 'kwargs'),
    [
        ('pgsig_inv', {'sig': 1.0, 'b': -1.0, 'sigma': 2.0}),
        ('pgsig_inv', {'sig': 1.0, 'b': 1.0, 'sigma': 0.0}),
        ('ppsig_inv', {'sig': 1.0, 'b': 1.0, 'alpha': 0.0}),
        ('ppsig_inv', {'sig': np.nan, 'b': 1.0, 'alpha': 1.0}),
    ],
)
def test_inverse_significance_rejects_invalid_inputs(name, kwargs):
    with pytest.raises(ValueError):
        getattr(significance_module, name)(**kwargs)
