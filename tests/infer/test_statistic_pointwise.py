import numpy as np
import pytest

from bayspec.infer.statistic import Statistic, StatisticResult

COMMON = {
    'sigma_S': np.array([1.0]),
    'sigma_B': np.array([1.0]),
}


def test_pstat_exposes_hand_derived_channel_loglikes():
    result = Statistic.Pstat(
        S=np.array([0.0, 2.0]),
        B=np.zeros(2),
        m=np.array([1.0, 1.0]),
        ts=1.0,
        tb=1.0,
        sigma_S=np.ones(2),
        sigma_B=np.ones(2),
    )

    np.testing.assert_allclose(result.pointwise_loglike, [-1.0, -0.3862943611198906])
    np.testing.assert_array_equal(result.pointwise_sign, [-1.0, 1.0])
    np.testing.assert_allclose(result.pointwise_stat, [2.0, 0.7725887222397811])
    assert result.loglike == pytest.approx(-1.3862943611198906)
    assert result.stat == pytest.approx(2.772588722239781)
    np.testing.assert_allclose(result.residual, [-np.sqrt(2.0), np.sqrt(0.7725887222397811)])


@pytest.mark.parametrize(
    ('name', 'kwargs', 'expected_loglike', 'expected_sign'),
    [
        (
            'Gstat',
            dict(
                S=np.array([3.0]),
                B=np.array([1.0]),
                m=np.array([1.0]),
                ts=1.0,
                tb=1.0,
                sigma_S=np.array([1.0]),
                sigma_B=np.array([0.0]),
            ),
            -0.5,
            1.0,
        ),
        (
            'PPstat',
            dict(
                S=np.array([2.0]),
                B=np.array([1.0]),
                m=np.array([0.5]),
                ts=1.0,
                tb=1.0,
                **COMMON,
            ),
            -0.042681523554247036,
            1.0,
        ),
        (
            'PGstat',
            dict(
                S=np.array([2.0]),
                B=np.array([1.0]),
                m=np.array([0.5]),
                ts=1.0,
                tb=1.0,
                **COMMON,
            ),
            -0.04487462510805783,
            1.0,
        ),
    ],
)
def test_statistic_results_match_hand_derived_values(name, kwargs, expected_loglike, expected_sign):
    result = getattr(Statistic, name)(**kwargs)

    np.testing.assert_allclose(result.pointwise_loglike, [expected_loglike], rtol=1e-12)
    np.testing.assert_array_equal(result.pointwise_sign, [expected_sign])


def test_statistic_methods_return_result_instead_of_legacy_tuple():
    kwargs = dict(
        S=np.array([2.0]),
        B=np.array([1.0]),
        m=np.array([0.5]),
        ts=1.0,
        tb=1.0,
        sigma_S=np.array([1.0]),
        sigma_B=np.array([1.0]),
    )
    result = Statistic.Pstat(**kwargs)

    assert isinstance(result, StatisticResult)
    with pytest.raises(TypeError):
        _, _ = result
    assert not hasattr(Statistic, 'Pstat_result')


def test_statistic_result_rejects_mismatched_shapes_and_positive_relative_loglike():
    with pytest.raises(ValueError, match='same one-dimensional shape'):
        StatisticResult(np.array([-1.0, -2.0]), np.array([1.0]))
    with pytest.raises(ValueError, match='positive relative log-likelihood'):
        StatisticResult(np.array([0.1]), np.array([1.0]))


def test_statistic_result_is_constructed_from_pointwise_loglike_and_sign():
    result = StatisticResult(
        pointwise_loglike=np.array([-1.0, -2.0]),
        pointwise_sign=np.array([-1.0, 1.0]),
    )

    np.testing.assert_array_equal(result.pointwise_loglike, [-1.0, -2.0])
    np.testing.assert_array_equal(result.pointwise_sign, [-1.0, 1.0])
    np.testing.assert_array_equal(result.pointwise_stat, [2.0, 4.0])
