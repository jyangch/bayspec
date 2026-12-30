import numpy as np
import pytest

from bayspec.infer.statistic import Statistic


@pytest.mark.parametrize('exposure_type', [float, np.asarray])
@pytest.mark.parametrize(
    ('background', 'model', 'exposure', 'sigma', 'expected', 'sign'),
    [
        # High-precision 90-digit PG-stat references for zero-count channels
        # (tiny model rate and negative fitted background).
        (
            0.3388140322658728,
            4.2051219759644645e-29,
            6.931138401925088,
            0.7488184698163981,
            -0.10236221761019543454,
            -1.0,
        ),
        (
            -1.1014083844493143,
            0.0010652140765909763,
            196.17414503575992,
            1.1145382200484337,
            -0.32058192056801369823,
            1.0,
        ),
    ],
)
def test_pgstat_zero_count_channel_has_finite_likelihood(
    exposure_type, background, model, exposure, sigma, expected, sign
):
    result = Statistic.PGstat(
        S=np.array([0.0]),
        B=np.array([background]),
        m=np.array([model]),
        ts=exposure_type(exposure),
        tb=exposure_type(exposure),
        sigma_S=np.array([0.0]),
        sigma_B=np.array([sigma]),
    )

    np.testing.assert_allclose(result.pointwise_loglike, [expected], rtol=2e-15, atol=0.0)
    np.testing.assert_array_equal(result.pointwise_sign, [sign])
    assert np.isfinite(result.residual).all()


@pytest.mark.parametrize(
    ('background', 'model', 'ts', 'tb', 'sigma', 'expected'),
    [
        # boundary meets interior solution
        (1.0, 0.0, 1.0, 1.0, 1.0, -0.5),
        # zero-mean boundary
        (0.5, 0.25, 2.0, 1.0, 1.0, -0.28125),
        # positive-mean interior
        (2.0, 2.0, 2.0, 1.0, 1.0, -6.0),
        # Gaussian background may be negative
        (-1.0, 1.0, 1.0, 1.0, 1.0, 0.0),
        # known background is unchanged
        (2.0, 1.0, 1.0, 1.0, 0.0, -3.0),
    ],
)
def test_pgstat_zero_counts_match_profile_likelihood(background, model, ts, tb, sigma, expected):
    result = Statistic.PGstat(
        S=np.array([0.0]),
        B=np.array([background]),
        m=np.array([model]),
        ts=ts,
        tb=tb,
        sigma_S=np.zeros(1),
        sigma_B=np.array([sigma]),
    )

    np.testing.assert_allclose(result.pointwise_loglike, [expected], rtol=2e-15, atol=0.0)


@pytest.mark.parametrize('exposure_type', [float, np.asarray])
@pytest.mark.parametrize(
    ('count', 'background', 'model', 'ts', 'tb', 'sigma', 'expected'),
    [
        (1.0, 0.0, 1e16, 1.0, 1.0, 1e16, -0.4999999999999999),
        (1.0, 0.0, 1e16, 2.0, 3.0, 1e16, -4.5),
        (100.0, 5.0, 95.0, 1.0, 1.0, 2.0, 0.0),
    ],
)
def test_pgstat_positive_counts_avoid_profile_cancellation(
    exposure_type, count, background, model, ts, tb, sigma, expected
):
    result = Statistic.PGstat(
        S=np.array([count]),
        B=np.array([background]),
        m=np.array([model]),
        ts=exposure_type(ts),
        tb=exposure_type(tb),
        sigma_S=np.zeros(1),
        sigma_B=np.array([sigma]),
    )
    np.testing.assert_allclose(result.pointwise_loglike, [expected], rtol=2e-14, atol=0.0)
