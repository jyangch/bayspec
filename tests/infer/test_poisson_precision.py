import numpy as np
import pytest

from bayspec.infer.statistic import Statistic, poisson_relative_loglike


@pytest.mark.parametrize(
    ('count', 'mean', 'expected'),
    [
        (1.0, 1e-16, -35.841361487904731065),
        (1.0, 1e-12, -26.631021115929548228),
        (1e300, 1e-300, -1.380551055796427482e303),
        (1e-300, 1e300, -1e300),
        (1e23, 1e-300, -7.427349850370767e25),
        (1e300, 1e-20, -7.358272297580946e302),
        (1e308, 1e307, -1.4025850929940457219e308),
        (1.6e308, 3.2e307, -1.2951006598945605414e308),
    ],
)
def test_poisson_loglike_preserves_small_mean_ratio(count, mean, expected):
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        actual = poisson_relative_loglike(count, mean)
    np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=0.0)


@pytest.mark.parametrize('name', ['Pstat', 'PGstat', 'PPstat'])
def test_statistics_preserve_small_poisson_mean(name):
    result = getattr(Statistic, name)(
        S=np.ones(1),
        B=np.zeros(1),
        m=np.array([0.0 if name == 'PPstat' else 1e-16]),
        ts=1e-16 if name == 'PPstat' else 1.0,
        tb=1.0,
        sigma_S=np.zeros(1),
        sigma_B=np.zeros(1),
    )
    expected = -36.841361487904731065 if name == 'PPstat' else -35.841361487904731065
    np.testing.assert_allclose(result.pointwise_loglike, [expected], rtol=2e-15, atol=0.0)
