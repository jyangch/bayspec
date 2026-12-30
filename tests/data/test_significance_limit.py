import numpy as np
import pytest

from bayspec.data.data import Data, DataUnit
from bayspec.data.response import Response
from bayspec.data.spectrum import Background, Source


def make_unit(stat, *, background=True):
    src = Source(
        counts=np.array([30.0, 20.0]),
        errors=np.sqrt([30.0, 20.0]),
        exposure=10.0,
    )
    bkg = None
    if background:
        bkg = Background(
            counts=np.array([20.0, 30.0]),
            errors=np.array([3.0, 4.0]),
            exposure=20.0,
        )
    rsp = Response(
        chbin=np.array([[1.0, 2.0], [2.0, 3.0]]),
        phbin=np.array([[1.0, 3.0]]),
        drm=np.ones((1, 2)),
    )
    return DataUnit(src=src, bkg=bkg, rsp=rsp, stat=stat)


def test_pgstat_significance_limit_uses_scaled_gaussian_background_error():
    unit = make_unit('pgstat')

    actual = unit.net_counts_significance_limit(sig=3)

    assert actual == pytest.approx(18.79790196537389)


@pytest.mark.parametrize('stat', ['ppstat', 'cstat'])
def test_poisson_background_significance_limit_uses_raw_background_and_alpha(stat):
    unit = make_unit(stat)

    actual = unit.net_counts_significance_limit(sig=3)

    assert actual == pytest.approx(21.408945453509844)


def test_significance_count_rate_limit_uses_corrected_source_efficiency():
    unit = make_unit('ppstat')

    actual = unit.net_ctsrate_significance_limit(sig=3)

    assert actual == pytest.approx(2.1408945453509844)


def test_data_returns_significance_limits_for_each_unit():
    data = Data([('pg', make_unit('pgstat')), ('pp', make_unit('ppstat'))])

    counts = data.net_counts_significance_limit(sig=3)
    rates = data.net_ctsrate_significance_limit(sig=3)

    assert counts == pytest.approx([18.79790196537389, 21.408945453509844])
    assert rates == pytest.approx([1.879790196537389, 2.1408945453509844])


@pytest.mark.parametrize('stat', ['pstat', 'gstat', 'chi2'])
def test_significance_limit_rejects_statistics_without_background_significance_model(stat):
    unit = make_unit(stat)

    with pytest.raises(ValueError, match='Poisson source statistic'):
        unit.net_counts_significance_limit(sig=3)


@pytest.mark.parametrize('sig', [0, -1, np.inf, np.nan, '3', True])
def test_significance_limit_requires_positive_finite_significance(sig):
    unit = make_unit('pgstat')

    with pytest.raises(ValueError, match=r"'sig' must be"):
        unit.net_counts_significance_limit(sig=sig)


def make_scaled_unit(stat, *, src_exposure=10.0, bkg_exposure=20.0, sf=1.0, bf=1.0):

    src = Source(counts=np.array([30.0, 20.0]), errors=np.sqrt([30.0, 20.0]), exposure=src_exposure)
    bkg = Background(
        counts=np.array([20.0, 30.0]),
        errors=np.array([3.0, 4.0]),
        exposure=bkg_exposure,
    )
    rsp = Response(
        chbin=np.array([[1.0, 2.0], [2.0, 3.0]]),
        phbin=np.array([[1.0, 3.0]]),
        drm=np.ones((1, 2)),
    )
    unit = DataUnit(src=src, bkg=bkg, rsp=rsp, stat=stat)
    unit.params['sf'].val, unit.params['bf'].val = sf, bf

    return unit


@pytest.mark.parametrize('stat', ['pgstat', 'ppstat', 'cstat'])
def test_limits_follow_background_factor_like_the_likelihood(stat):

    scaled = make_scaled_unit(stat, bf=2.0)
    longer = make_scaled_unit(stat, bkg_exposure=40.0)

    assert scaled.net_counts_upperlimit() == pytest.approx(longer.net_counts_upperlimit())
    assert scaled.net_counts_significance_limit(sig=3) == pytest.approx(
        longer.net_counts_significance_limit(sig=3)
    )
    assert scaled.corr_alpha == pytest.approx(scaled.alpha / 2.0)


@pytest.mark.parametrize('stat', ['pgstat', 'ppstat'])
def test_limits_follow_source_factor_like_the_likelihood(stat):

    scaled = make_scaled_unit(stat, sf=2.0)
    longer = make_scaled_unit(stat, src_exposure=20.0)

    assert scaled.net_ctsrate_upperlimit() == pytest.approx(longer.net_ctsrate_upperlimit())
    assert scaled.net_ctsrate_significance_limit(sig=3) == pytest.approx(
        longer.net_ctsrate_significance_limit(sig=3)
    )
