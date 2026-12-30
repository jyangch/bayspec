from types import SimpleNamespace
import warnings

import numpy as np
import pytest

from bayspec.infer.pair import Pair
from bayspec.model.local import pl
from bayspec.model.model import Model
from bayspec.model.physics.radiation import KEV_TO_ERG, phtspec_to_flux_density


class ConversionModel(Model):
    @property
    def conv_re_ctsspec(self):
        return [np.array([2.0, 0.0])]

    @property
    def re_phtspec_at_rsp(self):
        return [np.array([4.0, 0.0])]

    @property
    def re_flxspec_at_rsp(self):
        return [np.array([6.0, 0.0])]

    @property
    def re_ergspec_at_rsp(self):
        return [np.array([8.0, 0.0])]


class ConversionPair(Pair):
    @property
    def conv_re_ctsspec(self):
        return [np.array([2.0, 0.0])]

    @property
    def re_phtspec_at_rsp(self):
        return [np.array([4.0, 0.0])]

    @property
    def re_flxspec_at_rsp(self):
        return [np.array([6.0, 0.0])]

    @property
    def re_ergspec_at_rsp(self):
        return [np.array([8.0, 0.0])]


def test_rebinned_spectrum_conversion_marks_zero_model_counts_undefined():
    model = ConversionModel()

    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        ratios = [model.re_cts_to_pht[0], model.re_cts_to_flx[0], model.re_cts_to_erg[0]]

    for ratio, finite_value in zip(ratios, [2.0, 3.0, 4.0], strict=True):
        assert ratio[0] == finite_value
        assert np.isnan(ratio[1])


def test_pair_rebinned_spectrum_conversion_matches_model_zero_count_behavior():
    pair = object.__new__(ConversionPair)

    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        ratios = [pair.re_cts_to_pht[0], pair.re_cts_to_flx[0], pair.re_cts_to_erg[0]]

    for ratio, finite_value in zip(ratios, [2.0, 3.0, 4.0], strict=True):
        assert ratio[0] == finite_value
        assert np.isnan(ratio[1])


class FluxDensityPair(Pair):
    @property
    def conv_ctsrate(self):
        return [np.array([1.0, 3.0])]


def _flux_density_pair():
    pair = object.__new__(FluxDensityPair)
    pair._data = SimpleNamespace(net_ctsrate=[np.array([2.0, 6.0])])
    pair._model = pl()

    return pair


def test_pair_rate_to_fluxdensity_defaults_to_energy_flux_density():
    pair = _flux_density_pair()
    fv = pair.model.flxspec(1.0)

    assert pair.rate_to_fluxdensity() == [pytest.approx(fv / 8.0)]
    assert pair.conv_rate_to_fluxdensity() == [pytest.approx(fv / 4.0)]


def test_jansky_conversion_uses_hz_per_kev():
    pair = _flux_density_pair()
    # CODATA 2018: 1 keV / h
    hz_per_kev = 2.417989242e17
    jy = pair.model.flxspec(1.0) / hz_per_kev / 1e-23

    assert pair.conv_rate_to_fluxdensity(unit='Jy') == [pytest.approx(jy / 4.0, rel=1e-9)]


@pytest.mark.parametrize('emin', [0.0, -1.0])
@pytest.mark.parametrize('method', ['phtflux', 'ergflux'])
def test_flux_rejects_nonpositive_lower_bound(method, emin):
    model = pl()

    with pytest.raises(ValueError, match='0 < emin < emax'):
        getattr(model, method)(emin, 10.0, 100)


@pytest.mark.parametrize(('emin', 'emax'), [(100.0, 10.0), (10.0, 10.0), (10.0, np.inf)])
@pytest.mark.parametrize('method', ['phtflux', 'ergflux'])
def test_flux_rejects_reversed_or_infinite_upper_bound(method, emin, emax):
    model = pl()

    with pytest.raises(ValueError, match='0 < emin < emax'):
        getattr(model, method)(emin, emax, 100)


def test_energy_and_jy_spectra_share_the_physics_kev_to_erg_constant():

    model = pl()
    E = np.geomspace(1.0, 1000.0, 7)
    phtspec = model.phtspec(E)

    np.testing.assert_array_equal(model.flxspec(E), KEV_TO_ERG * E * phtspec)
    np.testing.assert_array_equal(model.ergspec(E), KEV_TO_ERG * E * E * phtspec)
    np.testing.assert_allclose(
        model._calc_fluxdensity(E, None, 'Jy') * 1e-23,
        phtspec_to_flux_density(E, phtspec, unit='cgs'),
        rtol=1e-14,
    )
