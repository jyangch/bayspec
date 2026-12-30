"""Input validation and domain guards for bayspec.model."""

import numpy as np
import pytest

from bayspec.model.local import cpl, eatssync, hlecpl, mbb, redden, tinvabs, uzsync, zdust
from bayspec.model.physics.radiation import phtspec_to_flux_density
from bayspec.model.physics.synchrotron import calc_eatssync_phtspec


def test_time_dependent_flux_without_time_raises_a_clear_error():
    with pytest.raises(ValueError, match='needs numeric times'):
        hlecpl().phtflux(10, 100, 50)


def test_flux_spectra_accept_list_energies():
    model = cpl()

    np.testing.assert_allclose(model.flxspec([1, 10]), model.flxspec(np.array([1.0, 10.0])))
    np.testing.assert_allclose(model.ergspec([1, 10]), model.ergspec(np.array([1.0, 10.0])))
    np.testing.assert_allclose(phtspec_to_flux_density([1, 10], [1, 2]), [0.66260702, 13.2521403])


def test_hlecpl_without_peak_returns_nan_like_cpl():
    model = hlecpl()
    model.params[r'$\alpha$'].val = -2.5

    assert np.isnan(model.func(100.0, 20.0))


def test_mbb_keeps_the_shape_of_2d_energies():
    E = np.array([[1.0, 10.0], [100.0, 1000.0]])

    np.testing.assert_array_equal(mbb().func(E), mbb().func(E.ravel()).reshape(2, 2))


@pytest.mark.parametrize('model_cls', [redden, zdust])
def test_dust_transmission_propagates_nan_energies(model_cls):
    out = model_cls().func(np.array([np.nan, 1e-3]))

    assert np.isnan(out[0]) and np.isfinite(out[1])


def test_tinvabs_propagates_nan_times_and_leaves_inner_tbabs_unchanged():
    model = tinvabs()
    nh_before = model.tbabs.params[r'$N_H$'].val

    out = model.func(np.array([1.0, 1.0]), np.array([np.nan, 5.0]))

    assert np.isnan(out[0]) and 0.0 < out[1] < 1.0
    assert model.tbabs.params[r'$N_H$'].val == nh_before


@pytest.mark.parametrize('t_obs', [np.nan, np.inf, [[1.0, 2.0]]])
def test_uzsync_elecspec_rejects_nonfinite_or_2d_times(t_obs):
    with pytest.raises(ValueError, match='t_obs must be'):
        uzsync().elecspec(t_obs=t_obs)


@pytest.mark.parametrize('kwargs', [{'t_src': np.inf}, {'R': np.nan}])
def test_eatssync_elecspec_rejects_nonfinite_coordinates(kwargs):
    with pytest.raises(ValueError, match='must be finite'):
        eatssync().elecspec(**kwargs)


def test_eatssync_kernel_rejects_bad_norm_mode_even_with_bad_parameters():
    with pytest.raises(ValueError, match='norm_mode must be one of'):
        calc_eatssync_phtspec(
            np.array([100.0]),
            np.array([1.0]),
            B0=-1.0,
            alpha_B=1.0,
            gamma_m=1e3,
            gamma_max=1e7,
            Gamma=100.0,
            p=2.5,
            q=1.0,
            t_inj=1.0,
            R_0=1e15,
            norm_val=1.0,
            redshift=1.0,
            DL=1e28,
            norm_mode='bogus',
        )


@pytest.mark.astromodels
def test_astromodels_bounds_are_plain_floats():
    pytest.importorskip('astromodels')
    from bayspec.model.astro import AS_Cutoff_powerlaw

    model = AS_Cutoff_powerlaw()

    assert 'np.float64' not in str(model)
    for par in model.params.values():
        assert type(par.val) is float
        assert all(type(bound) is float for bound in par.prior.args)
