"""Local slopes agree with independent differentiation of photon spectra."""

import numpy as np
import pytest

from bayspec.model.local.additive import csbpl, dsbpl, sbpl, tsbpl


@pytest.mark.parametrize(
    ('model_class', 'peak'),
    [
        (sbpl, True),
        (sbpl, False),
        (csbpl, True),
        (csbpl, False),
        (dsbpl, True),
        (dsbpl, False),
        (tsbpl, None),
    ],
)
@pytest.mark.parametrize('redshift', [0.0, 2.0])
def test_slope_matches_photon_spectrum_derivative(model_class, peak, redshift):
    model = model_class()
    if peak is not None:
        model.config['vfv_peak'].val = peak
    model.config['redshift'].val = redshift
    model.config['pivot_energy'].val = 30.0
    energies = np.geomspace(0.1, 300.0, 31).reshape(1, 31)
    h = 1e-5
    numeric = (
        np.log(model.func(energies * np.exp(h))) - np.log(model.func(energies * np.exp(-h)))
    ) / (2 * h)
    analytic = model.slope_func(energies)
    assert analytic.shape == energies.shape
    np.testing.assert_allclose(analytic, numeric, atol=3e-9, rtol=0)
    assert np.isscalar(model.slope_func(100.0))


@pytest.mark.parametrize(
    'alpha1,alpha2,logep',
    [
        (1.0, -1.0, 2.0),
        (-1.9, 1.9, np.log10(150.38979995974023)),
    ],
)
def test_csbpl_slope_at_high_energy_peak(alpha1, alpha2, logep):
    model = csbpl()
    model.params[r'$\alpha_1$'].val = alpha1
    model.params[r'$\alpha_2$'].val = alpha2
    model.params[r'log$E_b$'].val = 2.0
    model.params[r'log$E_p$'].val = logep
    model.config['redshift'].val = 2.0
    assert model.slope_func(10**logep / 3) == pytest.approx(-2, abs=2e-14)


@pytest.mark.parametrize('logep', [np.log10(5.033121674087619), 2.0])
def test_csbpl_slope_rejects_low_peak_and_valley(logep):
    model = csbpl()
    model.params[r'$\alpha_1$'].val = -1.9
    model.params[r'$\alpha_2$'].val = 1.9
    model.params[r'log$E_b$'].val = 2.0
    model.params[r'log$E_p$'].val = logep
    assert np.isnan(model.slope_func(100.0))
    assert np.isnan(model.slope_func(np.array([[1, 10], [100, 1000]]))).all()


def test_log_cosh_family_shares_one_shape_implementation():
    """All four log-cosh models read their shape and slope from the same mixin."""

    import inspect

    from bayspec.model.local.additive.empirical import _LogCoshMath

    for name in ('_logcosh_spec', '_logcosh_slope'):
        shared = _LogCoshMath.__dict__[name]
        for cls in (sbpl, csbpl, dsbpl, tsbpl):
            assert inspect.getattr_static(cls, name) is shared


@pytest.mark.parametrize('model_class', [sbpl, csbpl, dsbpl, tsbpl])
def test_func_and_slope_share_one_parameter_resolver(model_class, monkeypatch):
    """``func`` and ``slope_func`` both read the break energies from one resolver."""

    model = model_class()
    resolved = model._resolve_shape_pars()
    shifted = (resolved[0], tuple(Eb * 2.0 for Eb in resolved[1]), *resolved[2:])
    monkeypatch.setattr(model, '_resolve_shape_pars', lambda: shifted)

    alphas, breaks, deltas = shifted[:3]
    energies = np.geomspace(1.0, 1e3, 7)
    expected_slope = model._logcosh_slope(energies, alphas, breaks, deltas)
    if model_class is csbpl:
        expected_slope = expected_slope - energies / shifted[3]
    np.testing.assert_array_equal(model.slope_func(energies), expected_slope)

    monkeypatch.setattr(model, '_resolve_shape_pars', lambda: None)
    assert np.isnan(model.func(energies)).all()
    assert np.isnan(model.slope_func(energies)).all()
