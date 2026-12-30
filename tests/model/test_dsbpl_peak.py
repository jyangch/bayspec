"""Peak location, parameterization equivalence, and invalid-domain regressions."""

from itertools import pairwise

import numpy as np
import pytest
from scipy.optimize import brentq

from bayspec.model.local.additive import dsbpl


def peak_model(
    indices=(1.0, -1.0, -3.0), logeb1=1.0, logep=2.0, smoothness=(0.3, 0.3), redshift=0.0
):
    model = dsbpl()
    assert model.config['vfv_peak'].value is True
    for key, value in zip((r'$\alpha_1$', r'$\alpha_2$', r'$\beta$'), indices, strict=True):
        model.params[key].val = value
    model.params[r'log$E_b$'].val = logeb1
    model.params[r'log$E_p$'].val = logep
    model.config['smoothness1'].val, model.config['smoothness2'].val = smoothness
    model.config['redshift'].val = redshift
    return model


@pytest.mark.parametrize(
    'logeb1,smoothness',
    [
        (1.0, (0.3, 0.3)),
        (1.9, (0.3, 0.3)),
        (1.5, (0.6, 0.2)),
    ],
)
@pytest.mark.parametrize('redshift', [0.0, 2.0])
def test_peak_is_maximum_of_full_spectrum(logeb1, smoothness, redshift):
    model = peak_model(logeb1=logeb1, smoothness=smoothness, redshift=redshift)
    ep = 100.0 / (1.0 + redshift)
    energies = ep * np.array([0.99, 1.0, 1.01])
    vfv = energies**2 * model.func(energies)
    assert vfv[1] > vfv[0] and vfv[1] > vfv[2]
    assert model.slope_func(ep) == pytest.approx(-2.0, abs=2e-14)
    assert np.isscalar(model.func(ep))
    # differentiate the actual photon spectrum independently of slope_func.
    step = 1e-5
    slope = (np.log(model.func(ep * np.exp(step))) - np.log(model.func(ep * np.exp(-step)))) / (
        2 * step
    )
    assert slope == pytest.approx(-2.0, abs=2e-9)


def test_switch_to_break_mode_preserves_original_spectrum_and_can_switch_back():
    mp = pytest.importorskip('mpmath')
    model = peak_model()
    model.config['vfv_peak'].val = False
    assert r'$\beta$' not in model.params
    assert r'$\alpha_3$' in model.params
    assert r'log$E_p$' not in model.params
    assert r'log$E_b$' not in model.params
    assert r'log$E_{b1}$' in model.params
    assert r'log$E_{b2}$' in model.params
    energy = np.array([0.1, 1.0, 10.0, 100.0, 1000.0])
    # independent high-precision fixtures of the original break parameterization.
    with mp.workdps(60):

        def reference(e):
            e = mp.mpf(float(e))
            q1, q2 = mp.log10(e / 10) / mp.mpf('.3'), mp.log10(e / 100) / mp.mpf('.3')
            offset = mp.log(mp.cosh(-1 / mp.mpf('.3'))) + mp.log(mp.cosh(-2 / mp.mpf('.3')))
            return float(
                e**-1 * 10 ** (-mp.mpf('.3') * (mp.log(mp.cosh(q1)) + mp.log(mp.cosh(q2)) - offset))
            )

        expected = [reference(e) for e in energy]
    np.testing.assert_allclose(model.func(energy), expected, rtol=1e-14)
    model.config['vfv_peak'].val = True
    assert r'$\alpha_3$' not in model.params
    assert r'$\beta$' in model.params
    assert r'log$E_{b1}$' not in model.params
    assert r'log$E_b$' in model.params
    assert r'log$E_{b2}$' not in model.params
    assert model.slope_func(100.0) == pytest.approx(-2.0, abs=2e-14)


def test_peak_and_break_parameterizations_match_using_independent_root():
    peak = peak_model(logeb1=1.9, smoothness=(0.4, 0.2), redshift=1.0)
    brk = dsbpl()
    brk.config['vfv_peak'].val = False
    brk.config['smoothness1'].val = 0.4
    brk.config['smoothness2'].val = 0.2
    brk.config['redshift'].val = 1.0
    brk.params[r'log$E_{b1}$'].val = 1.9

    def residual(logeb2):
        brk.params[r'log$E_{b2}$'].val = logeb2
        return brk.slope_func(50.0) + 2.0

    root = brentq(residual, -10.0, 10.0, xtol=1e-14)
    brk.params[r'log$E_{b2}$'].val = root
    energy = np.geomspace(0.1, 1e5, 301).reshape(7, 43)
    np.testing.assert_allclose(peak.func(energy), brk.func(energy), rtol=2e-14)
    np.testing.assert_allclose(peak.slope_func(energy), brk.slope_func(energy), atol=2e-14)


@pytest.mark.parametrize(
    'kwargs',
    [
        {'indices': (-2.0, -1.0, -3.0)},
        {'indices': (1.0, -2.0, -3.0)},
        {'indices': (1.0, -1.0, -2.0)},
        {'indices': (-0.5, -1.5, -2.3), 'logeb1': 2.0},
        # boundary X=1: no finite second break
        {'logeb1': 2.0},
        {'smoothness': (0.0, 0.3)},
        {'smoothness': (0.3, -0.1)},
    ],
)
def test_invalid_peak_parameters_return_nan_without_runtime_warnings(kwargs):
    model = peak_model(**kwargs)
    with np.errstate(all='raise'):
        for func in (model.func, model.slope_func):
            assert np.isnan(func(100.0))
            result = func(np.ones((2, 3), dtype=int))
            assert result.shape == (2, 3)
            assert np.isnan(result).all()


@pytest.mark.parametrize(
    'indices,logeb1',
    [
        ((1.0, -1.0, np.nextafter(-2.0, -np.inf)), -10.0),
        ((np.nextafter(-2.0, np.inf), np.nextafter(-2.0, np.inf), -3.0), 1.0),
        ((np.nextafter(-2.0, np.inf), 1.9, -3.0), 10.0),
        ((-1.9, 1.9, -3.0), 1.0),
    ],
)
def test_near_index_boundaries_match_high_precision_peak_spectrum(indices, logeb1):
    mp = pytest.importorskip('mpmath')
    model = peak_model(indices=indices, logeb1=logeb1)
    with mp.workdps(90):
        a1, a2, a3 = map(mp.mpf, indices)
        d = mp.mpf(0.3)
        b, m1, m2 = (a1 + a3) / 2, (a2 - a1) / 2, (a3 - a2) / 2
        # bisection of the high-precision slope, without the production conversion.
        lo, hi = mp.mpf(-30), mp.mpf(30)
        for _ in range(320):
            mid = (lo + hi) / 2
            slope = b + m1 * mp.tanh((2 - logeb1) / d) + m2 * mp.tanh((2 - mid) / d)
            if slope < -2:
                lo = mid
            else:
                hi = mid
        logeb2 = (lo + hi) / 2

        def reference(e):
            loge = mp.log10(float(e))
            a = m1 * d * (mp.log(mp.cosh((loge - logeb1) / d)) - mp.log(mp.cosh(-logeb1 / d)))
            a += m2 * d * (mp.log(mp.cosh((loge - logeb2) / d)) - mp.log(mp.cosh(-logeb2 / d)))
            return float(mp.power(10, b * loge + a))

        energy = np.geomspace(0.1, 1e5, 31)
        expected = [reference(e) for e in energy]
    np.testing.assert_allclose(model.func(energy), expected, rtol=5e-14)


def hardening_break_model():
    model = dsbpl()
    model.config['vfv_peak'].val = False
    model.config['smoothness1'].val = 0.1
    model.config['smoothness2'].val = 0.5
    for key, value in [
        (r'$\alpha_1$', -1.9),
        (r'$\alpha_2$', 1.9),
        (r'$\alpha_3$', -3.0),
        (r'log$E_{b1}$', 2.0),
        (r'log$E_{b2}$', 2.0),
    ]:
        model.params[key].val = value
    return model


def hardening_extrema():
    model = hardening_break_model()
    h = 1e-5

    def derivative(loge):
        e = 10**loge
        return 2 + (np.log(model.func(e * np.exp(h))) - np.log(model.func(e * np.exp(-h)))) / (
            2 * h
        )

    grid = np.linspace(-4, 5, 301)
    roots = [
        10 ** brentq(derivative, lo, hi)
        for lo, hi in pairwise(grid)
        if derivative(lo) * derivative(hi) < 0
    ]
    assert len(roots) == 3
    return model, roots


@pytest.mark.parametrize('redshift', [0.0, 2.0])
def test_hardening_accepts_high_energy_peak_with_lower_peak_and_valley(redshift):
    brk, (low, valley, high) = hardening_extrema()
    model = peak_model(
        indices=(-1.9, 1.9, -3.0),
        logeb1=2.0,
        logep=np.log10(high),
        smoothness=(0.1, 0.5),
        redshift=redshift,
    )
    brk.config['redshift'].val = redshift
    e = np.geomspace(0.001, 1e4, 101) / (1 + redshift)
    np.testing.assert_allclose(model.func(e), brk.func(e), rtol=2e-9)
    np.testing.assert_allclose(model.slope_func(e), brk.slope_func(e), atol=2e-9)
    assert model.slope_func(high / (1 + redshift)) == pytest.approx(-2, abs=2e-14)
    for energy, maximum in [(low, True), (valley, False), (high, True)]:
        neighbors = energy / (1 + redshift) * np.array([0.99, 1.0, 1.01])
        vfv = neighbors**2 * model.func(neighbors)
        assert (vfv[1] > vfv[0]) == maximum
        assert (vfv[1] > vfv[2]) == maximum


@pytest.mark.parametrize('which', [0, 1])
def test_hardening_rejects_low_peak_and_valley_as_ep(which):
    _, roots = hardening_extrema()
    model = peak_model(
        indices=(-1.9, 1.9, -3.0), logeb1=2.0, logep=np.log10(roots[which]), smoothness=(0.1, 0.5)
    )
    for method in (model.func, model.slope_func):
        assert np.isnan(method(roots[which]))
        assert np.isnan(method(np.array([[1, 10], [100, 1000]]))).all()


@pytest.mark.parametrize('smoothness', [(0.3, 0.3), (0.6, 0.2), (0.1, 0.5)])
def test_hardening_accepts_unique_peak(smoothness):
    model = peak_model(indices=(-1.5, -1.0, -3.0), smoothness=smoothness)
    assert model.slope_func(100.0) == pytest.approx(-2, abs=2e-14)
    e = np.array([99.0, 100.0, 101.0])
    vfv = e**2 * model.func(e)
    assert vfv[1] > vfv[0] and vfv[1] > vfv[2]


def test_hardening_rejects_zero_curvature_stationary_point():
    model = peak_model(
        indices=(-1.5, -1.0, -2.5), logeb1=2.0, smoothness=(1 / np.log(10.0), 3 / np.log(10.0))
    )
    for method in (model.func, model.slope_func):
        assert np.isnan(method(100.0))
