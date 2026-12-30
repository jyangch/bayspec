"""Check full-spectrum peak locations independently of the conversion formula."""

import numpy as np
import pytest
from scipy.optimize import brentq

from bayspec.model.local.additive import csbpl


def hardening_model(peak=True):
    model = csbpl()
    model.config['vfv_peak'].val = peak
    model.params[r'$\alpha_1$'].val = -1.9
    model.params[r'$\alpha_2$'].val = 1.9
    model.params[r'log$E_b$'].val = 2.0
    return model


def hardening_extrema():
    # independent finite differences of a fixed cutoff spectrum with three extrema.
    model = hardening_model(peak=False)
    model.params[r'log$E_c$'].val = np.log10(50.0)
    h = 1e-5

    def derivative(e):
        return 2 + (np.log(model.func(e * np.exp(h))) - np.log(model.func(e * np.exp(-h)))) / (
            2 * h
        )

    roots = [brentq(derivative, lo, hi) for lo, hi in [(1.0, 20.0), (80.0, 120.0), (120.0, 300.0)]]
    return model, roots


@pytest.mark.parametrize('redshift', [0.0, 2.0])
def test_hardening_accepts_high_energy_peak_with_lower_peak_and_valley(redshift):
    cutoff, (low, valley, high) = hardening_extrema()
    assert low < valley < high
    assert low**2 * cutoff.func(low) > high**2 * cutoff.func(high)
    model = hardening_model()
    model.params[r'log$E_p$'].val = np.log10(high)
    model.config['redshift'].val = redshift
    cutoff.config['redshift'].val = redshift
    energies = np.geomspace(0.1, 1000.0, 301) / (1 + redshift)
    np.testing.assert_allclose(model.func(energies), cutoff.func(energies), rtol=2e-9)
    for e, maximum in [(low, True), (valley, False), (high, True)]:
        e /= 1 + redshift
        neighbors = e * np.array([0.99, 1.0, 1.01])
        vfv = neighbors**2 * model.func(neighbors)
        assert (vfv[1] > vfv[0]) == maximum
        assert (vfv[1] > vfv[2]) == maximum


@pytest.mark.parametrize('which', [0, 1])
def test_hardening_rejects_low_peak_and_valley_as_ep(which):
    _, roots = hardening_extrema()
    model = hardening_model()
    model.params[r'log$E_p$'].val = np.log10(roots[which])
    assert np.isnan(model.func(roots[which]))
    assert np.isnan(model.func(np.array([1, 10, 100]))).all()


@pytest.mark.parametrize('logep,delta', [(0.0, 0.3), (3.0, 0.3), (2.0, 1.0)])
def test_hardening_accepts_unique_peak(logep, delta):
    model = hardening_model()
    model.config['smoothness'].val = delta
    model.params[r'log$E_p$'].val = logep
    ep = 10**logep
    neighbors = ep * np.array([0.99, 1.0, 1.01])
    vfv = neighbors**2 * model.func(neighbors)
    assert np.isfinite(vfv).all()
    assert vfv[1] > vfv[0] and vfv[1] > vfv[2]


def test_rejects_degenerate_peak_with_zero_curvature():
    model = hardening_model()
    model.params[r'$\alpha_1$'].val = -1.0
    model.params[r'$\alpha_2$'].val = 1.0
    model.params[r'log$E_p$'].val = 2.0
    model.config['smoothness'].val = 0.5 / np.log(10.0)
    assert np.isnan(model.func(100.0))


@pytest.mark.parametrize('eb', [10.0, 80.0, 100.0, 300.0])
@pytest.mark.parametrize('redshift', [0.0, 2.0])
def test_peak_is_maximum_of_full_spectrum(eb, redshift):
    model = csbpl()
    model.params[r'log$E_b$'].val = np.log10(eb)
    model.config['redshift'].val = redshift
    ep = 100.0 / (1.0 + redshift)
    h = 1e-5

    def slope(e):
        return (np.log(model.func(e * np.exp(h))) - np.log(model.func(e * np.exp(-h)))) / (2 * h)

    assert slope(ep) == pytest.approx(-2.0, abs=2e-9)
    actual = np.exp(brentq(lambda loge: slope(np.exp(loge)) + 2, np.log(ep / 10), np.log(ep * 10)))
    assert actual == pytest.approx(ep, rel=2e-9)
    energies = ep * np.array([0.99, 1.0, 1.01])
    vfv = energies**2 * model.func(energies)
    assert vfv[1] > vfv[0] and vfv[1] > vfv[2]


@pytest.mark.parametrize(
    'alpha1,alpha2,logeb,delta',
    [
        (1.0, -1.0, 1.9, 0.3),
        # CPL limit
        (-1.0, -1.0, 1.0, 0.3),
        (1.9, -1.999999, -1.0, 0.01),
        (-1.999, -1.9999, 3.0, 2.0),
        # hardening spectrum with high-energy peak
        (-1.9, 1.9, 1.0, 0.3),
        # hardening spectrum with unique peak below Eb
        (-1.9, 1.9, 3.0, 1.0),
    ],
)
def test_matches_high_precision_peak_and_cutoff_modes(alpha1, alpha2, logeb, delta):
    mp = pytest.importorskip('mpmath')
    model = csbpl()
    model.params[r'$\alpha_1$'].val = alpha1
    model.params[r'$\alpha_2$'].val = alpha2
    model.params[r'log$E_b$'].val = logeb
    model.config['smoothness'].val = delta
    energy = np.geomspace(0.1, 300.0, 31)
    with mp.workdps(80):
        a1, a2, d = map(mp.mpf, (alpha1, alpha2, delta))
        eb, ep = mp.power(10, logeb), mp.mpf(100)
        b, m = (a1 + a2) / 2, (a2 - a1) / 2
        q = mp.log10(ep / eb) / d
        ec = ep / (2 + b + m * mp.tanh(q))

        def reference(e):
            e = mp.mpf(float(e))
            offset = mp.log(mp.cosh(mp.log10(e / eb) / d))
            offset -= mp.log(mp.cosh(mp.log10(1 / eb) / d))
            return float(e**b * mp.power(10, m * d * offset) * mp.exp(-e / ec))

        expected = [reference(e) for e in energy]
        logec = float(mp.log10(ec))
    np.testing.assert_allclose(model.func(energy), expected, rtol=5e-13)
    model.config['vfv_peak'].val = False
    model.params[r'$\alpha_1$'].val = alpha1
    model.params[r'$\alpha_2$'].val = alpha2
    model.params[r'log$E_b$'].val = logeb
    model.params[r'log$E_c$'].val = logec
    np.testing.assert_allclose(model.func(energy), expected, rtol=5e-13)
