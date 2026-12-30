"""Peak conversion, smoothness domains and stable convex spectra."""

import numpy as np
import pytest

from bayspec.model.local.additive import csb2pl, sb2pl, sb3pl, sb4pl


@pytest.mark.parametrize('eb', [10.0, 80.0, 100.0])
@pytest.mark.parametrize('redshift', [0.0, 2.0])
def test_csb2pl_input_peak_is_full_spectrum_maximum(eb, redshift):
    model = csb2pl()
    model.params[r'log$E_b$'].val = np.log10(eb)
    model.config['redshift'].val = redshift
    ep = 100 / (1 + redshift)
    h = 1e-5
    slope = (np.log(model.func(ep * np.exp(h))) - np.log(model.func(ep * np.exp(-h)))) / (2 * h)
    assert slope == pytest.approx(-2, abs=2e-9)
    e = ep * np.array([0.99, 1.0, 1.01])
    y = e**2 * model.func(e)
    assert y[1] > y[0] and y[1] > y[2]


@pytest.mark.parametrize(
    ('cls', 'key', 'peak'),
    [
        (sb2pl, 'smoothness', True),
        (sb2pl, 'smoothness', False),
        (csb2pl, 'smoothness', True),
        (csb2pl, 'smoothness', False),
        (sb3pl, 'smoothness1', None),
        (sb3pl, 'smoothness2', None),
        (sb4pl, 'smoothness1', None),
        (sb4pl, 'smoothness2', None),
        (sb4pl, 'smoothness3', None),
    ],
)
@pytest.mark.parametrize('omega', [0.0, -2.0])
def test_invalid_smoothness_returns_nan(cls, key, peak, omega):
    model = cls()
    if peak is not None:
        model.config['vfv_peak'].val = peak
    model.config[key].val = omega
    with np.errstate(all='raise'):
        assert np.isnan(model.func(100.0))
        y = model.func(np.array([[1, 10], [100, 1000]]))
        assert y.shape == (2, 2)
        assert np.isnan(y).all()


def test_sharp_sb2pl_preserves_representable_high_energy_flux():
    model = sb2pl()
    model.config['smoothness'].val = 100.0
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        assert model.func(1e4) == pytest.approx(1e-8, rel=1e-12)


@pytest.mark.parametrize('cls', [sb2pl, csb2pl, sb3pl, sb4pl])
@pytest.mark.parametrize('omega', [2.0, 100.0])
def test_matches_original_nested_formula_at_high_precision(cls, omega):
    mp = pytest.importorskip('mpmath')
    model = cls()
    if cls in (sb2pl, csb2pl):
        model.config['vfv_peak'].val = False
    count = 4 if cls == sb4pl else (3 if cls == sb3pl else 2)
    for i in range(1, count):
        model.config['smoothness' if count == 2 else f'smoothness{i}'].val = omega
    indices = [model.params[rf'$\alpha_{i}$'].value for i in range(1, count + 1)]
    breaks = [
        10 ** model.params['log$E_b$' if count == 2 else f'log$E_{{b{i}}}$'].value
        for i in range(1, count)
    ]
    energy = np.array([0.01, 1.0, 10.0, 100.0, 1e4])
    with mp.workdps(100):
        a = list(map(mp.mpf, indices))
        eb = list(map(mp.mpf, breaks))
        w = mp.mpf(omega)

        def original(e, segments):
            if segments == 2:
                return ((e / eb[0]) ** (-a[0] * w) + (e / eb[0]) ** (-a[1] * w)) ** (-1 / w)
            lower = original(e, segments - 1)
            upper = (e / eb[segments - 2]) ** a[segments - 1]
            upper *= original(eb[segments - 2], segments - 1)
            return (lower ** (-w) + upper ** (-w)) ** (-1 / w)

        expected = []
        for e in energy:
            value = original(mp.mpf(float(e)), count) / original(mp.mpf(1), count)
            if cls == csb2pl:
                value *= mp.exp(-mp.mpf(float(e)) / 100)
            expected.append(float(value))
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        np.testing.assert_allclose(model.func(energy), expected, rtol=2e-13)


@pytest.mark.parametrize('omega', [0.5, 2.0, 100.0])
def test_sb2pl_nonsymmetric_peak_conversion(omega):
    model = sb2pl()
    model.params[r'$\alpha$'].val = -0.5
    model.params[r'$\beta$'].val = -2.7
    model.config['smoothness'].val = omega
    # a sharper transition needs a smaller step to control truncation error.
    h = 1e-5 / max(1.0, omega / 10)
    slope = (np.log(model.func(100 * np.exp(h))) - np.log(model.func(100 * np.exp(-h)))) / (2 * h)
    assert slope == pytest.approx(-2, abs=1e-8)


def test_convex_family_shares_one_join_implementation():
    """All four convex models read their joins from the same mixin functions."""

    import inspect

    from bayspec.model.local.additive.empirical import _ConvexJoinMath

    for name in ('_ln_pl', '_ln_convex_join'):
        shared = _ConvexJoinMath.__dict__[name]
        for cls in (sb2pl, csb2pl, sb3pl, sb4pl):
            assert inspect.getattr_static(cls, name) is shared


@pytest.mark.parametrize('redshift', [0.0, 1.5])
def test_break_mode_sb2pl_and_csb2pl_match_closed_form(redshift):
    """Break-mode sb2pl/csb2pl equal the smooth-minimum formula plus cutoff."""

    alpha1, alpha2, logeb, logec, omega, epiv = 0.5, -2.5, 1.7, 2.6, 2.0, 1.0
    energy = np.geomspace(1.0, 1e4, 41)

    def log_join(e):
        logx = np.log(e) - logeb * np.log(10.0)
        return -np.logaddexp(-alpha1 * omega * logx, -alpha2 * omega * logx) / omega

    erest = energy * (1 + redshift)
    expected = np.exp(log_join(erest) - log_join(epiv))
    expected_cut = expected * np.exp(-erest / 10**logec)

    for cls, extra in ((sb2pl, None), (csb2pl, logec)):
        model = cls()
        model.config['vfv_peak'].val = False
        model.config['redshift'].val = redshift
        model.params[r'$\alpha_1$'].val = alpha1
        model.params[r'$\alpha_2$'].val = alpha2
        model.params[r'log$E_b$'].val = logeb
        model.params[r'log$A$'].val = 0.0
        if extra is not None:
            model.params[r'log$E_c$'].val = extra
        target = expected if extra is None else expected_cut
        np.testing.assert_allclose(model.func(energy), target, rtol=1e-12)
