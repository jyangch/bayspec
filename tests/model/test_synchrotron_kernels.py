"""Unit tests for low-level synchrotron radiation and electron-cooling kernels."""

import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import kv

from bayspec.model.physics import (
    C_LIGHT,
    SYNCHROTRON_NU_C_CONST,
    SYNCHROTRON_POWER_CONST,
    build_synchrotron_F_table,
    calc_eatssync_phtspec,
    calc_uzsync_electrons,
    calc_uzsync_phtspec,
    compute_comoving_power,
    convert_tobs_to_radius,
    eval_synchrotron_F,
    solve_electron_distribution,
)
from bayspec.model.physics.radiation import _eval_synchrotron_F_scalar


def test_synchrotron_F_accuracy_and_power_conservation():
    """Verify F(x) lookup accuracy (<1e-6) and exact total power integral."""

    test_xs = [1e-9, 1e-8, 3e-7, 1e-4, 0.01, 0.29, 1.0, 3.0, 10.0, 30.0, 60.0, 95.0, 120.0]
    for xv in test_xs:
        ref = (
            xv
            * quad(
                lambda u_var: kv(5.0 / 3.0, np.exp(u_var)) * np.exp(u_var),
                np.log(xv),
                np.log(max(xv + 60.0, 100.0)),
                epsrel=1e-12,
            )[0]
        )
        val = eval_synchrotron_F(xv)
        assert abs(val - ref) / ref < 1e-6

    # total power conservation: int_0^inf F(x) dx = 8*pi / (9*sqrt(3))
    x_grid = np.geomspace(1e-8, 80.0, 4000)
    F_grid = eval_synchrotron_F(x_grid)
    c_small = 2.1495282415344787
    num_tot = np.trapezoid(F_grid, x_grid) + 0.75 * c_small * (1e-8) ** (4.0 / 3.0)
    exact_tot = 8.0 * np.pi / (9.0 * np.sqrt(3.0))
    assert abs(num_tot - exact_tot) / exact_tot < 1e-5

    # boundary and shape behavior
    assert eval_synchrotron_F(0.0) == 0.0
    assert eval_synchrotron_F(-1.0) == 0.0
    assert eval_synchrotron_F(800.0) == 0.0
    arr = np.array([[0.1, 1.0], [10.0, 1000.0]])
    out = eval_synchrotron_F(arr)
    assert out.shape == (2, 2)
    assert out[1, 1] == 0.0


def test_electron_number_conservation_and_post_injection():
    """Verify exact particle conservation for constant, power-law, and truncated injection."""

    Gamma = 300.0
    beta = np.sqrt(1.0 - 1.0 / Gamma**2)
    r_0 = 1.0e15
    r_start = 1.0e14
    Rinj0 = 1.0e47
    R_targets = np.array(
        [
            convert_tobs_to_radius(1.0, Gamma, 1.0, r_start),
            convert_tobs_to_radius(3.0, Gamma, 1.0, r_start),
        ]
    )
    t_0 = r_0 / (beta * C_LIGHT * Gamma)

    for q in (-1.0, 0.0, 1.0, 2.0, 3.0):
        _, dg, Ne = solve_electron_distribution(
            R_targets,
            30.0,
            1.0,
            1.0e5,
            1.0e8,
            Gamma,
            2.8,
            q,
            Rinj0,
            r_0,
            r_start,
            1.0e300,
            adiabatic=True,
            n_gamma=200,
            n_quad=16,
        )
        assert np.all(Ne >= 0.0)
        for k, Rk in enumerate(R_targets):
            if abs(q + 1.0) > 1e-8:
                exact_N = (
                    Rinj0
                    * t_0
                    * ((Rk / r_0) ** (q + 1.0) - (r_start / r_0) ** (q + 1.0))
                    / (q + 1.0)
                )
            else:
                exact_N = Rinj0 * t_0 * np.log(Rk / r_start)
            num_N = np.sum(Ne[k] * dg)
            assert abs(num_N - exact_N) / exact_N < 1e-12

    # post-injection cooling: total particle count stays constant after R_inj_stop
    R_stop = 1.0e15
    _, dg, Ne_post = solve_electron_distribution(
        R_targets,
        30.0,
        1.0,
        1.0e5,
        1.0e8,
        Gamma,
        2.8,
        0.0,
        Rinj0,
        r_0,
        r_start,
        R_stop,
        adiabatic=True,
        n_gamma=200,
        n_quad=16,
    )
    expected_stop = Rinj0 * (R_stop - r_start) / (beta * C_LIGHT * Gamma)
    assert abs(np.sum(Ne_post[0] * dg) - expected_stop) / expected_stop < 1e-12
    assert abs(np.sum(Ne_post[1] * dg) - expected_stop) / expected_stop < 1e-12


def test_custom_synchrotron_F_table_boundaries():
    """Verify custom build_synchrotron_F_table bounds stay positive and exact everywhere."""

    with pytest.raises(ValueError, match='n_pts'):
        build_synchrotron_F_table(n_pts=1)
    with pytest.raises(ValueError, match='0 < x_min < x_max'):
        build_synchrotron_F_table(n_pts=100, x_min=10.0, x_max=1.0)

    B_prime = 10.0
    gamma = np.array([1.0e3], dtype=np.float64)
    dgamma = np.array([1.0], dtype=np.float64)
    Ne = np.array([1.0], dtype=np.float64)
    nu_c = SYNCHROTRON_NU_C_CONST * B_prime * gamma[0] ** 2

    # check narrow, shifted, and high-x_max custom tables including out-of-range intermediate x
    table_cases = [
        (0.01, 10.0, [0.007, 0.01, 0.1, 1.0, 9.999, 10.0, 10.0001, 50.0]),
        (2.0, 20.0, [1.9, 1.9999999, 2.0, 20.001]),
        (0.01, 1.0, [1.0, 1.000001, 1.01, 2.0]),
    ]
    for xmin, xmax, xs_list in table_cases:
        log_x_min, inv_dlog_x, log_exp_F_tab = build_synchrotron_F_table(
            n_pts=3000, x_min=xmin, x_max=xmax
        )
        assert np.all(np.isfinite(log_exp_F_tab))
        xs = np.array(xs_list, dtype=np.float64)
        P_got = compute_comoving_power(
            xs * nu_c, B_prime, gamma, dgamma, Ne, log_x_min, inv_dlog_x, log_exp_F_tab
        )
        for xi, pi_got in zip(xs, P_got, strict=True):
            F_exact = xi * quad(lambda t: kv(5.0 / 3.0, t), xi, np.inf, epsrel=1e-12, epsabs=0.0)[0]
            P_exact = SYNCHROTRON_POWER_CONST * B_prime * F_exact
            assert pi_got > 0.0
            assert pi_got == pytest.approx(P_exact, rel=2e-5, abs=0.0)

    # large x_max=1000 produces finite table entries with zero overflow/underflow warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _, _, big_tab = build_synchrotron_F_table(n_pts=3000, x_min=1.0e-8, x_max=1000.0)
    assert len(caught) == 0
    assert np.all(np.isfinite(big_tab))


def test_large_q_quadrature_and_crossover_smoothness():
    """Verify exact exponential-weight quadrature for large q=10, Gamma=1e4 without cell spikes."""

    # 1. near-no-cooling analytic power-law at Gamma=1e4, q=10, r_start=1e12 with n_quad=12
    G = 1.0e4
    q = 10.0
    r_start = 1.0e12
    t_obs = 1000.0
    R = convert_tobs_to_radius(t_obs, G, 1.0, r_start)
    beta = np.sqrt(1.0 - 1.0 / (G * G))
    Ntot = (
        (1.0e47 / (beta * C_LIGHT * G))
        / (q + 1.0)
        * 1.0e15
        * ((R / 1.0e15) ** (1.0 + q) - (r_start / 1.0e15) ** (1.0 + q))
    )
    g, dg, Ne = solve_electron_distribution(
        [R],
        1.0e-10,
        0.0,
        1.0e5,
        1.0e8,
        G,
        2.8,
        q,
        1.0e47,
        1.0e15,
        r_start,
        adiabatic=False,
        n_quad=12,
    )
    sqrt_r = np.sqrt(g[1] / g[0])
    lo = np.maximum(g / sqrt_r, 1.0e5)
    hi = np.minimum(g * sqrt_r, 1.0e8)
    true_frac = np.maximum(
        0.0, (lo**-1.8) * (-np.expm1(-1.8 * np.log(hi / lo))) / (1.0e5**-1.8 - 1.0e8**-1.8)
    )
    got_frac = Ne[0] * dg / Ntot
    mask = true_frac > 1.0e-15
    assert np.max(np.abs(got_frac[mask] / true_frac[mask] - 1.0)) < 1.0e-11

    # 2. decaying-B large-q photon & electron spectrum at default n_quad=16 vs n_quad=96
    E = np.geomspace(0.3, 4.0e4, 21)
    kw = dict(
        B0=0.01,
        b=1.0,
        gamma_m=1.0e5,
        Gamma=1.0e4,
        p=2.8,
        q=10.0,
        R_inj0=1.0e47,
        redshift=1.0,
        gamma_max=1.0e8,
        adiabatic=False,
    )
    f16 = calc_uzsync_phtspec(E, 1000.0, DL=1.0e28, n_quad=16, **kw)
    f96 = calc_uzsync_phtspec(E, 1000.0, DL=1.0e28, n_quad=96, **kw)
    assert np.allclose(f16, f96, rtol=1e-10, atol=0.0)

    # smooth across old CDF/survival crossover discontinuity near p = 2.519352490543011
    p_cross = 2.519352490543011
    kw_e = {k: v for k, v in kw.items() if k != 'p'}
    g_lo, ne_lo, _, _ = calc_uzsync_electrons(1000.0, p=p_cross - 1.0e-10, n_quad=16, **kw_e)
    _, ne_hi, _, _ = calc_uzsync_electrons(1000.0, p=p_cross + 1.0e-10, n_quad=16, **kw_e)
    idx_c = int(np.argmin(np.abs(g_lo - 153436.84)))
    assert abs(ne_hi[idx_c] / ne_lo[idx_c] - 1.0) < 1.0e-7


def test_negative_q_quadrature_and_extreme_F_table():
    """Verify negative injection-index quadrature (q < -1) and extreme custom F(x) tables."""

    # 1. UZ q = -1.8 near spectral peak (2.14426 keV)
    E_peak = 2.1442613167152267
    uz_16 = calc_uzsync_phtspec(
        E_peak, 2.0, 2.0, 0.5, 250.0, 3000.0, 3.0, -1.8, 1.0e47, 1.0, 1.0e28, n_quad=16
    )
    uz_64 = calc_uzsync_phtspec(
        E_peak, 2.0, 2.0, 0.5, 250.0, 3000.0, 3.0, -1.8, 1.0e47, 1.0, 1.0e28, n_quad=64
    )
    assert uz_16 == pytest.approx(9.37433437e-9, rel=5e-3, abs=0.0)
    assert uz_16 == pytest.approx(uz_64, rel=1e-10, abs=0.0)

    # 2. EATS q = -1.8 across 0.3 - 8 keV
    E_eats = np.array([0.3, 1.3, 2.1442613, 3.5, 8.0])
    kw_neg = dict(
        B0=2.0 * np.sqrt(10.0),
        alpha_B=0.5,
        gamma_m=250.0,
        Gamma=3000.0,
        p=3.0,
        q=-1.8,
        t_inj=5.0,
        R_0=1.0e14,
        norm_val=1.0e53,
        redshift=1.0,
        DL=1.0e28,
        gamma_max=1.0e8,
    )
    ea_12 = calc_eatssync_phtspec(E_eats, 2.0, n_quad=12, **kw_neg)
    ea_96 = calc_eatssync_phtspec(E_eats, 2.0, n_quad=96, **kw_neg)
    ref_ea = np.array([2.55567118e-2, 1.35072151e-3, 4.94448890e-4, 1.84649675e-4, 3.49396167e-5])
    assert ea_12 == pytest.approx(ref_ea, rel=5e-3, abs=0.0)
    assert ea_12 == pytest.approx(ea_96, rel=1e-10, abs=0.0)

    # 3. extreme custom F(x) tables stay strictly finite and accurate
    ref_f1 = eval_synchrotron_F(1.0)
    for xm in (1.0e10, 1.0e100):
        tab = build_synchrotron_F_table(3000, 1.0e-8, xm)
        assert np.all(np.isfinite(tab[2]))
        assert _eval_synchrotron_F_scalar(1.0, *tab) == pytest.approx(ref_f1, rel=1e-4, abs=0.0)


def test_physics_submodules_export_only_their_own_public_names():
    from bayspec.model import physics
    from bayspec.model.physics import radiation, synchrotron

    assert synchrotron.__all__ == [
        'calc_eatssync_electrons',
        'calc_eatssync_flux_density',
        'calc_eatssync_phtspec',
        'calc_uzsync_electrons',
        'calc_uzsync_flux_density',
        'calc_uzsync_phtspec',
    ]
    assert not hasattr(synchrotron, 'build_synchrotron_F_table')
    assert 'phtspec_to_flux_density' in radiation.__all__
    assert all(hasattr(physics, name) for name in physics.__all__)


def test_physics_package_reexports_every_radiation_name():
    from bayspec.model import physics
    from bayspec.model.physics import radiation

    assert set(radiation.__all__) <= set(physics.__all__)
    assert physics.phtspec_to_flux_density is radiation.phtspec_to_flux_density


def test_synchrotron_extreme_p_and_direct_kernel_guards():
    """Steep/hard-p spectra stay finite and direct physics kernels validate grid/flag types."""

    E = np.array([1.0, 10.0, 100.0, 1000.0])
    for p_val in (60.0, -50.0, 1.0 - 1e-9, 1.0, 1.0 + 1e-9):
        uz_spec = calc_uzsync_phtspec(
            E,
            1.0,
            B0=30.0,
            b=1.0,
            gamma_m=1.0e6,
            Gamma=100.0,
            p=p_val,
            q=0.0,
            R_inj0=1.0e48,
            redshift=1.0,
            DL=1.0e28,
            gamma_max=1.0e8,
        )
        assert np.all(np.isfinite(uz_spec)) and np.all(uz_spec > 0.0)

        ea_spec = calc_eatssync_phtspec(
            E,
            1.0,
            B0=30.0,
            alpha_B=1.0,
            gamma_m=1.0e6,
            Gamma=100.0,
            p=p_val,
            q=0.0,
            t_inj=10.0,
            R_0=1.0e15,
            norm_val=1.0e48,
            redshift=1.0,
            DL=1.0e28,
            gamma_max=1.0e8,
        )
        assert np.all(np.isfinite(ea_spec)) and np.all(ea_spec > 0.0)

    g_s, ne_s, _, _ = calc_uzsync_electrons(
        1.0,
        B0=30.0,
        b=1.0,
        gamma_m=1.0e6,
        Gamma=100.0,
        p=60.0,
        q=0.0,
        R_inj0=1.0e48,
        redshift=1.0,
        gamma_max=1.0e8,
    )
    assert np.all(np.isfinite(ne_s)) and np.max(ne_s) > 0.0 and len(g_s) == len(ne_s)

    with pytest.raises(ValueError, match='n_gamma'):
        solve_electron_distribution(
            np.array([2.0e14]),
            30.0,
            1.0,
            1.0e4,
            1.0e8,
            100.0,
            2.5,
            0.0,
            1.0e47,
            1.0e15,
            1.0e14,
            n_gamma=180.5,
        )
    with pytest.raises(ValueError, match='adiabatic'):
        solve_electron_distribution(
            np.array([2.0e14]),
            30.0,
            1.0,
            1.0e4,
            1.0e8,
            100.0,
            2.5,
            0.0,
            1.0e47,
            1.0e15,
            1.0e14,
            adiabatic='false',
        )
    assert np.isnan(
        calc_uzsync_phtspec(
            100.0, 1.0, 30.0, 1.0, 1.0e5, 250.0, 2.5, 0.0, 1.0e47, 1.0, 2.0e28, n_gamma=180.5
        )
    )
    assert np.isnan(
        calc_eatssync_phtspec(
            100.0,
            1.0,
            30.0,
            1.5,
            8.0e4,
            180.0,
            2.7,
            1.0,
            2.0,
            1.0e15,
            1.0e48,
            1.0,
            2.0e28,
            adiabatic='false',
        )
    )
