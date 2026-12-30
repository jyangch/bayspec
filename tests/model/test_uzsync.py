"""Physics benchmarks, convergence, and wrapper tests for the uzsync model."""

import os

from astropy.cosmology import WMAP9
import astropy.units as u
import numpy as np
import pytest
from scipy.optimize import least_squares

from _test_support import example_path
from bayspec import Data, DataUnit, Pair
from bayspec.model.local import eatssync, list_local_models, local_models, tbabs, uzsync
from bayspec.model.physics import (
    C_LIGHT,
    ERG_S_CM2_HZ_TO_MJY,
    H_PLANCK,
    KEV_TO_ERG,
    KEV_TO_HZ,
    M_ELECTRON,
    SIGMA_T,
    calc_uzsync_electrons,
    calc_uzsync_flux_density,
    calc_uzsync_phtspec,
)

QUICKSTART_DIR = example_path('quickstart')
WMAP9_DL_Z1 = WMAP9.luminosity_distance(1.0).to(u.cm).value


def _fit_band_log_vFv(E_kev, N_E):
    """Fit a Band function to log10(E^2 N(E)) over the given energy grid."""

    y_true = np.log10(E_kev**2 * N_E)

    def residuals(par):
        al, be, logE0, logA = par
        E0 = 10.0**logE0
        Eb = (al - be) * E0
        f = np.where(
            E_kev < Eb,
            (E_kev / 100.0) ** al * np.exp(-E_kev / E0),
            (Eb / 100.0) ** (al - be) * np.exp(be - al) * (E_kev / 100.0) ** be,
        )
        return np.log10((10.0**logA) * E_kev**2 * f) - y_true

    res = least_squares(
        residuals,
        [-1.1, -2.25, np.log10(400.0), np.log10(N_E[len(E_kev) // 2])],
        bounds=([-1.99, -5.0, 0.5, -25.0], [0.5, -2.001, 4.5, 25.0]),
    )
    al, be, logE0, _ = res.x
    E0 = 10.0**logE0
    Ep = (2.0 + al) * E0

    return al, be, E0, Ep


def test_uz14_model_a_steady_state_fast_cooling():
    """Verify UZ14 Model [a] (b=0, no adiabatic): gamma_c, p_tilde=2 / p+1, F_nu ~ nu^-1/2."""

    B0 = 30.0
    Gamma = 300.0
    gm = 1.0e5
    p = 2.8
    Rinj0 = 1.0e47
    z = 1.0
    t_obs = 1.0

    gamma_grid, Ne, R_val, B_val = calc_uzsync_electrons(
        t_obs, B0, 0.0, gm, Gamma, p, 0.0, Rinj0, redshift=z, adiabatic=False
    )
    assert B_val == pytest.approx(B0, rel=1e-12)

    beta = np.sqrt(1.0 - 1.0 / Gamma**2)
    dt_prime = (R_val - 1.0e14) / (beta * C_LIGHT * Gamma)
    gamma_c_exact = 1.0 / (
        1.0 / gm + SIGMA_T * B0**2 * dt_prime / (6.0 * np.pi * M_ELECTRON * C_LIGHT)
    )

    # sharp cooling cutoff at gamma_c: negligible below 0.85 * gamma_c, populated above 1.2 * gamma_c
    assert np.all(Ne[gamma_grid < 0.8 * gamma_c_exact] == 0.0)
    assert np.all(Ne[(gamma_grid > 1.3 * gamma_c_exact) & (gamma_grid < 0.9 * gm)] > 0.0)

    # local electron slopes: p_tilde = 2 below gm, p + 1 = 3.8 above gm
    log_g = np.log10(gamma_grid)
    log_Ne = np.log10(np.maximum(Ne, 1e-300))
    p_tilde = -np.gradient(log_Ne, log_g)

    m_fast = (gamma_grid > 6e3) & (gamma_grid < 5e4)
    m_high = (gamma_grid > 2e5) & (gamma_grid < 2e7)
    assert np.median(p_tilde[m_fast]) == pytest.approx(2.0, abs=0.02)
    assert np.median(p_tilde[m_high]) == pytest.approx(p + 1.0, abs=0.02)

    # photon spectrum F_nu slopes (UZ14 Fig. 2[a]): s = 0.5 below nu_m, s = p/2 above nu_m
    nu_obs = np.geomspace(1e17, 1e22, 200)
    E_kev = nu_obs / KEV_TO_HZ
    F_nu = calc_uzsync_flux_density(
        E_kev, t_obs, B0, 0.0, gm, Gamma, p, 0.0, Rinj0, z, WMAP9_DL_Z1, adiabatic=False
    )
    slope_s = -np.gradient(np.log10(F_nu), np.log10(nu_obs))
    # below nu_m (~1e20 Hz) and well above nu_c (~1e17 Hz): F_nu ~ nu^-1/2
    m_s_low = (nu_obs > 1e18) & (nu_obs < 1e19)
    m_s_high = (nu_obs > 3e21) & (nu_obs < 8e21)
    assert np.median(slope_s[m_s_low]) == pytest.approx(0.5, abs=0.04)
    assert np.median(slope_s[m_s_high]) == pytest.approx(0.5 * p, abs=0.04)

    # peak nu*F_nu matches UZ14 Fig. 4[a] (~7.4e-8 erg/cm^2/s, Ep ~ 900-950 keV)
    E_band = np.geomspace(5.0, 5000.0, 200)
    N_E = calc_uzsync_phtspec(
        E_band, t_obs, B0, 0.0, gm, Gamma, p, 0.0, Rinj0, z, WMAP9_DL_Z1, adiabatic=False
    )
    vFv = E_band**2 * N_E * KEV_TO_ERG
    assert 6.5e-8 < np.max(vFv) < 8.5e-8
    assert 850.0 < E_band[np.argmax(vFv)] < 1000.0


def test_uz14_asymptotic_electron_index():
    """Verify UZ14 Fig. 1 asymptotic low-energy index p_tilde_a = (6b - 4) / (6b - 1)."""

    for b in (1.0, 1.2, 1.5):
        p_asymp = (6.0 * b - 4.0) / (6.0 * b - 1.0)
        # UZ14 Fig. 1 green curve (t_obs = 3.0 s): asymptotic plateau in gamma_e in [150, 800]
        gamma_grid, Ne, _, _ = calc_uzsync_electrons(
            3.0, 30.0, b, 1.0e5, 300.0, 2.8, 0.0, 1.0e47, redshift=1.0, adiabatic=True, n_gamma=300
        )
        log_g = np.log10(gamma_grid)
        log_Ne = np.log10(np.maximum(Ne, 1e-300))
        p_tilde = -np.gradient(log_Ne, log_g)
        mask = (gamma_grid > 150.0) & (gamma_grid < 800.0)
        assert np.median(p_tilde[mask]) == pytest.approx(p_asymp, abs=0.025)
        # no sawtooth oscillations in local electron slope
        assert np.max(np.abs(np.diff(p_tilde[mask]))) < 0.02


def test_uz14_tables_1_2_3_and_fig4():
    """Reproduce Uhm & Zhang (2014) Fig. 4 and Tables 1, 2, 3 Band parameters and trends."""

    E_kev = np.geomspace(5.0, 5000.0, 200)
    Gamma = 300.0
    p = 2.8
    Rinj0 = 1.0e47
    z = 1.0

    # Fig. 4 & Tables 1-2: Models [a]-[d], [e]/[b]/[f]/[g] (q=0), and [e1]/[b1]/[f1]/[g1] (q=1)
    # Note: UZ14 Tables 1-3 tabulate E_0 (matching Fig. 4 caption) in the last column.
    cases_all = [
        # (name, B0, b, gm, q, adi, t_obs, ref_alpha, ref_beta, ref_E0)
        ('[a]', 30.0, 0.0, 1.0e5, 0.0, False, 1.0, -1.50, -2.30, 1800.0),
        ('[b]', 30.0, 1.0, 1.0e5, 0.0, True, 1.0, -1.22, -2.26, 490.0),
        ('[b]', 30.0, 1.0, 1.0e5, 0.0, True, 3.0, -1.17, -2.26, 220.0),
        ('[c]', 30.0, 1.2, 1.0e5, 0.0, True, 1.0, -1.16, -2.25, 400.0),
        ('[c]', 30.0, 1.2, 1.0e5, 0.0, True, 3.0, -1.12, -2.19, 160.0),
        ('[d]', 30.0, 1.5, 1.0e5, 0.0, True, 1.0, -1.10, -2.21, 320.0),
        ('[e]', 10.0, 1.0, 1.0e5 * np.sqrt(3.0), 0.0, True, 1.0, -1.03, -2.13, 480.0),
        ('[e]', 10.0, 1.0, 1.0e5 * np.sqrt(3.0), 0.0, True, 3.0, -1.03, -2.10, 220.0),
        ('[f]', 100.0, 1.0, 1.0e5 * np.sqrt(0.3), 0.0, True, 1.0, -1.42, -2.33, 590.0),
        ('[f]', 100.0, 1.0, 1.0e5 * np.sqrt(0.3), 0.0, True, 3.0, -1.39, -2.35, 240.0),
        ('[g]', 300.0, 1.0, 1.0e5 * np.sqrt(0.1), 0.0, True, 1.0, -1.50, -2.34, 650.0),
        ('[g]', 300.0, 1.0, 1.0e5 * np.sqrt(0.1), 0.0, True, 3.0, -1.50, -2.37, 250.0),
        ('[e1]', 10.0, 1.0, 1.0e5 * np.sqrt(3.0), 1.0, True, 1.0, -0.92, -2.09, 460.0),
        ('[e1]', 10.0, 1.0, 1.0e5 * np.sqrt(3.0), 1.0, True, 3.0, -0.92, -2.07, 220.0),
        ('[b1]', 30.0, 1.0, 1.0e5, 1.0, True, 1.0, -1.13, -2.24, 460.0),
        ('[b1]', 30.0, 1.0, 1.0e5, 1.0, True, 3.0, -1.09, -2.23, 210.0),
        ('[f1]', 100.0, 1.0, 1.0e5 * np.sqrt(0.3), 1.0, True, 1.0, -1.37, -2.32, 520.0),
        ('[f1]', 100.0, 1.0, 1.0e5 * np.sqrt(0.3), 1.0, True, 3.0, -1.34, -2.33, 220.0),
        ('[g1]', 300.0, 1.0, 1.0e5 * np.sqrt(0.1), 1.0, True, 1.0, -1.48, -2.33, 610.0),
        ('[g1]', 300.0, 1.0, 1.0e5 * np.sqrt(0.1), 1.0, True, 3.0, -1.48, -2.35, 240.0),
    ]

    for name, B0, b, gm, q, adi, t_obs, ref_al, ref_be, ref_E0 in cases_all:
        N_E = calc_uzsync_phtspec(
            E_kev, t_obs, B0, b, gm, Gamma, p, q, Rinj0, z, WMAP9_DL_Z1, adiabatic=adi
        )
        al, be, E0, _ = _fit_band_log_vFv(E_kev, N_E)
        assert abs(al - ref_al) < 0.06
        beta_tol = 0.05 if name == '[a]' else 0.03
        assert abs(be - ref_be) < beta_tol
        assert abs(E0 - ref_E0) / ref_E0 < 0.20

    # Table 3: B0 = 10 G, b = 1, q = 0, 1, 2, 3 -> monotonic hardening of alpha
    gm_e = 1.0e5 * np.sqrt(3.0)
    alphas_q = []
    for q, ref_al, ref_be in [
        (0.0, -1.03, -2.13),
        (1.0, -0.92, -2.09),
        (2.0, -0.87, -2.06),
        (3.0, -0.82, -2.04),
    ]:
        N_E = calc_uzsync_phtspec(
            E_kev, 1.0, 10.0, 1.0, gm_e, Gamma, p, q, Rinj0, z, WMAP9_DL_Z1, adiabatic=True
        )
        al, be, _, _ = _fit_band_log_vFv(E_kev, N_E)
        alphas_q.append(al)
        assert abs(al - ref_al) < 0.05
        assert abs(be - ref_be) < 0.03

    assert alphas_q[0] < alphas_q[1] < alphas_q[2] < alphas_q[3]


def test_special_exponents_and_parameter_smoothness():
    """Verify smoothness across singular exponents (alpha=0, q=-1, p=1) and gamma_m grid edges."""

    E_kev = np.geomspace(5.0, 5000.0, 60)

    # continuity across alpha = 1 - 2b - 2/3 = 0 (b = 1/6 with adiabatic=True)
    N_exact = calc_uzsync_phtspec(
        E_kev, 1.0, 30.0, 1.0 / 6.0, 1e5, 300.0, 2.8, 0.0, 1e47, 1.0, WMAP9_DL_Z1
    )
    N_plus = calc_uzsync_phtspec(
        E_kev, 1.0, 30.0, 1.0 / 6.0 + 1e-5, 1e5, 300.0, 2.8, 0.0, 1e47, 1.0, WMAP9_DL_Z1
    )
    N_minus = calc_uzsync_phtspec(
        E_kev, 1.0, 30.0, 1.0 / 6.0 - 1e-5, 1e5, 300.0, 2.8, 0.0, 1e47, 1.0, WMAP9_DL_Z1
    )
    assert np.all(np.isfinite(N_exact))
    assert np.max(np.abs(N_exact - 0.5 * (N_plus + N_minus)) / N_exact) < 1e-4

    # continuity across b = 0.5 (adiabatic=False), p = 1.0, q = -1.0, and slow-cooling B0=1e-3
    for kwargs in [
        {'B0': 30.0, 'b': 0.5, 'p': 2.8, 'q': 0.0, 'adiabatic': False},
        {'B0': 30.0, 'b': 1.0, 'p': 1.0, 'q': -1.0, 'adiabatic': True},
        {'B0': 1.0e-3, 'b': 1.0, 'p': 2.8, 'q': 0.0, 'adiabatic': True},
    ]:
        N_edge = calc_uzsync_phtspec(
            E_kev,
            1.0,
            gamma_m=1e5,
            Gamma=300.0,
            R_inj0=1e47,
            redshift=1.0,
            DL=WMAP9_DL_Z1,
            **kwargs,
        )
        assert np.all(np.isfinite(N_edge))
        assert np.all(N_edge >= 0.0)

    # smoothness across gamma_m crossing discrete gamma-grid bins (critical for iminuit / MCMC)
    log_gms = np.linspace(4.90, 5.10, 21)
    f_100 = np.array(
        [
            calc_uzsync_phtspec(
                100.0, 1.0, 30.0, 1.0, 10.0**lgm, 300.0, 2.8, 0.0, 1e47, 1.0, WMAP9_DL_Z1
            )
            for lgm in log_gms
        ]
    )
    diffs = np.diff(np.log(f_100))
    # all local log-derivatives should be consistent with no grid-crossing step spikes
    assert np.max(np.abs(np.diff(diffs))) < 0.02


def test_grid_convergence():
    """Verify default (200, 16, 120) grid matches high-res (400, 32, 240) to < 0.2%."""

    E_kev = np.geomspace(5.0, 5000.0, 250)
    N_def = calc_uzsync_phtspec(
        E_kev,
        1.0,
        30.0,
        1.0,
        1e5,
        300.0,
        2.8,
        0.0,
        1e47,
        1.0,
        WMAP9_DL_Z1,
        n_gamma=200,
        n_quad=16,
        n_energy=120,
    )
    N_hi = calc_uzsync_phtspec(
        E_kev,
        1.0,
        30.0,
        1.0,
        1e5,
        300.0,
        2.8,
        0.0,
        1e47,
        1.0,
        WMAP9_DL_Z1,
        n_gamma=400,
        n_quad=32,
        n_energy=240,
    )
    rel_err = np.max(np.abs(N_def - N_hi) / N_hi)
    assert rel_err < 2e-3


def test_uzsync_wrapper_modes_and_bayspec_integration():
    """Verify uzsync registration, dual time modes, helpers, composition, and DataUnit/Pair."""

    assert 'uzsync' in local_models
    assert 'uzsync' in list_local_models()

    mo = uzsync()
    assert mo.config['time_dependent'].value is True
    assert mo.config['log_gamma_max'].value == 8.0
    assert 'log_gmax' not in mo.config
    assert r'$t_0$' in mo.params
    assert mo.params[r'$t_0$'].frozen is True
    assert r'$\hat{t}$' not in mo.params

    E_arr = np.geomspace(10.0, 1000.0, 30)

    # time_dependent=True requires numeric T
    with pytest.raises(ValueError, match='T is required'):
        mo.func(E_arr)
    with pytest.raises(ValueError, match='T contains None'):
        mo.func(E_arr, np.repeat(None, len(E_arr)))

    # scalar T broadcasts cleanly to array E, and matches matching-shape T
    f_scalar_t = mo.func(E_arr, 1.0)
    f_array_t = mo.func(E_arr, np.ones_like(E_arr))
    assert np.allclose(f_scalar_t, f_array_t, rtol=1e-12)

    # multi-epoch array evaluation matches per-epoch calls
    E_two = np.concatenate([E_arr, E_arr])
    T_two = np.concatenate([np.full_like(E_arr, 1.0), np.full_like(E_arr, 3.0)])
    f_two = mo.func(E_two, T_two)
    assert np.allclose(f_two[: len(E_arr)], mo.func(E_arr, 1.0), rtol=1e-12)
    assert np.allclose(f_two[len(E_arr) :], mo.func(E_arr, 3.0), rtol=1e-12)

    # T <= t_0 returns NaN cleanly for sampler domain rejection
    assert np.all(np.isnan(mo.func(E_arr, 0.0)))
    assert np.isnan(mo.func(100.0, -0.5))

    # switch to time_dependent=False (Zhang+16 single-epoch mode)
    mo_single = uzsync()
    mo_single.config['time_dependent'].val = False
    assert r'$\hat{t}$' in mo_single.params
    assert mo_single.params[r'$\hat{t}$'].frozen is False
    assert r'$t_0$' not in mo_single.params

    # exact equivalence between time_dependent=True (T=2.5, t0=1.5) and time_dependent=False (t_hat=1.0)
    mo.params[r'$t_0$'].val = 1.5
    mo_single.params[r'$\hat{t}$'].val = 1.0
    assert np.allclose(mo.func(E_arr, 2.5), mo_single.func(E_arr), rtol=1e-12)
    # single-epoch mode handles all-None tgrid from DataUnit(time=None)
    assert np.allclose(
        mo_single.func(E_arr, np.repeat(None, len(E_arr))), mo_single.func(E_arr), rtol=1e-12
    )

    # helpers: elecspec and flux_density
    elec = mo_single.elecspec()
    assert elec['gamma'].shape == (200,)
    assert elec['Ne'].shape == (200,)
    assert elec['t_hat'] == pytest.approx(1.0)
    F_mjy = mo_single.flux_density(E_arr, unit='mJy')
    F_cgs = mo_single.flux_density(E_arr, unit='cgs')
    assert np.allclose(F_mjy, F_cgs * ERG_S_CM2_HZ_TO_MJY, rtol=1e-12, atol=0.0)
    assert np.allclose(F_cgs, mo_single.func(E_arr) * H_PLANCK * E_arr, rtol=1e-12, atol=0.0)

    # composite model with absorption and integrated flux
    comp = tbabs() * uzsync()
    assert np.all(np.isfinite(comp.phtspec(E_arr, np.ones_like(E_arr))))
    assert comp.ergflux(10.0, 1000.0, 100, time=1.0) > 0.0

    # end-to-end Pair + DataUnit integration using real bundled ME example data
    me_dir = QUICKSTART_DIR
    assert os.path.exists(os.path.join(me_dir, 'me.src'))
    du_timed = DataUnit(
        src=os.path.join(me_dir, 'me.src'),
        bkg=os.path.join(me_dir, 'me.bkg'),
        rsp=os.path.join(me_dir, 'me.rsp'),
        notc=[10, 35],
        stat='pgstat',
        time=1.0,
    )
    pair_timed = Pair(Data([('me', du_timed)]), uzsync())
    assert np.isfinite(pair_timed.stat)

    du_untimed = DataUnit(
        src=os.path.join(me_dir, 'me.src'),
        bkg=os.path.join(me_dir, 'me.bkg'),
        rsp=os.path.join(me_dir, 'me.rsp'),
        notc=[10, 35],
        stat='pgstat',
    )
    pair_single = Pair(Data([('me', du_untimed)]), mo_single)
    assert np.isfinite(pair_single.stat)
    assert pair_timed.stat == pytest.approx(pair_single.stat, rel=1e-10)


def test_elecspec_below_grid_isolation():
    """Ensure electrons cooled below gamma_min are reported in N_below, not piled into bin 0."""

    mo = uzsync()
    mo.config['time_dependent'].val = False
    mo.config['adiabatic'].val = False
    mo.params[r'log$B_0$'].val = np.log10(30.0)
    mo.params[r'$b$'].val = 0.0
    mo.params[r'log$\gamma_m$'].val = 5.0
    mo.params[r'log$\Gamma$'].val = np.log10(300.0)
    mo.params[r'$p$'].val = 2.8
    mo.params[r'$q$'].val = 0.0
    mo.params[r'log$R_{inj,0}$'].val = 47.0
    mo.params[r'$\hat{t}$'].val = 1.0

    res = mo.elecspec(gamma_min=1.0e4)
    g = res['gamma']
    Ne = res['Ne']
    N_below = res['N_below']
    sqrt_r = np.sqrt(g[1] / g[0])
    dgamma = g * (sqrt_r - 1.0 / sqrt_r)
    N_in_grid = float(np.sum(Ne * dgamma))
    N_total = N_in_grid + N_below

    # analytic reference for constant B=30 G, no adiabatic cooling, gamma_min=1e4
    bin0_frac = (Ne[0] * dgamma[0]) / N_total
    below_frac = N_below / N_total
    assert bin0_frac == pytest.approx(0.0132656, rel=1e-3)
    assert below_frac == pytest.approx(0.725121, rel=1e-3)

    # also check eatssync.elecspec reports N_below cleanly
    mo_e = eatssync()
    mo_e.config['adiabatic'].val = False
    res_e = mo_e.elecspec(t_obs=5.0, gamma_min=1.0e4)
    assert res_e['N_below'] > 0.0


def test_uzsync_accepts_numpy_bool_time_dependent():
    e_grid = np.geomspace(10.0, 1000.0, 8)
    for flag in (False, True):
        mo_py = uzsync()
        mo_np = uzsync()
        mo_py.config['time_dependent'].val = flag
        mo_np.config['time_dependent'].val = np.bool_(flag)
        assert list(mo_np.params) == list(mo_py.params)
        t_arg = 2.0 if flag else None
        np.testing.assert_allclose(
            mo_np.phtspec(e_grid, t_arg), mo_py.phtspec(e_grid, t_arg), rtol=1e-14, atol=0.0
        )
        np.testing.assert_allclose(
            mo_np.elecspec(t_obs=t_arg)['Ne'],
            mo_py.elecspec(t_obs=t_arg)['Ne'],
            rtol=1e-14,
            atol=0.0,
        )


def test_uzsync_domain_and_config_guards():
    """uzsync rejects out-of-domain elecspec parameters and invalid config values."""

    E = np.array([1.0, 10.0, 100.0, 1000.0])

    m = uzsync()
    m.params[r'log$\gamma_m$'].val = 9.0
    assert np.all(np.isnan(m.func(E, 1.0)))
    with pytest.raises(ValueError, match='gamma_m'):
        m.elecspec(t_obs=1.0)

    m = uzsync()
    m.params[r'log$\Gamma$'].val = -0.3
    assert np.all(np.isnan(m.func(E, 1.0)))
    with pytest.raises(ValueError, match='Gamma'):
        m.elecspec(t_obs=1.0)

    bad_cfgs = [
        ('adiabatic', 'false', 'bool'),
        ('redshift', 0.0, 'redshift'),
        ('n_gamma', 8, 'n_gamma'),
        ('n_quad', 2, 'n_quad'),
        ('n_energy', 2, 'n_energy'),
        ('r_0', 0.0, 'r_0'),
        ('r_start', -1.0, 'r_start'),
    ]
    for cfg_key, bad_val, pattern in bad_cfgs:
        m = uzsync()
        m.config[cfg_key].val = bad_val
        with pytest.raises(ValueError, match=pattern):
            m.func(E, 1.0)
        with pytest.raises(ValueError, match=pattern):
            m.elecspec(t_obs=1.0)
