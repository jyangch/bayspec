"""Physics benchmarks, EATS geometry, and wrapper tests for the eatssync model."""

import os

import numpy as np
import pytest

from _test_support import example_path
from bayspec import Data, DataUnit, Pair
from bayspec.data.response import Response
from bayspec.model.local import eatssync, list_local_models, local_models, tbabs, uzsync
from bayspec.model.physics import (
    C_LIGHT,
    ERG_S_CM2_HZ_TO_MJY,
    H_PLANCK,
    KEV_TO_ERG,
    calc_eatssync_electrons,
    calc_eatssync_phtspec,
    calc_uzsync_phtspec,
    convert_injection_norm,
)

QUICKSTART_DIR = example_path('quickstart')


def test_injection_norm_conversion_and_eatssync_modes():
    """Verify exact equivalence across rate, Q0_cm, and Q0_s normalization modes."""

    gm = 5.0e4
    gmax = 1.0e8
    Gamma = 150.0
    for p in (1.0, 2.24, 4.53):
        rate = 1.0e49
        q0_s = convert_injection_norm(rate, 'rate', 'Q0_s', gm, gmax, Gamma, p)
        q0_cm = convert_injection_norm(rate, 'rate', 'Q0_cm', gm, gmax, Gamma, p)
        assert convert_injection_norm(q0_s, 'Q0_s', 'rate', gm, gmax, Gamma, p) == pytest.approx(
            rate, rel=1e-12
        )
        assert convert_injection_norm(q0_cm, 'Q0_cm', 'rate', gm, gmax, Gamma, p) == pytest.approx(
            rate, rel=1e-12
        )
        assert convert_injection_norm(q0_s, 'Q0_s', 'Q0_cm', gm, gmax, Gamma, p) == pytest.approx(
            q0_cm, rel=1e-12
        )

    E_arr = np.geomspace(10.0, 2000.0, 40)
    T_arr = np.full_like(E_arr, 2.0)

    mo_rate = eatssync()
    assert mo_rate.config['log_gamma_max'].value == 8.0
    assert 'log_gmax' not in mo_rate.config
    mo_cm = eatssync()
    mo_cm.config['norm_mode'].val = 'Q0_cm'
    mo_s = eatssync()
    mo_s.config['norm_mode'].val = 'Q0_s'

    assert r'log$R_{inj,0}$' in mo_rate.params
    assert r'log$Q_0$' in mo_cm.params
    assert r'log$Q_0$' in mo_s.params

    rate_val = 10.0 ** mo_rate.params[r'log$R_{inj,0}$'].value
    gm_w = 10.0 ** mo_rate.params[r'log$\gamma_m$'].value
    Gamma_w = 10.0 ** mo_rate.params[r'log$\Gamma$'].value
    p_w = mo_rate.params[r'$p$'].value

    mo_cm.params[r'log$Q_0$'].val = np.log10(
        convert_injection_norm(rate_val, 'rate', 'Q0_cm', gm_w, 1e8, Gamma_w, p_w)
    )
    mo_s.params[r'log$Q_0$'].val = np.log10(
        convert_injection_norm(rate_val, 'rate', 'Q0_s', gm_w, 1e8, Gamma_w, p_w)
    )

    f_rate = mo_rate.func(E_arr, T_arr)
    f_cm = mo_cm.func(E_arr, T_arr)
    f_s = mo_s.func(E_arr, T_arr)
    assert np.allclose(f_rate, f_cm, rtol=1e-12, atol=0.0)
    assert np.allclose(f_rate, f_s, rtol=1e-12, atol=0.0)


def test_eatssync_yan24_grb120326a():
    """Reproduce Yan et al. (2024) GRB 120326A Fig. 2(c), 2(d), and 2(e)."""

    mo = eatssync()
    mo.config['redshift'].val = 1.798
    mo.config['norm_mode'].val = 'Q0_cm'
    mo.params[r'log$B_0$'].val = 1.24
    mo.params[r'$\alpha_B$'].val = 1.67
    mo.params[r'log$\gamma_m$'].val = 4.86
    mo.params[r'log$\Gamma$'].val = 2.14
    mo.params[r'$p$'].val = 4.53
    mo.params[r'$t_{inj}$'].val = 3.30
    mo.params[r'log$R_0$'].val = 15.55
    mo.params[r'log$Q_0$'].val = 54.12
    mo.params[r'$t_0$'].val = -2.51

    # Fig. 2(d): electron distributions at t_src = 188, 8780, 38475, 104165 s
    t_src = np.array([188.0, 8780.0, 38475.0, 104165.0])
    elec = mo.elecspec(t_src=t_src)
    g = elec['gamma']
    Ne = elec['Ne']
    peak_g = [g[np.argmax(Ne[k])] for k in range(len(t_src))]
    peak_Ne = [np.max(Ne[k]) for k in range(len(t_src))]
    # monotonic electron cooling to lower gamma_e with growing pileup amplitude
    assert peak_g[0] > peak_g[1] > peak_g[2] > peak_g[3]
    assert 5.0e3 < peak_g[3] < 9.0e3
    assert 3.0e47 < peak_Ne[3] < 6.0e47

    # Fig. 2(e): nu*F_nu at t - t_0 = 1.53, 3.08, 4.62, 6.16, 7.70 s
    dt_epochs = np.array([1.53, 3.08, 4.62, 6.16, 7.70])
    E_arr = np.geomspace(10.0, 1000.0, 150)
    E_all = np.tile(E_arr, len(dt_epochs))
    T_all = np.repeat(dt_epochs - 2.51, len(E_arr))
    N_all = mo.func(E_all, T_all).reshape(len(dt_epochs), len(E_arr))
    vFv = E_arr[None, :] ** 2 * N_all * KEV_TO_ERG

    Ep_list = [E_arr[np.argmax(vFv[k])] for k in range(len(dt_epochs))]
    pk_list = [np.max(vFv[k]) for k in range(len(dt_epochs))]
    # hard-to-soft Ep evolution and FRED rise-then-decay peak flux
    assert Ep_list[0] > Ep_list[1] > Ep_list[2] > Ep_list[3] > Ep_list[4]
    assert 80.0 < Ep_list[1] < 105.0
    assert pk_list[1] > pk_list[0]
    assert pk_list[1] > pk_list[2] > pk_list[3] > pk_list[4]
    assert 1.2e-7 < pk_list[1] < 2.2e-7


def test_eatssync_yang23_grb221009a_precursor():
    """Reproduce Yang et al. (2023) GRB 221009A precursor Table B1 and Fig. 2(b)-(d)."""

    mo = eatssync()
    mo.config['redshift'].val = 0.151
    mo.config['norm_mode'].val = 'Q0_cm'
    mo.params[r'log$B_0$'].val = 1.55
    mo.params[r'$\alpha_B$'].val = 1.17
    mo.params[r'log$\gamma_m$'].val = 4.65
    mo.params[r'log$\Gamma$'].val = 1.94
    mo.params[r'$p$'].val = 2.24
    mo.params[r'$t_{inj}$'].val = 1.52
    mo.params[r'log$R_0$'].val = 15.40
    mo.params[r'log$Q_0$'].val = 41.12
    mo.params[r'$t_0$'].val = -0.50

    # Fig. 2(b) & 2(c): spectra and hard-to-soft Ep evolution across precursor
    t_slices = np.array([-0.09, 0.50, 1.14, 1.55, 4.56, 15.00])
    E_arr = np.geomspace(1.0, 10000.0, 180)
    E_all = np.tile(E_arr, len(t_slices))
    T_all = np.repeat(t_slices, len(E_arr))
    N_all = mo.func(E_all, T_all).reshape(len(t_slices), len(E_arr))
    vFv = E_arr[None, :] ** 2 * N_all * KEV_TO_ERG

    Ep_list = [E_arr[np.argmax(vFv[k])] for k in range(len(t_slices))]
    pk_list = [np.max(vFv[k]) for k in range(len(t_slices))]

    # note: Yang+23 Table B1 lists log(Q_0)=41.12 labeled s^-1 and Ep=281.70+/-13.79 keV
    # for the [-0.50, 20.00] s row; interpreting 41.12 as Q0_cm empirically recovers the
    # Fig. 2(b) flux scale (~6.7e-7 erg cm^-2 s^-1, Ep ~ 280-300 keV near t=1.55 s).
    assert 260.0 < Ep_list[3] < 305.0
    assert 5.5e-7 < pk_list[3] < 8.5e-7
    assert Ep_list[0] > Ep_list[1] > Ep_list[2] >= Ep_list[3] > Ep_list[4] > Ep_list[5]
    assert 2.5e-8 < pk_list[5] < 5.5e-8

    # Fig. 2(d): positive spectral lag (high-energy band peaks before low-energy band)
    t_lc = np.linspace(-0.45, 6.0, 120)
    E_lc = np.geomspace(10.0, 1000.0, 50)
    N_lc = mo.func(np.tile(E_lc, len(t_lc)), np.repeat(t_lc, len(E_lc))).reshape(
        len(t_lc), len(E_lc)
    )
    m_lo = (E_lc >= 10.0) & (E_lc <= 25.0)
    m_hi = (E_lc >= 300.0) & (E_lc <= 1000.0)
    t_pk_lo = t_lc[np.argmax(np.trapezoid(N_lc[:, m_lo], E_lc[m_lo], axis=1))]
    t_pk_hi = t_lc[np.argmax(np.trapezoid(N_lc[:, m_hi], E_lc[m_hi], axis=1))]
    lag = t_pk_lo - t_pk_hi
    assert 0.15 < lag < 0.60


def test_eatssync_theta_j_and_grid_convergence():
    """Verify jet opening-angle cutoff behavior and grid convergence (< 1%)."""

    E_arr = np.geomspace(10.0, 5000.0, 120)
    t_arr = np.array([0.05, 1.5, 10.0])
    E_all = np.tile(E_arr, len(t_arr))
    T_all = np.repeat(t_arr, len(E_arr))

    common = dict(
        B0=30.0,
        alpha_B=1.2,
        gamma_m=5.0e4,
        Gamma=100.0,
        p=2.5,
        q=0.0,
        t_inj=1.5,
        R_0=2.0e15,
        norm_val=1.0e49,
        redshift=0.5,
        DL=9.0e27,
    )

    # large theta_j = pi/2 matches theta_j=None identically
    f_none = calc_eatssync_phtspec(E_all, T_all, theta_j=None, **common)
    f_wide = calc_eatssync_phtspec(E_all, T_all, theta_j=0.5 * np.pi, **common)
    assert np.allclose(f_none, f_wide, rtol=1e-12)

    # narrow jet opening angle suppresses late-time high-latitude tail
    f_narrow = calc_eatssync_phtspec(E_all, T_all, theta_j=0.005, **common)
    sl_late = slice(2 * len(E_arr), 3 * len(E_arr))
    assert np.all(f_narrow[sl_late] < f_none[sl_late])

    # default grid vs high-resolution grid convergence across early and late epochs
    f_hi = calc_eatssync_phtspec(
        E_all,
        T_all,
        n_gamma=360,
        n_quad=24,
        n_radius=240,
        n_eats=96,
        n_energy=240,
        **common,
    )
    rel_err = np.max(np.abs(f_none - f_hi) / f_hi)
    assert rel_err < 1.0e-2


def test_eatssync_wrapper_helpers_lightcurve_and_pair():
    """Verify eatssync registration, helpers, batched lightcurve, composition, and Pair."""

    assert 'eatssync' in local_models
    assert 'eatssync' in list_local_models()

    mo = eatssync()
    E_arr = np.geomspace(10.0, 1000.0, 25)

    # T validation and invalid-domain NaN behavior
    with pytest.raises(ValueError, match='T is required'):
        mo.func(E_arr, None)
    assert np.all(np.isnan(mo.func(E_arr, 0.0)))
    assert np.all(np.isnan(mo.func(E_arr, -1.0)))

    # scalar T broadcasts to array E and matches flux_density
    f_sc = mo.func(E_arr, 2.0)
    f_ar = mo.func(E_arr, np.full_like(E_arr, 2.0))
    assert np.allclose(f_sc, f_ar, rtol=1e-12)
    F_mjy = mo.flux_density(E_arr, 2.0, unit='mJy')
    F_cgs = mo.flux_density(E_arr, 2.0, unit='cgs')
    assert np.allclose(F_mjy, F_cgs * ERG_S_CM2_HZ_TO_MJY, rtol=1e-12, atol=0.0)
    assert np.allclose(F_cgs, mo.func(E_arr, 2.0) * H_PLANCK * E_arr, rtol=1e-12, atol=0.0)

    # elecspec coordinate consistency (t_obs vs R vs t_src)
    e_obs = mo.elecspec(t_obs=2.0)
    e_r = mo.elecspec(R=e_obs['R'])
    e_src = mo.elecspec(t_src=e_obs['t_src'])
    assert np.allclose(e_obs['Ne'], e_r['Ne'], rtol=1e-12, atol=0.0)
    assert np.allclose(e_obs['Ne'], e_src['Ne'], rtol=1e-12, atol=0.0)
    with pytest.raises(ValueError, match='exactly one'):
        mo.elecspec(t_obs=2.0, R=1e16)

    # composition with absorption
    comp = tbabs() * eatssync()
    assert np.all(np.isfinite(comp.phtspec(E_arr, np.full_like(E_arr, 2.0))))
    assert comp.ergflux(10.0, 1000.0, 80, time=2.0) > 0.0

    # Pair + DataUnit + batched lightcurve using distinct real ME and HE responses
    ex_root = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'examples')
    me_dir = os.path.join(ex_root, 'data', 'quickstart')
    he_dir = os.path.join(ex_root, 'data', 'quickstart')
    assert os.path.exists(os.path.join(me_dir, 'me.src'))
    assert os.path.exists(os.path.join(he_dir, 'he.src'))

    du_me = DataUnit(
        src=os.path.join(me_dir, 'me.src'),
        bkg=os.path.join(me_dir, 'me.bkg'),
        rsp=os.path.join(me_dir, 'me.rsp'),
        notc=[10, 35],
        stat='pgstat',
        time=0.02,
    )
    du_he = DataUnit(
        src=os.path.join(he_dir, 'he.src'),
        bkg=os.path.join(he_dir, 'he.bkg'),
        rsp=os.path.join(he_dir, 'he.rsp'),
        notc=[30, 250],
        stat='pgstat',
        time=20.0,
    )
    pair = Pair(Data([('me', du_me), ('he', du_he)]), mo)
    assert np.isfinite(pair.stat)

    # batched lightcurve matches per-epoch convolve_response for each nearest response
    resp_list = [du_me.rsp_ins, du_he.rsp_ins]
    time_list = [0.02, 20.0]
    tarr = np.array([20.0, 0.02, 3.2, 20.0, 7.2])
    lc_batched = mo.lightcurve(resp_list, time_list, tarr)
    assert len(lc_batched) == len(tarr)
    for ti, cts_b in zip(tarr, lc_batched, strict=False):
        j_near = int(np.argmin(np.abs(ti - np.asarray(time_list))))
        cts_ref, _ = mo.convolve_response(resp_list[j_near], ti)
        assert np.allclose(cts_b, cts_ref, rtol=5e-3, atol=0.0)


def test_steep_tail_dual_survival_and_linearity():
    """Verify steep-spectrum high-energy tail accuracy, convergence, and exact rate linearity."""

    E_hi = np.array([0.3, 1000.0, 9150.454, 40000.0])

    # UZ p=5, gamma_m=100, gamma_max=1e8 at 40 MeV (ref ~ 1.86564e-22)
    f_uz = calc_uzsync_phtspec(
        E_hi,
        1.0,
        B0=30.0,
        b=1.0,
        gamma_m=100.0,
        Gamma=300.0,
        p=5.0,
        q=0.0,
        R_inj0=1.0e47,
        redshift=1.0,
        DL=1.0e28,
        gamma_max=1.0e8,
        adiabatic=True,
    )
    f_uz_dense = calc_uzsync_phtspec(
        E_hi,
        1.0,
        B0=30.0,
        b=1.0,
        gamma_m=100.0,
        Gamma=300.0,
        p=5.0,
        q=0.0,
        R_inj0=1.0e47,
        redshift=1.0,
        DL=1.0e28,
        gamma_max=1.0e8,
        adiabatic=True,
        n_gamma=600,
    )
    assert abs(f_uz[-1] / 1.86563775e-22 - 1.0) < 0.02
    assert abs(f_uz_dense[-1] / 1.86563775e-22 - 1.0) < 0.003

    # exact linearity in R_inj0 under a 1e-9 dex perturbation at 40 MeV
    scale = 10.0**1.0e-9
    f_uz_bump = calc_uzsync_phtspec(
        E_hi,
        1.0,
        B0=30.0,
        b=1.0,
        gamma_m=100.0,
        Gamma=300.0,
        p=5.0,
        q=0.0,
        R_inj0=1.0e47 * scale,
        redshift=1.0,
        DL=1.0e28,
        gamma_max=1.0e8,
        adiabatic=True,
    )
    assert np.allclose(f_uz_bump / f_uz, scale, rtol=1e-13, atol=0.0)

    # EATS p=5, gamma_m=100, gamma_max=1e8 at 40 MeV (ref ~ 1.28985e-19)
    eats_kw = dict(
        B0=30.0,
        alpha_B=1.0,
        gamma_m=100.0,
        Gamma=300.0,
        p=5.0,
        q=0.0,
        t_inj=1.5,
        R_0=2.0e15,
        norm_val=1.0e49,
        redshift=0.5,
        DL=9.0e27,
        gamma_max=1.0e8,
    )
    f_eats = calc_eatssync_phtspec(E_hi, 1.0, **eats_kw)
    f_eats_dense = calc_eatssync_phtspec(E_hi, 1.0, n_gamma=600, **eats_kw)
    assert abs(f_eats[-1] / 1.28984803e-19 - 1.0) < 0.02
    assert abs(f_eats_dense[-1] / 1.28984803e-19 - 1.0) < 0.002

    # exact linearity of EATS across 3 orders of magnitude in norm_val
    f_eats_hi = calc_eatssync_phtspec(E_hi, 1.0, **(eats_kw | {'norm_val': 1.0e52}))
    assert np.allclose(f_eats_hi / f_eats, 1.0e3, rtol=1e-13, atol=0.0)

    # high-energy electron tail bin near gamma=1e8 (negligible cooling, p=5, gamma_m=100)
    gamma, Ne, _, _, _ = calc_eatssync_electrons(
        0.02,
        B0=1.0e-7,
        alpha_B=1.0,
        gamma_m=100.0,
        Gamma=300.0,
        p=5.0,
        q=0.0,
        t_inj=1.5,
        R_0=2.0e15,
        norm_val=1.0e49,
        redshift=0.5,
        gamma_max=1.0e8,
        adiabatic=False,
        coord_type='t_obs',
        n_gamma=180,
    )
    ratio = np.sqrt(gamma[1] / gamma[0])
    dgamma = gamma * (ratio - 1.0 / ratio)
    mass = Ne * dgamma
    mass_frac = mass / np.sum(mass)
    lo = max(gamma[-1] / ratio, 100.0)
    hi = min(gamma[-1] * ratio, 1.0e8)
    true_frac = (lo**-4 - hi**-4) / (100.0**-4 - 1.0e8**-4)
    assert true_frac > 0.0
    assert mass_frac[-1] == pytest.approx(true_frac, rel=1e-5, abs=0.0)


def test_eatssync_full_shell_theta_pi_bound():
    """Verify default full-shell EATS enforces theta <= pi (cos(theta) >= -1) at late times."""

    E_arr = np.geomspace(0.3, 1000.0, 20)
    kw = dict(
        B0=1.0,
        alpha_B=0.5,
        gamma_m=5.0e4,
        Gamma=10.0,
        p=2.5,
        q=0.0,
        t_inj=0.012,
        R_0=1.0e12,
        norm_val=1.0e49,
        redshift=0.5,
        DL=9.0e27,
        gamma_max=1.0e8,
    )
    # here c * t_hat / ((1+z) * R_0) >> 2, so the shell back (theta = pi) is reached
    f_default = calc_eatssync_phtspec(E_arr, 1000.0, theta_j=None, **kw)
    f_pi = calc_eatssync_phtspec(E_arr, 1000.0, theta_j=np.pi, **kw)
    assert np.all(np.isfinite(f_default))
    assert np.allclose(f_default, f_pi, rtol=1e-12, atol=0.0)


def test_mixed_invalid_times_isolation_and_lightcurve():
    """Ensure non-positive times return NaN only for those epochs without poisoning valid ones."""

    E_arr = np.geomspace(10.0, 500.0, 12)
    times = np.array([20.0, -1.0, 0.0, 0.02])
    E_grid = np.broadcast_to(E_arr[None, :], (len(times), len(E_arr)))
    T_grid = np.broadcast_to(times[:, None], (len(times), len(E_arr)))

    # direct uzsync and eatssync mixed-time isolation
    for mo in (uzsync(), eatssync()):
        mixed = mo.func(E_grid, T_grid)
        assert np.all(np.isfinite(mixed[0]))
        assert np.all(np.isnan(mixed[1]))
        assert np.all(np.isnan(mixed[2]))
        assert np.all(np.isfinite(mixed[3]))
        assert np.allclose(mixed[0], mo.func(E_arr, 20.0), rtol=5e-3, atol=0.0)
        assert np.allclose(mixed[3], mo.func(E_arr, 0.02), rtol=5e-3, atol=0.0)

    # eatssync.lightcurve with distinct ME + HE responses and mixed invalid epochs
    ex_root = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'examples')
    du_me = DataUnit(
        src=os.path.join(ex_root, 'data', 'quickstart', 'me.src'),
        bkg=os.path.join(ex_root, 'data', 'quickstart', 'me.bkg'),
        rsp=os.path.join(ex_root, 'data', 'quickstart', 'me.rsp'),
        notc=[10, 35],
        stat='pgstat',
        time=0.02,
    )
    du_he = DataUnit(
        src=os.path.join(ex_root, 'data', 'quickstart', 'he.src'),
        bkg=os.path.join(ex_root, 'data', 'quickstart', 'he.bkg'),
        rsp=os.path.join(ex_root, 'data', 'quickstart', 'he.rsp'),
        notc=[30, 250],
        stat='pgstat',
        time=20.0,
    )
    mo_e = eatssync()
    resp = [du_me.rsp_ins, du_he.rsp_ins]
    epochs = [0.02, 20.0]

    lc = mo_e.lightcurve(resp, epochs, times)
    assert len(lc) == 4
    ref_20, _ = mo_e.convolve_response(du_he.rsp_ins, 20.0)
    ref_002, _ = mo_e.convolve_response(du_me.rsp_ins, 0.02)
    assert np.all(np.isfinite(lc[0])) and np.allclose(lc[0], ref_20, rtol=2e-3, atol=0.0)
    assert np.all(np.isnan(lc[1]))
    assert np.all(np.isnan(lc[2]))
    assert np.all(np.isfinite(lc[3])) and np.allclose(lc[3], ref_002, rtol=2e-3, atol=0.0)

    # edge cases: empty tarr, scalar tarr, all-invalid tarr, mismatched lists
    assert mo_e.lightcurve(resp, epochs, []) == []
    lc_scalar = mo_e.lightcurve(resp, epochs, 3.2)
    assert len(lc_scalar) == 1 and np.all(np.isfinite(lc_scalar[0]))
    lc_bad = mo_e.lightcurve(resp, epochs, [-2.0, 0.0])
    assert len(lc_bad) == 2 and all(np.all(np.isnan(row)) for row in lc_bad)
    with pytest.raises(ValueError, match='equal length'):
        mo_e.lightcurve(resp, [0.02], [1.0])


def test_smoothness_and_cutoff_accuracy():
    """Verify smoothness in t_inj/t_0/p and cutoff accuracy for narrow jets and finite gmax."""

    # 1. t_inj smoothness across old radial-split rounding boundary (no step jump)
    E_check = np.array([0.3, 0.62723448])
    times = np.array([0.02, 1.575, 20.0])
    base = dict(
        B0=30.0,
        alpha_B=1.2,
        gamma_m=5.0e4,
        Gamma=100.0,
        p=2.5,
        q=2.0,
        R_0=2.0e15,
        norm_val=1.0e49,
        redshift=0.5,
        DL=9.0e27,
        gamma_max=1.0e8,
        theta_j=0.005,
    )
    t_edge = 1.435364493941259
    f_lo = calc_eatssync_phtspec(
        E_check[None, :], times[:, None], t_inj=t_edge * (1.0 - 1e-8), **base
    )
    f_hi = calc_eatssync_phtspec(
        E_check[None, :], times[:, None], t_inj=t_edge * (1.0 + 1e-8), **base
    )
    rel_jump = np.max(np.abs(f_hi[2] / f_lo[2] - 1.0))
    assert rel_jump < 1.0e-6

    # 2. narrow-jet late-time soft-X-ray cutoff accuracy vs independent reference
    f_narrow = calc_eatssync_phtspec(E_check, 20.0, t_inj=1.5, **base)
    f_narrow_fine = calc_eatssync_phtspec(
        E_check, 20.0, t_inj=1.5, n_radius=480, n_energy=240, **base
    )
    ref_narrow = np.array([4.97657308e-3, 2.22673999e-7])
    assert np.all(np.abs(f_narrow / ref_narrow - 1.0) < 0.04)
    assert np.all(np.abs(f_narrow_fine / ref_narrow - 1.0) < 0.01)

    # 3. finite gamma_max=1e5 broadband cutoff accuracy at 20 s, 2.093 MeV (< 2%)
    E_wide = np.geomspace(0.3, 4.0e4, 257)
    f_gmax = calc_eatssync_phtspec(
        E_wide[None, :],
        times[:, None],
        B0=30.0,
        alpha_B=1.2,
        gamma_m=5.0e4,
        Gamma=100.0,
        p=5.0,
        q=0.0,
        t_inj=1.5,
        R_0=2.0e15,
        norm_val=1.0e49,
        redshift=0.5,
        DL=9.0e27,
        gamma_max=1.0e5,
    )[2]
    f_gmax_dense = calc_eatssync_phtspec(
        E_wide[None, :],
        times[:, None],
        B0=30.0,
        alpha_B=1.2,
        gamma_m=5.0e4,
        Gamma=100.0,
        p=5.0,
        q=0.0,
        t_inj=1.5,
        R_0=2.0e15,
        norm_val=1.0e49,
        redshift=0.5,
        DL=9.0e27,
        gamma_max=1.0e5,
        n_gamma=600,
        n_radius=480,
        n_energy=480,
        n_eats=192,
    )[2]
    idx_2mev = int(np.argmin(np.abs(E_wide - 2093.27)))
    assert abs(f_gmax[idx_2mev] / f_gmax_dense[idx_2mev] - 1.0) < 0.02

    # 4. smoothness across p = 1 +/- 1e-6 (no branch discontinuity)
    E_s = np.geomspace(1.0, 1000.0, 10)
    f_p0 = calc_uzsync_phtspec(E_s, 1.0, 30.0, 1.0, 1e4, 300.0, 1.0, 0.0, 1e47, 1.0, 1e28)
    f_pm = calc_uzsync_phtspec(
        E_s, 1.0, 30.0, 1.0, 1e4, 300.0, 1.0 + 0.999999e-6, 0.0, 1e47, 1.0, 1e28
    )
    f_pp = calc_uzsync_phtspec(
        E_s, 1.0, 30.0, 1.0, 1e4, 300.0, 1.0 + 1.000001e-6, 0.0, 1e47, 1.0, 1e28
    )
    assert np.max(np.abs((f_pp - f_pm) / f_p0)) < 1.0e-10


def test_eatssync_tinj_boundary_batch_invariance_and_small_theta():
    """Verify continuity across t_inj=t_max, strict batch invariance, and tiny-theta accuracy."""

    energies = np.geomspace(0.3, 4.0e4, 17)
    times = np.array([0.02, 1.575, 20.0])
    kw = dict(
        B0=30.0,
        alpha_B=2.5,
        gamma_m=5.0e4,
        Gamma=100.0,
        p=2.5,
        q=2.0,
        R_0=1.0e14,
        norm_val=1.0e49,
        redshift=0.5,
        DL=9.0e27,
        gamma_max=1.0e8,
        theta_j=0.005,
    )

    # 1. t_inj crossing t_max = 20 s: earlier epochs unchanged to 0, 20 s continuous (< 1e-8)
    f_lo = calc_eatssync_phtspec(
        energies[None, :], times[:, None], t_inj=20.0 * (1.0 - 1.0e-8), **kw
    )
    f_hi = calc_eatssync_phtspec(
        energies[None, :], times[:, None], t_inj=20.0 * (1.0 + 1.0e-8), **kw
    )
    assert np.allclose(f_lo[0], f_hi[0], rtol=1e-14, atol=0.0)
    assert np.allclose(f_lo[1], f_hi[1], rtol=1e-14, atol=0.0)
    assert abs(f_hi[2, -1] / f_lo[2, -1] - 1.0) < 1.0e-8

    # 2. strict batch invariance: appending ultra-early/invalid epochs leaves 1.575 s and 20 s exact
    ref_pair = calc_eatssync_phtspec(
        energies[None, :], np.array([1.575, 20.0])[:, None], t_inj=20.0, **kw
    )
    for extra in ([-1.0], [1.0e-12], [1.0e-8], [1.0e-4], [0.02]):
        ts = np.array([*extra, 1.575, 20.0])
        got = calc_eatssync_phtspec(energies[None, :], ts[:, None], t_inj=20.0, **kw)
        assert np.allclose(got[-2:], ref_pair, rtol=1e-13, atol=0.0)

    # 3. ultra-narrow jet theta_j = 1e-9, 1e-10 rad avoids 1 + eps cancellation
    kw_jet = dict(
        B0=30.0,
        alpha_B=1.2,
        gamma_m=5.0e4,
        Gamma=100.0,
        p=2.5,
        q=0.0,
        t_inj=1.5,
        R_0=2.0e15,
        norm_val=1.0e49,
        redshift=0.5,
        DL=9.0e27,
        gamma_max=1.0e8,
    )
    f_1e6 = calc_eatssync_phtspec(10.0, 2.0, theta_j=1.0e-6, **kw_jet)
    f_1e9 = calc_eatssync_phtspec(10.0, 2.0, theta_j=1.0e-9, **kw_jet)
    f_1e10 = calc_eatssync_phtspec(10.0, 2.0, theta_j=1.0e-10, **kw_jet)
    assert f_1e6 > 0.0 and f_1e9 > 0.0 and f_1e10 > 0.0
    assert f_1e9 / f_1e6 == pytest.approx(1.0e-6, rel=1e-4, abs=0.0)
    assert f_1e10 / f_1e6 == pytest.approx(1.0e-8, rel=1e-4, abs=0.0)

    # exact t == t_inj with ultra-narrow jet theta_j = 1e-11, 1e-12 avoids silent zero
    t_nb = 1.5 * np.array([1.0 - 1.0e-10, 1.0, 1.0 + 1.0e-10])
    for th in (1.0e-10, 1.0e-11, 1.0e-12):
        scaled = calc_eatssync_phtspec(100.0, t_nb, theta_j=th, **kw_jet) / (th * th)
        assert np.all(scaled > 0.0)
        assert scaled[1] == pytest.approx(scaled[0], rel=1e-6, abs=0.0)
        assert scaled[1] == pytest.approx(scaled[2], rel=1e-6, abs=0.0)


def test_eatssync_short_injection_curvature_tail_and_edge_continuity():
    """Verify short-flash high-latitude emission, band flux, and jet-edge continuity."""

    # 1. full-shell short injection (t_inj = 0.02 s observed at t = 100 s, B0 = 1000 G)
    es = np.array([0.3, 10.0, 100.0, 1000.0, 4.0e4])
    f_flash = calc_eatssync_phtspec(
        es,
        100.0,
        B0=1000.0,
        alpha_B=1.2,
        gamma_m=5.0e4,
        Gamma=30.0,
        p=2.5,
        q=0.0,
        t_inj=0.02,
        R_0=1.0e16,
        norm_val=1.0e49,
        redshift=0.5,
        DL=9.0e27,
        gamma_max=1.0e8,
        theta_j=None,
    )
    ref_flash = np.array(
        [4.26280681e-3, 2.19352371e-5, 6.54514535e-7, 1.43834273e-8, 5.08996908e-12]
    )
    assert f_flash == pytest.approx(ref_flash, rel=5e-3, abs=0.0)

    # 2. full-shell 10-1000 keV integrated photon & energy flux (t_inj = 0.015 s, t = 40 s)
    en_band = np.geomspace(10.0, 1000.0, 65)
    f_band = calc_eatssync_phtspec(
        en_band,
        40.0,
        B0=300.0,
        alpha_B=1.2,
        gamma_m=5.0e4,
        Gamma=100.0,
        p=2.5,
        q=0.0,
        t_inj=0.015,
        R_0=4.0e16,
        norm_val=1.0e51,
        redshift=0.5,
        DL=9.0e27,
        gamma_max=1.0e8,
        theta_j=None,
    )
    log_e = np.log(en_band)
    pht_flux = float(np.trapezoid(f_band * en_band, log_e))
    erg_flux = float(np.trapezoid(f_band * en_band * en_band * KEV_TO_ERG, log_e))
    assert pht_flux == pytest.approx(0.8106836, rel=5e-3, abs=0.0)
    assert erg_flux == pytest.approx(1.14798e-7, rel=5e-3, abs=0.0)

    # 3. smoothness and accuracy across jet-edge onset t_edge = 2(1+z)R_0 sin^2(theta_j/2)/c
    kw_edge = dict(
        B0=300.0,
        alpha_B=1.2,
        gamma_m=5.0e4,
        Gamma=100.0,
        p=2.5,
        q=0.0,
        t_inj=0.01,
        R_0=1.0e17,
        norm_val=1.0e49,
        redshift=0.5,
        DL=9.0e27,
        gamma_max=1.0e8,
        theta_j=0.005,
    )
    t_edge = 2.0 * 1.5 * 1.0e17 * (np.sin(0.0025) ** 2) / C_LIGHT
    es_edge = np.array([0.3, 8.0, 100.0, 1000.0, 4.0e4])
    f_pre = calc_eatssync_phtspec(es_edge, t_edge * (1.0 - 1.0e-8), **kw_edge)
    f_post = calc_eatssync_phtspec(es_edge, t_edge * (1.0 + 1.0e-8), **kw_edge)
    ref_edge = np.array(
        [3.24961625e-2, 2.34171346e-4, 5.01078363e-6, 1.12628508e-7, 4.13194423e-11]
    )
    assert f_pre == pytest.approx(ref_edge, rel=5e-3, abs=0.0)
    assert f_post == pytest.approx(ref_edge, rel=5e-3, abs=0.0)
    assert np.max(np.abs(f_post / f_pre - 1.0)) < 1.0e-6


def test_eatssync_narrow_jet_monotonicity_and_energy_invariance():
    """Verify strict photon-spectrum monotonicity and energy-grid invariance at fast-cooling edges."""

    base = dict(
        alpha_B=1.2,
        gamma_m=5.0e4,
        Gamma=100.0,
        p=2.5,
        q=2.0,
        t_inj=1.5,
        R_0=2.0e15,
        norm_val=1.0e49,
        redshift=0.5,
        DL=9.0e27,
        gamma_max=1.0e8,
        theta_j=0.005,
    )
    beta = np.sqrt(1.0 - 100.0**-2)
    R_stop = base['R_0'] + beta * (1.0 + beta) * 100.0**2 * C_LIGHT * base['t_inj'] / 1.5
    t_jet_end = base['t_inj'] + 2.0 * 1.5 * R_stop * (np.sin(0.0025) ** 2) / C_LIGHT

    # 1. strict monotonicity (N(E) non-increasing) across dense 0.3 keV - 40 MeV grid
    en_dense = np.geomspace(0.3, 4.0e4, 400)
    for field in (30.0, 300.0, 1000.0, 3000.0):
        spec = calc_eatssync_phtspec(en_dense, t_jet_end, B0=field, **base)
        assert np.all(np.isfinite(spec)) and np.all(spec >= 0.0)
        assert np.all(np.diff(spec) <= 0.0)

    # 2. quantitative accuracy vs direct polar-angle reference at B0 = 300 G and 3000 G
    es_300 = np.array([0.3, 8.0, 100.0, 1000.0, 4.0e4])
    f_300 = calc_eatssync_phtspec(es_300, t_jet_end, B0=300.0, **base)
    ref_300 = np.array([25.3088207, 3.49292071e-2, 1.85112245e-4, 9.55948668e-7, 4.43725701e-11])
    assert f_300 == pytest.approx(ref_300, rel=1e-2, abs=0.0)

    es_3000 = np.array([0.3, 0.62723448, 8.0, 40.0, 100.0, 1000.0, 4.0e4])
    f_3000 = calc_eatssync_phtspec(es_3000, t_jet_end, B0=3000.0, **base)
    ref_3000 = np.array(
        [
            0.267702265,
            6.11546317e-2,
            3.70306671e-4,
            1.44091761e-5,
            2.23782068e-6,
            1.85627720e-8,
            2.48688721e-12,
        ]
    )
    assert f_3000 == pytest.approx(ref_3000, rel=1e-2, abs=0.0)

    # 3. duplicating identical energies or adding another epoch with lower E_min leaves outputs exact
    f_dup = calc_eatssync_phtspec(np.tile(es_3000, 25), t_jet_end, B0=3000.0, **base)[
        : len(es_3000)
    ]
    assert np.array_equal(f_dup, f_3000)

    es_hi = es_3000[2:]
    f_hi_only = calc_eatssync_phtspec(es_hi, t_jet_end, B0=3000.0, **base)
    f_hi_with_lo = calc_eatssync_phtspec(
        np.concatenate([es_hi, np.array([0.1, 0.3])]),
        np.concatenate([np.full(len(es_hi), t_jet_end), np.array([20.0, 20.0])]),
        B0=3000.0,
        **base,
    )[: len(es_hi)]
    assert np.allclose(f_hi_with_lo, f_hi_only, rtol=1e-12, atol=0.0)


def test_missing_t_message_names_model_and_hints_only_where_t_hat_can_be_fitted():

    E_arr = np.geomspace(10.0, 1000.0, 5)
    hint = 'set time_dependent=False'

    with pytest.raises(ValueError, match=f'T is required for uzsync.*{hint}'):
        uzsync().func(E_arr)
    with pytest.raises(ValueError, match=f'T contains None; uzsync.*{hint}'):
        uzsync().func(E_arr, np.repeat(None, len(E_arr)))

    for T in (None, np.repeat(None, len(E_arr))):
        with pytest.raises(ValueError, match='eatssync') as excinfo:
            eatssync().func(E_arr, T)
        assert hint not in str(excinfo.value)


def test_eatssync_high_energy_edge_is_batch_invariant():
    from bayspec.model.local.additive.physical import eatssync

    model = eatssync()
    model.config['log_gamma_max'].val = 6.0
    energies = np.geomspace(1.024, 5096.867429694364, 500)

    narrow = model.func(energies, 0.01)
    wide = model.func(np.concatenate([energies, [2.0 * energies[-1]]]), 0.01)

    np.testing.assert_allclose(narrow, wide[:-1], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize('model_cls', [uzsync, eatssync])
def test_elecspec_rejects_gamma_min_at_or_above_gamma_max(model_cls):

    mo = model_cls()
    gamma_max = 10.0 ** mo.config['log_gamma_max'].value
    for gamma_min in (gamma_max, 10.0 * gamma_max):
        with pytest.raises(ValueError, match='gamma_min must be < gamma_max'):
            mo.elecspec(t_obs=1.0, gamma_min=gamma_min)


def test_eatssync_domain_config_and_interval_lightcurve_guards():
    """eatssync validates domains, configs, missing times, and interval lightcurves."""

    E = np.array([1.0, 10.0, 100.0, 1000.0])

    m = eatssync()
    m.params[r'log$\gamma_m$'].val = 9.0
    assert np.all(np.isnan(m.func(E, 1.0)))
    with pytest.raises(ValueError, match='gamma_m'):
        m.elecspec(t_obs=1.0)

    m = eatssync()
    m.params[r'log$\Gamma$'].val = -0.3
    assert np.all(np.isnan(m.func(E, 1.0)))
    with pytest.raises(ValueError, match='Gamma'):
        m.elecspec(t_obs=1.0)

    bad_cfgs = [
        ('adiabatic', 'false', 'bool'),
        ('redshift', 0.0, 'redshift'),
        ('n_gamma', 8, 'n_gamma'),
        ('n_quad', 2, 'n_quad'),
        ('n_radius', 10, 'n_radius'),
        ('n_eats', 6, 'n_eats'),
        ('n_energy', 2, 'n_energy'),
        ('theta_j', -0.1, 'theta_j'),
        ('theta_j', 4.0, 'theta_j'),
    ]
    for cfg_key, bad_val, pattern in bad_cfgs:
        m = eatssync()
        m.config[cfg_key].val = bad_val
        with pytest.raises(ValueError, match=pattern):
            m.func(E, 1.0)
        with pytest.raises(ValueError, match=pattern):
            m.elecspec(t_obs=1.0)

    edges = np.array([[10.0, 30.0], [30.0, 100.0], [100.0, 300.0]], dtype=float)
    rsp1 = Response(phbin=edges, chbin=edges, drm=np.eye(3, dtype=float))
    rsp2 = Response(phbin=edges, chbin=edges, drm=2.0 * np.eye(3, dtype=float))
    em = eatssync()
    tarr = np.array([1.0, 2.5, 5.0])

    lc_int = em.lightcurve([rsp1, rsp2], [(0.5, 1.5), (1.5, 4.0)], tarr)
    lc_mix = em.lightcurve([rsp1, rsp2], [1.0, (1.5, 4.0)], tarr)
    lc_ref1 = em.lightcurve([rsp1], [1.0], tarr)
    lc_ref2 = em.lightcurve([rsp2], [2.5], tarr)
    assert len(lc_int) == 3 and all(np.all(np.isfinite(arr)) for arr in lc_int)
    assert len(lc_mix) == 3 and all(np.all(np.isfinite(arr)) for arr in lc_mix)
    np.testing.assert_allclose(lc_int[0], lc_ref1[0], rtol=1e-12)
    np.testing.assert_allclose(lc_int[1], lc_ref2[1], rtol=1e-12)
    np.testing.assert_allclose(lc_int[2], lc_ref2[2], rtol=1e-12)
    for got, ref in zip(lc_mix, lc_int, strict=True):
        np.testing.assert_allclose(got, ref, rtol=1e-12)

    with pytest.raises(ValueError, match='time_list'):
        em.lightcurve([rsp1], [None], tarr)

    with pytest.raises(ValueError, match='T is required'):
        em.func(100.0)
    with pytest.raises(ValueError, match='T is required'):
        em.flux_density(100.0)
