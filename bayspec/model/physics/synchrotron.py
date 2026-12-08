"""Relativistic shell synchrotron spectra combining cooling and EATS geometry.

Assembles the microphysical emissivity kernels (:mod:`.radiation`) and
comoving electron continuity solver (:mod:`.electrons`) into observer-frame
one-zone (Uhm & Zhang 2014; Zhang et al. 2016) and spherical-shell EATS
(Yang et al. 2023; Yan et al. 2024) electron and photon spectrum calculators.
"""

import numba as nb
import numpy as np

from .electrons import (
    convert_injection_norm,
    convert_tobs_to_radius,
    cooling_shift_K,
    fill_dual_electron_cells_nb,
    solve_electron_distribution,
    validate_electron_domain,
)
from .radiation import (
    C_LIGHT,
    ERG_S_CM2_HZ_TO_MJY,
    H_PLANCK,
    KEV_TO_ERG,
    KEV_TO_HZ,
    M_ELECTRON,
    MIN_N_EATS,
    MIN_N_ENERGY,
    MIN_N_GAMMA,
    MIN_N_QUAD,
    MIN_N_RADIUS,
    Q_ELECTRON,
    SIGMA_T,
    SYNCHROTRON_COOL_CONST,
    SYNCHROTRON_NU_C_CONST,
    SYNCHROTRON_POWER_CONST,
    build_synchrotron_F_table,
    compute_comoving_power,
    eval_synchrotron_F,
    expm1_over_x,
    geom_interp_nb,
    get_gauss_legendre_unit,
    get_synchrotron_F_table,
    phtspec_to_flux_density,
)

# -- Shared shell-radius power synthesis helpers --


def _valid_grid_count(val, min_n):
    """Return True when ``val`` is a non-boolean integer ``>= min_n``."""

    return (
        not isinstance(val, (bool, np.bool_))
        and isinstance(val, (int, np.integer))
        and int(val) >= min_n
    )


@nb.njit(cache=True)
def _unique_epoch_energies_nb(E_kev, t_idx, k, cnt):
    """Return sorted unique energies and per-point inverse indices for epoch ``k``."""

    vals = np.empty(cnt, dtype=np.float64)
    pos = 0
    for i in range(E_kev.shape[0]):
        if t_idx[i] == k:
            vals[pos] = E_kev[i]
            pos += 1

    order = np.argsort(vals)
    uniq = np.empty(cnt, dtype=np.float64)
    inv = np.empty(cnt, dtype=np.int64)
    n_u = 0
    prev = -1.0
    for idx in range(cnt):
        orig = order[idx]
        v = vals[orig]
        if n_u == 0 or v != prev:
            uniq[n_u] = v
            prev = v
            n_u += 1
        inv[orig] = n_u - 1

    return uniq[:n_u], inv


@nb.njit(cache=True)
def _solve_radius_power_adaptive_nb(
    Rj,
    dR_start,
    y_post,
    B0,
    b,
    gamma_m,
    gamma_max,
    Gamma,
    p,
    q,
    R_inj0,
    r_B,
    r_start,
    dR_inj_stop,
    adiabatic,
    n_gamma,
    gl_u,
    gl_wt,
    nu_grid,
    log_x_min,
    inv_dlog_x,
    log_exp_F_tab,
):
    """Solve cooled electrons on active support at ``Rj`` and return ``P'(nu')``."""

    n_nu = nu_grid.shape[0]
    if dR_start <= 0.0 or dR_inj_stop <= 0.0:
        return np.zeros(n_nu, dtype=np.float64)

    beta = np.sqrt(1.0 - 1.0 / (Gamma * Gamma))
    eta = 1.0 if adiabatic else 0.0
    c_adi = (2.0 / 3.0) * eta
    syn_const = SYNCHROTRON_COOL_CONST / (beta * Gamma)
    alpha = 1.0 - 2.0 * b - c_adi

    # Cancellation-free log ratios for both ultra-early onset and thin post-injection layers
    log_ratio_j = np.log1p(dR_start / r_start)
    l_lo = -log_ratio_j
    l_hi = -np.log1p(y_post / (r_start + dR_inj_stop)) if y_post > 0.0 else 0.0
    Bj = B0 * ((Rj / r_B) ** (-b))
    S_j = syn_const * Bj * Bj * Rj

    # Analytic minimum and maximum Lorentz factors present at Rj
    inv_g_lo_act = np.exp(-c_adi * l_lo) / gamma_m + cooling_shift_K(l_lo, S_j, alpha)
    inv_g_hi_act = np.exp(-c_adi * l_hi) / gamma_max + cooling_shift_K(l_hi, S_j, alpha)
    g_lo_act = 1.0 / inv_g_lo_act if inv_g_lo_act > 0.0 else gamma_m
    g_hi_act = 1.0 / inv_g_hi_act if inv_g_hi_act > 0.0 else gamma_max

    if g_hi_act <= 1.0:
        return np.zeros(n_nu, dtype=np.float64)

    g_lo_edge = g_lo_act * (1.0 - 1.0e-12) if g_lo_act > 1.0 else 1.0
    if g_lo_edge < 1.0:
        g_lo_edge = 1.0
    g_hi_cap = g_hi_act if g_hi_act < gamma_max else gamma_max
    g_hi_edge = g_hi_cap * (1.0 + 1.0e-12)
    if g_hi_edge <= g_lo_edge * (1.0 + 1.0e-15):
        g_hi_edge = g_lo_edge * (1.0 + 1.0e-12)

    log_gmin = np.log(g_lo_edge)
    log_gmax = np.log(g_hi_edge)
    dlogg = (log_gmax - log_gmin) / n_gamma

    g_edge = np.empty(n_gamma + 1, dtype=np.float64)
    gamma_grid = np.empty(n_gamma, dtype=np.float64)
    dgamma = np.empty(n_gamma, dtype=np.float64)
    for j in range(n_gamma + 1):
        g_edge[j] = np.exp(log_gmin + j * dlogg)
    for j in range(n_gamma):
        gamma_grid[j] = np.exp(log_gmin + (j + 0.5) * dlogg)
        dgamma[j] = g_edge[j + 1] - g_edge[j]

    a_om = abs(1.0 - p)
    lg_tot = np.log(gamma_max / gamma_m)
    inv_norm = 1.0 / (lg_tot * expm1_over_x(-a_om * lg_tot))

    Ne = np.empty(n_gamma, dtype=np.float64)
    fill_dual_electron_cells_nb(
        g_edge,
        dgamma,
        Rj,
        l_lo,
        l_hi,
        S_j,
        gamma_m,
        gamma_max,
        p,
        q,
        R_inj0,
        r_B,
        beta,
        Gamma,
        alpha,
        eta,
        inv_norm,
        gl_u,
        gl_wt,
        Ne,
    )

    return compute_comoving_power(
        nu_grid, Bj, gamma_grid, dgamma, Ne, log_x_min, inv_dlog_x, log_exp_F_tab
    )


# -- One-zone decaying-B synchrotron (uzsync) --


@nb.njit(cache=True)
def _eval_uzsync_epochs_nb(
    E_kev,
    unique_t,
    t_idx,
    B0,
    b,
    gamma_m,
    gamma_max,
    Gamma,
    p,
    q,
    R_inj0,
    redshift,
    DL,
    r_0,
    r_start,
    adiabatic,
    n_gamma,
    n_energy,
    gl_u,
    gl_wt,
    log_x_min,
    inv_dlog_x,
    log_exp_F_tab,
):
    """Evaluate Uhm & Zhang (2014) photon flux density across unique observer epochs."""

    n_pts = E_kev.shape[0]
    n_ep = unique_t.shape[0]
    out = np.empty(n_pts, dtype=np.float64)

    flux_pref = (1.0 + redshift) * Gamma / (4.0 * np.pi * DL * DL)
    nu_prime_per_kev = KEV_TO_HZ * (1.0 + redshift) / Gamma
    pts_per_dec_e = n_energy / 3.0
    if pts_per_dec_e < 30.0:
        pts_per_dec_e = 30.0
    dlog_e_lat = np.log(10.0) / pts_per_dec_e
    inv_dlog_e_lat = 1.0 / dlog_e_lat

    for k in range(n_ep):
        tk = unique_t[k]
        if not (tk > 0.0):
            for i in range(n_pts):
                if t_idx[i] == k:
                    out[i] = np.nan
            continue

        cnt = 0
        for i in range(n_pts):
            if t_idx[i] == k:
                cnt += 1
        if cnt == 0:
            continue

        E_uniq, E_inv = _unique_epoch_energies_nb(E_kev, t_idx, k, cnt)
        n_u = E_uniq.shape[0]
        E_lo = E_uniq[0]
        E_hi = E_uniq[n_u - 1]

        beta = np.sqrt(1.0 - 1.0 / (Gamma * Gamma))
        dRk = beta * (1.0 + beta) * Gamma * Gamma * C_LIGHT * tk / (1.0 + redshift)
        Rk = r_start + dRk

        m_e_lo = int(np.floor(np.log(E_lo) * inv_dlog_e_lat))
        m_e_hi = int(np.ceil(np.log(E_hi) * inv_dlog_e_lat))
        n_ek_lat = m_e_hi - m_e_lo + 1
        if n_ek_lat < 2:
            n_ek_lat = 2

        if n_u <= n_ek_lat or E_hi <= E_lo * (1.0 + 1.0e-12):
            nu_sub = np.empty(n_u, dtype=np.float64)
            for m in range(n_u):
                nu_sub[m] = E_uniq[m] * nu_prime_per_kev

            P_sub = _solve_radius_power_adaptive_nb(
                Rk,
                dRk,
                0.0,
                B0,
                b,
                gamma_m,
                gamma_max,
                Gamma,
                p,
                q,
                R_inj0,
                r_0,
                r_start,
                1.0e300,
                adiabatic,
                n_gamma,
                gl_u,
                gl_wt,
                nu_sub,
                log_x_min,
                inv_dlog_x,
                log_exp_F_tab,
            )
            N_u = np.empty(n_u, dtype=np.float64)
            for m in range(n_u):
                N_u[m] = (flux_pref * P_sub[m]) / (H_PLANCK * E_uniq[m])

            pos = 0
            for i in range(n_pts):
                if t_idx[i] == k:
                    out[i] = N_u[E_inv[pos]]
                    pos += 1
        else:
            log_E_lo = m_e_lo * dlog_e_lat
            E_grid = np.empty(n_ek_lat, dtype=np.float64)
            nu_grid = np.empty(n_ek_lat, dtype=np.float64)
            for m in range(n_ek_lat):
                Em = np.exp(log_E_lo + m * dlog_e_lat)
                E_grid[m] = Em
                nu_grid[m] = Em * nu_prime_per_kev

            P_grid = _solve_radius_power_adaptive_nb(
                Rk,
                dRk,
                0.0,
                B0,
                b,
                gamma_m,
                gamma_max,
                Gamma,
                p,
                q,
                R_inj0,
                r_0,
                r_start,
                1.0e300,
                adiabatic,
                n_gamma,
                gl_u,
                gl_wt,
                nu_grid,
                log_x_min,
                inv_dlog_x,
                log_exp_F_tab,
            )
            N_grid = np.empty(n_ek_lat, dtype=np.float64)
            for m in range(n_ek_lat):
                N_grid[m] = (flux_pref * P_grid[m]) / (H_PLANCK * E_grid[m])

            n_last = n_ek_lat - 1
            for i in range(n_pts):
                if t_idx[i] == k:
                    pos_f = (np.log(E_kev[i]) - log_E_lo) * inv_dlog_e_lat
                    if pos_f <= 0.0:
                        out[i] = N_grid[0]
                    elif pos_f >= n_last:
                        out[i] = N_grid[n_last]
                    else:
                        idx = int(pos_f)
                        out[i] = geom_interp_nb(N_grid[idx], N_grid[idx + 1], pos_f - idx)

    return out


def calc_uzsync_electrons(
    t_obs,
    B0,
    b,
    gamma_m,
    Gamma,
    p,
    q,
    R_inj0,
    redshift=1.0,
    r_0=1.0e15,
    r_start=1.0e14,
    gamma_max=1.0e8,
    adiabatic=True,
    gamma_min=1.0,
    n_gamma=200,
    n_quad=16,
    return_below=False,
):
    r"""Compute Uhm & Zhang (2014) comoving electron spectra.

    Parameters not listed below are as in :func:`calc_uzsync_phtspec`.

    Args:
        t_obs: Observer time since the onset at ``r_start`` in s, strictly
            positive (scalar or 1-D array).
        gamma_min: Lower edge of the electron Lorentz-factor grid.
        return_below: If ``True``, also return the number of electrons cooled
            below the lowest grid edge.

    Returns:
        ``(gamma_grid, Ne_grid, R, B)``, plus ``N_below`` when
        ``return_below=True``: the Lorentz-factor grid, the comoving spectrum
        :math:`\mathrm{d}N'_e/\mathrm{d}\gamma'_e` per epoch, the radius in cm
        and the field in G. Scalar ``t_obs`` gives 1-D ``Ne_grid`` and float
        scalars.

    Raises:
        ValueError: If a parameter is out of domain or ``t_obs <= 0``.
    """

    validate_electron_domain(
        B0=float(B0),
        b=float(b),
        gamma_m=float(gamma_m),
        gamma_max=float(gamma_max),
        Gamma=float(Gamma),
        p=float(p),
        q=float(q),
        r_0=float(r_0),
        r_start=float(r_start),
        gamma_min=float(gamma_min),
        n_gamma=n_gamma,
        n_quad=n_quad,
        adiabatic=adiabatic,
        redshift=float(redshift),
    )

    t_arr = np.asarray(t_obs, dtype=np.float64)
    scalar = t_arr.ndim == 0
    if scalar:
        t_arr = t_arr[np.newaxis]

    if np.any(t_arr <= 0.0):
        raise ValueError('t_obs must be strictly positive.')

    R_targets = np.empty(t_arr.shape[0], dtype=np.float64)
    for k in range(t_arr.shape[0]):
        R_targets[k] = convert_tobs_to_radius(float(t_arr[k]), Gamma, redshift, r_start)

    gamma_grid, _, Ne_grid, N_below = solve_electron_distribution(
        R_targets,
        float(B0),
        float(b),
        float(gamma_m),
        float(gamma_max),
        float(Gamma),
        float(p),
        float(q),
        float(R_inj0),
        float(r_0),
        float(r_start),
        R_inj_stop=1.0e300,
        adiabatic=bool(adiabatic),
        gamma_min=float(gamma_min),
        n_gamma=int(n_gamma),
        n_quad=int(n_quad),
        return_below=True,
    )
    B_targets = float(B0) * (R_targets / float(r_0)) ** (-float(b))

    if scalar:
        if return_below:
            return (
                gamma_grid,
                Ne_grid[0],
                float(R_targets[0]),
                float(B_targets[0]),
                float(N_below[0]),
            )
        return gamma_grid, Ne_grid[0], float(R_targets[0]), float(B_targets[0])

    if return_below:
        return gamma_grid, Ne_grid, R_targets, B_targets, N_below

    return gamma_grid, Ne_grid, R_targets, B_targets


def calc_uzsync_phtspec(
    E,
    t_obs,
    B0,
    b,
    gamma_m,
    Gamma,
    p,
    q,
    R_inj0,
    redshift,
    DL,
    r_0=1.0e15,
    r_start=1.0e14,
    gamma_max=1.0e8,
    adiabatic=True,
    n_gamma=200,
    n_quad=16,
    n_energy=120,
):
    r"""Compute the Uhm & Zhang (2014) photon spectrum :math:`N(E, t_{\rm obs})`.

    The observed flux density is ``F_nu = (1+z) Gamma P'(nu') / (4 pi DL^2)``
    with ``nu' = (1+z) nu / Gamma``, where ``P'`` is the comoving power per unit
    frequency of the whole shell. The shell radius is
    ``R = r_start + beta (1+beta) Gamma^2 c t_obs / (1+z)``, the field is
    ``B = B0 (R/r_0)^(-b)`` and electrons are injected at the comoving rate
    ``R_inj0 (R/r_0)^q`` from ``r_start`` onward.

    Args:
        E: Observer-frame photon energy in keV (scalar or array).
        t_obs: Observer time since the onset at ``r_start`` in s, broadcast
            against ``E``. Entries ``<= 0`` give NaN.
        B0: Comoving magnetic field at ``r_0`` in G.
        b: Field decay index.
        gamma_m: Minimum injected electron Lorentz factor.
        Gamma: Bulk Lorentz factor of the shell.
        p: Injected electron spectral index.
        q: Injection-rate index.
        R_inj0: Comoving injection rate at ``r_0`` in s^-1.
        redshift: Source redshift ``z``.
        DL: Luminosity distance in cm.
        r_0: Reference radius of ``B0`` and ``R_inj0`` in cm.
        r_start: Radius where injection starts in cm.
        gamma_max: Maximum injected electron Lorentz factor.
        adiabatic: Include adiabatic cooling if ``True``.
        n_gamma: Number of electron Lorentz-factor cells.
        n_quad: Number of Gauss-Legendre nodes in the injection integrals.
        n_energy: Energy lattice density in points per three decades (at least
            30 per decade).

    Returns:
        Photon flux density in ph cm^-2 s^-1 keV^-1, shaped like the broadcast
        of ``E`` and ``t_obs`` (a float for scalar inputs). Invalid parameters
        give NaN instead of raising.
    """

    E_arr = np.asarray(E, dtype=np.float64)
    t_arr = np.asarray(t_obs, dtype=np.float64)
    scalar = E_arr.ndim == 0 and t_arr.ndim == 0

    E_b, t_b = np.broadcast_arrays(E_arr, t_arr)
    orig_shape = E_b.shape
    E_flat = np.ascontiguousarray(E_b.ravel(), dtype=np.float64)
    t_flat = np.ascontiguousarray(t_b.ravel(), dtype=np.float64)

    if E_flat.size == 0:
        return np.empty(orig_shape, dtype=np.float64)

    if (
        not (
            np.isfinite(redshift)
            and np.isfinite(DL)
            and np.isfinite(r_0)
            and np.isfinite(r_start)
            and np.isfinite(B0)
            and np.isfinite(b)
            and np.isfinite(gamma_m)
            and np.isfinite(gamma_max)
            and np.isfinite(Gamma)
            and np.isfinite(p)
            and np.isfinite(q)
            and np.isfinite(R_inj0)
        )
        or not (redshift > 0.0 and DL > 0.0 and r_0 > 0.0 and r_start > 0.0)
        or not (B0 > 0.0 and Gamma > 1.0 and R_inj0 > 0.0)
        or not (1.0 <= gamma_m < gamma_max)
        or not isinstance(adiabatic, (bool, np.bool_))
        or not (
            _valid_grid_count(n_gamma, MIN_N_GAMMA)
            and _valid_grid_count(n_quad, MIN_N_QUAD)
            and _valid_grid_count(n_energy, MIN_N_ENERGY)
        )
    ):
        return np.nan if scalar else np.full(orig_shape, np.nan, dtype=np.float64)

    valid = np.isfinite(E_flat) & (E_flat > 0.0) & np.isfinite(t_flat) & (t_flat > 0.0)
    if not np.any(valid):
        return np.nan if scalar else np.full(orig_shape, np.nan, dtype=np.float64)

    gl_u, gl_wt = get_gauss_legendre_unit(n_quad)
    log_x_min, inv_dlog_x, log_exp_F_tab = get_synchrotron_F_table()

    if np.all(valid):
        unique_t, t_idx = np.unique(t_flat, return_inverse=True)
        out = _eval_uzsync_epochs_nb(
            E_flat,
            np.ascontiguousarray(unique_t, dtype=np.float64),
            np.ascontiguousarray(t_idx, dtype=np.int64),
            float(B0),
            float(b),
            float(gamma_m),
            float(gamma_max),
            float(Gamma),
            float(p),
            float(q),
            float(R_inj0),
            float(redshift),
            float(DL),
            float(r_0),
            float(r_start),
            bool(adiabatic),
            int(n_gamma),
            int(n_energy),
            gl_u,
            gl_wt,
            log_x_min,
            inv_dlog_x,
            log_exp_F_tab,
        )
    else:
        E_val = np.ascontiguousarray(E_flat[valid], dtype=np.float64)
        t_val = np.ascontiguousarray(t_flat[valid], dtype=np.float64)
        unique_t, t_idx = np.unique(t_val, return_inverse=True)
        out = np.full(E_flat.shape[0], np.nan, dtype=np.float64)
        out[valid] = _eval_uzsync_epochs_nb(
            E_val,
            np.ascontiguousarray(unique_t, dtype=np.float64),
            np.ascontiguousarray(t_idx, dtype=np.int64),
            float(B0),
            float(b),
            float(gamma_m),
            float(gamma_max),
            float(Gamma),
            float(p),
            float(q),
            float(R_inj0),
            float(redshift),
            float(DL),
            float(r_0),
            float(r_start),
            bool(adiabatic),
            int(n_gamma),
            int(n_energy),
            gl_u,
            gl_wt,
            log_x_min,
            inv_dlog_x,
            log_exp_F_tab,
        )

    if scalar:
        return float(out[0])

    return out.reshape(orig_shape)


def calc_uzsync_flux_density(
    E,
    t_obs,
    B0,
    b,
    gamma_m,
    Gamma,
    p,
    q,
    R_inj0,
    redshift,
    DL,
    r_0=1.0e15,
    r_start=1.0e14,
    gamma_max=1.0e8,
    adiabatic=True,
    n_gamma=200,
    n_quad=16,
    n_energy=120,
    unit='mJy',
):
    r"""Compute Uhm & Zhang (2014) synchrotron flux density :math:`F_\nu`.

    Parameters not listed below are as in :func:`calc_uzsync_phtspec`.

    Args:
        unit: Output unit, ``'mJy'`` or ``'cgs'`` (erg cm^-2 s^-1 Hz^-1).

    Returns:
        Flux density ``F_nu = (1+z) Gamma P'(nu') / (4 pi DL^2)`` in ``unit``,
        shaped like the broadcast of ``E`` and ``t_obs``.

    Raises:
        ValueError: If ``unit`` is neither ``'mJy'`` nor ``'cgs'``.
    """

    if unit not in ('mJy', 'cgs'):
        raise ValueError("unit must be 'mJy' or 'cgs'.")

    phtspec = calc_uzsync_phtspec(
        E,
        t_obs,
        B0,
        b,
        gamma_m,
        Gamma,
        p,
        q,
        R_inj0,
        redshift,
        DL,
        r_0=r_0,
        r_start=r_start,
        gamma_max=gamma_max,
        adiabatic=adiabatic,
        n_gamma=n_gamma,
        n_quad=n_quad,
        n_energy=n_energy,
    )
    return phtspec_to_flux_density(E, phtspec, unit=unit)


# -- Spherical-shell EATS lattice and quadrature building blocks (eatssync) --


@nb.njit(cache=True)
def _find_nearest_sorted(arr, target):
    """Search ascending ``arr`` via binary search for the index closest to ``target``."""

    lo = 0
    hi = arr.shape[0] - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid

    if lo > 0 and abs(arr[lo - 1] - target) < abs(arr[lo] - target):
        return lo - 1

    return lo


@nb.njit(cache=True)
def _merge_int_intervals_nb(lo_arr, hi_arr, mask_arr):
    """Return sorted, merged non-overlapping integer intervals where ``mask_arr != 0``."""

    n = mask_arr.shape[0]
    n_val = 0
    for k in range(n):
        if mask_arr[k] != 0:
            n_val += 1

    if n_val == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    seg_lo = np.empty(n_val, dtype=np.int64)
    seg_hi = np.empty(n_val, dtype=np.int64)
    pos = 0
    for k in range(n):
        if mask_arr[k] != 0:
            seg_lo[pos] = lo_arr[k]
            seg_hi[pos] = hi_arr[k]
            pos += 1

    for i in range(1, n_val):
        key_lo = seg_lo[i]
        key_hi = seg_hi[i]
        j = i - 1
        while j >= 0 and seg_lo[j] > key_lo:
            seg_lo[j + 1] = seg_lo[j]
            seg_hi[j + 1] = seg_hi[j]
            j -= 1
        seg_lo[j + 1] = key_lo
        seg_hi[j + 1] = key_hi

    m_lo = np.empty(n_val, dtype=np.int64)
    m_hi = np.empty(n_val, dtype=np.int64)
    n_seg = 0
    cur_lo = seg_lo[0]
    cur_hi = seg_hi[0]
    for i in range(1, n_val):
        if seg_lo[i] <= cur_hi + 1:
            if seg_hi[i] > cur_hi:
                cur_hi = seg_hi[i]
        else:
            m_lo[n_seg] = cur_lo
            m_hi[n_seg] = cur_hi
            n_seg += 1
            cur_lo = seg_lo[i]
            cur_hi = seg_hi[i]
    m_lo[n_seg] = cur_lo
    m_hi[n_seg] = cur_hi
    n_seg += 1

    return m_lo[:n_seg], m_hi[:n_seg]


@nb.njit(cache=True)
def _scan_eatssync_epoch_bounds_nb(
    unique_t,
    R_0,
    dR_inj,
    dr_per_s,
    delta_th,
    dlog_dR,
    y_cool_floor,
    y_merge,
    log_y_anchor,
    dlog_y,
):
    """Map observer epochs to EATS radial spans and lattice index intervals."""

    n_ep = unique_t.shape[0]
    dR_max_ep = np.empty(n_ep, dtype=np.float64)
    dR_min_ep = np.empty(n_ep, dtype=np.float64)
    R_max_ep = np.empty(n_ep, dtype=np.float64)
    dl_ep = np.empty(n_ep, dtype=np.float64)
    theta_lim_ep = np.zeros(n_ep, dtype=np.uint8)
    valid_ep = np.zeros(n_ep, dtype=np.uint8)
    lo_ep = np.zeros(n_ep, dtype=np.int64)
    hi_ep = np.zeros(n_ep, dtype=np.int64)
    c_lo_ep = np.zeros(n_ep, dtype=np.int64)
    c_hi_ep = np.zeros(n_ep, dtype=np.int64)
    has_cool_ep = np.zeros(n_ep, dtype=np.uint8)
    n_valid_ep = 0
    need_inj_knot = False

    log_R0 = np.log(R_0)
    c_max_merge = (
        int(np.floor((np.log(y_merge) - log_y_anchor) / dlog_y)) if y_merge > y_cool_floor else -1
    )

    max_ratio = 1.0
    for k in range(n_ep):
        tk = unique_t[k]
        if not (tk > 0.0):
            dR_max_ep[k] = 0.0
            dR_min_ep[k] = 0.0
            R_max_ep[k] = R_0
            dl_ep[k] = 0.0
            continue

        valid_ep[k] = 1
        n_valid_ep += 1
        dRk = dr_per_s * tk
        Rm = R_0 + dRk
        dR_max_ep[k] = dRk
        R_max_ep[k] = Rm

        # Ensure the radial lattice always resolves active injection [R_0, R_inj_stop]
        # even for short flashes (dR_inj << R_0, dRk) and transitions smoothly across t_edge.
        ref_scale = R_0
        if dRk < ref_scale:
            ref_scale = dRk
        if dR_inj < ref_scale:
            ref_scale = dR_inj
        dR_floor = 1.0e-3 * ref_scale

        if dRk > R_0 * delta_th:
            theta_lim_ep[k] = 1
            dl_ep[k] = np.log1p(delta_th)
            dR_min_k = (dRk - R_0 * delta_th) / (1.0 + delta_th)
            dR_min_ep[k] = dR_min_k
            rat = 1.0 + delta_th
            dR_need_lo = dR_min_k if dR_min_k > dR_floor else dR_floor
        else:
            theta_lim_ep[k] = 0
            dl_ep[k] = np.log1p(dRk / R_0)
            dR_min_ep[k] = 0.0
            rat = 1.0 + dRk / R_0
            dR_need_lo = dR_floor

        if rat > max_ratio:
            max_ratio = rat

        hi_k = int(np.ceil((np.log(dRk) - log_R0) / dlog_dR))
        lo_k = int(np.floor((np.log(dR_need_lo) - log_R0) / dlog_dR))
        if hi_k <= lo_k:
            hi_k = lo_k + 1
        lo_ep[k] = lo_k
        hi_ep[k] = hi_k

        # Post-injection cooling sub-lattice on (dR_inj, dR_inj + y_merge]
        y_b_k = dRk - dR_inj
        if y_b_k > 0.0:
            y_a_k = (dR_min_ep[k] - dR_inj) if dR_min_ep[k] > dR_inj else 0.0
            if y_a_k <= y_cool_floor:
                need_inj_knot = True
            if c_max_merge >= 0 and y_a_k < y_merge:
                y_need_lo = y_a_k if y_a_k > y_cool_floor else y_cool_floor
                c_lo_k = int(np.floor((np.log(y_need_lo) - log_y_anchor) / dlog_y))
                if c_lo_k < 0:
                    c_lo_k = 0
                if y_b_k >= y_merge:
                    c_hi_k = c_max_merge
                elif y_b_k <= y_cool_floor:
                    c_hi_k = 0
                else:
                    c_hi_k = int(np.ceil((np.log(y_b_k) - log_y_anchor) / dlog_y))
                    if c_hi_k > c_max_merge:
                        c_hi_k = c_max_merge
                if c_hi_k >= c_lo_k:
                    has_cool_ep[k] = 1
                    c_lo_ep[k] = c_lo_k
                    c_hi_ep[k] = c_hi_k

    return (
        dR_min_ep,
        dR_max_ep,
        R_max_ep,
        dl_ep,
        theta_lim_ep,
        valid_ep,
        lo_ep,
        hi_ep,
        c_lo_ep,
        c_hi_ep,
        has_cool_ep,
        n_valid_ep,
        need_inj_knot,
        max_ratio,
    )


@nb.njit(cache=True)
def _build_comoving_nu_grid_nb(E_kev, t_idx, valid_ep, nu_base, max_ratio, n_energy):
    """Build batch-invariant anchored comoving frequency lattice across valid points."""

    n_pts = E_kev.shape[0]
    E_min_all = 1.0e300
    E_max_all = 0.0
    for i in range(n_pts):
        if valid_ep[t_idx[i]] == 0:
            continue
        Ei = E_kev[i]
        if Ei < E_min_all:
            E_min_all = Ei
        if Ei > E_max_all:
            E_max_all = Ei

    # Universally anchored fixed-density comoving frequency lattice: adding other epochs
    # or changing the batch energy bandpass never shifts any node of nu_grid.
    nu_p_min = nu_base * E_min_all * 0.99
    nu_p_max = nu_base * E_max_all * max_ratio * 1.01
    pts_per_dec_nu = 0.25 * n_energy
    if pts_per_dec_nu < 30.0:
        pts_per_dec_nu = 30.0
    dlog_nu = np.log(10.0) / pts_per_dec_nu
    inv_dlog_nu = 1.0 / dlog_nu
    m_nu_lo = int(np.floor(np.log(nu_p_min) * inv_dlog_nu))
    m_nu_hi = int(np.ceil(np.log(nu_p_max) * inv_dlog_nu))
    n_nu = m_nu_hi - m_nu_lo + 1
    if n_nu < 16:
        n_nu = 16
    log_nu_min = m_nu_lo * dlog_nu
    nu_grid = np.empty(n_nu, dtype=np.float64)
    for m in range(n_nu):
        nu_grid[m] = np.exp(log_nu_min + m * dlog_nu)

    return nu_grid, log_nu_min, inv_dlog_nu


@nb.njit(cache=True)
def _build_eatssync_lattice_grid(
    R_0,
    dR_inj,
    lo_ep,
    hi_ep,
    valid_ep,
    dlog_dR,
    c_lo_ep,
    c_hi_ep,
    has_cool_ep,
    log_y_anchor,
    dlog_y,
    need_inj_knot,
):
    """Build batch-invariant anchored log-``dR`` and post-injection lattices.

    Regular nodes lie at ``ln(dR) = ln(R_0) + m * dlog_dR`` across merged
    per-epoch intervals ``[lo_ep[k], hi_ep[k]]``. Post-injection cooling nodes
    lie at ``y = R - R_inj_stop = exp(log_y_anchor + m * dlog_y)`` across
    merged intervals ``[c_lo_ep[k], c_hi_ep[k]]``. Both lattices are anchored
    strictly to physical model parameters so adding unrelated epochs never
    shifts any existing node.
    """

    m_lo, m_hi = _merge_int_intervals_nb(lo_ep, hi_ep, valid_ep)
    cm_lo, cm_hi = _merge_int_intervals_nb(c_lo_ep, c_hi_ep, has_cool_ep)

    n_seg = m_lo.shape[0]
    n_cseg = cm_lo.shape[0]
    log_R0 = np.log(R_0)
    log_dR_inj = np.log(dR_inj)
    R_inj_stop = R_0 + dR_inj
    tol = 1.0e-12 * dlog_dR

    # Collect regular nodes split cleanly around dR_inj
    n_reg_tot = 0
    for s in range(n_seg):
        n_reg_tot += m_hi[s] - m_lo[s] + 1

    reg_left_ld = np.empty(n_reg_tot, dtype=np.float64)
    reg_right_y = np.empty(n_reg_tot, dtype=np.float64)
    n_left = 0
    n_right_reg = 0
    has_inj = need_inj_knot

    for s in range(n_seg):
        lo_val = log_R0 + m_lo[s] * dlog_dR
        hi_val = log_R0 + m_hi[s] * dlog_dR
        if log_dR_inj > lo_val + tol and log_dR_inj < hi_val - tol:
            has_inj = True
        for m in range(m_lo[s], m_hi[s] + 1):
            ld = log_R0 + m * dlog_dR
            if ld < log_dR_inj - tol:
                reg_left_ld[n_left] = ld
                n_left += 1
            elif ld > log_dR_inj + tol:
                reg_right_y[n_right_reg] = dR_inj * np.expm1(ld - log_dR_inj)
                n_right_reg += 1
            else:
                has_inj = True

    n_cool_tot = 0
    for s in range(n_cseg):
        n_cool_tot += cm_hi[s] - cm_lo[s] + 1

    cool_y = np.empty(n_cool_tot, dtype=np.float64)
    pos = 0
    for s in range(n_cseg):
        for m in range(cm_lo[s], cm_hi[s] + 1):
            cool_y[pos] = np.exp(log_y_anchor + m * dlog_y)
            pos += 1

    max_n = n_left + (1 if has_inj else 0) + n_right_reg + n_cool_tot
    dR_grid = np.empty(max_n, dtype=np.float64)
    log_dR_grid = np.empty(max_n, dtype=np.float64)
    R_grid = np.empty(max_n, dtype=np.float64)
    y_post_grid = np.empty(max_n, dtype=np.float64)

    idx = 0
    for i in range(n_left):
        ld = reg_left_ld[i]
        dRv = np.exp(ld)
        log_dR_grid[idx] = ld
        dR_grid[idx] = dRv
        R_grid[idx] = R_0 + dRv
        y_post_grid[idx] = 0.0
        idx += 1

    if has_inj:
        log_dR_grid[idx] = log_dR_inj
        dR_grid[idx] = dR_inj
        R_grid[idx] = R_inj_stop
        y_post_grid[idx] = 0.0
        idx += 1

    # Sorted merge of positive post-injection offsets y = R - R_inj_stop
    ia = 0
    ib = 0
    last_y = 0.0
    while ia < n_right_reg or ib < n_cool_tot:
        if ia < n_right_reg and (ib >= n_cool_tot or reg_right_y[ia] <= cool_y[ib]):
            yv = reg_right_y[ia]
            ia += 1
        else:
            yv = cool_y[ib]
            ib += 1

        if yv <= 0.0:
            continue
        if last_y > 0.0 and abs(yv - last_y) <= 1.0e-11 * yv:
            continue
        last_y = yv
        y_post_grid[idx] = yv
        dR_grid[idx] = dR_inj + yv
        log_dR_grid[idx] = log_dR_inj + np.log1p(yv / dR_inj)
        R_grid[idx] = R_inj_stop + yv
        idx += 1

    R_grid = R_grid[:idx]
    dR_grid = dR_grid[:idx]
    log_dR_grid = log_dR_grid[:idx]
    y_post_grid = y_post_grid[:idx]

    n_ep = valid_ep.shape[0]
    start_idx_ep = np.zeros(n_ep, dtype=np.int64)
    end_idx_ep = np.zeros(n_ep, dtype=np.int64)
    for k in range(n_ep):
        if valid_ep[k] != 0:
            start_idx_ep[k] = _find_nearest_sorted(log_dR_grid, log_R0 + lo_ep[k] * dlog_dR)
            end_idx_ep[k] = _find_nearest_sorted(log_dR_grid, log_R0 + hi_ep[k] * dlog_dR)

    return R_grid, dR_grid, log_dR_grid, y_post_grid, start_idx_ep, end_idx_ep


@nb.njit(cache=True)
def _build_eats_epoch_quad_nb(
    dRk,
    dR_lo_k,
    R_hi_k,
    dl_tot,
    span_dR,
    has_pre,
    has_post,
    R_inj_stop,
    dR_inj,
    delta_0,
    nu_base,
    eats_u,
    eats_wt,
    sub_u,
    sub_wt,
):
    """Build cancellation-free EATS quadrature nodes and weights for one epoch."""

    n_e_gl = eats_u.shape[0]
    n_sub_gl = sub_u.shape[0]

    # Active injection [R_min, min(R_max, R_inj_stop)] is sampled in ln(R);
    # post-injection [max(R_min, R_inj_stop), R_max] is sampled in w = ln(y + delta_0).
    if has_post:
        y_a = (dR_lo_k - dR_inj) if dR_lo_k > dR_inj else 0.0
        y_b = dRk - dR_inj
        dy_post = (y_b - y_a) if has_pre else span_dR
        dw = np.log1p(dy_post / (y_a + delta_0))
        if dw <= 5.0:
            n_post_sub = 1
            n_post_gl = n_e_gl
        else:
            n_post_sub = int(np.ceil(dw / 4.0))
            n_post_gl = n_sub_gl
        n_post_q = n_post_sub * n_post_gl
    else:
        y_a = 0.0
        y_b = 0.0
        dw = 0.0
        n_post_sub = 0
        n_post_gl = 0
        n_post_q = 0

    n_pre_q = n_e_gl if has_pre else 0
    n_tot_q = n_pre_q + n_post_q
    dR_q = np.empty(n_tot_q, dtype=np.float64)
    y_q = np.empty(n_tot_q, dtype=np.float64)
    W_q = np.empty(n_tot_q, dtype=np.float64)
    nu_fac_q = np.empty(n_tot_q, dtype=np.float64)

    q_pos = 0
    if has_pre:
        if has_post:
            dl2 = np.log1p((dRk - dR_inj) / R_inj_stop)
            dl1 = dl_tot - dl2
            for qi in range(n_e_gl):
                s1 = -dl1 * (1.0 - eats_u[qi])
                rq1 = R_inj_stop * np.exp(s1)
                dR_q[q_pos] = dR_inj + R_inj_stop * np.expm1(s1)
                y_q[q_pos] = 0.0
                W_q[q_pos] = dl1 * eats_wt[qi] * rq1 * rq1
                nu_fac_q[q_pos] = nu_base * np.exp(dl2 - s1)
                q_pos += 1
        else:
            for qi in range(n_e_gl):
                s = -dl_tot * (1.0 - eats_u[qi])
                rq = R_hi_k * np.exp(s)
                dR_q[q_pos] = dRk + R_hi_k * np.expm1(s)
                y_q[q_pos] = 0.0
                W_q[q_pos] = dl_tot * eats_wt[qi] * rq * rq
                nu_fac_q[q_pos] = nu_base * np.exp(-s)
                q_pos += 1

    if has_post:
        dw_sub = dw / n_post_sub
        u_arr = eats_u if n_post_sub == 1 else sub_u
        w_arr = eats_wt if n_post_sub == 1 else sub_wt
        for pi in range(n_post_sub):
            w_off = pi * dw_sub
            for qi in range(n_post_gl):
                sw = w_off + dw_sub * u_arr[qi]
                yq = y_a + (y_a + delta_0) * np.expm1(sw)
                rq = R_inj_stop + yq
                dR_q[q_pos] = dR_inj + yq
                y_q[q_pos] = yq
                W_q[q_pos] = dw_sub * w_arr[qi] * rq * (yq + delta_0)
                nu_fac_q[q_pos] = nu_base * (1.0 + (y_b - yq) / rq)
                q_pos += 1

    return dR_q, y_q, W_q, nu_fac_q


@nb.njit(cache=True)
def _integrate_eats_epoch_spectrum_nb(
    E_eval,
    pref_k,
    dR_q,
    y_q,
    W_q,
    nu_fac_q,
    P_tab,
    dR_grid,
    log_dR_grid,
    y_post_grid,
    s_idx,
    e_idx,
    log_nu_min,
    inv_dlog_nu,
):
    """Bracket radial nodes and integrate 2D log-interpolated ``P'(nu', R)``."""

    n_tot_q = dR_q.shape[0]
    n_ek = E_eval.shape[0]
    n_nu_last = P_tab.shape[1] - 1

    r_idx_q = np.empty(n_tot_q, dtype=np.int64)
    r_frac_q = np.empty(n_tot_q, dtype=np.float64)
    dR_first_k = dR_grid[s_idx]
    cur = s_idx
    for qi in range(n_tot_q):
        yq = y_q[qi]
        if yq <= 0.0:
            dRq = dR_q[qi]
            if dRq <= dR_first_k:
                r_idx_q[qi] = -1 - s_idx
                r_frac_q[qi] = (dRq / dR_first_k) if dRq > 0.0 else 0.0
            else:
                ldq = np.log(dRq)
                while cur < e_idx - 1 and log_dR_grid[cur + 1] < ldq:
                    cur += 1
                r_idx_q[qi] = cur
                denom = log_dR_grid[cur + 1] - log_dR_grid[cur]
                f = (ldq - log_dR_grid[cur]) / denom if denom > 0.0 else 0.0
                if f < 0.0:
                    f = 0.0
                elif f > 1.0:
                    f = 1.0
                r_frac_q[qi] = f
        else:
            while cur < e_idx - 1 and y_post_grid[cur + 1] < yq:
                cur += 1
            r_idx_q[qi] = cur
            y0 = y_post_grid[cur]
            y1 = y_post_grid[cur + 1]
            if y0 > 0.0 and y1 > y0:
                f = np.log(yq / y0) / np.log(y1 / y0)
            elif y1 > 0.0:
                f = yq / y1
            else:
                f = 0.0
            if f < 0.0:
                f = 0.0
            elif f > 1.0:
                f = 1.0
            r_frac_q[qi] = f

    N_eval = np.empty(n_ek, dtype=np.float64)
    for m in range(n_ek):
        Em = E_eval[m]
        acc = 0.0
        for qi in range(n_tot_q):
            nu_p = Em * nu_fac_q[qi]
            pos_nu = (np.log(nu_p) - log_nu_min) * inv_dlog_nu
            if pos_nu <= 0.0:
                j_nu = 0
                f_nu = 0.0
            elif pos_nu >= n_nu_last:
                j_nu = n_nu_last - 1
                f_nu = 1.0
            else:
                j_nu = int(pos_nu)
                f_nu = pos_nu - j_nu

            ri = r_idx_q[qi]
            fr = r_frac_q[qi]

            if ri < 0:
                j0 = -1 - ri
                p1 = geom_interp_nb(P_tab[j0, j_nu], P_tab[j0, j_nu + 1], f_nu)
                p_val = fr * p1
            else:
                p0 = geom_interp_nb(P_tab[ri, j_nu], P_tab[ri, j_nu + 1], f_nu)
                p1 = geom_interp_nb(P_tab[ri + 1, j_nu], P_tab[ri + 1, j_nu + 1], f_nu)
                p_val = geom_interp_nb(p0, p1, fr)

            acc += W_q[qi] * p_val

        F_nu = pref_k * acc
        N_eval[m] = F_nu / (H_PLANCK * Em)

    return N_eval


@nb.njit(cache=True)
def _eval_eatssync_epochs_nb(
    E_kev,
    unique_t,
    t_idx,
    B0,
    alpha_B,
    gamma_m,
    gamma_max,
    Gamma,
    p,
    q,
    t_inj,
    R_0,
    R_inj0,
    redshift,
    DL,
    theta_j,
    adiabatic,
    n_gamma,
    n_radius,
    n_energy,
    gl_u,
    gl_wt,
    eats_u,
    eats_wt,
    sub_u,
    sub_wt,
    log_x_min,
    inv_dlog_x,
    log_exp_F_tab,
):
    """Evaluate spherical-shell EATS photon spectra across unique epochs."""

    n_pts = E_kev.shape[0]
    n_ep = unique_t.shape[0]
    out = np.empty(n_pts, dtype=np.float64)

    beta = np.sqrt(1.0 - 1.0 / (Gamma * Gamma))
    dr_per_s = beta * (1.0 + beta) * Gamma * Gamma * C_LIGHT / (1.0 + redshift)
    dR_inj = dr_per_s * t_inj
    R_inj_stop = R_0 + dR_inj

    # Physical post-injection cooling scale at R_inj_stop (depends only on model parameters)
    B_stop = B0 * ((R_0 / R_inj_stop) ** alpha_B)
    k_cool_stop = (SYNCHROTRON_COOL_CONST / (beta * Gamma)) * B_stop * B_stop
    dc_max = (1.0 / (k_cool_stop * gamma_max)) if k_cool_stop > 0.0 else 1.0e300
    y_cool_floor = 0.1 * dc_max
    if y_cool_floor < 1.0e-14 * R_inj_stop:
        y_cool_floor = 1.0e-14 * R_inj_stop
    delta_0 = 0.2 * dc_max
    if delta_0 < 1.0e-14 * R_inj_stop:
        delta_0 = 1.0e-14 * R_inj_stop
    y_merge = 0.5 * dR_inj
    log_y_anchor = np.log(y_cool_floor)

    # Full-shell default enforces theta <= pi (cos(theta) >= -1) via theta_eff = pi.
    # Keep delta_th = (theta_denom - 1) explicit so tiny theta_j avoids 1 + eps cancellation.
    theta_eff = theta_j if theta_j > 0.0 else np.pi
    sin_half = np.sin(0.5 * theta_eff)
    delta_th = 2.0 * beta * Gamma * Gamma * (1.0 + beta) * sin_half * sin_half

    pts_per_dec_r = n_radius / 3.0
    if pts_per_dec_r < 8.0:
        pts_per_dec_r = 8.0
    dlog_dR = np.log(10.0) / pts_per_dec_r

    pts_per_dec_y = n_radius / 6.0
    if pts_per_dec_y < 8.0:
        pts_per_dec_y = 8.0
    dlog_y = np.log(10.0) / pts_per_dec_y

    # 1. Scan radial bounds and lattice intervals across observer epochs
    (
        dR_min_ep,
        dR_max_ep,
        R_max_ep,
        dl_ep,
        theta_lim_ep,
        valid_ep,
        lo_ep,
        hi_ep,
        c_lo_ep,
        c_hi_ep,
        has_cool_ep,
        n_valid_ep,
        need_inj_knot,
        max_ratio,
    ) = _scan_eatssync_epoch_bounds_nb(
        unique_t,
        R_0,
        dR_inj,
        dr_per_s,
        delta_th,
        dlog_dR,
        y_cool_floor,
        y_merge,
        log_y_anchor,
        dlog_y,
    )
    if n_valid_ep == 0:
        for i in range(n_pts):
            out[i] = np.nan
        return out

    # 2. Build anchored comoving frequency grid and radial lattice, then tabulate P'(nu', R_i)
    nu_base = KEV_TO_HZ * (1.0 + redshift) / (Gamma * (1.0 + beta))
    nu_grid, log_nu_min, inv_dlog_nu = _build_comoving_nu_grid_nb(
        E_kev, t_idx, valid_ep, nu_base, max_ratio, n_energy
    )
    n_nu = nu_grid.shape[0]

    R_grid, dR_grid, log_dR_grid, y_post_grid, start_idx_ep, end_idx_ep = (
        _build_eatssync_lattice_grid(
            R_0,
            dR_inj,
            lo_ep,
            hi_ep,
            valid_ep,
            dlog_dR,
            c_lo_ep,
            c_hi_ep,
            has_cool_ep,
            log_y_anchor,
            dlog_y,
            need_inj_knot,
        )
    )
    n_rad = R_grid.shape[0]
    P_tab = np.zeros((n_rad, n_nu), dtype=np.float64)
    for i in range(n_rad):
        P_tab[i] = _solve_radius_power_adaptive_nb(
            R_grid[i],
            dR_grid[i],
            y_post_grid[i],
            B0,
            alpha_B,
            gamma_m,
            gamma_max,
            Gamma,
            p,
            q,
            R_inj0,
            R_0,
            R_0,
            dR_inj,
            adiabatic,
            n_gamma,
            gl_u,
            gl_wt,
            nu_grid,
            log_x_min,
            inv_dlog_x,
            log_exp_F_tab,
        )

    # 3. Integrate EATS over [R_min, R_max] for each unique observer epoch
    eats_pref_base = (
        (1.0 + redshift) * Gamma * (1.0 + beta) * (1.0 + beta) / (8.0 * np.pi * beta * DL * DL)
    )
    pts_per_dec_e = n_energy / 3.0
    if pts_per_dec_e < 30.0:
        pts_per_dec_e = 30.0
    dlog_e_lat = np.log(10.0) / pts_per_dec_e
    inv_dlog_e_lat = 1.0 / dlog_e_lat

    for k in range(n_ep):
        if valid_ep[k] == 0:
            for i in range(n_pts):
                if t_idx[i] == k:
                    out[i] = np.nan
            continue

        cnt = 0
        for i in range(n_pts):
            if t_idx[i] == k:
                cnt += 1
        if cnt == 0:
            continue

        E_uniq, E_inv = _unique_epoch_energies_nb(E_kev, t_idx, k, cnt)
        n_u = E_uniq.shape[0]
        E_lo = E_uniq[0]
        E_hi = E_uniq[n_u - 1]

        dRk = dR_max_ep[k]
        dR_lo_k = dR_min_ep[k]
        R_hi_k = R_max_ep[k]
        dl_tot = dl_ep[k]
        pref_k = eats_pref_base / (R_hi_k * R_hi_k)
        span_dR = (R_hi_k * delta_th / (1.0 + delta_th)) if theta_lim_ep[k] != 0 else dRk
        dy_b = dRk - dR_inj
        if dy_b <= 0.0:
            has_pre = True
            has_post = False
        else:
            has_post = dy_b > 1.0e-12 * span_dR
            has_pre = span_dR > dy_b + 1.0e-12 * span_dR
            if (not has_pre) and (not has_post):
                if dy_b > 0.5 * span_dR:
                    has_post = True
                else:
                    has_pre = True

        m_e_lo = int(np.floor(np.log(E_lo) * inv_dlog_e_lat))
        m_e_hi = int(np.ceil(np.log(E_hi) * inv_dlog_e_lat))
        n_ek_lat = m_e_hi - m_e_lo + 1
        if n_ek_lat < 2:
            n_ek_lat = 2

        direct = n_u <= n_ek_lat or E_hi <= E_lo * (1.0 + 1.0e-12)
        if direct:
            n_ek = n_u
            log_E_lo = 0.0
            E_eval = E_uniq
        else:
            n_ek = n_ek_lat
            log_E_lo = m_e_lo * dlog_e_lat
            E_eval = np.empty(n_ek, dtype=np.float64)
            for m in range(n_ek):
                E_eval[m] = np.exp(log_E_lo + m * dlog_e_lat)

        dR_q, y_q, W_q, nu_fac_q = _build_eats_epoch_quad_nb(
            dRk,
            dR_lo_k,
            R_hi_k,
            dl_tot,
            span_dR,
            has_pre,
            has_post,
            R_inj_stop,
            dR_inj,
            delta_0,
            nu_base,
            eats_u,
            eats_wt,
            sub_u,
            sub_wt,
        )
        N_eval = _integrate_eats_epoch_spectrum_nb(
            E_eval,
            pref_k,
            dR_q,
            y_q,
            W_q,
            nu_fac_q,
            P_tab,
            dR_grid,
            log_dR_grid,
            y_post_grid,
            start_idx_ep[k],
            end_idx_ep[k],
            log_nu_min,
            inv_dlog_nu,
        )

        if direct:
            pos = 0
            for i in range(n_pts):
                if t_idx[i] == k:
                    out[i] = N_eval[E_inv[pos]]
                    pos += 1
        else:
            n_last = n_ek - 1
            for i in range(n_pts):
                if t_idx[i] == k:
                    pos_f = (np.log(E_kev[i]) - log_E_lo) * inv_dlog_e_lat
                    if pos_f <= 0.0:
                        out[i] = N_eval[0]
                    elif pos_f >= n_last:
                        out[i] = N_eval[n_last]
                    else:
                        idx = int(pos_f)
                        out[i] = geom_interp_nb(N_eval[idx], N_eval[idx + 1], pos_f - idx)

    return out


# -- Public EATS synchrotron calculators --


def calc_eatssync_electrons(
    coord,
    B0,
    alpha_B,
    gamma_m,
    Gamma,
    p,
    q,
    t_inj,
    R_0,
    norm_val,
    redshift=1.0,
    norm_mode='rate',
    gamma_max=1.0e8,
    adiabatic=True,
    gamma_min=1.0,
    n_gamma=200,
    n_quad=16,
    coord_type='t_src',
    return_below=False,
):
    r"""Compute comoving electron spectra for the spherical-shell EATS model.

    Parameters not listed below are as in :func:`calc_eatssync_phtspec`.

    Args:
        coord: Scalar or array of epochs/radii interpreted by ``coord_type``:
            ``'t_src'`` (source-frame elapsed time since ``R_0`` in s, as in Yan et al. 2024 Fig. 2d),
            ``'t_obs'`` (observer-frame elapsed time since injection onset in s),
            or ``'R'`` (shell radius in cm, strictly ``> R_0``).
        gamma_min: Lower edge of the electron Lorentz-factor grid.
        coord_type: Interpretation of ``coord``, see above.
        return_below: If ``True``, append the count of electrons cooled below
            the lowest grid edge ``g_edge[0]``.

    Returns:
        ``(gamma_grid, Ne_grid, R, B, t_src)``, plus ``N_below`` when
        ``return_below=True``: the Lorentz-factor grid, the comoving spectrum
        :math:`\mathrm{d}N'_e/\mathrm{d}\gamma'_e` per epoch, the radius in cm,
        the field in G and the source-frame time since ``R_0`` in s. Scalar
        ``coord`` gives 1-D ``Ne_grid`` and float scalars.

    Raises:
        ValueError: If a parameter is out of domain or ``coord`` is outside
            the range allowed by ``coord_type``.
    """

    if coord_type not in ('t_src', 't_obs', 'R'):
        raise ValueError("coord_type must be 't_src', 't_obs', or 'R'.")

    validate_electron_domain(
        B0=float(B0),
        b=float(alpha_B),
        gamma_m=float(gamma_m),
        gamma_max=float(gamma_max),
        Gamma=float(Gamma),
        p=float(p),
        q=float(q),
        r_0=float(R_0),
        r_start=float(R_0),
        gamma_min=float(gamma_min),
        n_gamma=n_gamma,
        n_quad=n_quad,
        adiabatic=adiabatic,
        redshift=float(redshift),
    )
    if not (np.isfinite(float(t_inj)) and float(t_inj) >= 0.0):
        raise ValueError(f't_inj must be finite and >= 0, got {t_inj}')
    if not (np.isfinite(float(norm_val)) and float(norm_val) >= 0.0):
        raise ValueError(f'norm_val must be finite and >= 0, got {norm_val}')

    c_arr = np.asarray(coord, dtype=np.float64)
    scalar = c_arr.ndim == 0
    if scalar:
        c_arr = c_arr[np.newaxis]

    Gamma_f = float(Gamma)
    beta = float(np.sqrt(1.0 - 1.0 / (Gamma_f * Gamma_f)))
    R_0_f = float(R_0)

    if coord_type == 't_src':
        if np.any(c_arr <= 0.0):
            raise ValueError('t_src must be strictly positive.')
        R_targets = R_0_f + beta * C_LIGHT * c_arr
    elif coord_type == 't_obs':
        if np.any(c_arr <= 0.0):
            raise ValueError('t_obs must be strictly positive.')
        dr_per_s = beta * (1.0 + beta) * Gamma_f * Gamma_f * C_LIGHT / (1.0 + float(redshift))
        R_targets = R_0_f + dr_per_s * c_arr
    else:
        if np.any(c_arr <= R_0_f):
            raise ValueError('R must be strictly greater than R_0.')
        R_targets = c_arr.copy()

    dr_per_s = beta * (1.0 + beta) * Gamma_f * Gamma_f * C_LIGHT / (1.0 + float(redshift))
    R_inj_stop = R_0_f + dr_per_s * float(t_inj) if float(t_inj) > 0.0 else R_0_f
    R_inj0 = convert_injection_norm(
        norm_val, norm_mode, 'rate', gamma_m, gamma_max, Gamma_f, float(p)
    )

    gamma_grid, _, Ne_grid, N_below = solve_electron_distribution(
        R_targets,
        float(B0),
        float(alpha_B),
        float(gamma_m),
        float(gamma_max),
        Gamma_f,
        float(p),
        float(q),
        R_inj0,
        R_0_f,
        R_0_f,
        R_inj_stop=R_inj_stop,
        adiabatic=bool(adiabatic),
        gamma_min=float(gamma_min),
        n_gamma=int(n_gamma),
        n_quad=int(n_quad),
        return_below=True,
    )
    B_targets = float(B0) * (R_targets / R_0_f) ** (-float(alpha_B))
    t_src_out = (R_targets - R_0_f) / (beta * C_LIGHT)

    if scalar:
        if return_below:
            return (
                gamma_grid,
                Ne_grid[0],
                float(R_targets[0]),
                float(B_targets[0]),
                float(t_src_out[0]),
                float(N_below[0]),
            )
        return (
            gamma_grid,
            Ne_grid[0],
            float(R_targets[0]),
            float(B_targets[0]),
            float(t_src_out[0]),
        )

    if return_below:
        return gamma_grid, Ne_grid, R_targets, B_targets, t_src_out, N_below

    return gamma_grid, Ne_grid, R_targets, B_targets, t_src_out


def calc_eatssync_phtspec(
    E,
    t_obs,
    B0,
    alpha_B,
    gamma_m,
    Gamma,
    p,
    q,
    t_inj,
    R_0,
    norm_val,
    redshift,
    DL,
    norm_mode='rate',
    gamma_max=1.0e8,
    theta_j=None,
    adiabatic=True,
    n_gamma=180,
    n_quad=12,
    n_radius=120,
    n_eats=48,
    n_energy=120,
):
    r"""Compute Yang+23 / Yan+24 EATS photon spectrum :math:`N(E, t_{\rm obs})`.

    A shell of bulk Lorentz factor ``Gamma`` starts at ``R_0`` (``t_obs = 0``)
    and injects electrons at the comoving rate ``R_inj(R) = R_inj0 (R/R_0)^q``
    up to ``R_0 + beta (1+beta) Gamma^2 c t_inj / (1+z)``, with field
    ``B = B0 (R/R_0)^(-alpha_B)``. The injection law uses the radius ratio, as
    in the original Fortran code; it differs from the reading
    ``((R - R_0)/R_0)^q`` of the Yang et al. (2023) notation whenever
    ``q != 0``. The observed spectrum integrates the emission over the
    equal-arrival-time surface.

    Args:
        E: Observer-frame photon energy in keV (scalar or array).
        t_obs: Observer time since the onset at ``R_0`` in s, broadcast
            against ``E``. Entries ``<= 0`` give NaN.
        B0: Comoving magnetic field at ``R_0`` in G.
        alpha_B: Field decay index.
        gamma_m: Minimum injected electron Lorentz factor.
        Gamma: Bulk Lorentz factor of the shell.
        p: Injected electron spectral index.
        q: Injection-rate index.
        t_inj: Injection duration in observer time in s.
        R_0: Radius where injection starts in cm.
        norm_val: Injection normalization in the convention of ``norm_mode``.
        redshift: Source redshift ``z``.
        DL: Luminosity distance in cm.
        norm_mode: ``'rate'`` (``R_inj0`` in s^-1), ``'Q0_cm'`` (cm^-1) or
            ``'Q0_s'`` (s^-1); see :func:`convert_injection_norm`.
        gamma_max: Maximum injected electron Lorentz factor.
        theta_j: Jet half-opening angle in rad, or ``None`` for a full sphere.
        adiabatic: Include adiabatic cooling if ``True``.
        n_gamma: Number of electron Lorentz-factor cells.
        n_quad: Number of Gauss-Legendre nodes in the injection integrals.
        n_radius: Radial lattice density (larger is finer).
        n_eats: Number of Gauss-Legendre nodes along the EATS.
        n_energy: Energy and comoving-frequency lattice density (larger is finer).

    Returns:
        Photon flux density in ph cm^-2 s^-1 keV^-1, shaped like the broadcast
        of ``E`` and ``t_obs`` (a float for scalar inputs). Invalid parameters
        give NaN instead of raising.
    """

    E_arr = np.asarray(E, dtype=np.float64)
    t_arr = np.asarray(t_obs, dtype=np.float64)
    scalar = E_arr.ndim == 0 and t_arr.ndim == 0

    E_b, t_b = np.broadcast_arrays(E_arr, t_arr)
    orig_shape = E_b.shape
    E_flat = np.ascontiguousarray(E_b.ravel(), dtype=np.float64)
    t_flat = np.ascontiguousarray(t_b.ravel(), dtype=np.float64)

    if E_flat.size == 0:
        return np.empty(orig_shape, dtype=np.float64)

    theta_val = -1.0 if theta_j is None else float(theta_j)
    if (
        not (
            np.isfinite(redshift)
            and np.isfinite(DL)
            and np.isfinite(R_0)
            and np.isfinite(t_inj)
            and np.isfinite(B0)
            and np.isfinite(alpha_B)
            and np.isfinite(gamma_m)
            and np.isfinite(gamma_max)
            and np.isfinite(Gamma)
            and np.isfinite(p)
            and np.isfinite(q)
            and np.isfinite(norm_val)
            and (theta_j is None or np.isfinite(theta_val))
        )
        or not (redshift > 0.0 and DL > 0.0 and R_0 > 0.0 and t_inj > 0.0)
        or not (B0 > 0.0 and Gamma > 1.0 and norm_val > 0.0)
        or not (1.0 <= gamma_m < gamma_max)
        or (theta_j is not None and not (0.0 < theta_val <= np.pi))
        or not isinstance(adiabatic, (bool, np.bool_))
        or not (
            _valid_grid_count(n_gamma, MIN_N_GAMMA)
            and _valid_grid_count(n_quad, MIN_N_QUAD)
            and _valid_grid_count(n_radius, MIN_N_RADIUS)
            and _valid_grid_count(n_eats, MIN_N_EATS)
            and _valid_grid_count(n_energy, MIN_N_ENERGY)
        )
    ):
        return np.nan if scalar else np.full(orig_shape, np.nan, dtype=np.float64)

    valid = np.isfinite(E_flat) & (E_flat > 0.0) & np.isfinite(t_flat) & (t_flat > 0.0)
    if not np.any(valid):
        return np.nan if scalar else np.full(orig_shape, np.nan, dtype=np.float64)

    R_inj0 = convert_injection_norm(
        norm_val, norm_mode, 'rate', gamma_m, gamma_max, float(Gamma), float(p)
    )
    if not (np.isfinite(R_inj0) and R_inj0 > 0.0):
        return np.nan if scalar else np.full(orig_shape, np.nan, dtype=np.float64)

    gl_u, gl_wt = get_gauss_legendre_unit(n_quad)
    eats_u, eats_wt = get_gauss_legendre_unit(n_eats)
    sub_u, sub_wt = get_gauss_legendre_unit(max(16, int(n_eats) // 2))
    log_x_min, inv_dlog_x, log_exp_F_tab = get_synchrotron_F_table()

    if np.all(valid):
        unique_t, t_idx = np.unique(t_flat, return_inverse=True)
        out = _eval_eatssync_epochs_nb(
            E_flat,
            np.ascontiguousarray(unique_t, dtype=np.float64),
            np.ascontiguousarray(t_idx, dtype=np.int64),
            float(B0),
            float(alpha_B),
            float(gamma_m),
            float(gamma_max),
            float(Gamma),
            float(p),
            float(q),
            float(t_inj),
            float(R_0),
            float(R_inj0),
            float(redshift),
            float(DL),
            theta_val,
            bool(adiabatic),
            int(n_gamma),
            int(n_radius),
            int(n_energy),
            gl_u,
            gl_wt,
            eats_u,
            eats_wt,
            sub_u,
            sub_wt,
            log_x_min,
            inv_dlog_x,
            log_exp_F_tab,
        )
    else:
        E_val = np.ascontiguousarray(E_flat[valid], dtype=np.float64)
        t_val = np.ascontiguousarray(t_flat[valid], dtype=np.float64)
        unique_t, t_idx = np.unique(t_val, return_inverse=True)
        out = np.full(E_flat.shape[0], np.nan, dtype=np.float64)
        out[valid] = _eval_eatssync_epochs_nb(
            E_val,
            np.ascontiguousarray(unique_t, dtype=np.float64),
            np.ascontiguousarray(t_idx, dtype=np.int64),
            float(B0),
            float(alpha_B),
            float(gamma_m),
            float(gamma_max),
            float(Gamma),
            float(p),
            float(q),
            float(t_inj),
            float(R_0),
            float(R_inj0),
            float(redshift),
            float(DL),
            theta_val,
            bool(adiabatic),
            int(n_gamma),
            int(n_radius),
            int(n_energy),
            gl_u,
            gl_wt,
            eats_u,
            eats_wt,
            sub_u,
            sub_wt,
            log_x_min,
            inv_dlog_x,
            log_exp_F_tab,
        )

    if scalar:
        return float(out[0])

    return out.reshape(orig_shape)


def calc_eatssync_flux_density(
    E,
    t_obs,
    B0,
    alpha_B,
    gamma_m,
    Gamma,
    p,
    q,
    t_inj,
    R_0,
    norm_val,
    redshift,
    DL,
    norm_mode='rate',
    gamma_max=1.0e8,
    theta_j=None,
    adiabatic=True,
    n_gamma=180,
    n_quad=12,
    n_radius=120,
    n_eats=48,
    n_energy=120,
    unit='mJy',
):
    r"""Compute Yang+23 / Yan+24 EATS synchrotron flux density :math:`F_\nu`.

    Parameters not listed below are as in :func:`calc_eatssync_phtspec`.

    Args:
        unit: Output unit, ``'mJy'`` or ``'cgs'`` (erg cm^-2 s^-1 Hz^-1).

    Returns:
        Flux density in ``unit``, shaped like the broadcast of ``E`` and
        ``t_obs``.

    Raises:
        ValueError: If ``unit`` is neither ``'mJy'`` nor ``'cgs'``.
    """

    if unit not in ('mJy', 'cgs'):
        raise ValueError("unit must be 'mJy' or 'cgs'.")

    phtspec = calc_eatssync_phtspec(
        E,
        t_obs,
        B0,
        alpha_B,
        gamma_m,
        Gamma,
        p,
        q,
        t_inj,
        R_0,
        norm_val,
        redshift,
        DL,
        norm_mode=norm_mode,
        gamma_max=gamma_max,
        theta_j=theta_j,
        adiabatic=adiabatic,
        n_gamma=n_gamma,
        n_quad=n_quad,
        n_radius=n_radius,
        n_eats=n_eats,
        n_energy=n_energy,
    )
    return phtspec_to_flux_density(E, phtspec, unit=unit)


__all__ = [
    'C_LIGHT',
    'ERG_S_CM2_HZ_TO_MJY',
    'H_PLANCK',
    'KEV_TO_ERG',
    'KEV_TO_HZ',
    'MIN_N_EATS',
    'MIN_N_ENERGY',
    'MIN_N_GAMMA',
    'MIN_N_QUAD',
    'MIN_N_RADIUS',
    'M_ELECTRON',
    'Q_ELECTRON',
    'SIGMA_T',
    'SYNCHROTRON_COOL_CONST',
    'SYNCHROTRON_NU_C_CONST',
    'SYNCHROTRON_POWER_CONST',
    'build_synchrotron_F_table',
    'calc_eatssync_electrons',
    'calc_eatssync_flux_density',
    'calc_eatssync_phtspec',
    'calc_uzsync_electrons',
    'calc_uzsync_flux_density',
    'calc_uzsync_phtspec',
    'compute_comoving_power',
    'convert_injection_norm',
    'convert_tobs_to_radius',
    'eval_synchrotron_F',
    'get_gauss_legendre_unit',
    'get_synchrotron_F_table',
    'solve_electron_distribution',
]
