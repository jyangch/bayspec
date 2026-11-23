"""Pure-Python + Numba synchrotron cooling and radiation kernels.

Implements exact analytic-split conservative electron cooling in a decaying
magnetic field (Uhm & Zhang 2014, Nature Physics, 10, 351; Zhang et al. 2016,
ApJ, 816, 72), comoving synchrotron emissivity using the full single-electron
kernel :math:`F(x) = x \\int_x^\\infty K_{5/3}(t)\\,\\mathrm{d}t`, and
spherical-shell equal-arrival-time-surface (EATS) integration (Yang et al.
2023, ApJL, 947, L11; Yan et al. 2024, ApJ, 962, 85).

This module intentionally avoids importing ``bayspec.model``, ``bayspec.data``,
or ``astropy`` so the numerical physics core stays decoupled from wrapper and
cosmology layers.
"""

import numba as nb
import numpy as np
from scipy.special import gamma as scipy_gamma, kv

# Exact CODATA 2018 / CGS physical constants
C_LIGHT = 2.99792458e10
M_ELECTRON = 9.1093837015e-28
Q_ELECTRON = 4.803204712570263e-10
SIGMA_T = 6.6524587321e-25
H_PLANCK = 6.62607015e-27
KEV_TO_ERG = 1.602176634e-9
KEV_TO_HZ = KEV_TO_ERG / H_PLANCK
ERG_S_CM2_HZ_TO_MJY = 1.0e26

# Derived synchrotron CGS prefactors
SYNCHROTRON_POWER_CONST = np.sqrt(3.0) * Q_ELECTRON**3 / (M_ELECTRON * C_LIGHT**2)
SYNCHROTRON_NU_C_CONST = 3.0 * Q_ELECTRON / (4.0 * np.pi * M_ELECTRON * C_LIGHT)
SYNCHROTRON_COOL_CONST = SIGMA_T / (6.0 * np.pi * M_ELECTRON * C_LIGHT**2)

# Small-x asymptotic coefficients for F(x) = x * int_x^inf K_{5/3}(t) dt
_GAMMA_ONE_THIRD = float(scipy_gamma(1.0 / 3.0))
_F_SMALL_C1 = float(4.0 * np.pi / (np.sqrt(3.0) * _GAMMA_ONE_THIRD) * (0.5 ** (1.0 / 3.0)))
_F_SMALL_C2 = float(0.5 * _GAMMA_ONE_THIRD * (0.5 ** (2.0 / 3.0)))
_SQRT_HALF_PI = float(np.sqrt(0.5 * np.pi))

_F_TABLE_X_MIN = 1.0e-8
_F_TABLE_X_MAX = 100.0
_F_TABLE_CACHE = None
_GL_CACHE = {}


def build_synchrotron_F_table(n_pts=3000, x_min=_F_TABLE_X_MIN, x_max=_F_TABLE_X_MAX):
    r"""Build a high-accuracy log-grid lookup table for :math:`\ln(e^x F(x))`.

    Factoring out ``exp(-x)`` leaves a slowly varying function of ``ln(x)``
    whose linear interpolation error stays below :math:`5 \times 10^{-7}` across
    the entire tabulated domain ``[x_min, x_max]``.
    """

    log_x_min = float(np.log(x_min))
    log_x_max = float(np.log(x_max))
    log_x = np.linspace(log_x_min, log_x_max, n_pts, dtype=np.float64)
    x = np.exp(log_x)

    # Composite 8-point Gauss-Legendre integration in u = ln(t) over each bin
    gl_x, gl_w = np.polynomial.legendre.leggauss(8)
    du = np.diff(log_x)
    u_mid = 0.5 * (log_x[:-1] + log_x[1:])
    u_nodes = u_mid[:, None] + 0.5 * du[:, None] * gl_x[None, :]
    t_nodes = np.exp(u_nodes)
    seg_int = 0.5 * du * np.sum(kv(5.0 / 3.0, t_nodes) * t_nodes * gl_w[None, :], axis=1)

    tail_int = np.empty(n_pts, dtype=np.float64)
    inv_xmax = 1.0 / x[-1]
    tail_int[-1] = (
        np.sqrt(0.5 * np.pi * inv_xmax)
        * np.exp(-x[-1])
        * (
            1.0
            + inv_xmax
            * (55.0 / 72.0 + inv_xmax * (-10151.0 / 10368.0 + inv_xmax * (5265415.0 / 2239488.0)))
        )
    )
    tail_int[:-1] = tail_int[-1] + np.cumsum(seg_int[::-1])[::-1]

    F_tab = x * tail_int
    log_exp_F_tab = np.log(F_tab) + x
    inv_dlog_x = float((n_pts - 1) / (log_x_max - log_x_min))

    return log_x_min, inv_dlog_x, np.ascontiguousarray(log_exp_F_tab, dtype=np.float64)


def get_synchrotron_F_table():
    """Return the cached synchrotron ``F(x)`` lookup table, building it once."""

    global _F_TABLE_CACHE
    if _F_TABLE_CACHE is None:
        _F_TABLE_CACHE = build_synchrotron_F_table()

    return _F_TABLE_CACHE


def get_gauss_legendre_unit(n_quad):
    """Return cached Gauss-Legendre nodes and weights mapped onto ``[0, 1]``."""

    n_q = int(n_quad)
    if n_q not in _GL_CACHE:
        x, w = np.polynomial.legendre.leggauss(n_q)
        _GL_CACHE[n_q] = (
            np.ascontiguousarray(0.5 * (x + 1.0), dtype=np.float64),
            np.ascontiguousarray(0.5 * w, dtype=np.float64),
        )

    return _GL_CACHE[n_q]


@nb.njit(cache=True)
def eval_synchrotron_F_scalar(x, log_x_min, inv_dlog_x, log_exp_F_tab):
    """Evaluate the single-electron synchrotron function ``F(x)`` for scalar ``x``."""

    if x <= 0.0 or x > 700.0:
        return 0.0

    if x < _F_TABLE_X_MIN:
        x_cbrt = x ** (1.0 / 3.0)
        return _F_SMALL_C1 * x_cbrt * (1.0 - _F_SMALL_C2 * x_cbrt * x_cbrt)

    if x >= _F_TABLE_X_MAX:
        inv_x = 1.0 / x
        return (
            _SQRT_HALF_PI
            * np.sqrt(x)
            * np.exp(-x)
            * (
                1.0
                + inv_x
                * (55.0 / 72.0 + inv_x * (-10151.0 / 10368.0 + inv_x * (5265415.0 / 2239488.0)))
            )
        )

    pos = (np.log(x) - log_x_min) * inv_dlog_x
    idx = int(pos)
    n_last = log_exp_F_tab.shape[0] - 1
    if idx >= n_last:
        return np.exp(log_exp_F_tab[n_last] - x)

    frac = pos - idx
    val = log_exp_F_tab[idx] + frac * (log_exp_F_tab[idx + 1] - log_exp_F_tab[idx])

    return np.exp(val - x)


@nb.njit(cache=True)
def _eval_synchrotron_F_array(x_arr, log_x_min, inv_dlog_x, log_exp_F_tab):
    """Vectorized Numba evaluator for ``F(x)`` over a 1D array."""

    n = x_arr.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = eval_synchrotron_F_scalar(x_arr[i], log_x_min, inv_dlog_x, log_exp_F_tab)

    return out


def eval_synchrotron_F(x):
    """Evaluate the synchrotron function ``F(x)`` for scalar or array ``x``."""

    log_x_min, inv_dlog_x, log_exp_F_tab = get_synchrotron_F_table()
    x_arr = np.asarray(x, dtype=np.float64)
    scalar = x_arr.ndim == 0
    if scalar:
        return float(eval_synchrotron_F_scalar(float(x_arr), log_x_min, inv_dlog_x, log_exp_F_tab))

    flat = _eval_synchrotron_F_array(
        np.ascontiguousarray(x_arr.ravel()), log_x_min, inv_dlog_x, log_exp_F_tab
    )

    return flat.reshape(x_arr.shape)


@nb.njit(cache=True)
def _expm1_over_x(x):
    """Compute ``(exp(x) - 1) / x`` smoothly across ``x = 0``."""

    if abs(x) < 1.0e-5:
        return 1.0 + x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0)))

    return np.expm1(x) / x


@nb.njit(cache=True)
def _cooling_shift_K(ln_ratio, S_j, alpha):
    """Exact integrated radiative cooling shift ``K(R_k -> R_j)`` for ``ln(R_k / R_j) <= 0``."""

    if ln_ratio >= 0.0:
        return 0.0

    return S_j * (-ln_ratio) * _expm1_over_x(alpha * ln_ratio)


@nb.njit(cache=True)
def _invert_cooling_K(K, S_j, alpha):
    """Invert ``_cooling_shift_K`` to return ``ln(R_k / R_j) <= 0``."""

    if K <= 0.0 or S_j <= 0.0:
        return 0.0

    y = K / S_j
    ax = alpha * y
    if abs(alpha) < 1.0e-7 or abs(ax) < 1.0e-6:
        return -y * (1.0 + ax * (0.5 + ax * (1.0 / 3.0 + ax * 0.25)))

    if ax >= 1.0:
        return -1.0e300

    return np.log1p(-ax) / alpha


@nb.njit(cache=True)
def _solve_l_for_g0(inv_ge, inv_g0, l_lo, l_hi, S_j, alpha, eta):
    """Solve ``K(l) + exp(-2*eta*l/3) * inv_g0 = inv_ge`` on ``[l_lo, l_hi]``."""

    if l_hi <= l_lo:
        return l_lo

    c_adi = (2.0 / 3.0) * eta
    f_lo = _cooling_shift_K(l_lo, S_j, alpha) + np.exp(-c_adi * l_lo) * inv_g0
    if f_lo <= inv_ge:
        return l_lo

    f_hi = _cooling_shift_K(l_hi, S_j, alpha) + np.exp(-c_adi * l_hi) * inv_g0
    if f_hi >= inv_ge:
        return l_hi

    if eta == 0.0:
        l_sol = _invert_cooling_K(inv_ge - inv_g0, S_j, alpha)
        if l_sol < l_lo:
            return l_lo
        if l_sol > l_hi:
            return l_hi
        return l_sol

    a = l_lo
    b = l_hi
    l_cur = _invert_cooling_K(max(inv_ge - inv_g0, 0.0), S_j, alpha)
    if l_cur <= a or l_cur >= b:
        l_cur = 0.5 * (a + b)

    for _ in range(32):
        exp_adi = np.exp(-c_adi * l_cur)
        f_val = _cooling_shift_K(l_cur, S_j, alpha) + exp_adi * inv_g0 - inv_ge
        if f_val > 0.0:
            a = l_cur
        else:
            b = l_cur

        if b - a <= 1.0e-13 * (1.0 + abs(l_cur)):
            return 0.5 * (a + b)

        df = -S_j * np.exp(alpha * l_cur) - c_adi * exp_adi * inv_g0
        if df < 0.0:
            l_next = l_cur - f_val / df
            if l_next > a and l_next < b:
                l_cur = l_next
                continue

        l_cur = 0.5 * (a + b)

    return 0.5 * (a + b)


@nb.njit(cache=True)
def _eval_injection_cdf(g, gamma_m, gamma_max, p, inv_norm):
    """Cumulative fraction of injected electrons with Lorentz factor ``<= g``."""

    if g <= gamma_m:
        return 0.0

    if g >= gamma_max:
        return 1.0

    om = 1.0 - p
    lg = np.log(g / gamma_m)
    if abs(om) > 1.0e-6:
        return (gamma_m**om) * lg * _expm1_over_x(om * lg) * inv_norm

    return lg * inv_norm


@nb.njit(cache=True)
def _integrate_injected_l(la, lb, Rj, R_inj0, r_ref, beta, Gamma, q):
    """Exact number of electrons injected between ``Rj * exp(la)`` and ``Rj * exp(lb)``."""

    if lb <= la:
        return 0.0

    t_ref = r_ref / (beta * C_LIGHT * Gamma)
    ua = (Rj / r_ref) * np.exp(la)
    qp1 = q + 1.0
    dl = lb - la

    return R_inj0 * t_ref * (ua**qp1) * dl * _expm1_over_x(qp1 * dl)


@nb.njit(cache=True)
def convert_tobs_to_radius(t_obs, Gamma, redshift, r_start):
    """Map observer time ``t_obs`` (since injection start) to emission radius ``R`` (cm)."""

    beta = np.sqrt(1.0 - 1.0 / (Gamma * Gamma))
    # Identity: 1 / (1 - beta) = Gamma^2 * (1 + beta) avoids cancellation at large Gamma
    dr_per_s = beta * (1.0 + beta) * Gamma * Gamma * C_LIGHT / (1.0 + redshift)

    return r_start + dr_per_s * t_obs


@nb.njit(cache=True)
def _solve_electron_distribution_nb(
    R_targets,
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
    R_inj_stop,
    adiabatic,
    gamma_min,
    n_gamma,
    gl_u,
    gl_wt,
):
    """Numba kernel for exact analytic-split conservative electron cooling."""

    beta = np.sqrt(1.0 - 1.0 / (Gamma * Gamma))
    eta = 1.0 if adiabatic else 0.0
    syn_const = SYNCHROTRON_COOL_CONST / (beta * Gamma)
    alpha = 1.0 - 2.0 * b - (2.0 / 3.0) * eta
    t_ref = r_B / (beta * C_LIGHT * Gamma)

    # Equal-log Lorentz factor grid and finite-volume cell edges
    gamma_grid = np.empty(n_gamma, dtype=np.float64)
    log_gmin = np.log(gamma_min)
    log_gmax = np.log(gamma_max)
    dlogg = (log_gmax - log_gmin) / (n_gamma - 1)
    for j in range(n_gamma):
        gamma_grid[j] = np.exp(log_gmin + j * dlogg)

    sqrt_r = np.exp(0.5 * dlogg)
    g_edge = np.empty(n_gamma + 1, dtype=np.float64)
    g_edge[0] = gamma_grid[0] / sqrt_r
    for j in range(n_gamma):
        g_edge[j + 1] = gamma_grid[j] * sqrt_r

    dgamma = np.empty(n_gamma, dtype=np.float64)
    for j in range(n_gamma):
        dgamma[j] = g_edge[j + 1] - g_edge[j]

    om = 1.0 - p
    lg_tot = np.log(gamma_max / gamma_m)
    if abs(om) > 1.0e-6:
        inv_norm = 1.0 / ((gamma_m**om) * lg_tot * _expm1_over_x(om * lg_tot))
    else:
        inv_norm = 1.0 / lg_tot

    inv_gm = 1.0 / gamma_m
    inv_gmax = 1.0 / gamma_max
    n_gl = gl_u.shape[0]
    n_t = R_targets.shape[0]
    Ne_out = np.zeros((n_t, n_gamma), dtype=np.float64)
    cdf = np.empty(n_gamma + 1, dtype=np.float64)

    for m in range(n_t):
        Rj = R_targets[m]
        if Rj <= r_start:
            continue

        R_hi = Rj if Rj < R_inj_stop else R_inj_stop
        if R_hi <= r_start:
            continue

        l_lo = np.log(r_start / Rj)
        l_hi = np.log(R_hi / Rj)
        Bj = B0 * ((Rj / r_B) ** (-b))
        S_j = syn_const * Bj * Bj * Rj
        u_j = Rj / r_B
        N_tot = _integrate_injected_l(l_lo, l_hi, Rj, R_inj0, r_B, beta, Gamma, q)

        # Warm-start lower brackets exploit monotonicity of l_top(j) and l_bot(j)
        l_top_prev = l_lo
        l_bot_prev = l_lo

        for j in range(n_gamma + 1):
            inv_ge = 1.0 / g_edge[j]
            l_top = _solve_l_for_g0(inv_ge, inv_gmax, l_top_prev, l_hi, S_j, alpha, eta)
            l_top_prev = l_top
            l_bot_lo = l_top if l_top > l_bot_prev else l_bot_prev
            l_bot = _solve_l_for_g0(inv_ge, inv_gm, l_bot_lo, l_hi, S_j, alpha, eta)
            l_bot_prev = l_bot

            # Exact analytic integral where all injected electrons have cooled below g_edge[j]
            val = _integrate_injected_l(l_lo, l_top, Rj, R_inj0, r_B, beta, Gamma, q)
            dl = l_bot - l_top
            if dl > 0.0:
                acc = 0.0
                for k in range(n_gl):
                    lk = l_top + dl * gl_u[k]
                    s_k = np.exp((2.0 / 3.0) * eta * lk)
                    K_k = _cooling_shift_K(lk, S_j, alpha)
                    inv_gi = s_k * (inv_ge - K_k)
                    if inv_gi <= 0.0:
                        c_inj = 1.0
                    else:
                        c_inj = _eval_injection_cdf(1.0 / inv_gi, gamma_m, gamma_max, p, inv_norm)
                    if c_inj > 0.0:
                        uk = u_j * np.exp(lk)
                        acc += gl_wt[k] * (uk ** (q + 1.0)) * c_inj
                val += R_inj0 * t_ref * dl * acc
            cdf[j] = val

        cdf[0] = 0.0
        cdf[n_gamma] = N_tot
        for j in range(n_gamma):
            diff = cdf[j + 1] - cdf[j]
            Ne_out[m, j] = (diff / dgamma[j]) if diff > 0.0 else 0.0

    return gamma_grid, dgamma, Ne_out


def solve_electron_distribution(
    R_targets,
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
    R_inj_stop=1.0e300,
    adiabatic=True,
    gamma_min=1.0,
    n_gamma=200,
    n_quad=16,
):
    r"""Solve electron cooling and injection via exact analytic-split characteristics.

    Integrates the exact cooling trajectories of
    :math:`\mathrm{d}(1/\gamma'_e)/\mathrm{d}R = c_{\rm syn} B'(R)^2 + \frac{2\eta_{\rm adi}}{3R}(1/\gamma'_e)`
    for power-law injection :math:`Q(\gamma'_e, t') \propto (\gamma'_e/\gamma'_m)^{-p}`
    with total injection rate :math:`R_{\rm inj}(t') = R_{\rm inj,0} (t'/t'_0)^q`
    over ``[r_start, min(R_j, R_inj_stop)]``.

    Returns ``(gamma_grid, dgamma, Ne_grid)`` where ``Ne_grid`` has shape
    ``(len(R_targets), n_gamma)`` and stores cell-averaged :math:`\mathrm{d}N'_e/\mathrm{d}\gamma'_e`.
    """

    R_arr = np.ascontiguousarray(np.atleast_1d(np.asarray(R_targets, dtype=np.float64)))
    gl_u, gl_wt = get_gauss_legendre_unit(n_quad)

    return _solve_electron_distribution_nb(
        R_arr,
        float(B0),
        float(b),
        float(gamma_m),
        float(gamma_max),
        float(Gamma),
        float(p),
        float(q),
        float(R_inj0),
        float(r_B),
        float(r_start),
        float(R_inj_stop),
        bool(adiabatic),
        float(gamma_min),
        int(n_gamma),
        gl_u,
        gl_wt,
    )


@nb.njit(cache=True)
def compute_comoving_power(
    nu_prime, B_prime, gamma_grid, dgamma, Ne, log_x_min, inv_dlog_x, log_exp_F_tab
):
    r"""Compute comoving synchrotron power :math:`P'(\nu')` in erg s\ :sup:`-1` Hz\ :sup:`-1`."""

    n_nu = nu_prime.shape[0]
    n_g = gamma_grid.shape[0]
    P_prime = np.zeros(n_nu, dtype=np.float64)

    if B_prime <= 0.0:
        return P_prime

    pref = SYNCHROTRON_POWER_CONST * B_prime
    nu_c_base = SYNCHROTRON_NU_C_CONST * B_prime

    # Pre-filter populated electron bins and precompute weights and inverse nu_c
    inv_nuc = np.empty(n_g, dtype=np.float64)
    weights = np.empty(n_g, dtype=np.float64)
    n_act = 0
    for j in range(n_g):
        w = Ne[j] * dgamma[j]
        if w > 0.0:
            g = gamma_grid[j]
            inv_nuc[n_act] = 1.0 / (nu_c_base * g * g)
            weights[n_act] = w
            n_act += 1

    if n_act == 0:
        return P_prime

    for i in range(n_nu):
        nu_i = nu_prime[i]
        acc = 0.0
        for j in range(n_act):
            x = nu_i * inv_nuc[j]
            if x <= 700.0:
                acc += weights[j] * eval_synchrotron_F_scalar(
                    x, log_x_min, inv_dlog_x, log_exp_F_tab
                )
        P_prime[i] = pref * acc

    return P_prime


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

    R_targets = np.empty(n_ep, dtype=np.float64)
    for k in range(n_ep):
        if unique_t[k] <= 0.0:
            for i in range(n_pts):
                out[i] = np.nan
            return out
        R_targets[k] = convert_tobs_to_radius(unique_t[k], Gamma, redshift, r_start)

    gamma_grid, dgamma, Ne_grid = _solve_electron_distribution_nb(
        R_targets,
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
        1.0,
        n_gamma,
        gl_u,
        gl_wt,
    )

    flux_pref = (1.0 + redshift) * Gamma / (4.0 * np.pi * DL * DL)
    nu_prime_per_kev = KEV_TO_HZ * (1.0 + redshift) / Gamma

    for k in range(n_ep):
        # Gather count and energy bounds for epoch k
        cnt = 0
        E_lo = 1.0e300
        E_hi = 0.0
        for i in range(n_pts):
            if t_idx[i] == k:
                Ei = E_kev[i]
                cnt += 1
                if Ei < E_lo:
                    E_lo = Ei
                if Ei > E_hi:
                    E_hi = Ei

        if cnt == 0:
            continue

        Rk = R_targets[k]
        Bk = B0 * ((Rk / r_0) ** (-b))
        Ne_k = Ne_grid[k]

        if cnt <= n_energy or E_hi <= E_lo * (1.0 + 1.0e-12):
            E_sub = np.empty(cnt, dtype=np.float64)
            nu_sub = np.empty(cnt, dtype=np.float64)
            pos = 0
            for i in range(n_pts):
                if t_idx[i] == k:
                    E_sub[pos] = E_kev[i]
                    nu_sub[pos] = E_kev[i] * nu_prime_per_kev
                    pos += 1

            P_sub = compute_comoving_power(
                nu_sub, Bk, gamma_grid, dgamma, Ne_k, log_x_min, inv_dlog_x, log_exp_F_tab
            )
            pos = 0
            for i in range(n_pts):
                if t_idx[i] == k:
                    F_nu = flux_pref * P_sub[pos]
                    out[i] = F_nu / (H_PLANCK * E_sub[pos])
                    pos += 1
        else:
            log_E_lo = np.log(E_lo)
            log_E_hi = np.log(E_hi)
            inv_dlogE = (n_energy - 1) / (log_E_hi - log_E_lo)
            E_grid = np.empty(n_energy, dtype=np.float64)
            nu_grid = np.empty(n_energy, dtype=np.float64)
            for m in range(n_energy):
                Em = np.exp(log_E_lo + m / inv_dlogE)
                E_grid[m] = Em
                nu_grid[m] = Em * nu_prime_per_kev

            P_grid = compute_comoving_power(
                nu_grid, Bk, gamma_grid, dgamma, Ne_k, log_x_min, inv_dlog_x, log_exp_F_tab
            )
            N_grid = np.empty(n_energy, dtype=np.float64)
            for m in range(n_energy):
                N_grid[m] = (flux_pref * P_grid[m]) / (H_PLANCK * E_grid[m])

            n_last = n_energy - 1
            for i in range(n_pts):
                if t_idx[i] == k:
                    pos_f = (np.log(E_kev[i]) - log_E_lo) * inv_dlogE
                    if pos_f <= 0.0:
                        out[i] = N_grid[0]
                    elif pos_f >= n_last:
                        out[i] = N_grid[n_last]
                    else:
                        idx = int(pos_f)
                        frac = pos_f - idx
                        n0 = N_grid[idx]
                        n1 = N_grid[idx + 1]
                        if n0 > 0.0 and n1 > 0.0:
                            out[i] = np.exp(np.log(n0) + frac * (np.log(n1) - np.log(n0)))
                        else:
                            out[i] = n0 + frac * (n1 - n0)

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
):
    r"""Compute the comoving electron spectrum :math:`\mathrm{d}N'_e/\mathrm{d}\gamma'_e`."""

    t_arr = np.asarray(t_obs, dtype=np.float64)
    scalar = t_arr.ndim == 0
    if scalar:
        t_arr = t_arr[np.newaxis]

    if np.any(t_arr <= 0.0):
        raise ValueError('t_obs must be strictly positive.')

    R_targets = np.empty(t_arr.shape[0], dtype=np.float64)
    for k in range(t_arr.shape[0]):
        R_targets[k] = convert_tobs_to_radius(float(t_arr[k]), Gamma, redshift, r_start)

    gamma_grid, _, Ne_grid = solve_electron_distribution(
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
    )
    B_targets = float(B0) * (R_targets / float(r_0)) ** (-float(b))

    if scalar:
        return gamma_grid, Ne_grid[0], float(R_targets[0]), float(B_targets[0])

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

    Returns photon flux density in :math:`\mathrm{ph\,cm^{-2}\,s^{-1}\,keV^{-1}}`.
    """

    E_arr = np.asarray(E, dtype=np.float64)
    t_arr = np.asarray(t_obs, dtype=np.float64)
    scalar = E_arr.ndim == 0 and t_arr.ndim == 0

    E_b, t_b = np.broadcast_arrays(E_arr, t_arr)
    orig_shape = E_b.shape
    E_flat = np.ascontiguousarray(E_b.ravel(), dtype=np.float64)
    t_flat = np.ascontiguousarray(t_b.ravel(), dtype=np.float64)

    if (
        not (redshift > 0.0 and DL > 0.0 and r_0 > 0.0 and r_start > 0.0)
        or not (B0 > 0.0 and Gamma > 1.0 and R_inj0 > 0.0)
        or not (1.0 <= gamma_m < gamma_max)
        or not (int(n_gamma) >= 10 and int(n_quad) >= 4 and int(n_energy) >= 4)
        or np.any(E_flat <= 0.0)
        or np.any(t_flat <= 0.0)
    ):
        return np.nan if scalar else np.full(orig_shape, np.nan, dtype=np.float64)

    unique_t, t_idx = np.unique(t_flat, return_inverse=True)
    gl_u, gl_wt = get_gauss_legendre_unit(n_quad)
    log_x_min, inv_dlog_x, log_exp_F_tab = get_synchrotron_F_table()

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
    r"""Compute the Uhm & Zhang (2014) flux density :math:`F_\nu` in ``'mJy'`` or ``'cgs'``."""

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
    F_nu_cgs = phtspec * H_PLANCK * np.asarray(E, dtype=np.float64)
    if np.ndim(phtspec) == 0:
        F_nu_cgs = float(F_nu_cgs)

    if unit == 'mJy':
        return F_nu_cgs * ERG_S_CM2_HZ_TO_MJY

    return F_nu_cgs


def _powerlaw_gamma_integral(gamma_m, gamma_max, p):
    r"""Return :math:`\int_{\gamma_m}^{\gamma_{\max}} \gamma^{-p}\,\mathrm{d}\gamma` smoothly."""

    om = 1.0 - float(p)
    lg = float(np.log(gamma_max / gamma_m))
    if abs(om) > 1.0e-6:
        val = (float(gamma_m) ** om) * lg * float(np.expm1(om * lg) / (om * lg))
    else:
        val = (float(gamma_m) ** om) * lg * (1.0 + om * lg * (0.5 + om * lg / 6.0))

    return val


def convert_injection_norm(value, from_mode, to_mode, gamma_m, gamma_max, Gamma, p):
    r"""Convert electron injection normalization among ``'rate'``, ``'Q0_s'``, and ``'Q0_cm'``.

    Modes:
        - ``'rate'``: total comoving injection rate :math:`R_{\rm inj,0}` in :math:`\mathrm{s}^{-1}`.
        - ``'Q0_s'``: coefficient :math:`Q_0` in :math:`Q(\gamma'_e, t') = Q_0 (t'/t'_0)^q \gamma_e^{\prime -p}` (:math:`\mathrm{s}^{-1}`).
        - ``'Q0_cm'``: coefficient :math:`Q_0` in :math:`Q'(\gamma'_e, R) = Q_0 (R/R_0)^q \gamma_e^{\prime -p}` (:math:`\mathrm{cm}^{-1}`, Yan et al. 2024).
    """

    valid_modes = ('rate', 'Q0_s', 'Q0_cm')
    if from_mode not in valid_modes or to_mode not in valid_modes:
        raise ValueError(f'norm_mode must be one of {valid_modes}.')

    if from_mode == to_mode:
        return float(value)

    Gamma_f = float(Gamma)
    beta = float(np.sqrt(1.0 - 1.0 / (Gamma_f * Gamma_f)))
    pl_int = _powerlaw_gamma_integral(gamma_m, gamma_max, p)
    vel_fac = beta * C_LIGHT * Gamma_f

    if from_mode == 'rate':
        rate = float(value)
    elif from_mode == 'Q0_s':
        rate = float(value) * pl_int
    else:
        rate = float(value) * pl_int * vel_fac

    if to_mode == 'rate':
        return rate

    if to_mode == 'Q0_s':
        return rate / pl_int

    return rate / (pl_int * vel_fac)


@nb.njit(cache=True)
def _build_eatssync_radius_grid(R_0, R_top, dR_min_ep, R_inj_stop, n_radius):
    """Build a radial grid log-spaced in ``dR = R - R_0``, with an exact node at ``R_inj_stop``."""

    dR_top = R_top - R_0
    dR_lo = 1.0e-3 * dR_min_ep
    dR_cap = 1.0e-5 * dR_top
    if dR_cap < dR_lo:
        dR_lo = dR_cap
    if dR_lo <= 0.0:
        dR_lo = 1.0e-6 * dR_top

    log_lo = np.log(dR_lo)
    log_hi = np.log(dR_top)

    R_grid = np.empty(n_radius, dtype=np.float64)
    log_dR_grid = np.empty(n_radius, dtype=np.float64)
    R_grid[0] = R_0
    log_dR_grid[0] = -1.0e300

    dR_inj = R_inj_stop - R_0
    n_pos = n_radius - 1
    if dR_inj > dR_lo * (1.0 + 1.0e-12) and dR_inj < dR_top * (1.0 - 1.0e-12):
        log_inj = np.log(dR_inj)
        frac = (log_inj - log_lo) / (log_hi - log_lo)
        n1 = int(frac * (n_pos - 1) + 0.5)
        if n1 < 6:
            n1 = 6
        if n1 > n_pos - 7:
            n1 = n_pos - 7
        n2 = (n_pos - 1) - n1

        for i in range(n1 + 1):
            ld = log_lo + (i / n1) * (log_inj - log_lo)
            log_dR_grid[1 + i] = ld
            R_grid[1 + i] = R_0 + np.exp(ld)
        log_dR_grid[1 + n1] = log_inj
        R_grid[1 + n1] = R_inj_stop

        for i in range(1, n2 + 1):
            ld = log_inj + (i / n2) * (log_hi - log_inj)
            log_dR_grid[1 + n1 + i] = ld
            R_grid[1 + n1 + i] = R_0 + np.exp(ld)
        log_dR_grid[n_radius - 1] = log_hi
        R_grid[n_radius - 1] = R_top
    else:
        for i in range(n_pos):
            ld = log_lo + (i / (n_pos - 1)) * (log_hi - log_lo)
            log_dR_grid[1 + i] = ld
            R_grid[1 + i] = R_0 + np.exp(ld)
        log_dR_grid[n_radius - 1] = log_hi
        R_grid[n_radius - 1] = R_top

    return R_grid, log_dR_grid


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
    log_x_min,
    inv_dlog_x,
    log_exp_F_tab,
):
    """Evaluate spherical-shell EATS synchrotron photon spectrum across unique observer epochs."""

    n_pts = E_kev.shape[0]
    n_ep = unique_t.shape[0]
    out = np.empty(n_pts, dtype=np.float64)

    beta = np.sqrt(1.0 - 1.0 / (Gamma * Gamma))
    dr_per_s = beta * (1.0 + beta) * Gamma * Gamma * C_LIGHT / (1.0 + redshift)

    R_max_ep = np.empty(n_ep, dtype=np.float64)
    R_min_ep = np.empty(n_ep, dtype=np.float64)
    R_top = R_0
    dR_min_ep = 1.0e300

    has_theta = theta_j > 0.0
    if has_theta:
        sin_half = np.sin(0.5 * theta_j)
        theta_denom = 1.0 + 2.0 * beta * Gamma * Gamma * (1.0 + beta) * sin_half * sin_half
    else:
        theta_denom = 1.0

    for k in range(n_ep):
        if unique_t[k] <= 0.0:
            for i in range(n_pts):
                out[i] = np.nan
            return out

        dRk = dr_per_s * unique_t[k]
        Rm = R_0 + dRk
        R_max_ep[k] = Rm
        if Rm > R_top:
            R_top = Rm
        if dRk < dR_min_ep:
            dR_min_ep = dRk

        if has_theta:
            r_th = Rm / theta_denom
            R_min_ep[k] = r_th if r_th > R_0 else R_0
        else:
            R_min_ep[k] = R_0

    R_inj_stop = R_0 + dr_per_s * t_inj

    # Global energy bounds across all requested points
    E_min_all = 1.0e300
    E_max_all = 0.0
    for i in range(n_pts):
        Ei = E_kev[i]
        if Ei < E_min_all:
            E_min_all = Ei
        if Ei > E_max_all:
            E_max_all = Ei

    # Required comoving frequency span: nu' = (1+z)/(Gamma*(1+beta)) * (R_max / R) * nu_obs
    nu_base = KEV_TO_HZ * (1.0 + redshift) / (Gamma * (1.0 + beta))
    max_ratio = 1.0
    for k in range(n_ep):
        rat = R_max_ep[k] / R_min_ep[k]
        if rat > max_ratio:
            max_ratio = rat

    nu_p_min = nu_base * E_min_all * 0.99
    nu_p_max = nu_base * E_max_all * max_ratio * 1.01
    n_nu = n_energy if n_energy > 120 else 120
    log_nu_min = np.log(nu_p_min)
    log_nu_max = np.log(nu_p_max)
    inv_dlog_nu = (n_nu - 1) / (log_nu_max - log_nu_min)
    nu_grid = np.empty(n_nu, dtype=np.float64)
    for m in range(n_nu):
        nu_grid[m] = np.exp(log_nu_min + m / inv_dlog_nu)

    # 1. Solve electron cooling ONCE on the shared radial grid
    R_grid, log_dR_grid = _build_eatssync_radius_grid(R_0, R_top, dR_min_ep, R_inj_stop, n_radius)
    gamma_grid, dgamma, Ne_grid = _solve_electron_distribution_nb(
        R_grid,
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
        R_inj_stop,
        adiabatic,
        1.0,
        n_gamma,
        gl_u,
        gl_wt,
    )

    # 2. Precompute comoving synchrotron power P'(nu', R_i) ONCE on 2D (R, nu') grid
    P_tab = np.zeros((n_radius, n_nu), dtype=np.float64)
    for i in range(1, n_radius):
        Bi = B0 * ((R_grid[i] / R_0) ** (-alpha_B))
        P_tab[i] = compute_comoving_power(
            nu_grid, Bi, gamma_grid, dgamma, Ne_grid[i], log_x_min, inv_dlog_x, log_exp_F_tab
        )

    # 3. Integrate EATS over [R_min, R_max] for each unique observer epoch
    eats_pref_base = (
        (1.0 + redshift) * Gamma * (1.0 + beta) * (1.0 + beta) / (8.0 * np.pi * beta * DL * DL)
    )
    n_e_gl = eats_u.shape[0]
    n_nu_last = n_nu - 1
    dR_first = R_grid[1] - R_0

    for k in range(n_ep):
        cnt = 0
        E_lo = 1.0e300
        E_hi = 0.0
        for i in range(n_pts):
            if t_idx[i] == k:
                Ei = E_kev[i]
                cnt += 1
                if Ei < E_lo:
                    E_lo = Ei
                if Ei > E_hi:
                    E_hi = Ei
        if cnt == 0:
            continue

        R_lo_k = R_min_ep[k]
        R_hi_k = R_max_ep[k]
        pref_k = eats_pref_base / (R_hi_k * R_hi_k)

        use_split = (R_inj_stop > R_lo_k * (1.0 + 1.0e-12)) and (
            R_inj_stop < R_hi_k * (1.0 - 1.0e-12)
        )

        direct = cnt <= n_energy or E_hi <= E_lo * (1.0 + 1.0e-12)
        if direct:
            n_ek = cnt
            E_eval = np.empty(n_ek, dtype=np.float64)
            pos = 0
            for i in range(n_pts):
                if t_idx[i] == k:
                    E_eval[pos] = E_kev[i]
                    pos += 1
        else:
            n_ek = n_energy
            log_E_lo = np.log(E_lo)
            log_E_hi = np.log(E_hi)
            inv_dlogE = (n_ek - 1) / (log_E_hi - log_E_lo)
            E_eval = np.empty(n_ek, dtype=np.float64)
            for m in range(n_ek):
                E_eval[m] = np.exp(log_E_lo + m / inv_dlogE)

        # Gauss-Legendre nodes in ln(R) (split at R_inj_stop when inside the EATS range)
        if use_split:
            n_tot_q = 2 * n_e_gl
            R_q = np.empty(n_tot_q, dtype=np.float64)
            W_q = np.empty(n_tot_q, dtype=np.float64)
            l0 = np.log(R_lo_k)
            lm = np.log(R_inj_stop)
            l1 = np.log(R_hi_k)
            dl1 = lm - l0
            dl2 = l1 - lm
            for qi in range(n_e_gl):
                rq1 = np.exp(l0 + dl1 * eats_u[qi])
                R_q[qi] = rq1
                W_q[qi] = dl1 * eats_wt[qi] * rq1 * rq1
                rq2 = np.exp(lm + dl2 * eats_u[qi])
                R_q[n_e_gl + qi] = rq2
                W_q[n_e_gl + qi] = dl2 * eats_wt[qi] * rq2 * rq2
        else:
            n_tot_q = n_e_gl
            R_q = np.empty(n_tot_q, dtype=np.float64)
            W_q = np.empty(n_tot_q, dtype=np.float64)
            l0 = np.log(R_lo_k)
            l1 = np.log(R_hi_k)
            dl = l1 - l0
            for qi in range(n_e_gl):
                rq = np.exp(l0 + dl * eats_u[qi])
                R_q[qi] = rq
                W_q[qi] = dl * eats_wt[qi] * rq * rq

        # Precompute radial interpolation brackets along R_grid
        r_idx_q = np.empty(n_tot_q, dtype=np.int64)
        r_frac_q = np.empty(n_tot_q, dtype=np.float64)
        nu_fac_q = np.empty(n_tot_q, dtype=np.float64)
        cur = 1
        for qi in range(n_tot_q):
            rq = R_q[qi]
            dRq = rq - R_0
            if dRq <= dR_first:
                r_idx_q[qi] = 0
                r_frac_q[qi] = (dRq / dR_first) if dRq > 0.0 else 0.0
            else:
                ldq = np.log(dRq)
                while cur < n_radius - 2 and log_dR_grid[cur + 1] < ldq:
                    cur += 1
                r_idx_q[qi] = cur
                denom = log_dR_grid[cur + 1] - log_dR_grid[cur]
                f = (ldq - log_dR_grid[cur]) / denom if denom > 0.0 else 0.0
                if f < 0.0:
                    f = 0.0
                elif f > 1.0:
                    f = 1.0
                r_frac_q[qi] = f
            nu_fac_q[qi] = nu_base * (R_hi_k / rq)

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

                p10 = P_tab[ri + 1, j_nu]
                p11 = P_tab[ri + 1, j_nu + 1]
                if p10 > 0.0 and p11 > 0.0:
                    p1 = np.exp(np.log(p10) + f_nu * (np.log(p11) - np.log(p10)))
                else:
                    p1 = p10 + f_nu * (p11 - p10)

                if ri == 0:
                    p_val = fr * p1
                else:
                    p00 = P_tab[ri, j_nu]
                    p01 = P_tab[ri, j_nu + 1]
                    if p00 > 0.0 and p01 > 0.0:
                        p0 = np.exp(np.log(p00) + f_nu * (np.log(p01) - np.log(p00)))
                    else:
                        p0 = p00 + f_nu * (p01 - p00)

                    if p0 > 0.0 and p1 > 0.0:
                        p_val = np.exp(np.log(p0) + fr * (np.log(p1) - np.log(p0)))
                    else:
                        p_val = p0 + fr * (p1 - p0)

                acc += W_q[qi] * p_val

            F_nu = pref_k * acc
            N_eval[m] = F_nu / (H_PLANCK * Em)

        if direct:
            pos = 0
            for i in range(n_pts):
                if t_idx[i] == k:
                    out[i] = N_eval[pos]
                    pos += 1
        else:
            n_last = n_ek - 1
            for i in range(n_pts):
                if t_idx[i] == k:
                    pos_f = (np.log(E_kev[i]) - log_E_lo) * inv_dlogE
                    if pos_f <= 0.0:
                        out[i] = N_eval[0]
                    elif pos_f >= n_last:
                        out[i] = N_eval[n_last]
                    else:
                        idx = int(pos_f)
                        frac = pos_f - idx
                        n0 = N_eval[idx]
                        n1 = N_eval[idx + 1]
                        if n0 > 0.0 and n1 > 0.0:
                            out[i] = np.exp(np.log(n0) + frac * (np.log(n1) - np.log(n0)))
                        else:
                            out[i] = n0 + frac * (n1 - n0)

    return out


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
):
    r"""Compute comoving electron spectra :math:`\mathrm{d}N'_e/\mathrm{d}\gamma'_e` for ``eatssync``.

    Args:
        coord: Scalar or array of epochs/radii interpreted by ``coord_type``:
            ``'t_src'`` (source-frame elapsed time since ``R_0`` in s, as in Yan et al. 2024 Fig. 2d),
            ``'t_obs'`` (observer-frame elapsed time since injection onset in s),
            or ``'R'`` (shell radius in cm, strictly ``> R_0``).
    """

    if coord_type not in ('t_src', 't_obs', 'R'):
        raise ValueError("coord_type must be 't_src', 't_obs', or 'R'.")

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

    gamma_grid, _, Ne_grid = solve_electron_distribution(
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
    )
    B_targets = float(B0) * (R_targets / R_0_f) ** (-float(alpha_B))
    t_src_out = (R_targets - R_0_f) / (beta * C_LIGHT)

    if scalar:
        return (
            gamma_grid,
            Ne_grid[0],
            float(R_targets[0]),
            float(B_targets[0]),
            float(t_src_out[0]),
        )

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
    r"""Compute the Yang+23 / Yan+24 EATS synchrotron photon spectrum :math:`N(E, t_{\rm obs})`.

    Returns photon flux density in :math:`\mathrm{ph\,cm^{-2}\,s^{-1}\,keV^{-1}}`.
    """

    E_arr = np.asarray(E, dtype=np.float64)
    t_arr = np.asarray(t_obs, dtype=np.float64)
    scalar = E_arr.ndim == 0 and t_arr.ndim == 0

    E_b, t_b = np.broadcast_arrays(E_arr, t_arr)
    orig_shape = E_b.shape
    E_flat = np.ascontiguousarray(E_b.ravel(), dtype=np.float64)
    t_flat = np.ascontiguousarray(t_b.ravel(), dtype=np.float64)

    theta_val = -1.0 if theta_j is None else float(theta_j)
    if (
        not (redshift > 0.0 and DL > 0.0 and R_0 > 0.0 and t_inj > 0.0)
        or not (B0 > 0.0 and Gamma > 1.0 and norm_val > 0.0)
        or not (1.0 <= gamma_m < gamma_max)
        or (theta_j is not None and not (0.0 < theta_val <= np.pi))
        or not (
            int(n_gamma) >= 10
            and int(n_quad) >= 4
            and int(n_radius) >= 16
            and int(n_eats) >= 8
            and int(n_energy) >= 4
        )
        or np.any(E_flat <= 0.0)
        or np.any(t_flat <= 0.0)
    ):
        return np.nan if scalar else np.full(orig_shape, np.nan, dtype=np.float64)

    R_inj0 = convert_injection_norm(
        norm_val, norm_mode, 'rate', gamma_m, gamma_max, float(Gamma), float(p)
    )
    unique_t, t_idx = np.unique(t_flat, return_inverse=True)
    gl_u, gl_wt = get_gauss_legendre_unit(n_quad)
    eats_u, eats_wt = get_gauss_legendre_unit(n_eats)
    log_x_min, inv_dlog_x, log_exp_F_tab = get_synchrotron_F_table()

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
    r"""Compute the Yang+23 / Yan+24 EATS flux density :math:`F_\nu` in ``'mJy'`` or ``'cgs'``."""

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
    F_nu_cgs = phtspec * H_PLANCK * np.asarray(E, dtype=np.float64)
    if np.ndim(phtspec) == 0:
        F_nu_cgs = float(F_nu_cgs)

    if unit == 'mJy':
        return F_nu_cgs * ERG_S_CM2_HZ_TO_MJY

    return F_nu_cgs
