"""Pure-Python + Numba synchrotron cooling and radiation kernels.

Implements exact analytic-split conservative electron cooling in a decaying
magnetic field (Uhm & Zhang 2014, Nature Physics, 10, 351; Zhang et al. 2016,
ApJ, 816, 72) and comoving synchrotron emissivity using the full single-electron
kernel :math:`F(x) = x \\int_x^\\infty K_{5/3}(t)\\,\\mathrm{d}t`.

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
