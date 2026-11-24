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
from scipy.special import gamma as scipy_gamma, kve

# CODATA 2018 / CGS physical constants
C_LIGHT = 2.99792458e10
M_ELECTRON = 9.1093837015e-28
Q_ELECTRON = 4.803204712570263e-10
SIGMA_T = 6.6524587321e-25
H_PLANCK = 6.62607015e-27
KEV_TO_ERG = 1.602176634e-9
KEV_TO_HZ = KEV_TO_ERG / H_PLANCK
ERG_S_CM2_HZ_TO_MJY = 1.0e26

# Derived synchrotron CGS prefactors.
# Following Yan et al. (2024) Eqs. (2) & (5), single-electron emission uses
# sin(alpha_p) = 1 while radiative cooling uses the isotropic pitch-angle
# average <sin^2(alpha_p)> = 2/3, giving P_emit / P_cool = 3/2.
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
_F_ASYM_LOW_MAX = 1.0e-4
_F_ASYM_HIGH_MIN = 60.0
_F_ASYM_BUILD = 200.0
_F_TABLE_CACHE = None
_GL_CACHE = {}

# 64-point Gauss-Legendre nodes on [0, 1] for exact intermediate-x fallback outside custom tables
_F_FB_X, _F_FB_W = np.polynomial.legendre.leggauss(64)
_F_FALLBACK_U = np.ascontiguousarray(0.5 * (_F_FB_X + 1.0), dtype=np.float64)
_F_FALLBACK_W = np.ascontiguousarray(0.5 * _F_FB_W, dtype=np.float64)


def _synchrotron_g_asym(x_val):
    r"""Large-``x`` asymptotic expansion for :math:`e^x \int_x^\infty K_{5/3}(t)\,\mathrm{d}t`."""

    inv_x = 1.0 / x_val

    return np.sqrt(0.5 * np.pi * inv_x) * (
        1.0 + inv_x * (55.0 / 72.0 + inv_x * (-10151.0 / 10368.0 + inv_x * (5265415.0 / 2239488.0)))
    )


def _integrate_scaled_k53_interval(x_a, x_b, gl_x, gl_w):
    r"""Compute :math:`e^{x_a} \int_{x_a}^{x_b} K_{5/3}(t)\,\mathrm{d}t` without underflow."""

    n_sub = max(1, int(np.ceil((x_b - x_a) / 10.0)))
    log_edges = np.linspace(np.log(x_a), np.log(x_b), n_sub + 1, dtype=np.float64)
    x_edges = np.exp(log_edges)
    du = np.diff(log_edges)
    u_mid = 0.5 * (log_edges[:-1] + log_edges[1:])
    t_nodes = np.exp(u_mid[:, None] + 0.5 * du[:, None] * gl_x[None, :])
    seg = (
        0.5
        * du
        * np.sum(
            np.exp(-(t_nodes - x_edges[:-1, None]))
            * kve(5.0 / 3.0, t_nodes)
            * t_nodes
            * gl_w[None, :],
            axis=1,
        )
    )
    decay = np.exp(-(x_edges[1:] - x_edges[:-1]))
    acc = 0.0
    for k in range(n_sub - 1, -1, -1):
        acc = float(seg[k]) + float(decay[k]) * acc

    return acc


def build_synchrotron_F_table(n_pts=3000, x_min=_F_TABLE_X_MIN, x_max=_F_TABLE_X_MAX):
    r"""Build a high-accuracy log-grid lookup table for :math:`\ln(e^x F(x))`.

    Factoring out ``exp(-x)`` and combining exponentially scaled
    :math:`e^t K_{5/3}(t)` quadrature below ``200`` with the validated large-``x``
    asymptotic expansion above ``200`` keeps all table entries strictly finite
    for arbitrarily large ``x_max`` and linear interpolation error below
    :math:`5 \times 10^{-7}` across the default domain.
    """

    n_pts = int(n_pts)
    x_min = float(x_min)
    x_max = float(x_max)
    if n_pts < 2:
        raise ValueError('n_pts must be at least 2.')
    if not (np.isfinite(x_min) and np.isfinite(x_max) and 0.0 < x_min < x_max):
        raise ValueError('Require finite 0 < x_min < x_max.')

    log_x_min = float(np.log(x_min))
    log_x_max = float(np.log(x_max))
    log_x = np.linspace(log_x_min, log_x_max, n_pts, dtype=np.float64)
    x = np.exp(log_x)

    g_tab = np.empty(n_pts, dtype=np.float64)
    n_low = int(np.searchsorted(x, _F_ASYM_BUILD, side='left'))
    if n_low < n_pts:
        g_tab[n_low:] = _synchrotron_g_asym(x[n_low:])

    if n_low > 0:
        gl_x, gl_w = np.polynomial.legendre.leggauss(8)
        x_low = x[:n_low]
        log_x_low = log_x[:n_low]

        # Seed top low-region node by integrating from x[n_low - 1] up to _F_ASYM_BUILD
        x_top_low = float(x_low[-1])
        g_asym_top = float(_synchrotron_g_asym(_F_ASYM_BUILD))
        n_tail = max(
            64,
            int(120.0 * np.log10(_F_ASYM_BUILD / x_top_low)) + 1,
            int(np.ceil((_F_ASYM_BUILD - x_top_low) / 10.0)) + 1,
        )
        log_t_tail = np.linspace(
            float(log_x_low[-1]), np.log(_F_ASYM_BUILD), n_tail, dtype=np.float64
        )
        x_tail = np.exp(log_t_tail)
        du_t = np.diff(log_t_tail)
        um_t = 0.5 * (log_t_tail[:-1] + log_t_tail[1:])
        tn_t = np.exp(um_t[:, None] + 0.5 * du_t[:, None] * gl_x[None, :])
        st = (
            0.5
            * du_t
            * np.sum(
                np.exp(-(tn_t - x_tail[:-1, None])) * kve(5.0 / 3.0, tn_t) * tn_t * gl_w[None, :],
                axis=1,
            )
        )
        decay_t = np.exp(-(x_tail[1:] - x_tail[:-1]))
        g_top = g_asym_top
        for k in range(n_tail - 2, -1, -1):
            g_top = float(st[k]) + float(decay_t[k]) * g_top
        g_tab[n_low - 1] = g_top

        if n_low > 1:
            dx_low = np.diff(x_low)
            du = np.diff(log_x_low)
            u_mid = 0.5 * (log_x_low[:-1] + log_x_low[1:])
            t_nodes = np.exp(u_mid[:, None] + 0.5 * du[:, None] * gl_x[None, :])
            seg_scaled = (
                0.5
                * du
                * np.sum(
                    np.exp(-(t_nodes - x_low[:-1, None]))
                    * kve(5.0 / 3.0, t_nodes)
                    * t_nodes
                    * gl_w[None, :],
                    axis=1,
                )
            )
            coarse = np.flatnonzero(dx_low > 10.0)
            for k in coarse:
                seg_scaled[k] = _integrate_scaled_k53_interval(
                    float(x_low[k]), float(x_low[k + 1]), gl_x, gl_w
                )

            decay = np.exp(-dx_low)
            for k in range(n_low - 2, -1, -1):
                g_tab[k] = seg_scaled[k] + decay[k] * g_tab[k + 1]

    log_exp_F_tab = log_x + np.log(g_tab)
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


@nb.njit(cache=True, inline='never')
def _eval_synchrotron_F_exact_nb(x):
    """Exact positive integral representation of ``F(x)`` for out-of-table intermediate ``x``."""

    u_max = np.arccosh(1.0 + 44.0 / x)
    acc = 0.0
    for k in range(_F_FALLBACK_U.shape[0]):
        u = u_max * _F_FALLBACK_U[k]
        sh = np.sinh(0.5 * u)
        arg = 2.0 * x * sh * sh
        if arg < 700.0:
            acc += _F_FALLBACK_W[k] * np.exp(-arg) * (np.cosh((5.0 / 3.0) * u) / np.cosh(u))

    return x * np.exp(-x) * u_max * acc


@nb.njit(cache=True, inline='always')
def eval_synchrotron_F_scalar(x, log_x_min, inv_dlog_x, log_exp_F_tab):
    """Evaluate the single-electron synchrotron function ``F(x)`` for scalar ``x``."""

    if np.isnan(x):
        return np.nan

    if x <= 0.0 or x > 700.0:
        return 0.0

    pos = (np.log(x) - log_x_min) * inv_dlog_x
    n_last = log_exp_F_tab.shape[0] - 1
    if 0.0 <= pos <= n_last:
        idx = int(pos)
        if idx >= n_last:
            return np.exp(log_exp_F_tab[n_last] - x)

        frac = pos - idx
        val = log_exp_F_tab[idx] + frac * (log_exp_F_tab[idx + 1] - log_exp_F_tab[idx])

        return np.exp(val - x)

    # Outside the table: only use asymptotics inside their verified validity domains
    if x < _F_ASYM_LOW_MAX:
        x_cbrt = x ** (1.0 / 3.0)
        return _F_SMALL_C1 * x_cbrt * (1.0 - _F_SMALL_C2 * x_cbrt * x_cbrt)

    if x >= _F_ASYM_HIGH_MIN:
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

    return _eval_synchrotron_F_exact_nb(x)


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

    return (gamma_m**om) * lg * _expm1_over_x(om * lg) * inv_norm


@nb.njit(cache=True)
def _eval_injection_surv(g, gamma_m, gamma_max, p, inv_norm):
    """Survival fraction of injected electrons with Lorentz factor ``> g``."""

    if g <= gamma_m:
        return 1.0

    if g >= gamma_max:
        return 0.0

    om = 1.0 - p
    lg = np.log(gamma_max / g)

    return (g**om) * lg * _expm1_over_x(om * lg) * inv_norm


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


@nb.njit(cache=True, inline='always')
def _geom_interp_nb(v0, v1, f):
    """Continuous, monotone-preserving log-linear interpolation on ``[0, inf)^2``."""

    if f <= 0.0:
        return v0
    if f >= 1.0:
        return v1
    if v0 > 0.0 and v1 > 0.0:
        return np.exp(np.log(v0) + f * (np.log(v1) - np.log(v0)))

    return 0.0


@nb.njit(cache=True, inline='always')
def _quad_segment_cdf_surv_nb(
    want_cdf,
    l_top,
    l_bot,
    inv_ge,
    S_j,
    gamma_m,
    gamma_max,
    p,
    qp1,
    alpha,
    c_adi,
    inv_norm,
    gl_u,
    gl_wt,
):
    """Integrate ``c_inj`` or ``s_inj`` over ``[l_top, l_bot]`` under exact ``exp((q+1)*l)`` weight."""

    dl = l_bot - l_top
    z = qp1 * dl
    n_gl = gl_u.shape[0]
    acc = 0.0

    # For large positive z = (q+1)*dl, both weight and surviving high-energy electrons
    # concentrate near l_bot, so exact exponential importance sampling resolves the boundary layer.
    if z > 1.0:
        inv_qp1 = 1.0 / qp1
        ez = np.expm1(-z)
        for k in range(n_gl):
            lk = l_bot + np.log1p((1.0 - gl_u[k]) * ez) * inv_qp1
            if lk < l_top:
                lk = l_top
            elif lk > l_bot:
                lk = l_bot
            s_k = np.exp(c_adi * lk)
            K_k = _cooling_shift_K(lk, S_j, alpha)
            inv_gi = s_k * (inv_ge - K_k)
            if inv_gi <= 0.0:
                frac = 1.0 if want_cdf else 0.0
            elif want_cdf:
                frac = _eval_injection_cdf(1.0 / inv_gi, gamma_m, gamma_max, p, inv_norm)
            else:
                frac = _eval_injection_surv(1.0 / inv_gi, gamma_m, gamma_max, p, inv_norm)
            if frac > 0.0:
                acc += gl_wt[k] * frac
        return acc

    # For z <= 1 (including negative q < -1 where weight peaks at l_top while surviving
    # high-energy electrons peak at l_bot), uniform-in-l panels resolve both ends without bias.
    inv_norm_w = 1.0 / _expm1_over_x(z)
    if z >= -8.0:
        for k in range(n_gl):
            u = gl_u[k]
            lk = l_top + dl * u
            s_k = np.exp(c_adi * lk)
            K_k = _cooling_shift_K(lk, S_j, alpha)
            inv_gi = s_k * (inv_ge - K_k)
            if inv_gi <= 0.0:
                frac = 1.0 if want_cdf else 0.0
            elif want_cdf:
                frac = _eval_injection_cdf(1.0 / inv_gi, gamma_m, gamma_max, p, inv_norm)
            else:
                frac = _eval_injection_surv(1.0 / inv_gi, gamma_m, gamma_max, p, inv_norm)
            if frac > 0.0:
                acc += gl_wt[k] * np.exp(z * u) * frac
        return acc * inv_norm_w

    # Extreme negative z < -8: composite uniform-in-l panels keep |z_sub| <= 8 per panel
    n_sub = int(np.ceil(-z / 8.0))
    if n_sub > 16:
        n_sub = 16
    du_sub = 1.0 / n_sub
    for m in range(n_sub):
        u0 = m * du_sub
        for k in range(n_gl):
            u = u0 + du_sub * gl_u[k]
            zu = z * u
            if zu < -700.0:
                continue
            lk = l_top + dl * u
            s_k = np.exp(c_adi * lk)
            K_k = _cooling_shift_K(lk, S_j, alpha)
            inv_gi = s_k * (inv_ge - K_k)
            if inv_gi <= 0.0:
                frac = 1.0 if want_cdf else 0.0
            elif want_cdf:
                frac = _eval_injection_cdf(1.0 / inv_gi, gamma_m, gamma_max, p, inv_norm)
            else:
                frac = _eval_injection_surv(1.0 / inv_gi, gamma_m, gamma_max, p, inv_norm)
            if frac > 0.0:
                acc += du_sub * gl_wt[k] * np.exp(zu) * frac

    return acc * inv_norm_w


@nb.njit(cache=True)
def _fill_dual_electron_cells_nb(
    g_edge,
    dgamma,
    Rj,
    l_lo,
    l_hi,
    S_j,
    u_j,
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
    t_ref,
    gl_u,
    gl_wt,
    Ne_out,
):
    """Fill cell-averaged ``Ne_out`` via single-branch dual CDF/survival integration."""

    n_gamma = dgamma.shape[0]
    N_tot_u = _integrate_injected_l(l_lo, l_hi, Rj, 1.0, r_B, beta, Gamma, q)
    if N_tot_u <= 0.0:
        for j in range(n_gamma):
            Ne_out[j] = 0.0
        return 0.0

    half = 0.5 * N_tot_u
    c_adi = (2.0 / 3.0) * eta
    qp1 = q + 1.0
    inv_gm = 1.0 / gamma_m
    inv_gmax = 1.0 / gamma_max

    cdf = np.empty(n_gamma + 1, dtype=np.float64)
    surv = np.empty(n_gamma + 1, dtype=np.float64)
    l_top_prev = l_lo
    l_bot_prev = l_lo
    j_mid = n_gamma + 1

    for j in range(n_gamma + 1):
        inv_ge = 1.0 / g_edge[j]
        l_top = _solve_l_for_g0(inv_ge, inv_gmax, l_top_prev, l_hi, S_j, alpha, eta)
        l_top_prev = l_top
        l_bot_lo = l_top if l_top > l_bot_prev else l_bot_prev
        l_bot = _solve_l_for_g0(inv_ge, inv_gm, l_bot_lo, l_hi, S_j, alpha, eta)
        l_bot_prev = l_bot
        dl = l_bot - l_top

        if j_mid > n_gamma:
            c_val = _integrate_injected_l(l_lo, l_top, Rj, 1.0, r_B, beta, Gamma, q)
            if dl > 0.0:
                w_seg = _integrate_injected_l(l_top, l_bot, Rj, 1.0, r_B, beta, Gamma, q)
                c_val += w_seg * _quad_segment_cdf_surv_nb(
                    True,
                    l_top,
                    l_bot,
                    inv_ge,
                    S_j,
                    gamma_m,
                    gamma_max,
                    p,
                    qp1,
                    alpha,
                    c_adi,
                    inv_norm,
                    gl_u,
                    gl_wt,
                )
            cdf[j] = c_val

            if c_val > half:
                j_mid = j
                s_val = _integrate_injected_l(l_bot, l_hi, Rj, 1.0, r_B, beta, Gamma, q)
                if dl > 0.0:
                    w_seg = _integrate_injected_l(l_top, l_bot, Rj, 1.0, r_B, beta, Gamma, q)
                    s_val += w_seg * _quad_segment_cdf_surv_nb(
                        False,
                        l_top,
                        l_bot,
                        inv_ge,
                        S_j,
                        gamma_m,
                        gamma_max,
                        p,
                        qp1,
                        alpha,
                        c_adi,
                        inv_norm,
                        gl_u,
                        gl_wt,
                    )
                surv[j] = s_val
        else:
            s_val = _integrate_injected_l(l_bot, l_hi, Rj, 1.0, r_B, beta, Gamma, q)
            if dl > 0.0:
                w_seg = _integrate_injected_l(l_top, l_bot, Rj, 1.0, r_B, beta, Gamma, q)
                s_val += w_seg * _quad_segment_cdf_surv_nb(
                    False,
                    l_top,
                    l_bot,
                    inv_ge,
                    S_j,
                    gamma_m,
                    gamma_max,
                    p,
                    qp1,
                    alpha,
                    c_adi,
                    inv_norm,
                    gl_u,
                    gl_wt,
                )
            surv[j] = s_val

    for j in range(n_gamma):
        if j + 1 < j_mid:
            diff = cdf[j + 1] - cdf[j]
        elif j >= j_mid:
            diff = surv[j] - surv[j + 1]
        else:
            diff = N_tot_u - cdf[j] - surv[j + 1]
        Ne_out[j] = (R_inj0 * diff / dgamma[j]) if diff > 0.0 else 0.0

    return R_inj0 * cdf[0]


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
    inv_norm = 1.0 / ((gamma_m**om) * lg_tot * _expm1_over_x(om * lg_tot))

    n_t = R_targets.shape[0]
    Ne_out = np.zeros((n_t, n_gamma), dtype=np.float64)
    N_below = np.zeros(n_t, dtype=np.float64)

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

        N_below[m] = _fill_dual_electron_cells_nb(
            g_edge,
            dgamma,
            Rj,
            l_lo,
            l_hi,
            S_j,
            u_j,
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
            t_ref,
            gl_u,
            gl_wt,
            Ne_out[m],
        )

    return gamma_grid, dgamma, Ne_out, N_below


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
    return_below=False,
):
    r"""Solve electron cooling and injection via exact analytic-split characteristics.

    Integrates the exact cooling trajectories of
    :math:`\mathrm{d}(1/\gamma'_e)/\mathrm{d}R = c_{\rm syn} B'(R)^2 + \frac{2\eta_{\rm adi}}{3R}(1/\gamma'_e)`
    for power-law injection :math:`Q(\gamma'_e, t') \propto (\gamma'_e/\gamma'_m)^{-p}`
    with total injection rate :math:`R_{\rm inj}(t') = R_{\rm inj,0} (t'/t'_0)^q`
    over ``[r_start, min(R_j, R_inj_stop)]``.

    Returns ``(gamma_grid, dgamma, Ne_grid)`` (or ``(gamma_grid, dgamma,
    Ne_grid, N_below)`` when ``return_below=True``) where ``Ne_grid`` has shape
    ``(len(R_targets), n_gamma)`` and stores cell-averaged :math:`\mathrm{d}N'_e/\mathrm{d}\gamma'_e`,
    and ``N_below`` stores the number of electrons that have cooled below the
    lowest cell edge ``g_edge[0]``.
    """

    R_arr = np.ascontiguousarray(np.atleast_1d(np.asarray(R_targets, dtype=np.float64)))
    gl_u, gl_wt = get_gauss_legendre_unit(n_quad)

    gamma_grid, dgamma, Ne_out, N_below = _solve_electron_distribution_nb(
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

    if return_below:
        return gamma_grid, dgamma, Ne_out, N_below

    return gamma_grid, dgamma, Ne_out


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
    """Solve cooled electrons on their exact active support at ``Rj`` and return ``P'(nu')``."""

    n_nu = nu_grid.shape[0]
    if dR_start <= 0.0 or dR_inj_stop <= 0.0:
        return np.zeros(n_nu, dtype=np.float64)

    beta = np.sqrt(1.0 - 1.0 / (Gamma * Gamma))
    eta = 1.0 if adiabatic else 0.0
    c_adi = (2.0 / 3.0) * eta
    syn_const = SYNCHROTRON_COOL_CONST / (beta * Gamma)
    alpha = 1.0 - 2.0 * b - c_adi
    t_ref = r_B / (beta * C_LIGHT * Gamma)

    # Cancellation-free log ratios for both ultra-early onset and thin post-injection layers
    log_ratio_j = np.log1p(dR_start / r_start)
    l_lo = -log_ratio_j
    l_hi = -np.log1p(y_post / (r_start + dR_inj_stop)) if y_post > 0.0 else 0.0
    Bj = B0 * ((Rj / r_B) ** (-b))
    S_j = syn_const * Bj * Bj * Rj
    u_j = Rj / r_B

    # Analytic minimum and maximum Lorentz factors present at Rj
    inv_g_lo_act = np.exp(-c_adi * l_lo) / gamma_m + _cooling_shift_K(l_lo, S_j, alpha)
    inv_g_hi_act = np.exp(-c_adi * l_hi) / gamma_max + _cooling_shift_K(l_hi, S_j, alpha)
    g_lo_act = 1.0 / inv_g_lo_act if inv_g_lo_act > 0.0 else gamma_m
    g_hi_act = 1.0 / inv_g_hi_act if inv_g_hi_act > 0.0 else gamma_max

    if g_hi_act <= 1.0:
        return np.zeros(n_nu, dtype=np.float64)

    if g_lo_act > 1.0 and g_hi_act <= g_lo_act * (1.0 + 1.0e-12):
        N_tot = _integrate_injected_l(l_lo, l_hi, Rj, R_inj0, r_B, beta, Gamma, q)
        g_arr = np.empty(1, dtype=np.float64)
        dg_arr = np.empty(1, dtype=np.float64)
        Ne_arr = np.empty(1, dtype=np.float64)
        g_arr[0] = 0.5 * (g_lo_act + g_hi_act)
        dg_arr[0] = 1.0
        Ne_arr[0] = N_tot
        return compute_comoving_power(
            nu_grid, Bj, g_arr, dg_arr, Ne_arr, log_x_min, inv_dlog_x, log_exp_F_tab
        )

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

    om = 1.0 - p
    lg_tot = np.log(gamma_max / gamma_m)
    inv_norm = 1.0 / ((gamma_m**om) * lg_tot * _expm1_over_x(om * lg_tot))

    Ne = np.empty(n_gamma, dtype=np.float64)
    _fill_dual_electron_cells_nb(
        g_edge,
        dgamma,
        Rj,
        l_lo,
        l_hi,
        S_j,
        u_j,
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
        t_ref,
        gl_u,
        gl_wt,
        Ne,
    )

    return compute_comoving_power(
        nu_grid, Bj, gamma_grid, dgamma, Ne, log_x_min, inv_dlog_x, log_exp_F_tab
    )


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
                        out[i] = _geom_interp_nb(N_grid[idx], N_grid[idx + 1], pos_f - idx)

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

    Returns photon flux density in :math:`\mathrm{ph\,cm^{-2}\,s^{-1}\,keV^{-1}}`.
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
        or not (int(n_gamma) >= 10 and int(n_quad) >= 4 and int(n_energy) >= 4)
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
    x = om * lg
    if abs(x) < 1.0e-5:
        expm1_over_x = 1.0 + x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0)))
    else:
        expm1_over_x = float(np.expm1(x) / x)

    return (float(gamma_m) ** om) * lg * expm1_over_x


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
def _find_nearest_sorted(arr, target):
    """Binary search for the index in ascending ``arr`` closest to ``target``."""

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
    """Build a batch-invariant anchored log-``dR`` lattice with post-injection cooling sub-lattice.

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
    """Evaluate spherical-shell EATS synchrotron photon spectrum across unique observer epochs."""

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

    # Full-shell default enforces theta <= pi (cos(theta) >= -1) via theta_eff = pi.
    # Keep delta_th = (theta_denom - 1) explicit so tiny theta_j avoids 1 + eps cancellation.
    theta_eff = theta_j if theta_j > 0.0 else np.pi
    sin_half = np.sin(0.5 * theta_eff)
    delta_th = 2.0 * beta * Gamma * Gamma * (1.0 + beta) * sin_half * sin_half

    pts_per_dec_r = n_radius / 3.0
    if pts_per_dec_r < 8.0:
        pts_per_dec_r = 8.0
    dlog_dR = np.log(10.0) / pts_per_dec_r
    log_R0 = np.log(R_0)

    pts_per_dec_y = n_radius / 6.0
    if pts_per_dec_y < 8.0:
        pts_per_dec_y = 8.0
    dlog_y = np.log(10.0) / pts_per_dec_y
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

    if n_valid_ep == 0:
        for i in range(n_pts):
            out[i] = np.nan
        return out

    # Global energy bounds across all valid requested points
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
    nu_base = KEV_TO_HZ * (1.0 + redshift) / (Gamma * (1.0 + beta))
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

    # 1. Solve electron cooling + comoving power P'(nu', R_i) on anchored lattice nodes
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

    # 2. Integrate EATS over [R_min, R_max] for each unique observer epoch
    eats_pref_base = (
        (1.0 + redshift) * Gamma * (1.0 + beta) * (1.0 + beta) / (8.0 * np.pi * beta * DL * DL)
    )
    n_e_gl = eats_u.shape[0]
    n_sub_gl = sub_u.shape[0]
    n_nu_last = n_nu - 1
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
            E_eval = E_uniq
        else:
            n_ek = n_ek_lat
            log_E_lo = m_e_lo * dlog_e_lat
            E_eval = np.empty(n_ek, dtype=np.float64)
            for m in range(n_ek):
                E_eval[m] = np.exp(log_E_lo + m * dlog_e_lat)

        # Build cancellation-free EATS quadrature nodes:
        #   - Active injection [R_min, min(R_max, R_inj_stop)] in ln(R)
        #   - Post-injection [max(R_min, R_inj_stop), R_max] in w = ln(y + delta_0)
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

        # Bracket quadrature nodes within epoch k's lattice span [s_idx, e_idx]
        r_idx_q = np.empty(n_tot_q, dtype=np.int64)
        r_frac_q = np.empty(n_tot_q, dtype=np.float64)
        s_idx = start_idx_ep[k]
        e_idx = end_idx_ep[k]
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
                    p1 = _geom_interp_nb(P_tab[j0, j_nu], P_tab[j0, j_nu + 1], f_nu)
                    p_val = fr * p1
                else:
                    p0 = _geom_interp_nb(P_tab[ri, j_nu], P_tab[ri, j_nu + 1], f_nu)
                    p1 = _geom_interp_nb(P_tab[ri + 1, j_nu], P_tab[ri + 1, j_nu + 1], f_nu)
                    p_val = _geom_interp_nb(p0, p1, fr)

                acc += W_q[qi] * p_val

            F_nu = pref_k * acc
            N_eval[m] = F_nu / (H_PLANCK * Em)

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
                        out[i] = _geom_interp_nb(N_eval[idx], N_eval[idx + 1], pos_f - idx)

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
    return_below=False,
):
    r"""Compute comoving electron spectra :math:`\mathrm{d}N'_e/\mathrm{d}\gamma'_e` for ``eatssync``.

    Args:
        coord: Scalar or array of epochs/radii interpreted by ``coord_type``:
            ``'t_src'`` (source-frame elapsed time since ``R_0`` in s, as in Yan et al. 2024 Fig. 2d),
            ``'t_obs'`` (observer-frame elapsed time since injection onset in s),
            or ``'R'`` (shell radius in cm, strictly ``> R_0``).
        return_below: If ``True``, append the count of electrons cooled below
            the lowest grid edge ``g_edge[0]``.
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
        or not (
            int(n_gamma) >= 10
            and int(n_quad) >= 4
            and int(n_radius) >= 16
            and int(n_eats) >= 8
            and int(n_energy) >= 4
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
