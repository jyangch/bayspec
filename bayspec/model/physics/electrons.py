"""Comoving electron continuity solver under radiative and adiabatic cooling.

Implements exact analytic-split characteristic trajectories and dual
CDF/survival finite-volume quadrature for power-law electron injection in a
decaying magnetic field, decoupled from specific photon emission mechanisms.
"""

import numba as nb
import numpy as np

from .radiation import (
    C_LIGHT,
    MIN_N_GAMMA,
    MIN_N_QUAD,
    SYNCHROTRON_COOL_CONST,
    expm1_over_x,
    get_gauss_legendre_unit,
)

NORM_MODES = ('rate', 'Q0_s', 'Q0_cm')

# -- Characteristic cooling trajectory primitives --


@nb.njit(cache=True)
def _cooling_shift_K(ln_ratio, S_j, alpha):
    """Evaluate radiative cooling shift ``K(R_k -> R_j)`` for ``ln_ratio <= 0``."""

    if ln_ratio >= 0.0:
        return 0.0

    return S_j * (-ln_ratio) * expm1_over_x(alpha * ln_ratio)


@nb.njit(cache=True)
def _invert_cooling_K(K, S_j, alpha):
    """Invert ``_cooling_shift_K`` to return ``ln(R_k / R_j) <= 0``.

    The series branch covers ``alpha * y`` near zero, ``alpha == 0`` included;
    elsewhere ``log1p`` stays accurate for any small ``alpha``.
    """

    if K <= 0.0 or S_j <= 0.0:
        return 0.0

    y = K / S_j
    ax = alpha * y
    if abs(ax) < 1.0e-6:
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


# -- Electron injection primitives and kinematic conversions --


@nb.njit(cache=True)
def _eval_injection_cdf(g, gamma_m, gamma_max, p, inv_norm):
    """Evaluate cumulative fraction of injected electrons with Lorentz factor ``<= g``."""

    if g <= gamma_m:
        return 0.0

    if g >= gamma_max:
        return 1.0

    # dimensionless shifted form cancels gamma_m**(1-p) and keeps all exponents <= 0.
    om = 1.0 - p
    lg_lo = np.log(g / gamma_m)
    if om <= 0.0:
        return lg_lo * expm1_over_x(om * lg_lo) * inv_norm

    lg_hi = np.log(gamma_max / g)
    return np.exp(-om * lg_hi) * lg_lo * expm1_over_x(-om * lg_lo) * inv_norm


@nb.njit(cache=True)
def _eval_injection_surv(g, gamma_m, gamma_max, p, inv_norm):
    """Evaluate survival fraction of injected electrons with Lorentz factor ``> g``."""

    if g <= gamma_m:
        return 1.0

    if g >= gamma_max:
        return 0.0

    om = 1.0 - p
    lg_hi = np.log(gamma_max / g)
    if om <= 0.0:
        lg_lo = np.log(g / gamma_m)
        return np.exp(om * lg_lo) * lg_hi * expm1_over_x(om * lg_hi) * inv_norm

    return lg_hi * expm1_over_x(-om * lg_hi) * inv_norm


@nb.njit(cache=True)
def _integrate_injected_l(la, lb, Rj, R_inj0, r_ref, beta, Gamma, q):
    """Integrate injected electrons over ``[Rj * exp(la), Rj * exp(lb)]``."""

    if lb <= la:
        return 0.0

    t_ref = r_ref / (beta * C_LIGHT * Gamma)
    ua = (Rj / r_ref) * np.exp(la)
    qp1 = q + 1.0
    dl = lb - la

    return R_inj0 * t_ref * (ua**qp1) * dl * expm1_over_x(qp1 * dl)


def _powerlaw_gamma_integral(gamma_m, gamma_max, p):
    r"""Integrate :math:`\gamma^{-p}` over ``[gamma_m, gamma_max]`` smoothly."""

    om = 1.0 - float(p)
    lg = float(np.log(gamma_max / gamma_m))

    return (float(gamma_m) ** om) * lg * expm1_over_x(om * lg)


def convert_injection_norm(value, from_mode, to_mode, gamma_m, gamma_max, Gamma, p):
    r"""Convert electron injection normalization between supported modes.

    Args:
        value: Normalization value in ``from_mode``.
        from_mode: Source convention, one of ``'rate'`` (total comoving rate
            :math:`R_{\rm inj,0}` in :math:`\mathrm{s}^{-1}`), ``'Q0_s'``
            (:math:`Q_0` in :math:`Q(\gamma'_e, t') = Q_0 (t'/t'_0)^q \gamma_e^{\prime -p}`,
            :math:`\mathrm{s}^{-1}`), or ``'Q0_cm'`` (:math:`Q_0` in
            :math:`Q'(\gamma'_e, R) = Q_0 (R/R_0)^q \gamma_e^{\prime -p}`,
            :math:`\mathrm{cm}^{-1}`, Yan et al. 2024).
        to_mode: Target convention (``'rate'``, ``'Q0_s'``, or ``'Q0_cm'``).
        gamma_m: Minimum injected Lorentz factor.
        gamma_max: Maximum injected Lorentz factor.
        Gamma: Bulk Lorentz factor.
        p: Injected electron power-law index.

    Returns:
        Converted normalization value as a Python ``float``.

    Raises:
        ValueError: If ``from_mode`` or ``to_mode`` is unsupported.
    """

    if from_mode not in NORM_MODES or to_mode not in NORM_MODES:
        raise ValueError(
            f'norm_mode must be one of {NORM_MODES}, got from_mode={from_mode!r}, '
            f'to_mode={to_mode!r}'
        )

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
def convert_tobs_to_radius(t_obs, Gamma, redshift, r_start):
    """Map observer elapsed time ``t_obs`` (s) to emission radius ``R`` (cm)."""

    beta = np.sqrt(1.0 - 1.0 / (Gamma * Gamma))
    # identity: 1 / (1 - beta) = Gamma^2 * (1 + beta) avoids cancellation at large Gamma
    dr_per_s = beta * (1.0 + beta) * Gamma * Gamma * C_LIGHT / (1.0 + redshift)

    return r_start + dr_per_s * t_obs


# -- Dual CDF/survival finite-volume electron PDE solver --


@nb.njit(cache=True)
def _calc_cooling_coefficients_nb(Gamma, b, adiabatic):
    """Return ``(beta, eta, syn_const, alpha)`` of the cooling characteristics."""

    beta = np.sqrt(1.0 - 1.0 / (Gamma * Gamma))
    eta = 1.0 if adiabatic else 0.0
    syn_const = SYNCHROTRON_COOL_CONST / (beta * Gamma)
    alpha = 1.0 - 2.0 * b - (2.0 / 3.0) * eta

    return beta, eta, syn_const, alpha


@nb.njit(cache=True)
def _injection_inv_norm_nb(gamma_m, gamma_max, p):
    """Return the inverse normalization of the shifted injection CDF/survival."""

    a_om = abs(1.0 - p)
    lg_tot = np.log(gamma_max / gamma_m)

    return 1.0 / (lg_tot * expm1_over_x(-a_om * lg_tot))


@nb.njit(cache=True, inline='always')
def _injected_fraction_nb(want_cdf, lk, inv_ge, S_j, gamma_m, gamma_max, p, alpha, c_adi, inv_norm):
    """Return the injection CDF or survival fraction mapped onto ``inv_ge`` from ``lk``."""

    inv_gi = np.exp(c_adi * lk) * (inv_ge - _cooling_shift_K(lk, S_j, alpha))
    if inv_gi <= 0.0:
        return 1.0 if want_cdf else 0.0
    if want_cdf:
        return _eval_injection_cdf(1.0 / inv_gi, gamma_m, gamma_max, p, inv_norm)

    return _eval_injection_surv(1.0 / inv_gi, gamma_m, gamma_max, p, inv_norm)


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
    """Integrate ``c_inj`` or ``s_inj`` over ``[l_top, l_bot]`` with exact weight."""

    dl = l_bot - l_top
    z = qp1 * dl
    n_gl = gl_u.shape[0]
    acc = 0.0

    # for large positive z = (q+1)*dl, both weight and surviving high-energy electrons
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
            frac = _injected_fraction_nb(
                want_cdf, lk, inv_ge, S_j, gamma_m, gamma_max, p, alpha, c_adi, inv_norm
            )
            if frac > 0.0:
                acc += gl_wt[k] * frac
        return acc

    # for z <= 1 (including negative q < -1 where weight peaks at l_top while surviving
    # high-energy electrons peak at l_bot), uniform-in-l panels resolve both ends without bias.
    inv_norm_w = 1.0 / expm1_over_x(z)
    if z >= -8.0:
        for k in range(n_gl):
            u = gl_u[k]
            lk = l_top + dl * u
            frac = _injected_fraction_nb(
                want_cdf, lk, inv_ge, S_j, gamma_m, gamma_max, p, alpha, c_adi, inv_norm
            )
            if frac > 0.0:
                acc += gl_wt[k] * np.exp(z * u) * frac
        return acc * inv_norm_w

    # extreme negative z < -8: composite uniform-in-l panels keep |z_sub| <= 8 per panel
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
            frac = _injected_fraction_nb(
                want_cdf, lk, inv_ge, S_j, gamma_m, gamma_max, p, alpha, c_adi, inv_norm
            )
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

        w_seg = (
            _integrate_injected_l(l_top, l_bot, Rj, 1.0, r_B, beta, Gamma, q) if dl > 0.0 else 0.0
        )

        # CDF from below until it passes half the total, survival from above afterwards
        if j_mid > n_gamma:
            c_val = _integrate_injected_l(l_lo, l_top, Rj, 1.0, r_B, beta, Gamma, q)
            if dl > 0.0:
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

        if j >= j_mid:
            s_val = _integrate_injected_l(l_bot, l_hi, Rj, 1.0, r_B, beta, Gamma, q)
            if dl > 0.0:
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
def _solve_electrons_on_support_nb(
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
):
    """Solve cooled electrons on the active Lorentz-factor support at ``Rj``.

    Returns ``(gamma_grid, dgamma, Ne, Bj)``: ``n_gamma`` equal-log cells
    spanning the analytic minimum and maximum Lorentz factors present at
    ``Rj``, the cell-averaged spectrum and the field in G. Without electrons
    above ``gamma = 1`` the arrays are empty and ``Bj = 0``.
    """

    no_cells = np.empty(0, dtype=np.float64)
    if dR_start <= 0.0 or dR_inj_stop <= 0.0:
        return no_cells, no_cells, no_cells, 0.0

    beta, eta, syn_const, alpha = _calc_cooling_coefficients_nb(Gamma, b, adiabatic)
    c_adi = (2.0 / 3.0) * eta

    # cancellation-free log ratios for both ultra-early onset and thin post-injection layers
    log_ratio_j = np.log1p(dR_start / r_start)
    l_lo = -log_ratio_j
    l_hi = -np.log1p(y_post / (r_start + dR_inj_stop)) if y_post > 0.0 else 0.0
    Bj = B0 * ((Rj / r_B) ** (-b))
    S_j = syn_const * Bj * Bj * Rj

    # analytic minimum and maximum Lorentz factors present at Rj
    inv_g_lo_act = np.exp(-c_adi * l_lo) / gamma_m + _cooling_shift_K(l_lo, S_j, alpha)
    inv_g_hi_act = np.exp(-c_adi * l_hi) / gamma_max + _cooling_shift_K(l_hi, S_j, alpha)
    g_lo_act = 1.0 / inv_g_lo_act if inv_g_lo_act > 0.0 else gamma_m
    g_hi_act = 1.0 / inv_g_hi_act if inv_g_hi_act > 0.0 else gamma_max

    if g_hi_act <= 1.0:
        return no_cells, no_cells, no_cells, 0.0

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

    inv_norm = _injection_inv_norm_nb(gamma_m, gamma_max, p)
    Ne = np.empty(n_gamma, dtype=np.float64)
    _fill_dual_electron_cells_nb(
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

    return gamma_grid, dgamma, Ne, Bj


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
    """Solve exact analytic-split conservative electron cooling across ``R_targets``."""

    beta, eta, syn_const, alpha = _calc_cooling_coefficients_nb(Gamma, b, adiabatic)

    # equal-log Lorentz factor grid and finite-volume cell edges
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

    inv_norm = _injection_inv_norm_nb(gamma_m, gamma_max, p)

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

        N_below[m] = _fill_dual_electron_cells_nb(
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
            Ne_out[m],
        )

    return gamma_grid, dgamma, Ne_out, N_below


def _is_valid_grid_count(val, min_n):
    """Return True when ``val`` is a non-boolean integer ``>= min_n``."""

    return (
        not isinstance(val, (bool, np.bool_))
        and isinstance(val, (int, np.integer))
        and int(val) >= min_n
    )


def validate_electron_domain(
    *,
    B0,
    b,
    gamma_m,
    gamma_max,
    Gamma,
    p,
    q,
    r_0,
    r_start,
    gamma_min,
    n_gamma,
    n_quad,
    adiabatic=True,
    redshift=None,
):
    """Validate physical parameter bounds for electron-distribution solvers."""

    if not isinstance(adiabatic, (bool, np.bool_)):
        raise ValueError(f'adiabatic must be bool, got {adiabatic!r}')
    if not (np.isfinite(Gamma) and Gamma > 1.0):
        raise ValueError(f'Gamma must be finite and > 1, got {Gamma}')
    if not (np.isfinite(B0) and B0 > 0.0):
        raise ValueError(f'B0 must be finite and > 0, got {B0}')
    if not (np.isfinite(b) and np.isfinite(p) and np.isfinite(q)):
        raise ValueError(f'b, p, and q must be finite, got b={b}, p={p}, q={q}')
    if not (np.isfinite(gamma_min) and gamma_min > 0.0):
        raise ValueError(f'gamma_min must be finite and > 0, got {gamma_min}')
    if not (np.isfinite(gamma_m) and np.isfinite(gamma_max) and 1.0 <= gamma_m < gamma_max):
        raise ValueError(
            f'require finite 1 <= gamma_m < gamma_max, got gamma_m={gamma_m}, gamma_max={gamma_max}'
        )
    if not gamma_min < gamma_max:
        raise ValueError(
            f'gamma_min must be < gamma_max, got gamma_min={gamma_min}, gamma_max={gamma_max}'
        )
    if not (np.isfinite(r_0) and r_0 > 0.0 and np.isfinite(r_start) and r_start > 0.0):
        raise ValueError(
            f'r_0 and r_start must be finite and > 0, got r_0={r_0}, r_start={r_start}'
        )
    if redshift is not None and not (np.isfinite(redshift) and redshift > 0.0):
        raise ValueError(f'redshift must be finite and > 0, got {redshift}')
    if not _is_valid_grid_count(n_gamma, MIN_N_GAMMA):
        raise ValueError(f'n_gamma must be an integer >= {MIN_N_GAMMA}, got {n_gamma!r}')
    if not _is_valid_grid_count(n_quad, MIN_N_QUAD):
        raise ValueError(f'n_quad must be an integer >= {MIN_N_QUAD}, got {n_quad!r}')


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

    .. math::

        \mathrm{d}(1/\gamma'_e)/\mathrm{d}R
        = c_{\rm syn} B'(R)^2 + \frac{2\eta_{\rm adi}}{3R}(1/\gamma'_e)

    for power-law injection :math:`Q(\gamma'_e, t') \propto (\gamma'_e/\gamma'_m)^{-p}`
    with total injection rate :math:`R_{\rm inj}(t') = R_{\rm inj,0} (t'/t'_0)^q`
    over ``[r_start, min(R_j, R_inj_stop)]``.

    Returns ``(gamma_grid, dgamma, Ne_grid)`` (or ``(gamma_grid, dgamma,
    Ne_grid, N_below)`` when ``return_below=True``) where ``Ne_grid`` has shape
    ``(len(R_targets), n_gamma)`` and stores cell-averaged
    :math:`\mathrm{d}N'_e/\mathrm{d}\gamma'_e`, and ``N_below`` stores the number
    of electrons that have cooled below the lowest cell edge ``g_edge[0]``.
    """

    validate_electron_domain(
        B0=float(B0),
        b=float(b),
        gamma_m=float(gamma_m),
        gamma_max=float(gamma_max),
        Gamma=float(Gamma),
        p=float(p),
        q=float(q),
        r_0=float(r_B),
        r_start=float(r_start),
        gamma_min=float(gamma_min),
        n_gamma=n_gamma,
        n_quad=n_quad,
        adiabatic=adiabatic,
    )
    if not (np.isfinite(float(R_inj0)) and float(R_inj0) >= 0.0):
        raise ValueError(f'R_inj0 must be finite and >= 0, got {R_inj0}')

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


__all__ = [
    'convert_injection_norm',
    'convert_tobs_to_radius',
    'solve_electron_distribution',
]
