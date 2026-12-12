"""Microphysical synchrotron radiation kernels and numerical quadrature helpers.

Re-exports the CGS constants of :mod:`bayspec.util.const` and provides
the synchrotron prefactors, cached Gauss-Legendre unit-interval nodes,
the single-electron synchrotron function
:math:`F(x) = x \\int_x^\\infty K_{5/3}(t)\\,\\mathrm{d}t`, and comoving
synchrotron power convolution over arbitrary electron distributions.
"""

import numba as nb
import numpy as np
from scipy.special import gamma as scipy_gamma, kve

from ...util.const import (
    C_LIGHT,
    ERG_S_CM2_HZ_TO_MJY,
    H_PLANCK,
    KEV_TO_ERG,
    KEV_TO_HZ,
    M_ELECTRON,
    Q_ELECTRON,
    SIGMA_T,
)

# -- Synchrotron prefactors and shared numerical limits --

# derived synchrotron CGS prefactors.
# following Yan et al. (2024) Eqs. (2) & (5), single-electron emission uses
# sin(alpha_p) = 1 while radiative cooling uses the isotropic pitch-angle
# average <sin^2(alpha_p)> = 2/3, giving P_emit / P_cool = 3/2.
SYNCHROTRON_POWER_CONST = np.sqrt(3.0) * Q_ELECTRON**3 / (M_ELECTRON * C_LIGHT**2)
SYNCHROTRON_NU_C_CONST = 3.0 * Q_ELECTRON / (4.0 * np.pi * M_ELECTRON * C_LIGHT)
SYNCHROTRON_COOL_CONST = SIGMA_T / (6.0 * np.pi * M_ELECTRON * C_LIGHT**2)

# minimum numerical grid resolutions shared by physics kernels and model wrappers
MIN_N_GAMMA = 10
MIN_N_QUAD = 4
MIN_N_RADIUS = 16
MIN_N_EATS = 8
MIN_N_ENERGY = 4

# small-x asymptotic coefficients for F(x) = x * int_x^inf K_{5/3}(t) dt
_GAMMA_ONE_THIRD = float(scipy_gamma(1.0 / 3.0))
_F_SMALL_C1 = float(4.0 * np.pi / (np.sqrt(3.0) * _GAMMA_ONE_THIRD) * (0.5 ** (1.0 / 3.0)))
_F_SMALL_C2 = float(0.5 * _GAMMA_ONE_THIRD * (0.5 ** (2.0 / 3.0)))
_SQRT_HALF_PI = float(np.sqrt(0.5 * np.pi))

# large-x asymptotic series coefficients of e^x * int_x^inf K_{5/3}(t) dt in powers of 1/x
_F_LARGE_C1 = 55.0 / 72.0
_F_LARGE_C2 = -10151.0 / 10368.0
_F_LARGE_C3 = 5265415.0 / 2239488.0

_F_TABLE_X_MIN = 1.0e-8
_F_TABLE_X_MAX = 100.0
_F_ASYM_LOW_MAX = 1.0e-4
_F_ASYM_HIGH_MIN = 60.0
_F_ASYM_BUILD = 200.0
_F_TABLE_CACHE = None
_GL_CACHE = {}


# -- Shared numerical primitives --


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


# 64-point Gauss-Legendre nodes on [0, 1] for exact intermediate-x fallback outside custom tables
_F_FALLBACK_U, _F_FALLBACK_W = get_gauss_legendre_unit(64)


@nb.njit(cache=True)
def expm1_over_x(x):
    """Compute ``(exp(x) - 1) / x`` smoothly across ``x = 0``."""

    if abs(x) < 1.0e-5:
        return 1.0 + x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0)))

    return np.expm1(x) / x


@nb.njit(cache=True, inline='always')
def geom_interp_nb(v0, v1, f):
    """Interpolate ``v0`` and ``v1`` log-linearly on ``[0, inf)^2``."""

    if f <= 0.0:
        return v0
    if f >= 1.0:
        return v1
    if v0 > 0.0 and v1 > 0.0:
        return np.exp(np.log(v0) + f * (np.log(v1) - np.log(v0)))

    return 0.0


# -- Single-electron synchrotron kernel F(x) --


def _synchrotron_g_asym(x_val):
    r"""Evaluate large-``x`` asymptotic form of the scaled synchrotron tail.

    Approximates :math:`e^x \int_x^\infty K_{5/3}(t)\,\mathrm{d}t` for large ``x``.
    """

    inv_x = 1.0 / x_val

    return np.sqrt(0.5 * np.pi * inv_x) * (
        1.0 + inv_x * (_F_LARGE_C1 + inv_x * (_F_LARGE_C2 + inv_x * _F_LARGE_C3))
    )


def _integ_k53_panels(log_edges, gl_x, gl_w):
    r"""Integrate scaled :math:`K_{5/3}` on log panels with Gauss-Legendre nodes.

    Returns ``(seg, decay)`` with ``seg[k]`` the integral
    :math:`e^{x_k} \int_{x_k}^{x_{k+1}} K_{5/3}(t)\,\mathrm{d}t` over the panel
    edges ``x = exp(log_edges)`` and ``decay[k] = exp(x_k - x_{k+1})``.
    """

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

    return seg, np.exp(-np.diff(x_edges))


def _accumulate_scaled_tail(seg, decay, g_end):
    """Run ``g[k] = seg[k] + decay[k] * g[k + 1]`` backward from ``g[-1] = g_end``."""

    g = np.empty(seg.shape[0] + 1, dtype=np.float64)
    g[-1] = g_end
    for k in range(seg.shape[0] - 1, -1, -1):
        g[k] = seg[k] + decay[k] * g[k + 1]

    return g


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
        raise ValueError(f'n_pts must be at least 2, got {n_pts}')
    if not (np.isfinite(x_min) and np.isfinite(x_max) and 0.0 < x_min < x_max):
        raise ValueError(f'require finite 0 < x_min < x_max, got x_min={x_min}, x_max={x_max}')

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

        # seed top low-region node by integrating from x[n_low - 1] up to _F_ASYM_BUILD
        x_top_low = float(x_low[-1])
        n_tail = max(
            64,
            int(120.0 * np.log10(_F_ASYM_BUILD / x_top_low)) + 1,
            int(np.ceil((_F_ASYM_BUILD - x_top_low) / 10.0)) + 1,
        )
        log_t_tail = np.linspace(
            float(log_x_low[-1]), np.log(_F_ASYM_BUILD), n_tail, dtype=np.float64
        )
        seg_tail, decay_tail = _integ_k53_panels(log_t_tail, gl_x, gl_w)
        g_asym_top = float(_synchrotron_g_asym(_F_ASYM_BUILD))
        g_tab[n_low - 1] = _accumulate_scaled_tail(seg_tail, decay_tail, g_asym_top)[0]

        if n_low > 1:
            seg, decay = _integ_k53_panels(log_x_low, gl_x, gl_w)
            # panels wider than dx = 10 are re-split so each sub-panel stays well resolved
            for k in np.flatnonzero(np.diff(x_low) > 10.0):
                n_sub = max(1, int(np.ceil((x_low[k + 1] - x_low[k]) / 10.0)))
                log_sub = np.linspace(
                    np.log(x_low[k]), np.log(x_low[k + 1]), n_sub + 1, dtype=np.float64
                )
                seg[k] = _accumulate_scaled_tail(*_integ_k53_panels(log_sub, gl_x, gl_w), 0.0)[0]
            g_tab[:n_low] = _accumulate_scaled_tail(seg, decay, g_tab[n_low - 1])

    log_exp_F_tab = log_x + np.log(g_tab)
    inv_dlog_x = float((n_pts - 1) / (log_x_max - log_x_min))

    return log_x_min, inv_dlog_x, np.ascontiguousarray(log_exp_F_tab, dtype=np.float64)


def get_synchrotron_F_table():
    """Return the cached synchrotron ``F(x)`` lookup table, building it once."""

    global _F_TABLE_CACHE
    if _F_TABLE_CACHE is None:
        _F_TABLE_CACHE = build_synchrotron_F_table()

    return _F_TABLE_CACHE


@nb.njit(cache=True, inline='never')
def _eval_synchrotron_F_exact_nb(x):
    """Evaluate exact positive quadrature of ``F(x)`` outside table bounds."""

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
def _eval_synchrotron_F_scalar(x, log_x_min, inv_dlog_x, log_exp_F_tab):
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

    # outside the table: only use asymptotics inside their verified validity domains
    if x < _F_ASYM_LOW_MAX:
        x_cbrt = x ** (1.0 / 3.0)
        return _F_SMALL_C1 * x_cbrt * (1.0 - _F_SMALL_C2 * x_cbrt * x_cbrt)

    if x >= _F_ASYM_HIGH_MIN:
        inv_x = 1.0 / x
        return (
            _SQRT_HALF_PI
            * np.sqrt(x)
            * np.exp(-x)
            * (1.0 + inv_x * (_F_LARGE_C1 + inv_x * (_F_LARGE_C2 + inv_x * _F_LARGE_C3)))
        )

    return _eval_synchrotron_F_exact_nb(x)


@nb.njit(cache=True)
def _eval_synchrotron_F_array(x_arr, log_x_min, inv_dlog_x, log_exp_F_tab):
    """Evaluate ``F(x)`` across a 1D array using Numba."""

    n = x_arr.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = _eval_synchrotron_F_scalar(x_arr[i], log_x_min, inv_dlog_x, log_exp_F_tab)

    return out


def eval_synchrotron_F(x):
    """Evaluate the synchrotron function ``F(x)`` for scalar or array ``x``."""

    log_x_min, inv_dlog_x, log_exp_F_tab = get_synchrotron_F_table()
    x_arr = np.asarray(x, dtype=np.float64)
    scalar = x_arr.ndim == 0
    if scalar:
        return float(_eval_synchrotron_F_scalar(float(x_arr), log_x_min, inv_dlog_x, log_exp_F_tab))

    flat = _eval_synchrotron_F_array(
        np.ascontiguousarray(x_arr.ravel()), log_x_min, inv_dlog_x, log_exp_F_tab
    )

    return flat.reshape(x_arr.shape)


# -- Comoving synchrotron power synthesis --


@nb.njit(cache=True)
def compute_comoving_power(
    nu_prime, B_prime, gamma_grid, dgamma, Ne, log_x_min, inv_dlog_x, log_exp_F_tab
):
    r"""Compute comoving synchrotron power :math:`P'(\nu')` in CGS units.

    Returns spectral power in erg s\ :sup:`-1` Hz\ :sup:`-1` at frequencies
    ``nu_prime`` (Hz) for magnetic field ``B_prime`` (G).
    """

    n_nu = nu_prime.shape[0]
    n_g = gamma_grid.shape[0]
    P_prime = np.zeros(n_nu, dtype=np.float64)

    if B_prime <= 0.0:
        return P_prime

    pref = SYNCHROTRON_POWER_CONST * B_prime
    nu_c_base = SYNCHROTRON_NU_C_CONST * B_prime

    # pre-filter populated electron bins and precompute weights and inverse nu_c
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
                acc += weights[j] * _eval_synchrotron_F_scalar(
                    x, log_x_min, inv_dlog_x, log_exp_F_tab
                )
        P_prime[i] = pref * acc

    return P_prime


def phtspec_to_flux_density(E, phtspec, unit='mJy'):
    r"""Convert photon spectrum :math:`N(E)` to flux density :math:`F_\nu`.

    Args:
        E: Photon energy in keV (scalar or array matching ``phtspec``).
        phtspec: Photon flux density in ph cm\ :sup:`-2` s\ :sup:`-1` keV\ :sup:`-1`.
        unit: Output unit, either ``'mJy'`` or ``'cgs'``
            (erg cm\ :sup:`-2` s\ :sup:`-1` Hz\ :sup:`-1`).

    Returns:
        Specific flux density :math:`F_\nu` in the requested unit.

    Raises:
        ValueError: If ``unit`` is neither ``'mJy'`` nor ``'cgs'``.
    """

    if unit not in ('mJy', 'cgs'):
        raise ValueError(f"unit must be 'mJy' or 'cgs', got {unit!r}")

    F_nu_cgs = np.asarray(phtspec, dtype=np.float64) * H_PLANCK * np.asarray(E, dtype=np.float64)
    if np.ndim(phtspec) == 0:
        F_nu_cgs = float(F_nu_cgs)

    if unit == 'mJy':
        return F_nu_cgs * ERG_S_CM2_HZ_TO_MJY

    return F_nu_cgs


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
    'compute_comoving_power',
    'eval_synchrotron_F',
    'get_gauss_legendre_unit',
    'get_synchrotron_F_table',
    'phtspec_to_flux_density',
]
