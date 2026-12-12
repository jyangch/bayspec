"""Likelihood-statistic kernels for spectral fitting.

Implements the Gaussian (``Gstat``), Poisson (``Pstat``), Poisson-source
plus Poisson-background (``PPstat``/``cstat``), Poisson-source plus
Gaussian-background (``PGstat``) statistics. ``Statistic`` exposes the
Numba-accelerated dispatch table.

Every statistic takes the same keyword arguments (``S``, ``B``, ``m``,
``ts``, ``tb``, ``sigma_S``, ``sigma_B``) and returns a
:class:`StatisticResult`. Likelihood results expose channel-wise relative
log-likelihoods and signed pseudo-residuals.
"""

from dataclasses import dataclass
from functools import wraps

import numba as nb
import numpy as np


@dataclass
class StatisticResult:
    """Pointwise likelihood output and its derived fit diagnostics."""

    pointwise_loglike: np.ndarray
    pointwise_sign: np.ndarray

    def __post_init__(self):
        self.pointwise_loglike = np.asarray(self.pointwise_loglike, dtype=np.float64)
        self.pointwise_sign = np.asarray(self.pointwise_sign, dtype=np.float64)

        if (
            self.pointwise_loglike.ndim != 1
            or self.pointwise_sign.shape != self.pointwise_loglike.shape
        ):
            raise ValueError(
                'pointwise_loglike and pointwise_sign must have the same one-dimensional shape'
            )

        # one pass covers both checks: NaN and positive values both fail ``<= 0``
        if not (self.pointwise_loglike <= 0.0).all() or np.isnan(self.pointwise_sign).any():
            if np.isnan(self.pointwise_loglike).any() or np.isnan(self.pointwise_sign).any():
                raise ValueError('statistic result must not contain NaN')
            raise ValueError('positive relative log-likelihood cannot define a pseudo-residual')

    @property
    def pointwise_stat(self):
        """Per-observation deviance contributions."""

        return -2.0 * self.pointwise_loglike

    @property
    def loglike(self):
        """Total relative log-likelihood."""

        return np.sum(self.pointwise_loglike)

    @property
    def stat(self):
        """Total fit statistic."""

        return np.sum(self.pointwise_stat)

    @property
    def residual(self):
        """Signed square-root statistic contribution per channel."""

        return self.pointwise_sign * np.sqrt(self.pointwise_stat)


def guard_statistic(func):
    """Return an infinite statistic result when model predictions are invalid."""

    @wraps(func)
    def guarded(**kwargs):
        model = np.asarray(kwargs['m'])
        if not np.isfinite(model).all():
            return StatisticResult(
                np.full_like(model, -np.inf, dtype=np.float64),
                np.ones_like(model, dtype=np.float64),
            )
        return func(**kwargs)

    return guarded


@nb.vectorize([nb.float64(nb.float64, nb.float64)], cache=True)
def poisson_relative_loglike(count, mean):
    """Return the Poisson log-likelihood relative to its saturated value."""

    if (
        np.isnan(count)
        or np.isnan(mean)
        or count == np.inf
        or count == -np.inf
        or mean == np.inf
        or mean == -np.inf
        or count < 0.0
        or mean < 0.0
    ):
        return -np.inf
    if count == 0.0:
        return -mean
    if mean == 0.0:
        return -np.inf

    if mean < 0.5 * count or count < 0.5 * mean:
        ratio = min(mean, count) / max(mean, count)
        if ratio >= np.finfo(np.float64).tiny:
            log_ratio = np.log(ratio)
            if mean > count:
                log_ratio = -log_ratio
        else:
            log_ratio = np.log(mean) - np.log(count)
        if mean < count:
            return count * (log_ratio + 1.0 - ratio)
        return count * log_ratio - mean + count

    delta = (mean - count) / count
    if np.abs(delta) < 1e-4:
        return (
            -count
            * delta
            * delta
            * (0.5 - delta / 3.0 + delta * delta / 4.0 - delta * delta * delta / 5.0)
        )
    return -count * (delta - np.log1p(delta))


@nb.njit(inline='always')
def _sign(delta):
    """Return the residual sign of ``delta``: 1.0, -1.0, or 0.0 for zero and NaN.

    ``np.sign`` is not equivalent here because it returns NaN for a NaN ``delta``.
    """

    if delta > 0.0:
        return 1.0
    if delta < 0.0:
        return -1.0

    return 0.0


@nb.njit(cache=True, fastmath=True)
def _calc_gstat_nb(S, B, m, ts, tb, sigma_S, sigma_B):
    """Numba kernel for pointwise ``Gstat`` likelihood and residual sign."""

    n = S.shape[0]
    pointwise_loglike = np.empty(n, dtype=np.float64)
    pointwise_sign = np.empty(n, dtype=np.float64)

    ratio = 0.0
    if tb != 0.0:
        ratio = ts / tb

    for i in range(n):
        bi = B[i]
        sigma_bi = sigma_B[i]
        if tb != 0.0:
            bi = bi * ratio
            sigma_bi = sigma_bi * ratio

        sigma = np.sqrt(sigma_S[i] * sigma_S[i] + sigma_bi * sigma_bi)
        di = S[i] - bi
        mi = m[i] * ts
        delta = di - mi

        if sigma != 0.0:
            z = delta / sigma
            logli = -0.5 * z * z
        else:
            logli = 0.0 if delta == 0.0 else -np.inf

        pointwise_loglike[i] = logli
        pointwise_sign[i] = _sign(delta)

    return pointwise_loglike, pointwise_sign


@nb.njit(cache=True, fastmath=True)
def _calc_pstat_nb(S, m, ts):
    """Numba kernel for pointwise pure-Poisson likelihood and residual sign."""

    n = S.shape[0]
    pointwise_loglike = np.empty(n, dtype=np.float64)
    pointwise_sign = np.empty(n, dtype=np.float64)

    for i in range(n):
        si = S[i]
        mu = m[i] * ts

        logli = poisson_relative_loglike(si, mu)
        delta = si - mu

        pointwise_loglike[i] = logli
        pointwise_sign[i] = _sign(delta)

    return pointwise_loglike, pointwise_sign


@nb.njit(cache=True, fastmath=True)
def _calc_ppstat_nb(S, B, m, ts, tb):
    """Numba kernel for ``PPstat``/``cstat``: Poisson source + Poisson background.

    Profiles out the true background rate ``b`` per bin via the standard
    ``cstat`` closed-form, then sums the profiled Poisson log-likelihoods. A
    negative model rate is impossible for a Poisson source and gives ``-inf``,
    as in ``Pstat``.
    """

    n = S.shape[0]
    pointwise_loglike = np.empty(n, dtype=np.float64)
    pointwise_sign = np.empty(n, dtype=np.float64)

    aa = ts + tb

    for i in range(n):
        si = S[i]
        bi = B[i]
        mi = m[i]

        if mi < 0.0:
            logli = -np.inf
        else:
            bb = aa * mi - si - bi
            cc = -bi * mi
            dd = np.sqrt(bb * bb - 4.0 * aa * cc)

            if bb < 0.0:
                b = -(bb - dd) / (2.0 * aa)
            elif bb + dd == 0.0:
                b = 0.0
            else:
                b = -2.0 * cc / (bb + dd)

            mu_s = ts * (b + mi)
            mu_b = tb * b

            logli = poisson_relative_loglike(si, mu_s) + poisson_relative_loglike(bi, mu_b)

        delta = si / ts - bi / tb - mi

        pointwise_loglike[i] = logli
        pointwise_sign[i] = _sign(delta)

    return pointwise_loglike, pointwise_sign


@nb.njit(cache=True, fastmath=True)
def _calc_pgstat_nb(S, B, m, ts, tb, sigma_B):
    """Numba kernel for ``PGstat``: Poisson source + Gaussian background.

    Profiles the background rate via the quadratic closed-form used in
    XSPEC's ``pgstat`` and combines the profiled Poisson source and
    Gaussian background log-likelihoods. With ``sigma_B == 0`` the background
    is known exactly and fixed at ``B / tb``. A negative model rate gives
    ``-inf``, as in ``Pstat``.
    """

    n = S.shape[0]
    pointwise_loglike = np.empty(n, dtype=np.float64)
    pointwise_sign = np.empty(n, dtype=np.float64)

    aa = tb * tb

    for i in range(n):
        si = S[i]
        bi = B[i]
        mi = m[i]
        sigma = sigma_B[i]

        if mi < 0.0:
            logli = -np.inf

        elif sigma == 0.0:
            b = bi / tb if tb > 0.0 else 0.0
            logli = poisson_relative_loglike(si, ts * (b + mi))

        elif si == 0.0:
            ratio = ts / tb
            expected = ts * mi + ratio * bi
            variance = (ratio * sigma) ** 2

            if expected <= variance:
                z = (bi + tb * mi) / sigma
                logli = -0.5 * z * z
            else:
                logli = -expected + 0.5 * variance

        elif si > 0.0:
            error = (ts / tb) * sigma
            expected = ts * mi + (ts / tb) * bi
            variance = error * error
            coefficient = variance - expected
            discriminant = np.hypot(coefficient, 2.0 * np.sqrt(si) * error)

            if coefficient >= 0.0:
                mu_s = si * (variance / (0.5 * coefficient + 0.5 * discriminant))
            else:
                mu_s = 0.5 * discriminant - 0.5 * coefficient

            z = ((expected - si) / (mu_s + variance)) * error
            logli = poisson_relative_loglike(si, mu_s) - 0.5 * z * z

        else:
            bb = ts * sigma * sigma - tb * bi + tb * tb * mi
            cc = ts * sigma * sigma * mi - si * sigma * sigma - tb * bi * mi
            dd = np.sqrt(bb * bb - 4.0 * aa * cc)

            sgn = 1.0
            if bb < 0.0:
                sgn = -1.0

            qq = -0.5 * (bb + sgn * dd)

            b1 = qq / aa
            b2 = cc / qq if qq != 0.0 else 0.0
            b = b1 if b1 > 0.0 else b2

            mu_s = ts * (b + mi)

            pois_logli = poisson_relative_loglike(si, mu_s)

            gauss_logli = 0.0
            if sigma != 0.0:
                z = (bi - tb * b) / sigma
                gauss_logli = -0.5 * z * z

            logli = pois_logli + gauss_logli

        delta = si / ts - bi / tb - mi

        pointwise_loglike[i] = logli
        pointwise_sign[i] = _sign(delta)

    return pointwise_loglike, pointwise_sign


class Statistic:
    """Numba-accelerated statistic dispatch table.

    Every method takes the standard keyword bundle (``S``, ``B``, ``m``,
    ``ts``, ``tb``, ``sigma_S``, ``sigma_B``) and returns a
    :class:`StatisticResult`.
    """

    @staticmethod
    @guard_statistic
    def Gstat(**kwargs):
        """Return the pointwise Gaussian statistic result."""

        pointwise_loglike, pointwise_sign = _calc_gstat_nb(
            kwargs['S'],
            kwargs['B'],
            kwargs['m'],
            kwargs['ts'],
            kwargs['tb'],
            kwargs['sigma_S'],
            kwargs['sigma_B'],
        )

        return StatisticResult(pointwise_loglike, pointwise_sign)

    @staticmethod
    @guard_statistic
    def Pstat(**kwargs):
        """Return the pointwise pure-Poisson statistic result."""

        pointwise_loglike, pointwise_sign = _calc_pstat_nb(kwargs['S'], kwargs['m'], kwargs['ts'])

        return StatisticResult(pointwise_loglike, pointwise_sign)

    @staticmethod
    @guard_statistic
    def PPstat(**kwargs):
        """Return the pointwise profiled Poisson-Poisson result."""

        pointwise_loglike, pointwise_sign = _calc_ppstat_nb(
            kwargs['S'], kwargs['B'], kwargs['m'], kwargs['ts'], kwargs['tb']
        )

        return StatisticResult(pointwise_loglike, pointwise_sign)

    @staticmethod
    @guard_statistic
    def PGstat(**kwargs):
        """Return the pointwise profiled Poisson-Gaussian result."""

        pointwise_loglike, pointwise_sign = _calc_pgstat_nb(
            kwargs['S'],
            kwargs['B'],
            kwargs['m'],
            kwargs['ts'],
            kwargs['tb'],
            kwargs['sigma_B'],
        )

        return StatisticResult(pointwise_loglike, pointwise_sign)
