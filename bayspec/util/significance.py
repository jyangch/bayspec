"""Significance calculators for count detections against a noisy background.

Adapted from ``gv_significance`` (Giacomo Vianello, 2018, BSD 3-Clause,
https://github.com/giacomov/gv_significance) and the corresponding
Vianello 2018 ApJS (https://doi.org/10.3847/1538-4365/aab780) and Li &
Ma (1983) formulations. ``pgsig`` treats the background as Gaussian;
``ppsig`` dispatches to Li & Ma, Vianello eq. 7, or Vianello eq. 9
based on the systematic-uncertainty inputs.
"""

import numpy as np
import scipy.optimize
from scipy.special import xlogy

__all__ = ['pgsig', 'pgsig_inv', 'ppsig', 'ppsig_inv']


def _broadcast_to_n(value, n_arr, name):
    """Broadcast a scalar or array to the shape of ``n_arr``.

    Args:
        value: Scalar or array broadcastable to ``n_arr``.
        n_arr: Reference array whose shape the result takes.
        name: Label used in the error message.

    Returns:
        A float array with the shape of ``n_arr``.

    Raises:
        ValueError: If ``value`` does not broadcast to the shape of ``n_arr``.
    """

    value_arr = np.array(value, dtype=float, ndmin=1)

    try:
        return np.broadcast_to(value_arr, n_arr.shape).copy()
    except ValueError:
        if n_arr.ndim == 1 and value_arr.ndim == 1:
            msg = f'{name} must have size 1 or {n_arr.size}, got {value_arr.size}'
        else:
            msg = f'{name} must broadcast to shape {n_arr.shape}, got shape {value_arr.shape}'
        raise ValueError(msg) from None


def pgsig(n, b, sigma):
    """Compute the Gaussian-background detection significance.

    Treats the background estimate ``b`` as a Gaussian with standard
    deviation ``sigma``, maximizes the likelihood under the null
    hypothesis, and returns the signed square-root of the likelihood
    ratio.

    Args:
        n: Observed counts; scalar or array.
        b: Background expectation; scalar or same shape as ``n``.
        sigma: Background uncertainty; broadcasts against ``n``.

    Returns:
        Signed significance (``z`` score); negative when ``n < b``.

    Raises:
        ValueError: If any input is not finite, ``n`` is negative,
            ``sigma`` is not positive, or ``b`` or ``sigma`` does not broadcast
            to the shape of ``n``. A negative ``b`` is accepted, since a
            fitted Gaussian background can dip below zero.
    """

    n_ = np.array(n, dtype=float, ndmin=1)
    b_ = _broadcast_to_n(b, n_, 'b')

    sigma_ = _broadcast_to_n(sigma, n_, 'sigma')

    if not all(np.all(np.isfinite(arr)) for arr in (n_, b_, sigma_)):
        raise ValueError('pgsig inputs must be finite')
    if np.any(n_ < 0):
        raise ValueError(f'n must be non-negative, got {n_.min()}')
    if np.any(sigma_ <= 0):
        raise ValueError(f'sigma must be positive, got {sigma_.min()}')

    sign = np.where(n_ >= b_, 1, -1)

    # positive root of B**2 - d*B - n*sigma**2 = 0, written without cancellation
    d = b_ - sigma_**2
    disc = np.hypot(d, 2 * np.sqrt(n_) * sigma_)
    small = np.divide(2 * n_ * sigma_**2, disc - d, out=np.zeros_like(n_), where=d < 0)
    B0_mle = np.where(d >= 0, 0.5 * (d + disc), small)

    ratio = np.divide(n_, B0_mle, out=np.ones_like(n_), where=n_ > 0)
    half_ts = xlogy(n_, ratio) + (b_ - B0_mle) ** 2 / (2 * sigma_**2) + B0_mle - n_

    return np.squeeze(np.sqrt(np.maximum(2 * half_ts, 0.0)) * sign)


def _li_and_ma(n_, b_, alpha):
    """Return the Li & Ma (1983) significance for array inputs."""

    n_ += 1e-25
    b_ += 1e-25

    n_plus_b = n_ + b_
    ap1 = alpha + 1

    res = n_ * np.log(ap1 / alpha * (n_ / n_plus_b))

    res += b_ * np.log(ap1 * (b_ / n_plus_b))

    return np.sqrt(np.maximum(2 * res, 0.0))


def _likelihood_with_sys(o, b, a, s, k, B, M):
    """Log-likelihood for the Vianello 2018 eq. 9 model with a systematic term.

    Returns a large negative number in unphysical regions so that
    :func:`scipy.optimize.minimize` steers away.
    """

    if M + a * B <= 0 or k + 1 <= 0 or B <= 0:
        return -1000

    Ba = B * a
    Bak = B * a * k

    res = -Bak - Ba - B - M + xlogy(b, B) - k**2 / (2 * s**2) + xlogy(o, Bak + Ba + M)

    return res


def _get_TS_by_numerical_optimization(n_, b_, alpha, sigma):
    """Return the likelihood-ratio test statistic for Vianello 2018 eq. 9.

    Uses the paper's closed-form ``B_mle`` to reduce the null-hypothesis
    optimization to a single variable ``kk``, then computes
    ``TS = 2 * (logL_H0 - logL_H1)``. With no counts in either region both
    hypotheses fit ``B = M = 0`` exactly, so ``TS`` is 0.
    """

    if n_ == 0 and b_ == 0:
        return 0.0

    def wrapper(kk):
        return -1 * _likelihood_with_sys(
            n_, b_, alpha, sigma, kk, B=(b_ + n_) / (alpha * kk + alpha + 1), M=0
        )

    res = scipy.optimize.minimize(wrapper, [0.0], tol=1e-3)

    h0_mlike_value = res['fun']

    h1_mlike_value = -(xlogy(b_, b_) - b_ + xlogy(n_, n_) - n_)

    TS = 2 * (h0_mlike_value - h1_mlike_value)

    return TS


_get_TS_by_numerical_optimization_v = np.vectorize(_get_TS_by_numerical_optimization)


def ppsig(n, b, alpha, sigma=0, k=0):
    """Compute the Poisson-background detection significance.

    Dispatches per-element among three formulations:

    - Both ``sigma == 0`` and ``k == 0``: classic Li & Ma (1983).
    - ``sigma > 0``: Vianello 2018 eq. 9, assuming a Gaussian systematic
      with standard deviation ``sigma``; takes precedence, so ``k`` is
      ignored.
    - ``k > 0`` with ``sigma == 0``: Vianello 2018 eq. 7, treating ``k`` as
      an upper bound on the fractional systematic uncertainty.

    Args:
        n: Observed counts; scalar or array.
        b: Expected background counts under the null; scalar or same shape
            as ``n``.
        alpha: Ratio of source to background observation efficiencies;
            scalar or same shape as ``n``.
        sigma: Gaussian systematic standard deviation; scalar or matching ``n``.
        k: Upper bound on fractional systematic uncertainty; scalar or
            matching ``n``.

    Returns:
        Signed significance (``z`` score) for each element; negative when
        ``n < alpha * b``.

    Raises:
        ValueError: If any input is not finite, ``n`` or ``b`` is negative,
            ``alpha`` is not positive, ``sigma`` or ``k`` is negative, or
            ``b``, ``alpha``, ``sigma`` or ``k`` does not broadcast to the
            shape of ``n``.
    """

    n_ = np.array(n, dtype=float, ndmin=1)
    b_ = _broadcast_to_n(b, n_, 'b')

    k_ = _broadcast_to_n(k, n_, 'k')

    sigma_ = _broadcast_to_n(sigma, n_, 'sigma')

    alpha_ = _broadcast_to_n(alpha, n_, 'alpha')

    if not all(np.all(np.isfinite(arr)) for arr in (n_, b_, alpha_, sigma_, k_)):
        raise ValueError('ppsig inputs must be finite')
    if np.any(n_ < 0):
        raise ValueError(f'n must be non-negative, got {n_.min()}')
    if np.any(b_ < 0):
        raise ValueError(f'b must be non-negative, got {b_.min()}')
    if np.any(alpha_ <= 0):
        raise ValueError(f'alpha must be positive, got {alpha_.min()}')
    if np.any(sigma_ < 0):
        raise ValueError(f'sigma must be non-negative, got {sigma_.min()}')
    if np.any(k_ < 0):
        raise ValueError(f'k must be non-negative, got {k_.min()}')

    sign = np.where(n_ >= alpha_ * b_, 1, -1)

    res = np.zeros(n_.shape, dtype=float)

    idx_lima = (sigma_ == 0) & (k_ == 0)

    res[idx_lima] = _li_and_ma(n_[idx_lima], b_[idx_lima], alpha_[idx_lima])

    idx_eq7 = (k_ > 0) & (sigma_ == 0)
    res[idx_eq7] = _li_and_ma(n_[idx_eq7], b_[idx_eq7], alpha_[idx_eq7] * (k_[idx_eq7] + 1))

    idx_eq9 = sigma_ > 0

    if np.any(idx_eq9):
        TS = _get_TS_by_numerical_optimization_v(
            n_[idx_eq9], b_[idx_eq9], alpha_[idx_eq9], sigma_[idx_eq9]
        )

        res[idx_eq9] = np.sqrt(np.maximum(TS, 0.0))

    return np.squeeze(sign * res)


def _solve_inverse_scalar(forward, sig, zero_point, negative_upper=None):
    """Solve one signed-significance inverse on a selected monotonic branch."""

    if sig == 0:
        return zero_point, (zero_point, None)

    if sig < 0:
        upper = zero_point if negative_upper is None else negative_upper
        upper_is_zero = negative_upper is None

        if upper <= 0:
            raise ValueError(f'sig={sig} is not reachable for non-negative counts')

        lower_value = forward(0.0)
        upper_value = 0.0 if upper_is_zero else forward(upper)

        if sig < lower_value or sig > upper_value:
            raise ValueError(f'sig={sig} is not reachable on the low-count branch')

        if sig == lower_value:
            return 0.0, (0.0, upper)
        if sig == upper_value:
            return upper, (0.0, upper)

        root = scipy.optimize.brentq(
            lambda n: -sig if upper_is_zero and n == upper else forward(n) - sig,
            0.0,
            upper,
        )
        return root, (0.0, upper)

    lower = zero_point
    upper = max(lower + 1.0, 2.0 * lower)

    for _ in range(100):
        upper_value = forward(upper)
        if upper_value >= sig:
            break
        upper = max(upper + 1.0, 2.0 * upper)
    else:
        raise ValueError(f'could not bracket sig={sig} on the high-count branch')

    root = scipy.optimize.brentq(
        lambda n: -sig if n == lower else forward(n) - sig,
        lower,
        upper,
    )
    return root, (lower, None)


def _find_integer_inverse(forward, sig, root, branch):
    """Return the first integer count reaching ``sig`` on ``branch``."""

    lower, upper = branch
    lower_integer = max(0, int(np.ceil(lower)))
    upper_integer = None if upper is None else int(np.floor(upper))
    candidate = max(lower_integer, int(np.floor(root)))

    def significance(count):
        if upper is None and count == lower:
            return 0.0
        return forward(count)

    while significance(candidate) < sig:
        candidate += 1
        if upper_integer is not None and candidate > upper_integer:
            raise ValueError(f'sig={sig} is not reachable at an integer count on this branch')

    while candidate > lower_integer and significance(candidate - 1) >= sig:
        candidate -= 1

    return candidate


def _invert_elementwise(function, sig, parameters, integer):
    """Broadcast inverse inputs and evaluate ``function`` element by element."""

    if not isinstance(integer, (bool, np.bool_)):
        raise ValueError('integer must be a boolean')

    arrays = np.broadcast_arrays(
        np.asarray(sig, dtype=float),
        *(np.asarray(value, dtype=float) for value in parameters),
    )

    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise ValueError('inverse-significance inputs must be finite')

    result = np.empty(arrays[0].shape, dtype=int if integer else float)
    flat_arrays = [array.ravel() for array in arrays]

    for index, values in enumerate(zip(*flat_arrays, strict=True)):
        result.ravel()[index] = function(*map(float, values), integer=integer)

    return result.item() if result.ndim == 0 else result


def _pgsig_inv_scalar(sig, b, sigma, integer):
    """Return the count whose :func:`pgsig` equals ``sig`` for scalar inputs."""

    if b < 0:
        raise ValueError('b must be non-negative')
    if sigma <= 0:
        raise ValueError('sigma must be positive')

    def forward(n):
        return float(pgsig(n, b, sigma))

    root, branch = _solve_inverse_scalar(forward, sig, zero_point=b)

    return _find_integer_inverse(forward, sig, root, branch) if integer else root


def pgsig_inv(sig, b, sigma, integer=False):
    """Invert :func:`pgsig` to obtain the observed source-region counts.

    Args:
        sig: Target signed significance; scalar or array.
        b: Gaussian background estimate; non-negative and broadcastable with
            the other inputs.
        sigma: Positive background uncertainty; broadcastable with the other
            inputs.
        integer: If true, return the smallest non-negative integer count whose
            significance reaches ``sig``. By default, return the continuous
            real-valued root.

    Returns:
        The inferred observed count or an array with the broadcast input shape.

    Raises:
        ValueError: If inputs are invalid or the target is unreachable.
    """

    return _invert_elementwise(_pgsig_inv_scalar, sig, (b, sigma), integer)


def _ppsig_inv_scalar(sig, b, alpha, sigma, k, integer):
    """Return the count whose :func:`ppsig` equals ``sig`` for scalar inputs."""

    if b < 0:
        raise ValueError('b must be non-negative')
    if alpha <= 0:
        raise ValueError('alpha must be positive')
    if sigma < 0:
        raise ValueError('sigma must be non-negative')
    if k < 0:
        raise ValueError('k must be non-negative')

    def forward(n):
        return float(ppsig(n, b, alpha, sigma=sigma, k=k))

    if sigma == 0 and k > 0:
        zero_point = alpha * (1 + k) * b
        negative_upper = np.nextafter(alpha * b, 0.0)
    else:
        zero_point = alpha * b
        negative_upper = None

    root, branch = _solve_inverse_scalar(
        forward,
        sig,
        zero_point=zero_point,
        negative_upper=negative_upper,
    )

    return _find_integer_inverse(forward, sig, root, branch) if integer else root


def ppsig_inv(sig, b, alpha, sigma=0, k=0, integer=False):
    """Invert :func:`ppsig` to obtain the observed source-region counts.

    The inverse follows the same Li & Ma / Vianello dispatch as :func:`ppsig`.
    For Vianello eq. 7 (``k > 0`` and ``sigma == 0``), positive targets use
    the high-count branch beginning at ``alpha * (1 + k) * b`` and negative
    targets use the low-count branch below ``alpha * b``. Targets in the gap
    introduced by the existing signed eq. 7 definition are rejected.

    Args:
        sig: Target signed significance; scalar or array.
        b: Expected Poisson background counts; non-negative and broadcastable.
        alpha: Positive source-to-background efficiency ratio; broadcastable.
        sigma: Non-negative Gaussian systematic standard deviation.
        k: Non-negative upper bound on fractional systematic uncertainty.
        integer: If true, return the smallest non-negative integer count on the
            selected branch whose significance reaches ``sig``. By default,
            return the continuous real-valued root.

    Returns:
        The inferred observed count or an array with the broadcast input shape.

    Raises:
        ValueError: If inputs are invalid or the target is unreachable on the
            selected branch.
    """

    return _invert_elementwise(
        _ppsig_inv_scalar,
        sig,
        (b, alpha, sigma, k),
        integer,
    )
