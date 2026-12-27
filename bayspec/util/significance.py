"""Significance calculators for count detections against a noisy background.

Adapted from ``gv_significance`` (Giacomo Vianello, 2018, BSD 3-Clause,
https://github.com/giacomov/gv_significance) and the corresponding
Vianello (2018) ApJS (https://doi.org/10.3847/1538-4365/aab780) and
Li & Ma (1983) ApJ 272, 317 formulations. ``pgsig`` treats the
background as Gaussian; ``ppsig`` dispatches to Li & Ma, symmetric
Vianello eq. 7, or exact Vianello eq. 9 based on the systematic
uncertainty inputs. ``pgsig_inv`` and ``ppsig_inv`` invert the two
forward significance functions.
"""

import numpy as np
import scipy.optimize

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


def _poisson_kl_u(rel_diff):
    """Evaluate ``u - log(1 + u) >= 0`` without cancellation for small ``|u|``."""

    kl_vals = np.empty_like(rel_diff, dtype=float)
    small = np.abs(rel_diff) < 1e-4
    if np.any(small):
        small_diff = rel_diff[small]
        kl_vals[small] = (
            small_diff
            * small_diff
            * (0.5 - small_diff / 3.0 + small_diff * small_diff * 0.25 - small_diff**3 * 0.2)
        )
    large = ~small
    if np.any(large):
        large_diff = rel_diff[large]
        kl_vals[large] = large_diff - np.log1p(large_diff)

    return kl_vals


def _poisson_kl_scalar(obs, mu):
    """Evaluate single-point Poisson KL ``obs * log(obs / mu) + mu - obs >= 0``."""

    if obs == 0.0:
        return float(mu)
    if mu <= 0.0:
        return float('inf')

    rel_diff = (mu - obs) / obs

    if abs(rel_diff) < 1e-4:
        return (
            obs
            * rel_diff
            * rel_diff
            * (0.5 - rel_diff / 3.0 + rel_diff * rel_diff * 0.25 - rel_diff**3 * 0.2)
        )
    if abs(rel_diff) < 0.5:
        return obs * (rel_diff - np.log1p(rel_diff))

    return obs * (np.log(obs) - np.log(mu)) + (mu - obs)


def pgsig(n, b, sigma):
    """Compute the Gaussian-background detection significance.

    Treats the background estimate ``b`` as a Gaussian with standard
    deviation ``sigma``, maximizes the likelihood under the null
    hypothesis, and returns the signed square-root of the likelihood
    ratio.

    Args:
        n: Observed counts; scalar or array.
        b: Background expectation; scalar or broadcastable to ``n``.
        sigma: Background uncertainty; scalar or broadcastable to ``n``.

    Returns:
        Signed significance (``z`` score); negative when ``n < b``.

    Raises:
        ValueError: If any input is not finite, ``n`` is negative,
            ``sigma`` is not positive, or ``b`` or ``sigma`` does not
            broadcast to the shape of ``n``. A negative ``b`` is accepted,
            since a fitted Gaussian background can dip below zero.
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

    sign = np.where(n_ >= b_, 1.0, -1.0)

    # compute B0_mle without catastrophic cancellation when b - sigma^2 < 0
    diff = b_ - sigma_**2
    disc = np.hypot(diff, 2.0 * np.sqrt(n_) * sigma_)
    b0_mle = np.where(
        diff >= 0.0,
        0.5 * (diff + disc),
        np.divide(
            2.0 * n_ * sigma_**2,
            disc - diff,
            out=np.zeros_like(n_),
            where=(diff < 0.0) & (n_ > 0.0),
        ),
    )
    b0_mle = np.clip(b0_mle, 0.0, None)

    # evaluate Poisson KL term n * log(n / B0) + B0 - n separately from the
    # Gaussian term so large n does not cancel small (b - B0)^2 / (2 sigma^2);
    # use u - log1p(u) only near n == B0 to avoid log1p(-1) collapse when B0 << n
    poisson_kl = np.where(n_ == 0.0, b0_mle, 0.0)
    pos = n_ > 0.0
    if np.any(pos):
        n_pos = n_[pos]
        b0_pos = b0_mle[pos]
        pos_b0 = b0_pos > 0.0
        kl_pos = np.full_like(n_pos, np.inf)
        if np.any(pos_b0):
            n_eval = n_pos[pos_b0]
            b0_eval = b0_pos[pos_b0]
            rel_diff = (b0_eval - n_eval) / n_eval
            near = np.abs(rel_diff) < 0.5
            kl_eval = np.empty_like(n_eval)
            if np.any(near):
                kl_eval[near] = n_eval[near] * _poisson_kl_u(rel_diff[near])
            far = ~near
            if np.any(far):
                kl_eval[far] = n_eval[far] * (np.log(n_eval[far]) - np.log(b0_eval[far])) + (
                    b0_eval[far] - n_eval[far]
                )
            kl_pos[pos_b0] = kl_eval
        poisson_kl[pos] = kl_pos

    gauss_term = (b_ - b0_mle) ** 2 / (2.0 * sigma_**2)
    log_lr = poisson_kl + gauss_term
    result = np.sqrt(2.0 * np.maximum(log_lr, 0.0)) * sign

    return np.squeeze(result)


def _li_and_ma(n_, b_, alpha):
    """Evaluate unsigned Li & Ma (1983) Eq. 17 significance with cancellation protection."""

    total = n_ + b_
    sig_vals = np.zeros_like(n_, dtype=float)
    nonzero_mask = total > 0.0
    if np.any(nonzero_mask):
        n_nz = n_[nonzero_mask]
        b_nz = b_[nonzero_mask]
        alpha_nz = alpha[nonzero_mask]
        total_nz = total[nonzero_mask]

        delta = n_nz - alpha_nz * b_nz
        near = np.abs(delta) < 0.5 * np.minimum(alpha_nz, 1.0) * total_nz
        lr_nz = np.zeros_like(n_nz)

        # near n == alpha * b, decompose L = delta^2 / (alpha * (n + b)) - n * g(x1) - b * g(x2)
        # with g(x) = x - log1p(x) to avoid catastrophic cancellation at large counts
        if np.any(near):
            n_near = n_nz[near]
            b_near = b_nz[near]
            alpha_near = alpha_nz[near]
            total_near = total_nz[near]
            delta_near = delta[near]
            x1 = delta_near / (alpha_near * total_near)
            x2 = -delta_near / total_near
            lr_nz[near] = (
                (delta_near * delta_near) / (alpha_near * total_near)
                - n_near * _poisson_kl_u(x1)
                - b_near * _poisson_kl_u(x2)
            )

        far = ~near
        if np.any(far):
            n_far = n_nz[far]
            b_far = b_nz[far]
            alpha_far = alpha_nz[far]
            total_far = total_nz[far]
            alpha_plus_1 = alpha_far + 1.0
            term = np.zeros_like(n_far)
            pos_n = n_far > 0.0
            if np.any(pos_n):
                term[pos_n] += n_far[pos_n] * np.log(
                    (alpha_plus_1[pos_n] / alpha_far[pos_n]) * (n_far[pos_n] / total_far[pos_n])
                )
            pos_b = b_far > 0.0
            if np.any(pos_b):
                term[pos_b] += b_far[pos_b] * np.log(
                    alpha_plus_1[pos_b] * (b_far[pos_b] / total_far[pos_b])
                )
            lr_nz[far] = term

        sig_vals[nonzero_mask] = np.sqrt(2.0 * np.maximum(lr_nz, 0.0))

    return sig_vals


def _calc_profile_ts(n_, b_, alpha, sigma):
    """Compute exact Vianello (2018) Eq. 9 LRT statistic via cubic roots and KL decomposition."""

    if n_ == 0.0 and b_ == 0.0:
        return 0.0

    # profile null LRT half-TS in terms of u = k + 1 > 0 with B_mle(u) = (n + b) / (alpha * u + 1):
    # half_TS(u) = KL(n || mu_n(u)) + KL(b || mu_b(u)) + (u - 1)^2 / (2 * sigma^2) >= 0;
    # stationary points satisfy alpha*u^3 + (1 - alpha)*u^2 + (alpha*b*sigma^2 - 1)*u - n*sigma^2 = 0
    total = n_ + b_
    sigma_sq = sigma * sigma
    inv_sigma_sq = 1.0 / sigma_sq
    c3 = alpha
    c2 = 1.0 - alpha
    c1 = alpha * b_ * sigma_sq - 1.0
    c0 = -n_ * sigma_sq

    def calc_half_ts(scale_u):
        denom = alpha * scale_u + 1.0
        mu_b = total / denom
        mu_n = alpha * scale_u * mu_b

        return (
            _poisson_kl_scalar(n_, mu_n)
            + _poisson_kl_scalar(b_, mu_b)
            + 0.5 * (scale_u - 1.0) ** 2 * inv_sigma_sq
        )

    candidates = [1.0]
    min_half_ts = calc_half_ts(1.0)

    if n_ == 0.0:
        # exact continuous u -> 0+ boundary limit when n == 0
        min_half_ts = min(min_half_ts, 0.5 * inv_sigma_sq)
        roots = np.roots([c3, c2, c1])
    else:
        roots = np.roots([c3, c2, c1, c0])
        # asymptotic small-root seed prevents precision loss when c1 >> |c0|
        if c1 > 0.0 and -c0 < c1:
            candidates.append(-c0 / c1)

    for root in roots:
        if abs(root.imag) <= 1e-7 * max(1.0, abs(root.real)) and root.real > 0.0:
            candidates.append(float(root.real))

    for init_u in candidates:
        scale_u = init_u
        for _ in range(8):
            poly_val = ((c3 * scale_u + c2) * scale_u + c1) * scale_u + c0
            deriv = (3.0 * c3 * scale_u + 2.0 * c2) * scale_u + c1
            if deriv == 0.0:
                break
            next_u = scale_u - poly_val / deriv
            if not np.isfinite(next_u) or next_u <= 0.0:
                break
            next_poly_val = ((c3 * next_u + c2) * next_u + c1) * next_u + c0
            if abs(next_poly_val) > abs(poly_val):
                break
            scale_u = next_u
            if abs(next_poly_val) <= 1e-15 * max(1.0, abs(c1 * scale_u), abs(c0)):
                break
        min_half_ts = min(min_half_ts, calc_half_ts(scale_u))

    return max(2.0 * min_half_ts, 0.0)


_calc_profile_ts_vec = np.vectorize(_calc_profile_ts, otypes=[float])


def ppsig(n, b, alpha, sigma=0, k=0):
    """Compute the Poisson-background detection significance.

    Dispatches per-element among three formulations:

    - Both ``sigma == 0`` and ``k == 0``: classic Li & Ma (1983) Eq. 17.
    - ``k > 0`` with ``sigma == 0``: symmetric Vianello (2018) Eq. 7,
      treating ``k`` as an upper bound on the fractional systematic
      uncertainty; returns ``0`` inside
      ``[alpha * max(1 - k, 0) * b, alpha * (1 + k) * b]``.
    - ``sigma > 0`` with ``k == 0``: exact Vianello (2018) Eq. 9,
      assuming a Gaussian systematic with standard deviation ``sigma``.

    Args:
        n: Observed counts; scalar or array.
        b: Expected background counts under the null; scalar or
            broadcastable to ``n``.
        alpha: Ratio of source to background observation efficiencies;
            scalar or broadcastable to ``n``.
        sigma: Gaussian systematic standard deviation; scalar or
            broadcastable to ``n``.
        k: Upper bound on fractional systematic uncertainty; scalar or
            broadcastable to ``n``.

    Returns:
        Signed significance (``z`` score) for each element; negative when
        ``n < alpha * b``.

    Raises:
        ValueError: If any input is not finite, ``n`` or ``b`` is
            negative, ``alpha`` is not positive, ``sigma`` or ``k`` is
            negative, both ``k > 0`` and ``sigma > 0`` are set on the
            same element, or any parameter does not broadcast to the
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
    if np.any((k_ > 0) & (sigma_ > 0)):
        raise ValueError('cannot specify both k > 0 and sigma > 0')

    sign = np.where(n_ >= alpha_ * b_, 1.0, -1.0)
    unsigned_sig = np.zeros(n_.shape, dtype=float)

    idx_lima = (sigma_ == 0) & (k_ == 0)
    if np.any(idx_lima):
        unsigned_sig[idx_lima] = _li_and_ma(n_[idx_lima], b_[idx_lima], alpha_[idx_lima])

    # bounded fractional systematic uncertainty (Vianello 2018, Eq. 7):
    # zero inside [alpha * max(1 - k, 0) * b, alpha * (1 + k) * b], Li & Ma outside
    idx_eq7_hi = (k_ > 0) & (n_ > alpha_ * (1.0 + k_) * b_)
    if np.any(idx_eq7_hi):
        unsigned_sig[idx_eq7_hi] = _li_and_ma(
            n_[idx_eq7_hi], b_[idx_eq7_hi], alpha_[idx_eq7_hi] * (1.0 + k_[idx_eq7_hi])
        )
    idx_eq7_lo = (k_ > 0) & (k_ < 1.0) & (n_ < alpha_ * (1.0 - k_) * b_)
    if np.any(idx_eq7_lo):
        unsigned_sig[idx_eq7_lo] = _li_and_ma(
            n_[idx_eq7_lo], b_[idx_eq7_lo], alpha_[idx_eq7_lo] * (1.0 - k_[idx_eq7_lo])
        )

    idx_eq9 = sigma_ > 0
    if np.any(idx_eq9):
        ts_vals = _calc_profile_ts_vec(n_[idx_eq9], b_[idx_eq9], alpha_[idx_eq9], sigma_[idx_eq9])
        unsigned_sig[idx_eq9] = np.sqrt(np.maximum(ts_vals, 0.0))

    return np.squeeze(sign * unsigned_sig)


def _solve_inverse_scalar(forward, sig, zero_point, negative_upper=None):
    """Solve one signed-significance inverse on a selected monotonic branch."""

    if sig == 0:
        return zero_point, (zero_point, None)

    if sig < 0:
        upper = zero_point if negative_upper is None else negative_upper

        if upper <= 0:
            raise ValueError(f'sig={sig} is not reachable for non-negative counts')

        lower_value = forward(0.0)
        upper_value = 0.0 if negative_upper is None else forward(upper)

        if sig < lower_value or sig > upper_value:
            raise ValueError(f'sig={sig} is not reachable on the low-count branch')

        if sig == lower_value:
            return 0.0, (0.0, upper)
        if sig == upper_value:
            return upper, (0.0, upper)

        root = scipy.optimize.brentq(
            lambda n: -sig if n == upper and upper_value == 0.0 else forward(n) - sig,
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
    if k > 0 and sigma > 0:
        raise ValueError('cannot specify both k > 0 and sigma > 0')

    def forward(n):
        return float(ppsig(n, b, alpha, sigma=sigma, k=k))

    if sigma == 0 and k > 0:
        zero_point = alpha * (1.0 + k) * b
        negative_upper = alpha * (1.0 - k) * b if k < 1.0 else 0.0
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
    For symmetric Vianello eq. 7 (``k > 0`` and ``sigma == 0``), positive
    targets (and ``sig == 0``) use the high-count branch beginning at
    ``alpha * (1 + k) * b`` and negative targets use the low-count branch
    below ``alpha * (1 - k) * b`` (unreachable when ``k >= 1``).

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
