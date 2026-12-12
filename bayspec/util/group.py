"""Numerical utilities for response-aware spectral grouping."""

import numpy as np
from scipy.special import xlogy

from .significance import pgsig, ppsig
from .tools import validate_scalar

_POISSON_STATS = ('pstat', 'cstat', 'ppstat')
_GAUSSIAN_STATS = ('gstat', 'chi2')
_GROUPING_STATS = (*_POISSON_STATS, 'pgstat', *_GAUSSIAN_STATS)


def _round_half_away_from_zero(value):
    """Round a value to the nearest integer, rounding away from zero."""

    if value >= 0:
        return int(np.floor(value + 0.5))

    return int(np.ceil(value - 0.5))


def _find_energy_bin_index(energy, low, high):
    """Reproduce HEASP's response-energy bin lookup."""

    if len(low) == 1:
        return 0

    increasing = low[1] > low[0]
    if increasing:
        if energy < low[0]:
            return 0
        if energy > high[-1]:
            return len(low) - 1
    else:
        if energy > low[0]:
            return 0
        if energy < high[-1]:
            return len(low) - 1

    ilo = 0
    ihi = len(low) - 1
    while ihi - ilo > 1:
        mid = (ilo + ihi) // 2
        if (increasing and energy > low[mid]) or (not increasing and energy < low[mid]):
            ilo = mid
        else:
            ihi = mid

    if low[ilo] < energy <= high[ilo]:
        return ilo
    return ihi


def _find_valid_runs(valid):
    """Return ``(start, end)`` index pairs of contiguous valid runs, ``end`` exclusive."""

    return np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)


def estimate_channel_fwhm(chbin, phbin, drm):
    """Estimate the HEASP-compatible response FWHM for each detector channel."""

    chbin = np.asarray(chbin)
    phbin = np.asarray(phbin)
    drm = np.asarray(drm)

    rsp_fwhm = np.empty(len(phbin), dtype=float)
    for i, row in enumerate(drm):
        peak = int(np.argmax(row))
        half_max = row[peak] / 2.0

        high = peak + 1 if peak < len(row) - 1 else peak
        while high < len(row) - 1 and row[high] > half_max:
            high += 1

        low = peak - 1 if peak > 0 else peak
        while low > 0 and row[low] > half_max:
            low -= 1

        good_high = row[-1] <= half_max
        good_low = row[0] <= half_max

        width = 0.0
        if good_high:
            width += high - peak
        if good_low:
            width += peak - low
        if good_high != good_low:
            width *= 2
        if not good_high and not good_low:
            width = -1.0
        rsp_fwhm[i] = width

    ch_mean = np.mean(chbin, axis=1)
    idx = [_find_energy_bin_index(energy, phbin[:, 0], phbin[:, 1]) for energy in ch_mean]

    return rsp_fwhm[idx]


def calculate_optimal_bin_widths(rsp_fwhm, src_cts, valid=None):
    """Calculate Kaastra-Bleeker widths using only selected channel counts.

    Selected channels share one resolution-element count. Local FWHM windows
    stay within contiguous valid runs, in original channel coordinates. With
    all channels valid, the calculation reproduces HEASP. Excluded channels
    receive a neutral width of one, so their FWHM and counts are not checked.
    """

    rsp_fwhm = np.asarray(rsp_fwhm, dtype=float)
    src_cts = np.asarray(src_cts)

    if len(rsp_fwhm) != len(src_cts):
        raise ValueError('FWHM and counts must have the same length')
    valid = np.ones(len(src_cts), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if valid.shape != rsp_fwhm.shape:
        raise ValueError('valid and FWHM must have the same length and shape')

    if not np.all(np.isfinite(rsp_fwhm[valid])):
        raise ValueError('FWHM must be finite for optimal grouping')
    if np.any(rsp_fwhm[valid] <= 0):
        raise ValueError('FWHM must be positive for optimal grouping')
    if not np.all(np.isfinite(src_cts[valid])):
        raise ValueError('counts must be finite for optimal grouping')

    n_res = 1.0 + np.sum(1.0 / rsp_fwhm[valid])
    log_n_res = np.log(n_res)
    rounded_counts = np.zeros(len(src_cts), dtype=int)
    rounded_counts[valid] = [_round_half_away_from_zero(value) for value in src_cts[valid]]

    src_cts_per_res = np.zeros(len(rsp_fwhm), dtype=float)
    for seg_start, seg_end in _find_valid_runs(valid):
        for i in range(seg_start, seg_end):
            width = rsp_fwhm[i]
            start = max(seg_start, _round_half_away_from_zero(i - width / 2.0))
            stop = min(seg_end - 1, _round_half_away_from_zero(i + width / 2.0))
            src_cts_per_res[i] = 1.314 * np.sum(rounded_counts[start : stop + 1])

    opt_widths = np.where(valid, rsp_fwhm, 1.0)
    for i, src_cts_res in enumerate(src_cts_per_res):
        arg = src_cts_res * (1.0 + 0.2 * log_n_res)
        if arg <= 0:
            continue
        x = np.log(arg)
        if x > 2.119:
            opt_widths[i] *= (0.08 * x + 7.0 + 1.8 / x) / (x + 5.9)

    return np.maximum(opt_widths.astype(int), 1)


def build_optimal_grouping(rsp_fwhm, src_cts, valid=None):
    """Return OGIP optimal grouping flags within valid channel runs.

    Equivalent to :func:`build_optimal_threshold_grouping` without thresholds,
    where the background inputs are unused.
    """

    zeros = np.zeros(len(src_cts))

    return build_optimal_threshold_grouping(
        rsp_fwhm, src_cts, zeros, zeros, 1.0, 1.0, 1.0, 1.0, valid=valid
    )


def _calc_known_bkg_significance(src, bkg_exp):
    r"""Return the Poisson significance of ``src`` counts over a known background.

    This is the ``sigma -> 0`` limit of :func:`pgsig`:
    :math:`\mathrm{sign}(n - b)\sqrt{2[n \ln(n / b) + b - n]}`. A background
    at or below zero leaves no room for counts, so any ``src > 0`` (and any
    negative background) is infinitely significant; ``src == bkg_exp == 0``
    is 0.

    Args:
        src: Observed source counts, non-negative.
        bkg_exp: Expected background counts in the source region.

    Returns:
        Signed significance as a float, possibly ``inf``.
    """

    if bkg_exp <= 0:
        return 0.0 if src == 0 and bkg_exp == 0 else np.inf

    half_ts = xlogy(src, src / bkg_exp) + bkg_exp - src
    sign = 1.0 if src >= bkg_exp else -1.0

    return sign * np.sqrt(max(2.0 * half_ts, 0.0))


def _calc_grouping_significance(src, bkg, bkg_err, alpha, stat, src_err=None):
    """Return the significance of one candidate group under fit statistic ``stat``.

    - ``pstat``, ``cstat``, ``ppstat``: Li & Ma (:func:`ppsig`); 0 for
      negative counts.
    - ``pgstat``: Gaussian background (:func:`pgsig`), or its known-background
      limit when ``bkg_err`` is 0; 0 for negative source counts.
    - ``gstat``, ``chi2``: Gaussian signal-to-noise
      ``(src - alpha * bkg) / sqrt(src_err**2 + (alpha * bkg_err)**2)``; 0
      when the total error is 0.

    Args:
        src: Summed source counts of the group.
        bkg: Summed background counts of the group.
        bkg_err: Quadrature-summed background count error.
        alpha: Source-to-background exposure and area scaling.
        stat: Fit statistic name.
        src_err: Quadrature-summed source count error; required for
            ``gstat`` and ``chi2``.

    Returns:
        Signed significance as a float.

    Raises:
        ValueError: If ``stat`` is unsupported, or ``src_err`` is missing for
            a Gaussian statistic.
    """

    if stat in _POISSON_STATS:
        if src < 0 or bkg < 0:
            return 0.0
        return float(ppsig(src, bkg, alpha))

    if stat == 'pgstat':
        if src < 0:
            return 0.0
        if bkg_err == 0:
            return _calc_known_bkg_significance(src, bkg * alpha)
        return float(pgsig(src, bkg * alpha, bkg_err * alpha))

    if stat in _GAUSSIAN_STATS:
        if src_err is None:
            raise ValueError(f'src_err is required for the {stat} significance')
        total_err = np.sqrt(src_err**2 + (alpha * bkg_err) ** 2)
        if total_err == 0:
            return 0.0
        return float((src - alpha * bkg) / total_err)

    raise ValueError(f'unsupported stat: {stat}')


def _build_threshold_check(
    src_cts, bkg_cts, bkg_err, src_err, alpha, stat, min_sigma, min_evt, min_nevt
):
    """Return ``is_threshold_met(start, stop)`` for an inclusive channel range.

    A threshold set to ``None`` is not checked, so the significance is only
    computed when ``min_sigma`` is given.

    Raises:
        ValueError: If ``stat`` is unsupported, or ``min_sigma`` is given for
            ``gstat`` or ``chi2`` without ``src_err``.
    """

    if stat not in _GROUPING_STATS:
        raise ValueError(f'unsupported stat: {stat}')
    if min_sigma is not None and stat in _GAUSSIAN_STATS and src_err is None:
        raise ValueError(f'src_err is required for min_sigma with stat={stat}')

    def is_threshold_met(start, stop):
        """Return whether channels ``start..stop`` meet every given threshold."""

        group = slice(start, stop + 1)
        src_sum = np.sum(src_cts[group])
        bkg_sum = np.sum(bkg_cts[group])

        if min_evt is not None and src_sum < min_evt:
            return False
        if min_nevt is not None and src_sum - bkg_sum * alpha < min_nevt:
            return False
        if min_sigma is not None:
            sigma = _calc_grouping_significance(
                src_sum,
                bkg_sum,
                np.sqrt(np.sum(bkg_err[group] ** 2)),
                alpha,
                stat,
                src_err=None if src_err is None else np.sqrt(np.sum(src_err[group] ** 2)),
            )
            if sigma < min_sigma:
                return False
        return True

    return is_threshold_met


def _merge_short_tail(seg_bins, is_threshold_met, max_bin):
    """Merge the last bin of a run backward until it meets the thresholds.

    Merging stops at the first bin of the run or before the merged bin would
    exceed ``max_bin``; ``seg_bins`` is edited in place.
    """

    tail_start, tail_stop = seg_bins[-1]
    while not is_threshold_met(tail_start, tail_stop) and len(seg_bins) >= 2:
        prev_start = seg_bins[-2][0]
        if tail_stop - prev_start + 1 > max_bin:
            break
        seg_bins.pop()
        seg_bins[-1] = (prev_start, tail_stop)
        tail_start = prev_start


def _flag_bins(bins, nchan):
    """Return OGIP grouping flags: 1 opens a bin, -1 continues it, 0 is excluded."""

    grouping = np.zeros(nchan, dtype=int)
    for start, stop in bins:
        grouping[start] = 1
        grouping[start + 1 : stop + 1] = -1

    return grouping


def check_grouping_thresholds(min_sigma=None, min_evt=None, min_nevt=None, max_bin=None):
    """Raise ``ValueError`` unless every grouping threshold is ``None`` or valid.

    ``min_sigma``, ``min_evt`` and ``min_nevt`` must be finite reals and
    ``max_bin`` an integer of at least 1.
    """

    for name, value in (('min_sigma', min_sigma), ('min_evt', min_evt), ('min_nevt', min_nevt)):
        validate_scalar(name, value, float, allow_none=True)
    validate_scalar('max_bin', max_bin, int, allow_none=True, ge=1)


def _parse_grouping_inputs(src_cts, bkg_cts, bkg_err, src_err, valid, max_bin, stat):
    """Return the grouping inputs as arrays with ``None`` options resolved.

    ``valid`` channels are those flagged exactly 1, so quality flags such as 2
    are excluded.
    """

    src_cts = np.asarray(src_cts, dtype=float)
    valid = np.ones(len(src_cts), dtype=bool) if valid is None else np.asarray(valid) == 1

    return (
        src_cts,
        np.asarray(bkg_cts, dtype=float),
        np.asarray(bkg_err, dtype=float),
        None if src_err is None else np.asarray(src_err, dtype=float),
        valid,
        np.inf if max_bin is None else max_bin,
        'pgstat' if stat is None else stat,
    )


def build_threshold_grouping(
    src_cts,
    bkg_cts,
    bkg_err,
    src_expo,
    bkg_expo,
    src_scal,
    bkg_scal,
    min_sigma=None,
    min_evt=None,
    min_nevt=None,
    max_bin=None,
    stat=None,
    valid=None,
    src_err=None,
):
    """Group channels sequentially until each bin meets the BaySpec thresholds.

    Within each contiguous run of valid channels, a bin grows one channel at a
    time and closes once it meets every threshold or reaches ``max_bin``
    channels. An unfinished last bin is merged backward within its run, never
    across excluded channels and never beyond ``max_bin``.

    Args:
        src_cts: Source counts per channel.
        bkg_cts: Background counts per channel.
        bkg_err: Background count errors per channel.
        src_expo: Source exposure (s).
        bkg_expo: Background exposure (s).
        src_scal: Source area scaling (BACKSCAL).
        bkg_scal: Background area scaling (BACKSCAL).
        min_sigma: Minimum significance under ``stat``; not checked if None.
        min_evt: Minimum source counts; None means 0.
        min_nevt: Minimum net counts; None means 0, so a bin always needs
            non-negative net counts.
        max_bin: Maximum channels per bin; None means unlimited.
        stat: Fit statistic for the significance; defaults to ``'pgstat'``.
        valid: Per-channel flags, where only 1 is valid; defaults to all valid.
        src_err: Source count errors per channel; required for ``min_sigma``
            with ``gstat`` or ``chi2``.

    Returns:
        Integer OGIP grouping flags, one per channel.

    Raises:
        ValueError: If a threshold or ``stat`` is invalid, or ``src_err`` is
            missing for ``min_sigma`` with a Gaussian statistic.
    """

    check_grouping_thresholds(min_sigma, min_evt, min_nevt, max_bin)
    src_cts, bkg_cts, bkg_err, src_err, valid, max_bin, stat = _parse_grouping_inputs(
        src_cts, bkg_cts, bkg_err, src_err, valid, max_bin, stat
    )
    alpha = src_expo * src_scal / (bkg_expo * bkg_scal)
    is_threshold_met = _build_threshold_check(
        src_cts,
        bkg_cts,
        bkg_err,
        src_err,
        alpha,
        stat,
        min_sigma,
        0 if min_evt is None else min_evt,
        0 if min_nevt is None else min_nevt,
    )

    bins = []
    for start, seg_end in _find_valid_runs(valid):
        seg_bins = []
        bin_start = start
        for stop in range(start, seg_end):
            if is_threshold_met(bin_start, stop) or stop - bin_start + 1 == max_bin:
                seg_bins.append((bin_start, stop))
                bin_start = stop + 1

        if bin_start < seg_end:
            seg_bins.append((bin_start, seg_end - 1))
            _merge_short_tail(seg_bins, is_threshold_met, max_bin)

        bins.extend(seg_bins)

    return _flag_bins(bins, len(src_cts))


def build_optimal_threshold_grouping(
    rsp_fwhm,
    src_cts,
    bkg_cts,
    bkg_err,
    src_expo,
    bkg_expo,
    src_scal,
    bkg_scal,
    min_sigma=None,
    min_evt=None,
    min_nevt=None,
    max_bin=None,
    stat=None,
    valid=None,
    src_err=None,
):
    """Extend Kaastra-Bleeker optimal bins until they meet the BaySpec thresholds.

    Within each contiguous run of valid channels, a bin starts at the most
    restrictive optimal width inside it, then grows until it meets every
    threshold or reaches ``max_bin``. The last bin of each run is merged
    backward until it meets the thresholds, never beyond ``max_bin``. The
    other arguments are as in :func:`build_threshold_grouping`.

    Args:
        rsp_fwhm: Response FWHM per channel, in channels.
        min_evt: Minimum source counts; not checked if None.
        min_nevt: Minimum net counts; not checked if None.

    Returns:
        Integer OGIP grouping flags, one per channel.

    Raises:
        ValueError: If a threshold or ``stat`` is invalid, if ``max_bin`` is
            smaller than an optimal bin width, or if ``src_err`` is missing
            for ``min_sigma`` with a Gaussian statistic.
    """

    check_grouping_thresholds(min_sigma, min_evt, min_nevt, max_bin)
    src_cts, bkg_cts, bkg_err, src_err, valid, max_bin, stat = _parse_grouping_inputs(
        src_cts, bkg_cts, bkg_err, src_err, valid, max_bin, stat
    )
    alpha = src_expo * src_scal / (bkg_expo * bkg_scal)
    is_threshold_met = _build_threshold_check(
        src_cts, bkg_cts, bkg_err, src_err, alpha, stat, min_sigma, min_evt, min_nevt
    )
    opt_widths = calculate_optimal_bin_widths(rsp_fwhm, src_cts, valid=valid)

    bins = []
    for start, seg_end in _find_valid_runs(valid):
        seg_stop = seg_end - 1
        seg_bins = []
        while start <= seg_stop:
            cand_stop = min(seg_stop, start + opt_widths[start] - 1)
            stop = cand_stop
            for i in range(start + 1, cand_stop + 1):
                stop = min(stop, i + opt_widths[i] - 1)

            if stop - start + 1 > max_bin:
                raise ValueError('max_bin cannot be smaller than the optimal bin width')

            while (
                not is_threshold_met(start, stop) and stop < seg_stop and stop - start + 1 < max_bin
            ):
                stop += 1

            seg_bins.append((start, stop))
            start = stop + 1

        _merge_short_tail(seg_bins, is_threshold_met, max_bin)
        bins.extend(seg_bins)

    return _flag_bins(bins, len(src_cts))


def build_grouping(
    src_cts,
    bkg_cts,
    bkg_err,
    src_expo,
    bkg_expo,
    src_scal,
    bkg_scal,
    method='threshold',
    rsp_fwhm=None,
    min_sigma=None,
    min_evt=None,
    min_nevt=None,
    max_bin=None,
    stat=None,
    valid=None,
    src_err=None,
):
    """Build OGIP grouping flags with the threshold or optimal method.

    The other arguments are passed to the selected builder.

    Args:
        method: ``'threshold'`` for :func:`build_threshold_grouping` or
            ``'optimal'`` for :func:`build_optimal_threshold_grouping`.
        rsp_fwhm: Response FWHM per channel; required for ``'optimal'``.

    Returns:
        Integer OGIP grouping flags, one per channel.

    Raises:
        ValueError: If ``method`` is unsupported, ``rsp_fwhm`` is missing for
            ``'optimal'``, or the builder rejects its inputs.
    """

    if method == 'threshold':
        return build_threshold_grouping(
            src_cts,
            bkg_cts,
            bkg_err,
            src_expo,
            bkg_expo,
            src_scal,
            bkg_scal,
            min_sigma=min_sigma,
            min_evt=min_evt,
            min_nevt=min_nevt,
            max_bin=max_bin,
            stat=stat,
            valid=valid,
            src_err=src_err,
        )

    if method == 'optimal':
        if rsp_fwhm is None:
            raise ValueError('rsp_fwhm is required for optimal grouping')
        return build_optimal_threshold_grouping(
            rsp_fwhm,
            src_cts,
            bkg_cts,
            bkg_err,
            src_expo,
            bkg_expo,
            src_scal,
            bkg_scal,
            min_sigma=min_sigma,
            min_evt=min_evt,
            min_nevt=min_nevt,
            max_bin=max_bin,
            stat=stat,
            valid=valid,
            src_err=src_err,
        )

    raise ValueError(f'unsupported grouping method: {method}')
