"""Check records returned with every session operation.

A check is a dict ``{'level', 'code', 'message'}``:

- ``block``: a mathematical or physical error; the operation is refused.
- ``warn``: something the assistant must relay to the user verbatim.
- ``info``: context only.

Thresholds come in two kinds and every ``code`` says which: plain codes
for hard rules, and ``heuristic:``-prefixed codes for engineering
experience, which may only ``warn``.
"""

import json
import os
from types import MappingProxyType

import numpy as np

from ..util.significance import pgsig, ppsig

_LEVELS = ('info', 'warn', 'block')

# every numeric threshold with its source; 'heuristic' marks engineering experience
THRESHOLDS = MappingProxyType(
    {
        'low_counts': (5, 'XSPEC User Guide App. B: chi-square wants >= 5 counts per channel'),
        'sparse_bkg_fraction': (0.5, 'heuristic: most background channels below low_counts'),
        'low_snr_sigma': (3.0, 'heuristic: net significance of the noticed channels'),
        'high_bkg_fraction': (0.9, 'heuristic: scaled background over source counts'),
        'boundary_fraction': (
            0.02,
            'heuristic: 1-sigma quantile within min(2% of prior width, 0.5 posterior 1-sigma '
            'width) of a finite bound',
        ),
        'min_ess': (400, 'Vehtari et al. (2021); UltraNest default min_ess: nested-sampler ESS'),
        'emcee_tau_factor': (50, 'emcee docs (autocorr tutorial): nstep >= 50 tau'),
        'emcee_burnin_factor': (2, 'heuristic (emcee docs, monitor tutorial): discard >= 2 tau'),
        'max_lnz_err': (0.5, 'heuristic: lnZ error in ln units (> 1 uncertainty on 2 delta lnZ)'),
        'max_stat_per_dof': (2.0, 'heuristic: poor fit'),
        'min_stat_per_dof': (0.5, 'heuristic (Kaastra 2017): gstat/chi2 only'),
        'residual_run': (7, 'heuristic: same-sign residual run, channels'),
        'residual_run_sigma': (
            3.5,
            'heuristic: Stouffer combined |sum(r)| / sqrt(L) over a same-sign residual run',
        ),
    }
)

# normalised labels whose value must not be negative; defaults start at 0 or 1e-4
NONNEGATIVE_LABELS = ('nh', 'nh,0', 'e(b-v)', 'tau')

# data-side scale factors must stay strictly positive
POSITIVE_LABELS = ('sf', 'bf', 'rf')

# heuristic outer bounds in linear space; a leading 'log' means log10 bounds
HEURISTIC_RANGES = MappingProxyType(
    {
        'alpha': (-5.0, 5.0),
        'beta': (-10.0, 5.0),
        'ec': (1e-2, 1e8),
        'ep': (1e-2, 1e8),
        'eb': (1e-2, 1e8),
        'kt': (1e-3, 1e4),
        'nh': (1e-4, 1e6),
    }
)


def make_check(level, code, message):
    """Build one check record.

    Args:
        level: ``'info'``, ``'warn'`` or ``'block'``.
        code: Short identifier; prefix ``heuristic:`` for experience-based rules.
        message: Sentence for the user.

    Raises:
        ValueError: If ``level`` is unknown.
    """

    if level not in _LEVELS:
        raise ValueError(f'check level should be one of {_LEVELS}, got {level!r}')

    return {'level': level, 'code': code, 'message': message}


def has_block(checks):
    """Return ``True`` when any check in ``checks`` has level ``block``."""

    return any(check['level'] == 'block' for check in checks)


def prior_bounds(prior_spec):
    """Return ``(low, high)`` support bounds of a prior spec, ``None`` where open.

    ``logunif(min, max, loc=0, scale=1)`` follows ``scipy.stats.loguniform``:
    its support is ``[loc + scale * min, loc + scale * max]``.

    Args:
        prior_spec: ``{'name': ..., 'args': [...]}`` as used by ``build_prior``.
    """

    name, args = prior_spec.get('name'), list(prior_spec.get('args') or [])
    if name == 'unif' and len(args) == 2:
        return float(args[0]), float(args[1])
    if name == 'logunif' and 2 <= len(args) <= 4:
        # missing loc and scale take their defaults 0 and 1
        low, high, loc, scale = [*map(float, args), *(0.0, 1.0)[len(args) - 2 :]]
        return loc + scale * low, loc + scale * high
    if name == 'truncnorm' and len(args) == 4:
        z_low, z_high, loc, scale = (float(arg) for arg in args)
        return loc + z_low * scale, loc + z_high * scale

    return None, None


def check_prior(label, prior_spec):
    """Check a prior against hard sign rules and heuristic ranges.

    Args:
        label: Parameter label as bayspec writes it (e.g. ``'log$E_p$'``).
        prior_spec: ``{'name': ..., 'args': [...]}``.

    Returns:
        List of check records, empty when nothing is notable.
    """

    from .snapshot import normalize_label

    key = normalize_label(label)
    low, high = prior_bounds(prior_spec)
    if low is None:
        return []

    checks = []
    if key in NONNEGATIVE_LABELS and low < 0:
        checks.append(
            make_check(
                'block',
                'prior_negative',
                f'{label} cannot be negative, but its prior lower bound is {low:g}',
            )
        )
    if key in POSITIVE_LABELS and low <= 0:
        checks.append(
            make_check(
                'block',
                'prior_not_positive',
                f'{label} must be positive, but its prior lower bound is {low:g}',
            )
        )

    is_log = key.startswith('log')
    base = key[3:] if is_log else key
    if base in HEURISTIC_RANGES:
        # clamp exponents so a huge log bound cannot overflow a float
        lin_low, lin_high = (
            (10.0 ** np.clip(low, -300, 300), 10.0 ** np.clip(high, -300, 300))
            if is_log
            else (low, high)
        )
        phys_low, phys_high = HEURISTIC_RANGES[base]
        if lin_low < phys_low or lin_high > phys_high:
            checks.append(
                make_check(
                    'warn',
                    f'heuristic:range_{base}',
                    f'prior of {label} spans {lin_low:g} to {lin_high:g} (linear), beyond the '
                    f'usual {phys_low:g} to {phys_high:g}; please confirm with the user',
                )
            )

    return checks


def _parse_notc_intervals(notc):
    """Return ``notc`` as a list of ``[low, high]`` pairs."""

    if notc is None:
        return []
    if len(notc) == 2 and all(np.isscalar(x) for x in notc):
        return [list(notc)]

    return [list(pair) for pair in notc]


def check_statistic(entry):
    """Check that the fit statistic matches whether a background is loaded.

    bayspec's ``cstat``/``ppstat`` profile a Poisson background; with no
    background file they fit a fake zero-count background that absorbs
    source counts. bayspec's ``pstat`` ignores the background entirely,
    unlike XSPEC's ``pstat``.

    Args:
        entry: Session entry of a data unit (``stat``, optional ``bkg``).

    Returns:
        ``block`` for ``cstat``/``ppstat`` without a background, ``warn``
        for ``pstat`` with one.
    """

    stat = entry.get('stat', 'pgstat')
    has_bkg = entry.get('bkg') is not None
    if stat in ('cstat', 'ppstat') and not has_bkg:
        return [
            make_check(
                'block',
                'background_stat_without_background',
                f'{stat} models a Poisson background but no background file was given; '
                'use pstat for a spectrum with no background, or add the background file',
            )
        ]
    if stat == 'pstat' and has_bkg:
        return [
            make_check(
                'warn',
                'pstat_ignores_background',
                'pstat ignores the background file; use cstat for a Poisson background '
                'or pgstat for a Gaussian one',
            )
        ]

    return []


def check_background_type(unit, entry):
    """Warn when the statistic does not suit the background's error type.

    The background error type comes from its ``POISSERR`` keyword
    (OGIP/92-007); the statistic premises follow XSPEC App. B.

    Args:
        unit: The built ``DataUnit``.
        entry: Its session entry (``stat``, ``bkg``).

    Returns:
        ``bkg_gaussian_with_cstat``, ``bkg_poisson_with_pgstat`` or
        ``low_counts_with_chi2`` warnings.
    """

    from .data import read_poisserr

    stat = entry.get('stat', 'pgstat')
    low_counts = THRESHOLDS['low_counts'][0]
    checks = []
    if stat in ('gstat', 'chi2'):
        sparse = int(np.sum(np.asarray(unit.src_counts) < low_counts))
        if sparse:
            checks.append(
                make_check(
                    'warn',
                    'low_counts_with_chi2',
                    f'{sparse} noticed source channels have fewer than {low_counts} counts, '
                    f'where {stat} is biased; use cstat or pgstat, or group channels with grpg',
                )
            )
    if entry.get('bkg') is None:
        return checks

    poisserr = read_poisserr(entry['bkg'])
    if stat in ('cstat', 'ppstat') and poisserr is False:
        checks.append(
            make_check(
                'warn',
                'bkg_gaussian_with_cstat',
                f'the background has Gaussian errors (POISSERR = F) but {stat} assumes a '
                'Poisson background; pgstat is usually the right statistic',
            )
        )
    if stat == 'pgstat' and poisserr is True:
        fraction = float(np.mean(np.asarray(unit.bkg_counts) < low_counts))
        if fraction > THRESHOLDS['sparse_bkg_fraction'][0]:
            checks.append(
                make_check(
                    'warn',
                    'bkg_poisson_with_pgstat',
                    f'the background is Poisson (POISSERR = T) and {fraction:.0%} of its noticed '
                    f'channels have fewer than {low_counts} counts, too few for the Gaussian '
                    'background pgstat assumes; cstat is usually the right statistic',
                )
            )

    return checks


def known_bkg_sig(src_counts, bkg_counts):
    r"""Return Poisson significance of ``src_counts`` over known ``bkg_counts``.

    Signed square root of the likelihood ratio,
    :math:`2 [n \ln(n / b) - (n - b)]`, with :math:`n` = ``src_counts`` and
    :math:`b` = ``bkg_counts``, for a background without error (``STAT_ERR``
    of zero).
    """

    if bkg_counts <= 0:
        return float('inf') if src_counts > 0 else 0.0
    if src_counts <= 0:
        return -float(np.sqrt(2 * bkg_counts))
    ratio = 2 * (src_counts * np.log(src_counts / bkg_counts) - (src_counts - bkg_counts))

    return float(np.sign(src_counts - bkg_counts) * np.sqrt(max(ratio, 0.0)))


def check_signal(unit, entry):
    """Warn on a weak signal or a background-dominated spectrum.

    Uses the noticed channels: ``ppsig`` (Li & Ma) for ``cstat`` and
    ``ppstat``; ``pgsig`` with the scaled background and its error for
    ``pgstat`` (Poisson source, Gaussian background); and for the Gaussian
    statistics ``chi2`` and ``gstat``, whose source counts may be negative,
    the net counts over their combined Gaussian error. Units without a
    background are skipped.

    Args:
        unit: The built ``DataUnit``.
        entry: Its session entry.

    Returns:
        ``heuristic:low_snr`` and ``heuristic:high_bkg_fraction`` warnings.
    """

    stat = entry.get('stat', 'pgstat')
    if entry.get('bkg') is None or stat == 'pstat':
        return []

    alpha = float(unit.corr_alpha)
    source = float(np.sum(unit.src_counts))
    background = float(np.sum(unit.bkg_counts))
    if stat in ('cstat', 'ppstat'):
        sigma = float(ppsig(source, background, alpha))
    elif stat in ('chi2', 'gstat'):
        variance = np.sum(np.asarray(unit.src_errors) ** 2)
        variance += alpha**2 * np.sum(np.asarray(unit.bkg_errors) ** 2)
        net = source - alpha * background
        sigma = float(net / np.sqrt(variance)) if variance > 0 else float(np.copysign(np.inf, net))
    else:
        error = float(np.sqrt(np.sum(np.asarray(unit.bkg_errors) ** 2)))
        if error > 0:
            sigma = float(pgsig(source, alpha * background, alpha * error))
        else:
            sigma = known_bkg_sig(source, alpha * background)

    checks = []
    min_sigma = THRESHOLDS['low_snr_sigma'][0]
    if sigma < min_sigma:
        checks.append(
            make_check(
                'warn',
                'heuristic:low_snr',
                f'net significance of the noticed channels is {sigma:.1f} sigma (< {min_sigma:g}); '
                'parameters will be poorly constrained, consider an upper limit instead',
            )
        )
    fraction = alpha * background / source if source > 0 else np.inf
    max_fraction = THRESHOLDS['high_bkg_fraction'][0]
    if fraction > max_fraction:
        checks.append(
            make_check(
                'warn',
                'heuristic:high_bkg_fraction',
                f'the scaled background is {fraction:.0%} of the source counts '
                f'(> {max_fraction:.0%}); results depend strongly on the background model',
            )
        )

    return checks


def check_data_unit(unit, entry):
    """Check a data unit's statistic and noticed energy range.

    Args:
        unit: The built ``DataUnit``.
        entry: Its session entry; ``entry['notc']`` is the requested range.

    Returns:
        The :func:`check_statistic` checks; unless they block, the
        :func:`check_background_type` and :func:`check_signal` warnings;
        then ``block`` when every
        requested interval lies outside the response channel range, or
        ``warn`` when an interval is clipped by it.
    """

    checks = check_statistic(entry)
    if not has_block(checks):
        checks += check_background_type(unit, entry) + check_signal(unit, entry)
    chbin = np.asarray(unit.rsp_ins.chbin)
    low, high = float(np.min(chbin)), float(np.max(chbin))
    intervals = _parse_notc_intervals(entry.get('notc'))
    if not intervals:
        return checks

    if all(hi <= low or lo >= high for lo, hi in intervals):
        checks.append(
            make_check(
                'block',
                'notc_outside_response',
                f'notc {entry["notc"]} lies outside the response range {low:g}-{high:g} keV',
            )
        )
    elif any(lo < low or hi > high for lo, hi in intervals):
        checks.append(
            make_check(
                'warn',
                'notc_clipped',
                f'notc {entry["notc"]} extends beyond the response range {low:g}-{high:g} keV '
                'and is clipped to it',
            )
        )

    return checks


# ---- posterior checks ----


def find_sign_runs(values, min_run):
    """Return ``[(start, length)]`` of runs of at least ``min_run`` same-sign values.

    Zeros end a run and never start one.
    """

    signs = np.sign(np.asarray(values, dtype=float))
    runs, start = [], 0
    for i in range(1, len(signs) + 1):
        if i < len(signs) and signs[i] == signs[start] and signs[i] != 0:
            continue
        if signs[start] != 0 and i - start >= min_run:
            runs.append((start, i - start))
        start = i

    return runs


def _find_significant_sign_runs(values, min_run, min_sigma):
    r"""Return ``[(start, length, sigma)]`` of same-sign runs exceeding ``min_sigma``.

    ``sigma`` is the run's Stouffer combined significance
    :math:`|\sum r_i| / \sqrt{L}` for residuals ``r_i`` over a run of length
    ``L >= min_run``. Filtering on combined significance avoids flagging
    small-amplitude random sign runs on detectors with many channels.
    """

    arr = np.asarray(values, dtype=float)
    hits = []
    for start, length in find_sign_runs(arr, min_run):
        sigma = float(abs(np.sum(arr[start : start + length])) / np.sqrt(length))
        if sigma >= min_sigma:
            hits.append((start, length, sigma))

    return hits


def _read_output(savepath, name):
    """Read ``1-<name>`` from a sampler's output folder, or ``None``."""

    path = os.path.join(savepath, '1-' + name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _read_nested_stats(sampler, savepath):
    """Read a nested sampler's ``1-*_stats.json`` dict, or an empty dict."""

    stats_name = {'multinest': 'posterior_stats.json'}.get(sampler, f'{sampler}_stats.json')
    stats = _read_output(savepath, stats_name)
    if stats is None and sampler == 'dynesty':
        stats = _read_output(savepath, 'dynesty_dynamic_stats.json')

    return stats if isinstance(stats, dict) else {}


def _parse_emcee_tau(raw):
    """Return the finite max autocorrelation time from ``1-autocorr_time.json``, or ``None``."""

    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (list, tuple)) and any(isinstance(x, bool) for x in raw):
        return None
    try:
        values = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        return None
    if values.size == 0 or not np.all(np.isfinite(values)):
        return None

    return float(np.max(values))


def _to_finite_float(value):
    """Return a non-bool finite float, or ``None``."""

    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    number = float(value)

    return number if np.isfinite(number) else None


def _to_nonneg_int(value):
    """Return a non-bool non-negative integer, or ``None``."""

    if isinstance(value, bool):
        return None
    if isinstance(value, (int, np.integer)):
        number = int(value)
        return number if number >= 0 else None
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if np.isfinite(number) and number.is_integer() and number >= 0:
            return int(number)

    return None


def read_sampler_diagnostics(sampler, savepath):
    """Read sampler-reported convergence diagnostics from ``savepath``.

    Args:
        sampler: Sampler name.
        savepath: Folder holding the ``1-*`` output files.

    Returns:
        Dict ``{'ess', 'ncall', 'max_tau'}``, each ``None`` when the sampler
        does not report that diagnostic or its recorded value is not finite.
    """

    if sampler == 'emcee':
        max_tau = _parse_emcee_tau(_read_output(savepath, 'autocorr_time.json'))
        return {'ess': None, 'ncall': None, 'max_tau': max_tau}

    stats = _read_nested_stats(sampler, savepath)

    return {
        'ess': _to_finite_float(stats.get('ess')),
        'ncall': _to_nonneg_int(stats.get('ncall')),
        'max_tau': None,
    }


def check_sampler_output(sampler, savepath, lnz_err):
    """Check a sampler's convergence from the files it wrote.

    R-hat is never computed: bayspec runs one ensemble or one nested run,
    not the independent chains rank-normalized split-R-hat requires
    (Vehtari et al. 2021); the walkers of one emcee ensemble are not
    independent chains (emcee docs, autocorr tutorial). An autocorrelation
    time or effective sample size that is not finite counts as failing its
    check.

    Args:
        sampler: Sampler name.
        savepath: Folder holding the ``1-*`` output files.
        lnz_err: Evidence uncertainty (ln units) or ``None``.

    Returns:
        ``nested_not_converged`` (also when MultiNest stopped at its
        ``max_iter`` cap), ``low_ess``, ``heuristic:large_lnz_err``,
        ``emcee_short_chain`` and ``heuristic:emcee_burnin`` warnings.
    """

    checks = []
    if sampler == 'emcee':
        max_tau = _parse_emcee_tau(_read_output(savepath, 'autocorr_time.json'))
        nstep = _read_output(savepath, 'nstep.json')
        discard = _read_output(savepath, 'discard.json')
        factor = THRESHOLDS['emcee_tau_factor'][0]
        if max_tau is None or nstep is None:
            checks.append(
                make_check(
                    'warn',
                    'emcee_short_chain',
                    'the chain is too short to estimate its autocorrelation time; '
                    f'run more steps (at least {factor} autocorrelation times)',
                )
            )
            return checks
        if nstep < factor * max_tau:
            checks.append(
                make_check(
                    'warn',
                    'emcee_short_chain',
                    f'{nstep} steps is less than {factor} autocorrelation times '
                    f'({factor} x {max_tau:.1f}); run more steps',
                )
            )
        burnin = THRESHOLDS['emcee_burnin_factor'][0]
        if discard is not None and discard < burnin * max_tau:
            checks.append(
                make_check(
                    'warn',
                    'heuristic:emcee_burnin',
                    f'discard = {discard} is less than {burnin} autocorrelation times '
                    f'({max_tau:.1f}); the start of the chain may still be in the sample',
                )
            )
        return checks

    stats = _read_nested_stats(sampler, savepath)
    capped = sampler == 'multinest' and os.path.exists(
        os.path.join(savepath, '1-max_iter_warning.txt')
    )
    if capped:
        checks.append(
            make_check(
                'warn',
                'nested_not_converged',
                'MultiNest stopped at its max_iter cap before reaching the evidence '
                'tolerance; run it again with a larger max_iter or more live points',
            )
        )
    elif stats.get('converged') is False:
        checks.append(
            make_check(
                'warn',
                'nested_not_converged',
                f'{sampler} reports that it did not converge; run it again with more '
                'live points or a larger call budget',
            )
        )
    min_ess = THRESHOLDS['min_ess'][0]
    ess = stats.get('ess')
    if ess is not None and not ess >= min_ess:
        checks.append(
            make_check(
                'warn',
                'low_ess',
                f'effective sample size {ess:.0f} is below {min_ess}; quantiles and '
                'intervals are noisy, increase the live points',
            )
        )
    max_err = THRESHOLDS['max_lnz_err'][0]
    if lnz_err is not None and lnz_err > max_err:
        checks.append(
            make_check(
                'warn',
                'heuristic:large_lnz_err',
                f'the lnZ error is {lnz_err:.2f} (> {max_err}); evidence comparisons '
                'need more live points',
            )
        )

    return checks


def check_power_likelihood(posts):
    """Warn when a posterior weights a data unit (``weight != 1``).

    A weighted likelihood is a power likelihood, so WAIC and LOO lose their
    usual meaning of predictive accuracy for independent observations.

    Args:
        posts: Iterable of bayspec ``Posterior`` objects.

    Returns:
        A ``power_likelihood`` warning, or an empty list.
    """

    if not any(post.has_nonunit_weights for post in posts):
        return []
    message = (
        'a data unit has weight != 1, so the likelihood is a power likelihood; WAIC and LOO '
        'do not keep their usual meaning for independent observations'
    )

    return [make_check('warn', 'power_likelihood', message)]


def _check_boundaries(post, summary):
    """Warn when a 1-sigma quantile piles up at a finite prior bound.

    Requiring proximity relative to both the prior width and the posterior's
    own 1-sigma width avoids false positives on narrow, well-constrained
    posteriors sitting inside a wide linear prior (e.g. ``tbabs`` ``N_H``
    near 1 on ``unif(0.0001, 50)``) while still catching true boundary hits
    without flagging flat unconstrained posteriors.
    """

    fraction = THRESHOLDS['boundary_fraction'][0]
    checks = []
    for par, (address, row) in zip(post.free_par.values(), summary['params'].items(), strict=True):
        low, high = float(par.prior.ppf(0.0)), float(par.prior.ppf(1.0))
        if not (np.isfinite(low) and np.isfinite(high)) or None in (row['low'], row['high']):
            continue
        post_width = max(row['high'] - row['low'], 0.0)
        margin = min(fraction * (high - low), 0.5 * post_width)
        side = None
        if row['low'] <= low or row['low'] - low < margin:
            side = f'lower bound {low:g}'
        elif row['high'] >= high or high - row['high'] < margin:
            side = f'upper bound {high:g}'
        if side:
            checks.append(
                make_check(
                    'warn',
                    'heuristic:boundary_hit',
                    f'{address}: the posterior piles up at the prior {side}; the data may '
                    'want values outside the prior, so widen it if that is physical',
                )
            )

    return checks


def _check_fit_quality(post, summary):
    """Warn on a poor stat/dof and on long same-sign residual runs at the median."""

    checks = []
    stats = [stat for pair in post.Pair for stat in pair.data.stats]
    names = [name for pair in post.Pair for name in pair.data.data]
    stat, dof = summary['stat'], summary['dof']
    if stat is not None and dof:
        ratio = stat / dof
        high = THRESHOLDS['max_stat_per_dof'][0]
        low = THRESHOLDS['min_stat_per_dof'][0]
        gaussian = all(s in ('gstat', 'chi2') for s in stats)
        if ratio > high or (gaussian and ratio < low):
            checks.append(
                make_check(
                    'warn',
                    'heuristic:stat_per_dof',
                    f'stat/dof = {stat:.1f}/{dof} = {ratio:.2f}; the model may not describe '
                    'the data (look at the residuals)'
                    if ratio > high
                    else f'stat/dof = {ratio:.2f} < {low}; the errors may be overestimated',
                )
            )

    min_run = THRESHOLDS['residual_run'][0]
    min_sigma = THRESHOLDS['residual_run_sigma'][0]
    post.at_par(post.par_median)
    try:
        residuals = post.residual
    finally:
        post.at_par(post.par_best)
    for name, values in zip(names, residuals, strict=True):
        runs = _find_significant_sign_runs(values, min_run, min_sigma)
        if runs:
            longest = max(length for _, length, _ in runs)
            peak_sigma = max(sigma for _, _, sigma in runs)
            checks.append(
                make_check(
                    'warn',
                    'heuristic:residual_run',
                    f'{name}: {len(runs)} run(s) of >= {min_run} adjacent channels with '
                    f'residuals of one sign and combined significance >= {min_sigma:g} sigma '
                    f'(longest {longest}, max {peak_sigma:.1f} sigma); check the residual plot '
                    'for an unmodeled feature or calibration offset',
                )
            )

    return checks


def check_posterior(post, summary, sampler, savepath):
    """Check a posterior sample and its best fit.

    Args:
        post: A bayspec ``Posterior``.
        summary: Its summary from ``result.summarize_posterior``.
        sampler: Sampler name.
        savepath: Folder holding the sampler's output files.

    Returns:
        List of warning records (see ``THRESHOLDS`` for each threshold).
    """

    checks = _check_boundaries(post, summary)
    checks += check_sampler_output(sampler, savepath, summary['lnZ_err'])
    if post.waic().warning:
        checks.append(
            make_check(
                'warn',
                'waic_unreliable',
                'WAIC is unreliable here (posterior variance of the log-likelihood > 0.4 '
                'for some channels); prefer LOO',
            )
        )
    if post.loo(scale='log', pointwise=False).warning:
        checks.append(
            make_check(
                'warn',
                'loo_unreliable',
                'PSIS-LOO is unreliable here (Pareto k too large for some channels); '
                'treat LOO comparisons with care',
            )
        )
    checks += _check_fit_quality(post, summary)
    checks += check_power_likelihood([post])

    return checks
