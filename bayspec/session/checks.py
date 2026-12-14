"""Check records returned with every session operation.

A check is a dict ``{'level', 'code', 'message'}``:

- ``block``: a mathematical or physical error; the operation is refused.
- ``warn``: something the assistant must relay to the user verbatim.
- ``info``: context only.

Thresholds come in two kinds and every ``code`` says which: plain codes
for hard rules, and ``heuristic:``-prefixed codes for engineering
experience, which may only ``warn``.
"""

from types import MappingProxyType

import numpy as np

from ..util.significance import pgsig, ppsig

_LEVELS = ('info', 'warn', 'block')

# every numeric threshold with its source; 'heuristic' marks engineering experience
# (see docs/design/2026-12-14-statistical-thresholds-provenance.md)
THRESHOLDS = MappingProxyType(
    {
        'low_counts': (5, 'XSPEC User Guide App. B: chi-square wants >= 5 counts per channel'),
        'sparse_bkg_fraction': (0.5, 'heuristic: most background channels below low_counts'),
        'low_snr_sigma': (3.0, 'heuristic: net significance of the noticed channels'),
        'high_bkg_fraction': (0.9, 'heuristic: scaled background over source counts'),
    }
)

# normalised labels whose value must not be negative; defaults start at 0 or 1e-4
NONNEGATIVE_LABELS = ('nh', 'nh,0', 'e(b-v)', 'tau')

# data-side scale factors must stay strictly positive
POSITIVE_LABELS = ('sf', 'bf', 'rf')

# heuristic outer bounds in linear space, ported from the 2025 MCP prototype;
# a leading 'log' on a label means its prior bounds are log10 values
HEURISTIC_RANGES = {
    'alpha': (-5.0, 5.0),
    'beta': (-10.0, 5.0),
    'ec': (1e-2, 1e8),
    'ep': (1e-2, 1e8),
    'eb': (1e-2, 1e8),
    'kt': (1e-3, 1e4),
    'nh': (1e-4, 1e6),
}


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

    Args:
        prior_spec: ``{'name': ..., 'args': [...]}`` as used by ``build_prior``.
    """

    name, args = prior_spec.get('name'), list(prior_spec.get('args') or [])
    if name in ('unif', 'logunif') and len(args) == 2:
        return float(args[0]), float(args[1])
    if name == 'truncnorm' and len(args) == 4:
        a, b, loc, scale = (float(x) for x in args)
        return loc + a * scale, loc + b * scale

    return None, None


def check_prior(label, prior_spec):
    """Check a prior against hard sign rules and heuristic ranges.

    Args:
        label: Parameter label as bayspec writes it (e.g. ``'log$E_p$'``).
        prior_spec: ``{'name': ..., 'args': [...]}``.

    Returns:
        List of check records, empty when nothing is notable.
    """

    from .spec import normalize_label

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


def _notc_intervals(notc):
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


def check_signal(unit, entry):
    """Warn on a weak signal or a background-dominated spectrum.

    Uses the noticed channels: ``pgsig`` with the scaled background and its
    error for Gaussian backgrounds, ``ppsig`` (Li & Ma) for ``cstat`` and
    ``ppstat``. Units without a background are skipped.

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
    else:
        error = float(np.sqrt(np.sum(np.asarray(unit.bkg_errors) ** 2)))
        sigma = float(pgsig(source, alpha * background, alpha * error))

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
    intervals = _notc_intervals(entry.get('notc'))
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
