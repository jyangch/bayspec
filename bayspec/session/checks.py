"""Check records returned with every session operation.

A check is a dict ``{'level', 'code', 'message'}``:

- ``block``: a mathematical or physical error; the operation is refused.
- ``warn``: something the assistant must relay to the user verbatim.
- ``info``: context only.

Thresholds come in two kinds and every ``code`` says which: plain codes
for hard rules, and ``heuristic:``-prefixed codes for engineering
experience, which may only ``warn``.
"""

import numpy as np

_LEVELS = ('info', 'warn', 'block')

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
        lin_low, lin_high = (10**low, 10**high) if is_log else (low, high)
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


def check_data_unit(unit, entry):
    """Check a data unit's noticed energy range against its response.

    Args:
        unit: The built ``DataUnit``.
        entry: Its session entry; ``entry['notc']`` is the requested range.

    Returns:
        ``block`` when every requested interval lies outside the response
        channel range, ``warn`` when an interval is clipped by it.
    """

    chbin = np.asarray(unit.rsp_ins.chbin)
    low, high = float(np.min(chbin)), float(np.max(chbin))
    intervals = _notc_intervals(entry.get('notc'))
    if not intervals:
        return []

    if all(hi <= low or lo >= high for lo, hi in intervals):
        return [
            make_check(
                'block',
                'notc_outside_response',
                f'notc {entry["notc"]} lies outside the response range {low:g}-{high:g} keV',
            )
        ]
    if any(lo < low or hi > high for lo, hi in intervals):
        return [
            make_check(
                'warn',
                'notc_clipped',
                f'notc {entry["notc"]} extends beyond the response range {low:g}-{high:g} keV '
                'and is clipped to it',
            )
        ]

    return []
