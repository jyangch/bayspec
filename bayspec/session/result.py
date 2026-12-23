"""Posterior loading and summaries for finished sampling jobs.

A posterior is always rebuilt from the snapshot frozen in its plan, never
from the live session, so later edits to data, priors or configs cannot
change an old result.
"""

import csv
import json
import math
import os
from types import MappingProxyType
import warnings

import numpy as np

from ..infer import BayesInfer, Posterior
from ..util.tools import select_model
from . import job
from .build import build_objects
from .check import (
    check_posterior,
    check_power_likelihood,
    make_check,
    read_sampler_diagnostics,
)

INTERVAL = 0.6827

# criteria compared, in table order; AICc falls back to AIC when undefined
COMPARE_CRITERIA = ('lnZ', 'BIC', 'AICc', 'WAIC', 'LOOIC')

# select_model thresholds in each criterion's native units, matching the verbal
# grades below (Kass & Raftery 1995; Burnham & Anderson 2002; Sivula et al. 2020)
SELECT_THRESHOLDS = MappingProxyType(
    {'lnZ': 1.0, 'BIC': 2.0, 'AIC': 2.0, 'AICc': 2.0, 'WAIC': 8.0, 'LOOIC': 8.0}
)

# scale of the deltas reported per criterion
_DELTA_SCALES = MappingProxyType(
    {
        'lnZ': '2 delta lnZ',
        'BIC': 'deviance (asymptotic 2 ln B)',
        'AIC': 'deviance',
        'AICc': 'deviance',
        'WAIC': 'deviance',
        'LOOIC': 'deviance',
    }
)

# Kass & Raftery (1995, Sec. 3.2) on the 2 ln B scale
_BAYES_GRADES = ((2, 'not worth more than a bare mention'), (6, 'positive'), (10, 'strong'))

# Burnham & Anderson (2002, Sec. 2.6), with the 2-4 and 7-10 gaps labelled transitional
_AIC_GRADES = (
    (2, 'substantial support'),
    (4, 'transitional'),
    (7, 'considerably less support'),
    (10, 'transitional'),
)

# Sivula et al. (2020, Sec. 6-7): |delta elpd| below this is no clear difference
_SMALL_ELPD = 4.0

# Sivula et al. (2020, Sec. 6-7): fewer channels make the elpd SE poorly calibrated
_FEW_CHANNELS = 100


def load_posterior(job_dir, entry):
    """Rebuild a finished job's posterior from its plan.

    Args:
        job_dir: The job directory holding ``plan.json``.
        entry: The posterior's results entry (``sampler``, ``savepath``).

    Returns:
        ``(Posterior, objects)``: the posterior and the private objects it
        was built on (see ``build.build_objects``).

    Raises:
        ValueError: If a data file changed or the sampler files are missing.
    """

    plan = job.read_plan(job_dir)
    objects = build_objects(plan['spec'])
    infer = BayesInfer(objects['infers'][plan['infer']])
    if not os.path.isdir(entry['savepath']):
        raise ValueError(f'sampler files of {plan["job_id"]!r} are missing: {entry["savepath"]}')
    ins = entry.get('settings', {}).get('ins', True)
    post = Posterior.load(infer, entry['savepath'], entry['sampler'], ins=ins)

    return post, objects


def _to_finite_float(value):
    """Return ``value`` as a finite float, or ``None``."""

    if value is None:
        return None
    value = float(value)

    return value if math.isfinite(value) else None


def summarize_posterior(post, addresses, sampler, savepath):
    """Summarise a posterior and check it.

    Args:
        post: A bayspec ``Posterior``.
        addresses: Session addresses of its free parameters, in fit order
            (``Posterior`` holds copies of the parameters, so they are
            matched by position).
        sampler: Sampler name.
        savepath: Folder holding the sampler's output files.

    Returns:
        ``(summary, checks)``. ``summary`` has ``params`` (address ->
        ``median``, ``low``, ``high`` at ``interval`` = 0.6827, ``best``),
        ``lnZ``/``lnZ_err`` (ln units, nested samplers only), ``WAIC``/
        ``WAIC_err`` (deviance scale, smaller is better), ``LOO``/``LOO_err``
        (elpd, log scale, larger is better; ``LOO_scale`` names it),
        ``AIC``, ``AICc``, ``BIC``, ``stat`` and ``dof`` at the best draw,
        ``nsample``, and sampler diagnostics ``ess``, ``ncall`` and
        ``max_tau`` (each ``None`` when not reported by the sampler).

    Raises:
        ValueError: If ``len(addresses)`` does not match ``post.free_nparams``.
    """

    if len(addresses) != post.free_nparams:
        raise ValueError(
            f'{len(addresses)} addresses for a posterior of {post.free_nparams} free parameters'
        )
    intervals = post.par_interval(INTERVAL)
    params = {}
    for i, address in enumerate(addresses):
        params[address] = {
            'median': _to_finite_float(post.par_median[i]),
            'low': _to_finite_float(intervals[i][0]),
            'high': _to_finite_float(intervals[i][1]),
            'best': _to_finite_float(post.par_best[i]),
        }

    criteria = post.ic_criteria['criteria']
    loo = post.loo(scale='log', pointwise=False)
    diagnostics = read_sampler_diagnostics(sampler, savepath)
    post.at_par(post.par_best)
    summary = {
        'params': params,
        'interval': INTERVAL,
        'lnZ': _to_finite_float(post.lnZ),
        'lnZ_err': _to_finite_float(post.lnZ_err),
        'WAIC': _to_finite_float(criteria['WAIC']['value']),
        'WAIC_err': _to_finite_float(criteria['WAIC']['error']),
        'LOO': _to_finite_float(loo.elpd_loo),
        'LOO_err': _to_finite_float(loo.se),
        'LOO_scale': 'log',
        'AIC': _to_finite_float(criteria['AIC']['value']),
        'AICc': _to_finite_float(criteria['AICc']['value']),
        'BIC': _to_finite_float(criteria['BIC']['value']),
        'stat': _to_finite_float(post.stat),
        'dof': int(post.dof),
        'nsample': len(post.posterior_sample),
        'ess': diagnostics['ess'],
        'ncall': diagnostics['ncall'],
        'max_tau': diagnostics['max_tau'],
    }

    return summary, check_posterior(post, summary, sampler, savepath)


def build_ic_bundle(post):
    """Return ``post.ic_criteria`` with a LOOIC entry shaped like its WAIC entry.

    LOOIC comes from ``post.loo(scale='deviance')``: value and error on the
    deviance scale (smaller is better), pointwise values, the PSIS
    ``warning`` and the per-channel diagnostics ``select_model`` needs to
    call a choice settled (``pareto_k``, ``good_k``, ``nearly_constant``,
    ``psis_failed``).
    """

    bundle = post.ic_criteria
    loo = post.loo(scale='deviance')
    bundle['criteria']['LOOIC'] = {
        'value': _to_finite_float(loo.elpd_loo),
        'error': _to_finite_float(loo.se),
        'scale': 'deviance',
        'higher_is_better': False,
        'penalty': _to_finite_float(loo.p_loo),
        'warning': bool(loo.warning),
        'pointwise': [float(value) for value in loo.loo_i],
        'pareto_k': np.asarray(loo.pareto_k, dtype=float),
        'good_k': float(loo.good_k),
        'nearly_constant': np.asarray(loo.nearly_constant, dtype=bool),
        'psis_failed': np.asarray(loo.psis_failed, dtype=bool),
    }

    return bundle


def grade_difference(criterion, delta, delta_error):
    """Describe a criterion difference on standard literature scales.

    Uses Kass & Raftery (1995) for ``lnZ``/``BIC``, Burnham & Anderson (2002)
    for ``AIC``/``AICc``, and Sivula et al. (2020) for ``WAIC``/``LOOIC``.

    Args:
        criterion: Criterion name.
        delta: Difference from the best model on the reported scale.
        delta_error: Its error, or ``None``.
    """

    size = abs(delta)
    if criterion in ('lnZ', 'BIC'):
        grades, last = _BAYES_GRADES, 'very strong'
        word = next((label for bound, label in grades if size < bound), last)
        return f'evidence against: {word}'
    if criterion in ('AIC', 'AICc'):
        grades, last = _AIC_GRADES, 'essentially no support'
        return next((label for bound, label in grades if size < bound), last)

    elpd, elpd_error = size / 2, (delta_error or 0) / 2
    if elpd < _SMALL_ELPD:
        return f'small difference (|delta elpd| = {elpd:.1f} < {_SMALL_ELPD:g})'
    if elpd > 2 * elpd_error:
        return f'worse predictive accuracy (delta elpd = {elpd:.1f} +/- {elpd_error:.1f})'

    return f'within 2 SE (delta elpd = {elpd:.1f} +/- {elpd_error:.1f})'


def _is_available(value):
    """Return whether an ``ic_criteria`` value is a finite number."""

    return isinstance(value, (int, float)) and math.isfinite(value)


def _build_comparison_row(key, selection, bundles):
    """Build one table row from a ``select_model`` result."""

    factor = 2.0 if key == 'lnZ' else 1.0
    group = selection['comparisons']['highest_score']
    models = {}
    for name, record in group['models'].items():
        delta = factor * record['delta']
        error = record['delta_error']
        error = None if error is None else factor * error
        is_best = name == group['reference_model']
        models[name] = {
            'value': bundles[name]['criteria'][key]['value'],
            'delta': delta,
            'delta_error': error,
            'grade': 'best' if is_best else grade_difference(key, delta, error),
        }

    return {
        'criterion': key,
        'scale': _DELTA_SCALES[key],
        'best': group['reference_model'],
        'selected': selection['best_model'],
        'models': models,
    }


def _collect_comparison_checks(key, row):
    """Return uncertainty notes for one comparison row."""

    checks = []
    for name, record in row['models'].items():
        if name == row['best'] or record['delta_error'] is None:
            continue
        if key == 'lnZ' and abs(record['delta']) < 2 * record['delta_error']:
            checks.append(
                make_check(
                    'warn',
                    'lnz_difference_within_error',
                    f'{name}: 2 delta lnZ = {record["delta"]:.1f} is within twice its error '
                    f'({record["delta_error"]:.1f}); rerun with more live points before '
                    'reading the evidence',
                )
            )
        if key in ('WAIC', 'LOOIC') and abs(record['delta']) / 2 < _SMALL_ELPD:
            checks.append(
                make_check(
                    'info',
                    'predictive_difference_small',
                    f'{name}: |delta elpd| by {key} is below {_SMALL_ELPD:g}, so the '
                    'predictive accuracy of the models does not clearly differ',
                )
            )

    return checks


def compare_posteriors(posts, criterion='WAIC'):
    """Compare posteriors of the same data by every available criterion.

    The caller must have checked that the posteriors share their data.

    Args:
        posts: Mapping of result name to ``Posterior``.
        criterion: Criterion whose ``select_model`` choice is reported as
            ``best_model``: ``'lnZ'``, ``'BIC'``, ``'AIC'``, ``'AICc'``,
            ``'WAIC'`` or ``'LOOIC'``.

    Returns:
        ``(result, checks)``; ``result`` has ``criterion``, ``best_model``,
        ``selection_status``, ``n_data_points`` and ``table``, one row per
        criterion (the AICc row is AIC when ``criterion`` is ``'AIC'``) with
        ``scale``, ``best`` (highest score), ``selected`` (``select_model``'s
        choice, preferring fewer parameters) and per-model ``value``,
        ``delta``, ``delta_error`` and ``grade``.

    A criterion that is missing for a posterior, or that ``select_model``
    refuses (WAIC with a single channel, ``lnZ`` without a valid error), is
    skipped with a ``criterion_unavailable`` check, so it cannot stop the
    comparison by another criterion.

    Raises:
        ValueError: If ``criterion`` is unknown or unavailable for a posterior.
    """

    if criterion not in SELECT_THRESHOLDS:
        raise ValueError(
            f'criterion should be one of {tuple(SELECT_THRESHOLDS)}, got {criterion!r}'
        )
    bundles = {name: build_ic_bundle(post) for name, post in posts.items()}
    checks, rows, selections, reasons = [], [], {}, {}

    def find_missing(key):

        return [
            name
            for name, bundle in bundles.items()
            if not _is_available(bundle['criteria'][key]['value'])
        ]

    for key in COMPARE_CRITERIA:
        if key == 'AICc' and criterion == 'AIC':
            key = 'AIC'
        elif key == 'AICc' and find_missing('AICc') and not find_missing('AIC'):
            message = f'AICc is undefined for {", ".join(find_missing("AICc"))}; AIC is used'
            checks.append(make_check('info', 'criterion_unavailable', message))
            key = 'AIC'
        missing = find_missing(key)
        if missing:
            message = f'{key} is not available for {", ".join(missing)}, so it is skipped'
            checks.append(make_check('info', 'criterion_unavailable', message))
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                selection = select_model(bundles, criterion=key, threshold=SELECT_THRESHOLDS[key])
        except ValueError as exc:
            reasons[key] = str(exc)
            message = f'{key} is skipped: {exc}'
            checks.append(make_check('info', 'criterion_unavailable', message))
            continue
        selections[key] = selection
        rows.append(_build_comparison_row(key, selection, bundles))
        checks += _collect_comparison_checks(key, rows[-1])

    if criterion not in selections:
        reason = f' ({reasons[criterion]})' if criterion in reasons else ''
        raise ValueError(
            f'{criterion} is not available for every posterior{reason}; choose another'
        )
    npoint = next(iter(bundles.values()))['n_data_points']
    if npoint < _FEW_CHANNELS:
        message = (
            f'only {npoint} channels: the standard errors of WAIC and LOO differences are '
            'poorly calibrated'
        )
        checks.append(make_check('info', 'few_channels', message))
    checks += check_power_likelihood(posts.values())
    chosen = selections[criterion]
    if chosen['selection_status'] == 'provisional':
        message = (
            f'the {criterion} choice is provisional because a diagnostic warned '
            '(see the posterior checks)'
        )
        checks.append(make_check('info', 'selection_provisional', message))
    result = {
        'criterion': criterion,
        'best_model': chosen['best_model'],
        'selection_status': chosen['selection_status'],
        'n_data_points': npoint,
        'table': rows,
    }

    return result, checks


def _compute_interval_errors(row):
    """Return ``(err_lo, err_hi)`` of a summary row, or ``(None, None)`` if undefined."""

    if None in (row['median'], row['low'], row['high']):
        return None, None

    return row['median'] - row['low'], row['high'] - row['median']


def write_result_table(name, summary, fmt, target):
    """Write a posterior's parameter table as CSV, JSON or a LaTeX row.

    A quantile that is not finite (stored as ``None``) leaves its CSV cells
    empty and its LaTeX cell as ``--``.

    Args:
        name: Result name (the LaTeX row label).
        summary: Its summary from :func:`summarize_posterior`.
        fmt: ``'csv'``, ``'json'`` or ``'latex'``.
        target: Output path.
    """

    params = summary['params']
    if fmt == 'json':
        with open(target, 'w') as f:
            json.dump({'name': name, **summary}, f, indent=4)
        return

    if fmt == 'csv':
        with open(target, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['address', 'median', 'low', 'high', 'err_lo', 'err_hi'])
            for address, row in params.items():
                errors = _compute_interval_errors(row)
                writer.writerow([address, row['median'], row['low'], row['high'], *errors])
        return

    cells = []
    for row in params.values():
        lower, upper = _compute_interval_errors(row)
        if lower is None:
            cells.append('--')
            continue
        cells.append(f'${row["median"]:.2f}_{{-{lower:.2f}}}^{{+{upper:.2f}}}$')
    with open(target, 'w') as f:
        f.write(f'% {name}: median and {summary["interval"]:.2%} interval\n')
        f.write('% ' + ' & '.join(['name', *params]) + '\n')
        f.write(' & '.join([name, *cells]) + r' \\' + '\n')
