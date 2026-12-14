"""Fit-statistic preview and the maximum-likelihood fit.

The maximum-likelihood fit is a diagnostic: it reports the best fit but
leaves every parameter value as it found it (see :func:`run_maxlike`).
"""

import json
import math
import os

MAXLIKE_METHODS = ('iminuit', 'lmfit')


def _free_rows(infer, addresses):
    """Return ``[{'address', 'value'}]`` for the free parameters, in fit order."""

    return [{'address': addresses[id(par)], 'value': par.val} for par in infer.free_par.values()]


def preview_fit(infer, addresses):
    """Evaluate the fit statistic at the current parameter values.

    Args:
        infer: A bayspec ``Infer``.
        addresses: Map from ``id(Par)`` to its session address.

    Returns:
        Dict with ``stat``, ``dof``, ``stat_per_dof`` (``None`` when
        ``dof <= 0``) and ``free_params``.
    """

    stat, dof = float(infer.stat), int(infer.dof)

    return {
        'stat': stat,
        'dof': dof,
        'stat_per_dof': stat / dof if dof > 0 else None,
        'free_params': _free_rows(infer, addresses),
    }


def _finite_or_none(value):
    """Return ``value`` as a float, or ``None`` when it is missing or not finite."""

    if value is None or not math.isfinite(value):
        return None

    return float(value)


def read_maxlike_errors(savepath, names):
    """Read the parameter errors bayspec wrote for a maximum-likelihood fit.

    Args:
        savepath: Directory holding bayspec's ``1-maxlike_res.json``.
        names: Addresses of the free parameters, in fit order.

    Returns:
        ``(errors, minos_errors)``: ``errors`` maps each address to its
        symmetric error (Hesse for iminuit, ``stderr`` for lmfit; ``None``
        when it could not be estimated); ``minos_errors`` maps each address
        to ``[lower, upper]`` (iminuit only, else ``None``).
    """

    with open(os.path.join(savepath, '1-maxlike_res.json')) as f:
        saved = json.load(f)
    errors = {name: _finite_or_none(e) for name, e in zip(names, saved['errors'], strict=True)}
    minos = saved.get('minos_errors')
    if minos is not None:
        minos = {
            name: [_finite_or_none(low), _finite_or_none(high)]
            for name, (low, high) in zip(names, minos, strict=True)
        }

    return errors, minos


def run_maxlike(maxlike, method, savepath, addresses):
    """Run a maximum-likelihood fit and restore every parameter afterwards.

    Args:
        maxlike: A bayspec ``MaxLikeFit``.
        method: ``'iminuit'`` or ``'lmfit'``.
        savepath: Directory for the bootstrap sample and fit summary.
        addresses: Map from ``id(Par)`` to its session address.

    Returns:
        ``(bootstrap, summary)``: the bayspec ``Bootstrap`` (its stored
        truth is the best fit) and ``{'method', 'best', 'errors',
        'minos_errors', 'stat', 'dof'}`` with ``best`` mapping addresses to
        best-fit values (errors: see :func:`read_maxlike_errors`).

    Raises:
        ValueError: If ``method`` is not supported.
    """

    if method not in MAXLIKE_METHODS:
        raise ValueError(f'method should be one of {MAXLIKE_METHODS}, got {method!r}')

    saved = [(par, par.val) for par in maxlike.par.values()]
    try:
        bootstrap = getattr(maxlike, method)(savepath)
        best = {row['address']: float(row['value']) for row in _free_rows(maxlike, addresses)}
        errors, minos_errors = read_maxlike_errors(savepath, list(best))
        summary = {
            'method': method,
            'best': best,
            'errors': errors,
            'minos_errors': minos_errors,
            'stat': float(maxlike.stat),
            'dof': int(maxlike.dof),
        }
    finally:
        for par, value in saved:
            par.val = value

    return bootstrap, summary
