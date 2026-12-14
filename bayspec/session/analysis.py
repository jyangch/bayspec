"""Posterior loading and summaries for finished sampling jobs.

A posterior is always rebuilt from the snapshot frozen in its plan, never
from the live session, so later edits to data, priors or configs cannot
change an old result.
"""

import math
import os

from ..infer import BayesInfer, Posterior
from . import jobs
from .checks import check_posterior

INTERVAL = 0.6827


def load_posterior(job_dir, entry):
    """Rebuild a finished job's posterior from its plan.

    Args:
        job_dir: The job directory holding ``plan.json``.
        entry: The posterior's results entry (``sampler``, ``savepath``).

    Returns:
        ``(Posterior, objects)``: the posterior and the private objects it
        was built on (see ``session.build_objects``).

    Raises:
        ValueError: If a data file changed or the sampler files are missing.
    """

    from .session import build_objects

    plan = jobs.read_plan(job_dir)
    objects = build_objects(plan['spec'])
    infer = BayesInfer(objects['infers'][plan['infer']])
    if not os.path.isdir(entry['savepath']):
        raise ValueError(f'sampler files of {plan["job_id"]!r} are missing: {entry["savepath"]}')
    post = Posterior.load(infer, entry['savepath'], entry['sampler'])

    return post, objects


def _number(value):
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
        and ``nsample``.
    """

    if len(addresses) != post.free_nparams:
        raise ValueError(
            f'{len(addresses)} addresses for a posterior of {post.free_nparams} free parameters'
        )
    intervals = post.par_interval(INTERVAL)
    params = {}
    for i, address in enumerate(addresses):
        params[address] = {
            'median': _number(post.par_median[i]),
            'low': _number(intervals[i][0]),
            'high': _number(intervals[i][1]),
            'best': _number(post.par_best[i]),
        }

    criteria = post.ic_criteria['criteria']
    loo = post.loo(scale='log', pointwise=False)
    post.at_par(post.par_best)
    summary = {
        'params': params,
        'interval': INTERVAL,
        'lnZ': _number(post.lnZ),
        'lnZ_err': _number(post.lnZ_err),
        'WAIC': _number(criteria['WAIC']['value']),
        'WAIC_err': _number(criteria['WAIC']['error']),
        'LOO': _number(loo.elpd_loo),
        'LOO_err': _number(loo.se),
        'LOO_scale': 'log',
        'AIC': _number(criteria['AIC']['value']),
        'AICc': _number(criteria['AICc']['value']),
        'BIC': _number(criteria['BIC']['value']),
        'stat': _number(post.stat),
        'dof': int(post.dof),
        'nsample': len(post.posterior_sample),
    }

    return summary, check_posterior(post, summary, sampler, savepath)
