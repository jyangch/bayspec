"""dynesty static and dynamic nested-sampling driver.

When to use dynesty
-------------------
- **Best for**: Pure-Python nested sampling without compiled Fortran/C
  dependencies (unlike MultiNest), low-to-moderate dimensional empirical
  models, and studies needing explicit control over static (``dynamic=False``)
  vs dynamic (``dynamic=True``) live-point allocation to boost posterior ESS
  relative to evidence precision.
- **Parallelism**: Optional multiprocessing pool via ``n_workers > 1``
  (keep ``n_workers=1`` on fast ``< 1 ms`` empirical models to avoid pool
  startup overhead).
- **Checkpoint / resume**: Persists checkpoints to ``1-dynesty.save`` (static)
  or ``1-dynesty_dynamic.save`` (dynamic) when ``savepath`` is provided.
- **Limitations**: Default multi-ellipsoid bounding (``bound='multi'``,
  ``sample='auto'``) can experience ellipsoid enlargement on strongly curved
  ``>= 6D`` physical posteriors; switch to ``sample='rslice'`` or ``'rwalk'``,
  or prefer :func:`run_nautilus` for expensive curved high-D models.
"""

from contextlib import ExitStack
import json
import os

import numpy as np

from ...util.tools import JsonEncoder
from ._mpi import check_mpi_worker_conflict, get_mpi_context, reject_uncoordinated_mpi
from ._pool import (
    InferPool,
    bind_worker_infer,
    resample_equal_weighted,
    suppress_blas_warnings,
    validate_n_workers,
    worker_loglike,
    worker_prior_transform,
)


def _dynesty_is_finished(sampler, dynamic):
    """Return True when a restored dynesty sampler already completed its run."""

    if dynamic:
        from dynesty.dynamicsampler import DynamicSamplerStatesEnum

        return getattr(sampler, 'internal_state', None) == DynamicSamplerStatesEnum.RUN_DONE
    return bool(getattr(sampler, 'added_live', False))


def _sync_restored_queue_size(sampler, pool, qsize):
    """Update ``queue_size`` across restored static/dynamic dynesty sub-samplers."""

    target_qsize = qsize if pool is not None else 1
    sub_samplers = [sampler]
    if hasattr(sampler, 'sampler') and sampler.sampler is not None:
        sub_samplers.append(sampler.sampler)
    if hasattr(sampler, 'batch_sampler') and sampler.batch_sampler is not None:
        sub_samplers.append(sampler.batch_sampler)
    for cur in sub_samplers:
        cur.queue_size = target_qsize


def _read_existing_stats(stats_path):
    """Load an existing ``1-dynesty_stats.json`` dict when available."""

    if stats_path is None or not os.path.exists(stats_path):
        return None
    try:
        with open(stats_path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _actual_dynesty_config(
    sampler, results, dynamic, fallback_nlive, fallback_bound, fallback_sample
):
    """Inspect the active sampler/results for the true ``(nlive, bound, sample)``."""

    if dynamic:
        batch_nlive = getattr(results, 'batch_nlive', None)
        if batch_nlive is not None and len(batch_nlive) > 0:
            actual_nlive = int(batch_nlive[0])
        else:
            actual_nlive = getattr(sampler, 'nlive0', fallback_nlive)
        inner = getattr(sampler, 'sampler', None)
        actual_bound = getattr(sampler, 'bounding', getattr(inner, 'bounding', fallback_bound))
        actual_sample = getattr(sampler, 'method', getattr(inner, 'method', fallback_sample))
    else:
        actual_nlive = getattr(sampler, 'nlive', fallback_nlive)
        actual_bound = getattr(sampler, 'bounding', fallback_bound)
        actual_sample = getattr(sampler, 'method', fallback_sample)

    return int(actual_nlive), str(actual_bound), str(actual_sample)


def run_dynesty(
    infer,
    nlive=500,
    dynamic=False,
    bound='multi',
    sample='auto',
    dlogz=0.5,
    n_workers=1,
    resume=True,
    verbose=False,
    savepath='./',
    random_seed=None,
    sampler_kwargs=None,
    run_kwargs=None,
):
    """Run ``dynesty.NestedSampler`` or ``DynamicNestedSampler`` and return a :class:`Posterior`."""

    try:
        import dynesty
    except ImportError as e:
        raise ImportError(
            "BayesInfer.dynesty requires optional dependency 'dynesty'. "
            'Install it with `pip install dynesty`.'
        ) from e

    from ..analyzer import Posterior

    n_workers = validate_n_workers(n_workers)
    _, rank, size = get_mpi_context()
    check_mpi_worker_conflict(n_workers, size, 'dynesty')
    reject_uncoordinated_mpi(rank, size, 'dynesty')

    infer._clear_sampler_outputs()
    infer.sampler_type = 'nested'

    infer._you_free()

    ndim = infer.free_nparams
    sampler_rng = np.random.default_rng(random_seed)
    resample_rng = np.random.default_rng(random_seed)

    checkpoint_file = None
    savepath_prefix = None
    stats_path = None
    if savepath is not None:
        os.makedirs(savepath, exist_ok=True)
        savepath_prefix = os.path.join(savepath, '1-')
        ckpt_name = 'dynesty_dynamic.save' if dynamic else 'dynesty.save'
        stats_name = 'dynesty_dynamic_stats.json' if dynamic else 'dynesty_stats.json'
        checkpoint_file = savepath_prefix + ckpt_name
        stats_path = savepath_prefix + stats_name

    extra_sampler_kwargs = dict(sampler_kwargs) if sampler_kwargs is not None else {}
    extra_run_kwargs = dict(run_kwargs) if run_kwargs is not None else {}

    sampler_cls = dynesty.DynamicNestedSampler if dynamic else dynesty.NestedSampler

    def _dynamic_run_opts():
        opts = dict(extra_run_kwargs)
        opts.setdefault('nlive_init', int(nlive))
        opts.setdefault('nlive_batch', max(100, int(nlive) // 4))
        opts.setdefault('dlogz_init', dlogz)
        return opts

    resumed_finished = False
    with suppress_blas_warnings(), ExitStack() as stack:
        if n_workers > 1:
            infer_pool = stack.enter_context(InferPool(infer, n_workers, nonfinite_loglike=-np.inf))
            pool = infer_pool.pool
            qsize = n_workers
        else:
            stack.enter_context(bind_worker_infer(infer, nonfinite_loglike=-np.inf))
            pool = None
            qsize = None

        restoring = bool(resume and checkpoint_file is not None and os.path.exists(checkpoint_file))
        if restoring:
            sampler = sampler_cls.restore(checkpoint_file, pool=pool)
            _sync_restored_queue_size(sampler, pool, qsize)
            if _dynesty_is_finished(sampler, dynamic):
                resumed_finished = True
            elif dynamic:
                sampler.run_nested(
                    print_progress=verbose,
                    checkpoint_file=checkpoint_file,
                    resume=True,
                    **_dynamic_run_opts(),
                )
            else:
                sampler.run_nested(
                    dlogz=dlogz,
                    print_progress=verbose,
                    checkpoint_file=checkpoint_file,
                    resume=True,
                    **extra_run_kwargs,
                )
        else:
            if dynamic:
                sampler = sampler_cls(
                    worker_loglike,
                    worker_prior_transform,
                    ndim,
                    nlive=int(nlive),
                    bound=bound,
                    sample=sample,
                    rstate=sampler_rng,
                    pool=pool,
                    queue_size=qsize,
                    **extra_sampler_kwargs,
                )
                sampler.run_nested(
                    print_progress=verbose,
                    checkpoint_file=checkpoint_file,
                    **_dynamic_run_opts(),
                )
            else:
                sampler = sampler_cls(
                    worker_loglike,
                    worker_prior_transform,
                    ndim,
                    nlive=int(nlive),
                    bound=bound,
                    sample=sample,
                    rstate=sampler_rng,
                    pool=pool,
                    queue_size=qsize,
                    **extra_sampler_kwargs,
                )
                sampler.run_nested(
                    dlogz=dlogz,
                    print_progress=verbose,
                    checkpoint_file=checkpoint_file,
                    **extra_run_kwargs,
                )

    results = sampler.results
    logwt = np.asarray(results.logwt, dtype=float)
    logz = float(results.logz[-1])
    logz_err = float(results.logzerr[-1])
    equal_samples, ess = resample_equal_weighted(results.samples, logwt, rng=resample_rng)

    infer.logevidence = logz
    infer.logevidence_err = logz_err
    infer.posterior_sample = equal_samples

    if savepath_prefix is not None:
        np.savetxt(savepath_prefix + 'posterior_sample.txt', infer.posterior_sample)
        actual_nlive, actual_bound, actual_sample = _actual_dynesty_config(
            sampler, results, dynamic, nlive, bound, sample
        )
        prior_stats = _read_existing_stats(stats_path) if resumed_finished else None
        if prior_stats is not None and prior_stats.get('dynamic') != bool(dynamic):
            prior_stats = None
        effective_dlogz = _dynamic_run_opts()['dlogz_init'] if dynamic else dlogz
        recorded_dlogz = (
            float(prior_stats['dlogz'])
            if prior_stats is not None and 'dlogz' in prior_stats
            else float(effective_dlogz)
        )
        stats = {
            'sampler': 'dynesty',
            'dynamic': bool(dynamic),
            'nlive': actual_nlive,
            'bound': actual_bound,
            'sample': actual_sample,
            'dlogz': recorded_dlogz,
            'ncall': int(np.sum(results.ncall)),
            'ess': ess,
            'logevidence': logz,
            'logevidence_err': logz_err,
        }
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=4, cls=JsonEncoder)

    return Posterior(infer)
