"""dynesty static and dynamic nested-sampling driver.

Note:
    - **Best for**: Pure-Python nested sampling without compiled Fortran/C
      dependencies (unlike MultiNest), low-to-moderate dimensional empirical
      models, and studies needing explicit control over static
      (``dynamic=False``) vs dynamic (``dynamic=True``) live-point allocation
      to boost posterior ESS relative to evidence precision.
    - **Parallelism**: Optional multiprocessing pool via ``n_workers > 1``
      (keep ``n_workers=1`` on fast ``< 1 ms`` empirical models to avoid pool
      startup overhead).
    - **Checkpoint / resume**: Persists checkpoints to ``1-dynesty.save``
      (static) or ``1-dynesty_dynamic.save`` (dynamic) when ``savepath`` is
      provided.
    - **Limitations**: Default multi-ellipsoid bounding (``bound='multi'``,
      ``sample='auto'``) can experience ellipsoid enlargement on strongly
      curved ``>= 6D`` physical posteriors; switch to ``sample='rslice'`` or
      ``'rwalk'``, or prefer :func:`run_nautilus` for expensive curved high-D
      models.
"""

from contextlib import ExitStack
import json
import os

import numpy as np

from ...util.tools import json_dump, validate_scalar
from ._mpi import require_single_rank
from ._pool import (
    InferPool,
    bind_worker_infer,
    notify_resume,
    precompute_posterior,
    publish_posterior,
    resample_equal_weighted,
    suppress_blas_warnings,
    validate_n_workers,
    validate_seed,
    worker_loglike,
    worker_prior_transform,
)

_DYNESTY3_SAMPLING_NAMES = {
    'UniformBoundSampler': 'unif',
    'UnitCubeSampler': 'unif',
    'RWalkSampler': 'rwalk',
    'SliceSampler': 'slice',
    'RSliceSampler': 'rslice',
    'HSliceSampler': 'hslice',
}


def _extract_dynesty_sample_name(sampler, inner, fallback_sample):
    """Extract canonical proposal method name across dynesty 2.x and 3.x."""

    for obj in (sampler, inner):
        if obj is None:
            continue
        method = getattr(obj, 'method', None)
        if isinstance(method, str) and method:
            return method

    for obj in (sampler, inner):
        if obj is None:
            continue
        sampling = getattr(obj, 'sampling', None)
        if sampling is not None:
            cls_name = type(sampling).__name__
            return _DYNESTY3_SAMPLING_NAMES.get(cls_name, cls_name)

    return str(fallback_sample)


def _is_dynesty_finished(sampler, dynamic):
    """Return True when a restored dynesty sampler already completed its run."""

    if dynamic:
        from dynesty.dynamicsampler import DynamicSamplerStatesEnum

        return getattr(sampler, 'internal_state', None) == DynamicSamplerStatesEnum.RUN_DONE
    return bool(getattr(sampler, 'added_live', False))


def _sync_restored_queue_size(sampler, pool, queue_size):
    """Update ``queue_size`` across restored static/dynamic dynesty sub-samplers."""

    target_queue_size = queue_size if pool is not None else 1
    sub_samplers = [sampler]
    if hasattr(sampler, 'sampler') and sampler.sampler is not None:
        sub_samplers.append(sampler.sampler)
    if hasattr(sampler, 'batch_sampler') and sampler.batch_sampler is not None:
        sub_samplers.append(sampler.batch_sampler)
    for sub_sampler in sub_samplers:
        sub_sampler.queue_size = target_queue_size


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


def _extract_dynesty_bound_name(sampler, inner, fallback_bound):
    """Extract a deterministic bound name across dynesty 2.x strings and 3.x objects."""

    for obj in (sampler, inner):
        if obj is None:
            continue
        bounding = getattr(obj, 'bounding', None)
        if isinstance(bounding, str) and bounding:
            return bounding
        if bounding is not None:
            return type(bounding).__name__

    if isinstance(fallback_bound, str):
        return fallback_bound
    return type(fallback_bound).__name__


def _inspect_dynesty_config(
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
        actual_bound = _extract_dynesty_bound_name(sampler, inner, fallback_bound)
        actual_sample = _extract_dynesty_sample_name(sampler, inner, fallback_sample)
    else:
        actual_nlive = getattr(sampler, 'nlive', fallback_nlive)
        actual_bound = _extract_dynesty_bound_name(sampler, None, fallback_bound)
        actual_sample = _extract_dynesty_sample_name(sampler, None, fallback_sample)

    return int(actual_nlive), str(actual_bound), str(actual_sample)


def run_dynesty(
    infer,
    nlive=500,
    dynamic=False,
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
    """Run static or dynamic ``dynesty`` and return a :class:`Posterior`.

    ``sampler_kwargs`` defaults ``bound`` to ``'multi'``, the dynesty default.
    A checkpoint to resume is checked against ``free_nparams`` before any
    previous result is cleared or a worker pool is started.
    """

    random_seed = validate_seed(random_seed)
    n_workers = validate_n_workers(n_workers)
    nlive = validate_scalar('nlive', nlive, int, ge=1)

    try:
        import dynesty
    except ImportError as e:
        raise ImportError(
            "BayesInfer.dynesty requires optional dependency 'dynesty'. Install it with `pip install dynesty`."
        ) from e

    require_single_rank(n_workers, 'dynesty')

    sampler_opts = dict(sampler_kwargs or {})
    run_opts = dict(run_kwargs or {})
    sampler_opts.setdefault('bound', 'multi')
    if dynamic:
        run_opts.setdefault('nlive_init', nlive)
        run_opts.setdefault('nlive_batch', max(100, nlive // 4))
        run_opts.setdefault('dlogz_init', dlogz)
    elif 'dlogz' in run_opts:
        raise TypeError("run_kwargs must not repeat 'dlogz'; pass it through the dlogz argument")
    else:
        run_opts['dlogz'] = dlogz
    effective_dlogz = run_opts['dlogz_init' if dynamic else 'dlogz']

    ndim = infer.free_nparams
    sampler_cls = dynesty.DynamicNestedSampler if dynamic else dynesty.NestedSampler

    checkpoint_file = None
    savepath_prefix = None
    stats_path = None
    if savepath is not None:
        savepath_prefix = os.path.join(savepath, '1-')
        checkpoint_name = 'dynesty_dynamic.save' if dynamic else 'dynesty.save'
        stats_name = 'dynesty_dynamic_stats.json' if dynamic else 'dynesty_stats.json'
        checkpoint_file = savepath_prefix + checkpoint_name
        stats_path = savepath_prefix + stats_name

    restoring = bool(resume and checkpoint_file is not None and os.path.exists(checkpoint_file))
    restored_sampler = None
    if restoring:
        restored_sampler = sampler_cls.restore(checkpoint_file)
        if restored_sampler.ndim != ndim:
            raise ValueError(
                f'Resumed dynesty checkpoint parameter dimension ({restored_sampler.ndim}) does '
                f'not match current free_nparams ({ndim}); set resume=False or use a new savepath'
            )

    infer._begin_sampler_run('nested')

    if savepath is not None:
        os.makedirs(savepath, exist_ok=True)
    sampler_rng = np.random.default_rng(random_seed)
    resample_rng = np.random.default_rng(random_seed)

    resumed_finished = False
    with suppress_blas_warnings(), ExitStack() as stack:
        infer_pool = None
        if n_workers > 1:
            infer_pool = stack.enter_context(InferPool(infer, n_workers, nonfinite_loglike=-np.inf))
            pool = infer_pool.pool
            queue_size = n_workers
        else:
            stack.enter_context(bind_worker_infer(infer, nonfinite_loglike=-np.inf))
            pool = None
            queue_size = None

        if restoring:
            # the pre-check restored without a pool; reload to attach the worker pool
            sampler = (
                restored_sampler
                if pool is None
                else sampler_cls.restore(checkpoint_file, pool=pool)
            )
            _sync_restored_queue_size(sampler, pool, queue_size)
            resumed_finished = _is_dynesty_finished(sampler, dynamic)
            notify_resume('dynesty', checkpoint_file, completed=resumed_finished)
        else:
            sampler = sampler_cls(
                worker_loglike,
                worker_prior_transform,
                ndim,
                nlive=nlive,
                sample=sample,
                rstate=sampler_rng,
                pool=pool,
                queue_size=queue_size,
                **sampler_opts,
            )
        if not resumed_finished:
            sampler.run_nested(
                print_progress=verbose,
                checkpoint_file=checkpoint_file,
                resume=restoring,
                **run_opts,
            )

        results = sampler.results
        log_weights = np.asarray(results.logwt, dtype=float)
        logz = float(results.logz[-1])
        logz_err = float(results.logzerr[-1])
        posterior_sample, ess = resample_equal_weighted(
            results.samples, log_weights, rng=resample_rng
        )
        precomputed = precompute_posterior(infer, posterior_sample, infer_pool)

    infer.logevidence = logz
    infer.logevidence_err = logz_err
    infer.posterior_sample = posterior_sample

    if savepath_prefix is not None:
        np.savetxt(savepath_prefix + 'posterior_sample.txt', infer.posterior_sample)
        actual_nlive, actual_bound, actual_sample = _inspect_dynesty_config(
            sampler, results, dynamic, nlive, sampler_opts['bound'], sample
        )
        # static and dynamic runs write different stats files, so these stats match dynamic
        existing_stats = _read_existing_stats(stats_path) if resumed_finished else None
        recorded_dlogz = (
            float(existing_stats['dlogz'])
            if existing_stats is not None and 'dlogz' in existing_stats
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
        json_dump(stats, stats_path)

    return publish_posterior(infer, precomputed)
