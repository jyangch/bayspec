"""UltraNest reactive nested-sampling driver with native MPI and batch support.

Note:
    - **Best for**: Fast low-dimensional empirical models (``~2-5D``, fewest
      evaluations and fastest single-core wall time in our 3D CPL benchmark),
      multimodal or non-Gaussian posteriors where conservative evidence
      uncertainties and insertion-order convergence diagnostics matter, and
      referee-grade cross-checks under ``mpirun -np N``.
    - **Parallelism**: Native ``mpi4py`` MPI (``OMP_NUM_THREADS=1 mpirun -np N
      python -m mpi4py run.py`` -- using ``-m mpi4py`` lets ``mpi4py`` abort
      peer ranks cleanly if one rank raises an unhandled exception) with
      ``n_workers=1``, or vectorised batch multiprocessing via ``n_workers > 1``
      outside MPI.
    - **High-D / curved posteriors**: Default ``MLFriends`` region sampling can
      collapse in acceptance efficiency on strongly curved ``>= 6D`` targets
      (such as 7D ``eatssync``); pass ``step_sampler='slice'`` (or an UltraNest
      step-sampler instance) or prefer :func:`run_nautilus` for expensive
      curved physical fits.
    - **Step samplers and workers**: UltraNest step samplers such as
      ``step_sampler='slice'`` propose one point at a time, so ``n_workers > 1``
      gives them little or no speed-up; use MPI ranks instead.
    - **macOS**: Apple Accelerate raises spurious underflow errors in
      ``np.linalg.slogdet``, which made UltraNest skip every region update;
      :func:`run_ultranest` ignores that underflow while it runs.
"""

from contextlib import ExitStack, contextmanager
import inspect
import os
import sys
import threading

import numpy as np

from ...util.tools import json_dump, validate_scalar
from ._mpi import check_mpi_worker_conflict, ensure_dir, get_mpi_context, run_on_root_and_sync
from ._pool import (
    InferPool,
    eval_loglike_serial_batch,
    eval_prior_batch,
    precompute_posterior,
    publish_posterior,
    suppress_blas_warnings,
    validate_n_workers,
    validate_seed,
)

_ULTRANEST_NONFINITE = -1e100

_SLOGDET_LOCK = threading.Lock()
_SLOGDET_COUNT = 0
_SLOGDET_SAVED = None


@contextmanager
def _ignore_slogdet_underflow():
    """Ignore underflow in ``np.linalg.slogdet`` on macOS while UltraNest runs.

    UltraNest refits its MLFriends region under ``np.errstate(all='raise')`` and
    skips the update on any ``FloatingPointError``. Apple Accelerate flags a
    spurious underflow in ``slogdet`` on well-conditioned matrices, so the region
    never shrinks and sampling stalls. Other platforms are left untouched.
    Concurrent and nested runs share one patch, and the original function is
    restored when the last run exits.
    """

    global _SLOGDET_COUNT, _SLOGDET_SAVED
    if sys.platform != 'darwin':
        yield
        return

    with _SLOGDET_LOCK:
        if _SLOGDET_COUNT == 0:
            original = _SLOGDET_SAVED = np.linalg.slogdet

            def slogdet_ignoring_underflow(a):

                with np.errstate(under='ignore'):
                    return original(a)

            np.linalg.slogdet = slogdet_ignoring_underflow
        _SLOGDET_COUNT += 1
    try:
        yield
    finally:
        with _SLOGDET_LOCK:
            _SLOGDET_COUNT -= 1
            if _SLOGDET_COUNT == 0:
                np.linalg.slogdet = _SLOGDET_SAVED
                _SLOGDET_SAVED = None


def _validate_step_sampler(step_sampler):
    """Reject unsupported string ``step_sampler`` options before mutating state."""

    if isinstance(step_sampler, str) and step_sampler.lower() != 'slice':
        raise ValueError(
            f"Unsupported step_sampler={step_sampler!r}; expected None, 'slice', or an UltraNest step-sampler instance."
        )


def _attach_step_sampler(sampler, step_sampler, ndim):
    """Configure an optional UltraNest step sampler on ``sampler``."""

    if step_sampler is None:
        return
    if isinstance(step_sampler, str):
        from ultranest import stepsampler

        sampler.stepsampler = stepsampler.SliceSampler(
            nsteps=max(2 * ndim, 10),
            generate_direction=stepsampler.generate_mixture_random_direction,
        )
        return
    sampler.stepsampler = step_sampler


def _is_comm_supported(sampler_cls):
    """Return True when ``ReactiveNestedSampler.__init__`` accepts ``comm=``."""

    try:
        sig = inspect.signature(sampler_cls.__init__)
    except (TypeError, ValueError):
        return False
    return 'comm' in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def run_ultranest(
    infer,
    nlive=400,
    dlogz=0.5,
    step_sampler=None,
    n_workers=1,
    resume=True,
    verbose=False,
    savepath='./',
    random_seed=None,
    sampler_kwargs=None,
    run_kwargs=None,
):
    """Run ``ultranest.ReactiveNestedSampler`` and return a :class:`Posterior`.

    ``run_kwargs`` defaults ``frac_remain`` to ``0.01`` and ``min_ess`` to
    ``400``, the UltraNest defaults.
    """

    random_seed = validate_seed(random_seed)
    n_workers = validate_n_workers(n_workers)
    nlive = validate_scalar('nlive', nlive, int, ge=1)
    _validate_step_sampler(step_sampler)

    sampler_opts = dict(sampler_kwargs or {})
    run_opts = dict(run_kwargs or {})
    run_opts.setdefault('frac_remain', 0.01)
    run_opts.setdefault('min_ess', 400)
    run_opts['min_ess'] = validate_scalar('min_ess', run_opts['min_ess'], int, ge=1)

    try:
        import ultranest
    except ImportError as e:
        raise ImportError(
            "BayesInfer.ultranest requires optional dependency 'ultranest'. Install it with `pip install ultranest`."
        ) from e

    user_comm = sampler_opts.get('comm')
    if user_comm is not None:
        rank = int(user_comm.Get_rank()) if hasattr(user_comm, 'Get_rank') else 0
        size = int(user_comm.Get_size()) if hasattr(user_comm, 'Get_size') else 1
        comm = user_comm if size > 1 else None
        if size <= 1:
            rank, size = 0, 1
    else:
        sampler_opts.pop('comm', None)
        comm, rank, size = get_mpi_context()
        if comm is not None and size > 1 and _is_comm_supported(ultranest.ReactiveNestedSampler):
            sampler_opts['comm'] = comm

    check_mpi_worker_conflict(n_workers, size, 'ultranest')

    infer._begin_sampler_run('nested')

    ndim = infer.free_nparams
    param_names = list(
        getattr(infer, 'clean_free_indexed_plabels', None) or [f'p{i}' for i in range(ndim)]
    )

    log_dir = None
    savepath_prefix = None
    if savepath is not None:
        ensure_dir(savepath, comm=comm, rank=rank)
        savepath_prefix = os.path.join(savepath, '1-')
        log_dir = savepath_prefix + 'ultranest'
        ensure_dir(log_dir, comm=comm, rank=rank)

    resume_mode = (
        ('resume' if resume else 'overwrite')
        if isinstance(resume, (bool, np.bool_))
        else str(resume)
    )

    def prior_transform_batch(u):
        return eval_prior_batch(infer, u)

    with suppress_blas_warnings(), _ignore_slogdet_underflow(), ExitStack() as stack:
        if random_seed is not None:
            # ultranest draws from NumPy's global RNG; give the caller its state back
            stack.callback(np.random.set_state, np.random.get_state())
            np.random.seed((random_seed + rank) % (2**32))

        infer_pool = None
        if n_workers > 1:
            infer_pool = stack.enter_context(
                InferPool(infer, n_workers, nonfinite_loglike=_ULTRANEST_NONFINITE)
            )
            loglike_batch = infer_pool.eval_loglike_batch
        else:

            def loglike_batch(thetas):
                return eval_loglike_serial_batch(infer, thetas, nonfinite=_ULTRANEST_NONFINITE)

        sampler = ultranest.ReactiveNestedSampler(
            param_names,
            loglike_batch,
            transform=prior_transform_batch,
            log_dir=log_dir,
            resume=resume_mode,
            vectorized=True,
            **sampler_opts,
        )
        _attach_step_sampler(sampler, step_sampler, ndim)
        results = sampler.run(
            min_num_live_points=nlive,
            dlogz=dlogz,
            show_status=verbose,
            viz_callback=False,
            **run_opts,
        )

        logz = float(results['logz'])
        logz_err = float(results['logzerr'])
        posterior_sample = np.asarray(results['samples'], dtype=float)
        precomputed = precompute_posterior(infer, posterior_sample, infer_pool)

    if comm is not None and size > 1:
        logz, logz_err, posterior_sample = comm.bcast((logz, logz_err, posterior_sample), root=0)

    infer.logevidence = logz
    infer.logevidence_err = logz_err
    infer.posterior_sample = posterior_sample

    if savepath_prefix is not None:

        def _write_summary_outputs():
            np.savetxt(savepath_prefix + 'posterior_sample.txt', infer.posterior_sample)
            stats = {
                'sampler': 'ultranest',
                'nlive': nlive,
                'dlogz': float(dlogz),
                'frac_remain': float(run_opts['frac_remain']),
                'ncall': int(results.get('ncall', 0)),
                'ess': float(results.get('ess', len(infer.posterior_sample))),
                'logevidence': logz,
                'logevidence_err': logz_err,
            }
            json_dump(stats, savepath_prefix + 'ultranest_stats.json')

        run_on_root_and_sync(comm, rank, _write_summary_outputs)

    if precomputed is None:
        precomputed = precompute_posterior(
            infer, infer.posterior_sample, comm=comm, rank=rank, size=size
        )

    return publish_posterior(infer, precomputed)
