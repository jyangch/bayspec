"""UltraNest reactive nested-sampling driver with native MPI and batch support.

When to use UltraNest
---------------------
- **Best for**: Fast low-dimensional empirical models (``~2-5D``, fewest
  evaluations and fastest single-core wall time in our 3D CPL benchmark),
  multimodal or non-Gaussian posteriors where conservative evidence
  uncertainties and insertion-order convergence diagnostics matter, and
  referee-grade cross-checks under ``mpirun -np N``.
- **Parallelism**: Native ``mpi4py`` MPI (``OMP_NUM_THREADS=1 mpirun -np N
  python -m mpi4py run.py`` — using ``-m mpi4py`` lets ``mpi4py`` abort peer
  ranks cleanly if one rank raises an unhandled exception) with
  ``n_workers=1``, or vectorised batch multiprocessing via ``n_workers > 1``
  outside MPI.
- **High-D / curved posteriors**: Default ``MLFriends`` region sampling can
  collapse in acceptance efficiency on strongly curved ``>= 6D`` targets (such
  as 7D ``eatssync``); pass ``step_sampler='slice'`` (or an UltraNest
  step-sampler instance) or prefer :func:`run_nautilus` for expensive curved
  physical fits.
"""

from contextlib import ExitStack
import inspect
import json
import os

import numpy as np

from ...util.tools import JsonEncoder
from ._mpi import (
    check_mpi_worker_conflict,
    ensure_dir,
    eval_posterior_sample_mpi,
    get_mpi_context,
    run_on_root_and_sync,
)
from ._pool import (
    InferPool,
    attach_precomputed_posterior_eval,
    can_precompute_posterior,
    safe_loglike_value,
    suppress_blas_warnings,
    validate_n_workers,
)

# UltraNest enforces strictly finite log-likelihood values in its pre-check.
_ULTRANEST_NONFINITE = -1e100


def _eval_prior_batch(infer, u):
    """Apply ``infer.prior_transform`` to a 2D ``(N, D)`` unit-cube batch."""

    arr = np.asarray(u, dtype=float)
    if arr.ndim == 1:
        return np.asarray(infer.prior_transform(arr), dtype=float)
    return np.asarray([infer.prior_transform(row) for row in arr], dtype=float)


def _eval_loglike_serial_batch(infer, thetas):
    """Evaluate a 2D ``(N, D)`` batch of strictly finite log-likelihoods."""

    arr = np.asarray(thetas, dtype=float)
    if arr.ndim == 1:
        return safe_loglike_value(infer.calc_loglike(arr), _ULTRANEST_NONFINITE)
    out = np.empty(len(arr), dtype=float)
    for i, row in enumerate(arr):
        out[i] = safe_loglike_value(infer.calc_loglike(row), _ULTRANEST_NONFINITE)
    return out


def _attach_step_sampler(sampler, step_sampler, ndim):
    """Configure an optional UltraNest step sampler on ``sampler``."""

    if step_sampler is None:
        return
    if isinstance(step_sampler, str):
        if step_sampler.lower() == 'slice':
            from ultranest import stepsampler

            sampler.stepsampler = stepsampler.SliceSampler(
                nsteps=max(2 * ndim, 10),
                generate_direction=stepsampler.generate_mixture_random_direction,
            )
            return
        raise ValueError(
            f"Unsupported step_sampler={step_sampler!r}; expected None, 'slice', "
            'or an UltraNest step-sampler instance.'
        )
    sampler.stepsampler = step_sampler


def _sampler_accepts_comm(sampler_cls):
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
    frac_remain=0.01,
    min_ess=400,
    step_sampler=None,
    n_workers=1,
    resume=True,
    verbose=False,
    savepath='./',
    random_seed=None,
    sampler_kwargs=None,
    run_kwargs=None,
):
    """Run ``ultranest.ReactiveNestedSampler`` on ``infer`` and return a :class:`Posterior`."""

    try:
        import ultranest
    except ImportError as e:
        raise ImportError(
            "BayesInfer.ultranest requires optional dependency 'ultranest'. "
            'Install it with `pip install ultranest`.'
        ) from e

    from ..analyzer import Posterior

    n_workers = validate_n_workers(n_workers)
    comm, rank, size = get_mpi_context()
    check_mpi_worker_conflict(n_workers, size, 'ultranest')

    infer._clear_sampler_outputs()
    infer.sampler_type = 'nested'

    infer._you_free()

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

    resume_mode = ('resume' if resume else 'overwrite') if isinstance(resume, bool) else str(resume)

    extra_sampler_kwargs = dict(sampler_kwargs) if sampler_kwargs is not None else {}
    extra_run_kwargs = dict(run_kwargs) if run_kwargs is not None else {}
    # UltraNest <= 4.5 discovers MPI.COMM_WORLD automatically and rejects comm=;
    # only forward comm when running multi-rank MPI and supported by the installed version.
    if (
        comm is not None
        and size > 1
        and 'comm' not in extra_sampler_kwargs
        and _sampler_accepts_comm(ultranest.ReactiveNestedSampler)
    ):
        extra_sampler_kwargs['comm'] = comm

    if random_seed is not None:
        base_seed = int(random_seed)
        if not (0 <= base_seed < 2**32):
            raise ValueError(f'random_seed must be in [0, 2**32 - 1], got {base_seed}')
        np.random.seed((base_seed + rank) % (2**32))

    def prior_transform_batch(u):
        return _eval_prior_batch(infer, u)

    precomputed = None
    with suppress_blas_warnings(), ExitStack() as stack:
        infer_pool = None
        if n_workers > 1:
            infer_pool = stack.enter_context(
                InferPool(infer, n_workers, nonfinite_loglike=_ULTRANEST_NONFINITE)
            )
            loglike_batch = infer_pool.eval_loglike_batch
        else:

            def loglike_batch(thetas):
                return _eval_loglike_serial_batch(infer, thetas)

        sampler = ultranest.ReactiveNestedSampler(
            param_names,
            loglike_batch,
            transform=prior_transform_batch,
            log_dir=log_dir,
            resume=resume_mode,
            vectorized=True,
            **extra_sampler_kwargs,
        )
        _attach_step_sampler(sampler, step_sampler, ndim)
        results = sampler.run(
            min_num_live_points=int(nlive),
            dlogz=dlogz,
            frac_remain=frac_remain,
            min_ess=int(min_ess),
            show_status=verbose,
            viz_callback=False,
            **extra_run_kwargs,
        )

        logz = float(results['logz'])
        logz_err = float(results['logzerr'])
        posterior_sample = np.asarray(results['samples'], dtype=float)
        if infer_pool is not None and can_precompute_posterior(infer) and len(posterior_sample) > 0:
            pw_loglike, logprior = infer_pool.eval_posterior_sample(posterior_sample)
            precomputed = (posterior_sample, pw_loglike, logprior)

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
                'nlive': int(nlive),
                'dlogz': float(dlogz),
                'frac_remain': float(frac_remain),
                'ncall': int(results.get('ncall', 0)),
                'ess': float(results.get('ess', len(infer.posterior_sample))),
                'logevidence': logz,
                'logevidence_err': logz_err,
            }
            with open(savepath_prefix + 'ultranest_stats.json', 'w') as f:
                json.dump(stats, f, indent=4, cls=JsonEncoder)

        run_on_root_and_sync(comm, rank, _write_summary_outputs)

    if (
        precomputed is None
        and comm is not None
        and size > 1
        and can_precompute_posterior(infer)
        and len(infer.posterior_sample) > 0
    ):
        pw_loglike, logprior = eval_posterior_sample_mpi(
            infer, infer.posterior_sample, comm, rank, size
        )
        precomputed = (infer.posterior_sample, pw_loglike, logprior)

    with attach_precomputed_posterior_eval(infer, precomputed):
        return Posterior(infer)
