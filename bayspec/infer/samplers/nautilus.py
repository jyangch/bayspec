"""Nautilus neural-network-guided importance nested sampling driver.

Note:
    - **Best for**: Expensive likelihoods (``>= 10 ms``/eval, especially
      ``>= 100 ms``/eval) and strongly curved or degenerate physical models
      with ``>= 2`` free parameters (especially ``>= 5D``, e.g. multi-epoch
      ``uzsync`` and ``eatssync`` joint spectral fits). In 16-core benchmarks,
      adaptive neural bounds beat MultiNest by >2x on 7D ``eatssync``
      (~120 ms/eval) and lead whenever ``mpirun`` is unavailable (e.g.
      notebooks) on 6D ``uzsync``.
    - **Parallelism**: Native batched ``(N, D)`` evaluation with multi-core
      ``n_workers`` multiprocessing directly inside Python scripts and Jupyter
      notebooks (no ``mpirun`` needed). Reuses the worker pool across
      likelihood batches, neural-network training (``pool=(None, pool)``), and
      post-sampling :class:`~bayspec.infer.analyzer.Posterior` evaluations.
    - **Checkpoint / resume**: Persists progress to ``1-nautilus.hdf5`` when
      ``savepath`` is given and ``h5py`` is installed.
    - **Limitations**: Requires at least ``2`` free parameters (use
      :func:`run_ultranest`, :func:`run_dynesty`, or :func:`run_multinest` for
      1D fits); incurs fixed ``scikit-learn`` neural-network training overhead
      (~15-70 s depending on dimension), so fast (``< 1 ms``) low-D empirical
      models finish faster with :func:`run_ultranest`, :func:`run_multinest`,
      or :func:`run_dynesty`, and medium-cost (``~10 ms``) scripted HPC runs
      with ``mpirun`` can be faster with :func:`run_multinest`. Reported
      ``logevidence_err`` uses Nautilus's ``1 / sqrt(n_eff)``
      importance-sampling approximation for converged runs.
"""

from contextlib import ExitStack
import importlib.util
import os
import warnings

import numpy as np

from ...util.tools import json_dump, validate_scalar
from ._mpi import require_single_rank
from ._pool import (
    InferPool,
    eval_loglike_serial_batch,
    eval_prior_batch,
    notify_resume,
    precompute_posterior,
    publish_posterior,
    resample_equal_weighted,
    suppress_blas_warnings,
    validate_n_workers,
    validate_seed,
)


def run_nautilus(
    infer,
    nlive=1000,
    neff=3000,
    n_workers=1,
    resume=True,
    verbose=False,
    savepath='./',
    random_seed=None,
    sampler_kwargs=None,
    run_kwargs=None,
):
    """Run ``nautilus.Sampler`` on ``infer`` and return a :class:`Posterior`.

    ``sampler_kwargs`` defaults ``n_batch`` to ``max(100, 16 * n_workers)``;
    ``run_kwargs`` defaults ``f_live`` to ``0.01`` and ``discard_exploration``
    to ``True`` (Nautilus itself defaults to ``False``, which leaves the
    exploration-phase bias in the evidence and weights).

    Raises:
        ValueError: If fewer than 2 free parameters are active.
        RuntimeError: If Nautilus terminates before convergence (e.g. due to
            ``n_like_max`` or ``timeout``); any HDF5 checkpoint under
            ``savepath`` is preserved for resuming with ``resume=True``.
    """

    random_seed = validate_seed(random_seed)
    n_workers = validate_n_workers(n_workers)
    nlive = validate_scalar('nlive', nlive, int, ge=1)

    sampler_opts = dict(sampler_kwargs or {})
    run_opts = dict(run_kwargs or {})
    sampler_opts.setdefault('n_batch', max(100, 16 * n_workers))
    sampler_opts['n_batch'] = validate_scalar('n_batch', sampler_opts['n_batch'], int, ge=1)
    run_opts.setdefault('f_live', 0.01)
    run_opts.setdefault('discard_exploration', True)

    try:
        import nautilus
    except ImportError as e:
        raise ImportError(
            "BayesInfer.nautilus requires optional dependency 'nautilus-sampler'. "
            'Install it with `pip install nautilus-sampler`.'
        ) from e

    require_single_rank(n_workers, 'nautilus')

    ndim = infer.free_nparams
    if ndim < 2:
        raise ValueError(
            f'Nautilus requires at least 2 free parameters (got {ndim}); '
            'use ultranest, dynesty, or multinest for 1D fits.'
        )

    infer._begin_sampler_run('nested')

    checkpoint_file = None
    savepath_prefix = None
    if savepath is not None:
        os.makedirs(savepath, exist_ok=True)
        savepath_prefix = os.path.join(savepath, '1-')
        if importlib.util.find_spec('h5py') is not None:
            checkpoint_file = savepath_prefix + 'nautilus.hdf5'
            if resume and os.path.exists(checkpoint_file):
                notify_resume('nautilus', checkpoint_file)
        else:
            warnings.warn(
                'h5py is not installed; Nautilus HDF5 checkpoint/resume is disabled.',
                UserWarning,
                stacklevel=3,
            )

    def prior_transform_batch(u):
        return eval_prior_batch(infer, u)

    with suppress_blas_warnings(), ExitStack() as stack:
        infer_pool = None
        if n_workers > 1:
            infer_pool = stack.enter_context(InferPool(infer, n_workers, nonfinite_loglike=-np.inf))
            loglike_batch = infer_pool.eval_loglike_batch
            pool_arg = (None, infer_pool.pool)
        else:

            def loglike_batch(thetas):
                return eval_loglike_serial_batch(infer, thetas, nonfinite=-np.inf)

            pool_arg = None

        sampler = nautilus.Sampler(
            prior_transform_batch,
            loglike_batch,
            n_dim=ndim,
            n_live=nlive,
            vectorized=True,
            pass_dict=False,
            pool=pool_arg,
            seed=random_seed,
            filepath=checkpoint_file,
            resume=resume,
            **sampler_opts,
        )
        converged = sampler.run(
            n_eff=neff,
            verbose=verbose,
            **run_opts,
        )

        if converged is not None and not bool(converged):
            checkpoint_hint = (
                f' Checkpoint preserved at {checkpoint_file}; re-run with resume=True and a larger budget.'
                if checkpoint_file is not None
                else ' Re-run with a larger n_like_max or timeout budget.'
            )
            raise RuntimeError(
                'Nautilus stopped before reaching convergence (hit n_like_max or timeout); '
                'no Posterior was published.' + checkpoint_hint
            )

        points, log_weights, _ = sampler.posterior()
        rng = np.random.default_rng(random_seed)
        posterior_sample, ess = resample_equal_weighted(points, log_weights, rng=rng)
        precomputed = precompute_posterior(infer, posterior_sample, infer_pool)

    n_eff_reported = float(getattr(sampler, 'n_eff', ess))
    logz = float(sampler.log_z)
    logz_err = float(1.0 / np.sqrt(max(n_eff_reported, 1.0)))

    infer.logevidence = logz
    infer.logevidence_err = logz_err
    infer.posterior_sample = posterior_sample

    if savepath_prefix is not None:
        np.savetxt(savepath_prefix + 'posterior_sample.txt', infer.posterior_sample)
        stats = {
            'sampler': 'nautilus',
            'converged': True,
            'nlive': nlive,
            'target_neff': float(neff),
            'n_eff': n_eff_reported,
            'ess': ess,
            'f_live': float(run_opts['f_live']),
            'discard_exploration': bool(run_opts['discard_exploration']),
            'logevidence': logz,
            'logevidence_err': logz_err,
        }
        json_dump(stats, savepath_prefix + 'nautilus_stats.json')

    return publish_posterior(infer, precomputed)
