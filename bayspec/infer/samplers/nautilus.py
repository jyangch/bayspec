"""Nautilus neural-network-guided importance nested sampling driver.

When to use Nautilus
--------------------
- **Best for**: Expensive likelihoods (``>= 5 ms``/eval) and strongly curved
  or degenerate physical models with ``>= 2`` free parameters (especially
  ``>= 5D``, e.g. multi-epoch ``uzsync`` and ``eatssync`` joint spectral
  fits). In our 6D ``uzsync`` and 7D ``eatssync`` benchmarks, adaptive neural
  bounds cut likelihood calls by ~2x relative to MultiNest and delivered
  ~4-9x wall-clock speedup on 8 cores (actual speedup depends on hardware
  and model cost).
- **Parallelism**: Native batched ``(N, D)`` evaluation with multi-core
  ``n_workers`` multiprocessing directly inside Python scripts and Jupyter
  notebooks (no ``mpirun`` needed). Shares the worker pool across both
  likelihood batches and neural-network training (``pool=(None, pool)``),
  and naturally aligns with future GPU/JAX vectorised likelihoods.
- **Checkpoint / resume**: Persists progress to ``1-nautilus.hdf5`` when
  ``savepath`` is given and ``h5py`` is installed.
- **Limitations**: Requires at least ``2`` free parameters (use
  :func:`run_ultranest`, :func:`run_dynesty`, or :func:`run_multinest` for
  1D fits); incurs fixed ``scikit-learn`` neural-network training overhead
  (~15-30 s in our 3D CPL benchmark), so ultra-fast (``< 1 ms``) low-D
  empirical models finish faster with single-core :func:`run_ultranest`,
  :func:`run_multinest`, or :func:`run_dynesty`. Reported ``logevidence_err``
  uses Nautilus's ``1 / sqrt(n_eff)`` importance-sampling approximation for
  converged runs.
"""

import importlib.util
import json
import os
import warnings

import numpy as np

from ...util.tools import JsonEncoder
from ._mpi import check_mpi_worker_conflict, get_mpi_context, reject_uncoordinated_mpi
from ._pool import (
    InferPool,
    resample_equal_weighted,
    safe_loglike_value,
    suppress_blas_warnings,
    validate_n_workers,
)


def _eval_prior_batch(infer, u):
    """Apply ``infer.prior_transform`` to either 1D ``(D,)`` or 2D ``(N, D)`` input."""

    arr = np.asarray(u, dtype=float)
    if arr.ndim == 1:
        return np.asarray(infer.prior_transform(arr), dtype=float)
    return np.asarray([infer.prior_transform(row) for row in arr], dtype=float)


def _eval_loglike_serial_batch(infer, thetas):
    """Evaluate 1D ``(D,)`` or 2D ``(N, D)`` log-likelihoods in the current process."""

    arr = np.asarray(thetas, dtype=float)
    if arr.ndim == 1:
        return safe_loglike_value(infer.calc_loglike(arr), -np.inf)
    out = np.empty(len(arr), dtype=float)
    for i, row in enumerate(arr):
        out[i] = safe_loglike_value(infer.calc_loglike(row), -np.inf)
    return out


def run_nautilus(
    infer,
    nlive=1000,
    neff=3000,
    f_live=0.01,
    discard_exploration=True,
    n_batch=None,
    n_workers=1,
    resume=True,
    verbose=False,
    savepath='./',
    random_seed=None,
    sampler_kwargs=None,
    run_kwargs=None,
):
    """Run ``nautilus.Sampler`` on ``infer`` and return a :class:`Posterior`.

    Raises:
        ValueError: If fewer than 2 free parameters are active.
        RuntimeError: If Nautilus terminates before convergence (e.g. due to
            ``n_like_max`` or ``timeout``); any HDF5 checkpoint under
            ``savepath`` is preserved for resuming with ``resume=True``.
    """

    try:
        import nautilus
    except ImportError as e:
        raise ImportError(
            "BayesInfer.nautilus requires optional dependency 'nautilus-sampler'. "
            'Install it with `pip install nautilus-sampler`.'
        ) from e

    from ..analyzer import Posterior

    n_workers = validate_n_workers(n_workers)
    _, rank, size = get_mpi_context()
    check_mpi_worker_conflict(n_workers, size, 'nautilus')
    reject_uncoordinated_mpi(rank, size, 'nautilus')

    infer._clear_sampler_outputs()
    infer.sampler_type = 'nested'

    infer._you_free()

    ndim = infer.free_nparams
    if ndim < 2:
        raise ValueError(
            f'Nautilus requires at least 2 free parameters (got {ndim}); '
            'use ultranest, dynesty, or multinest for 1D fits.'
        )

    batch_size = max(100, 16 * n_workers) if n_batch is None else int(n_batch)

    filepath = None
    savepath_prefix = None
    if savepath is not None:
        os.makedirs(savepath, exist_ok=True)
        savepath_prefix = os.path.join(savepath, '1-')
        if importlib.util.find_spec('h5py') is not None:
            filepath = savepath_prefix + 'nautilus.hdf5'
        else:
            warnings.warn(
                'h5py is not installed; Nautilus HDF5 checkpoint/resume is disabled.',
                UserWarning,
                stacklevel=3,
            )

    extra_sampler_kwargs = dict(sampler_kwargs) if sampler_kwargs is not None else {}
    extra_run_kwargs = dict(run_kwargs) if run_kwargs is not None else {}

    def ptform(u):
        return _eval_prior_batch(infer, u)

    with suppress_blas_warnings():
        if n_workers > 1:
            with InferPool(infer, n_workers, nonfinite_loglike=-np.inf) as infer_pool:
                sampler = nautilus.Sampler(
                    ptform,
                    infer_pool.eval_loglike_batch,
                    n_dim=ndim,
                    n_live=int(nlive),
                    n_batch=batch_size,
                    vectorized=True,
                    pass_dict=False,
                    pool=(None, infer_pool.pool),
                    seed=random_seed,
                    filepath=filepath,
                    resume=resume,
                    **extra_sampler_kwargs,
                )
                converged = sampler.run(
                    f_live=f_live,
                    n_eff=neff,
                    discard_exploration=discard_exploration,
                    verbose=verbose,
                    **extra_run_kwargs,
                )
        else:

            def ll_fn(thetas):
                return _eval_loglike_serial_batch(infer, thetas)

            sampler = nautilus.Sampler(
                ptform,
                ll_fn,
                n_dim=ndim,
                n_live=int(nlive),
                n_batch=batch_size,
                vectorized=True,
                pass_dict=False,
                pool=None,
                seed=random_seed,
                filepath=filepath,
                resume=resume,
                **extra_sampler_kwargs,
            )
            converged = sampler.run(
                f_live=f_live,
                n_eff=neff,
                discard_exploration=discard_exploration,
                verbose=verbose,
                **extra_run_kwargs,
            )

    if converged is not None and not bool(converged):
        ckpt_hint = (
            f' Checkpoint preserved at {filepath}; re-run with resume=True and a larger budget.'
            if filepath is not None
            else ' Re-run with a larger n_like_max or timeout budget.'
        )
        raise RuntimeError(
            'Nautilus stopped before reaching convergence (hit n_like_max or timeout); '
            'no Posterior was published.' + ckpt_hint
        )

    points, log_w, _ = sampler.posterior()
    rng = np.random.default_rng(random_seed)
    equal_samples, ess = resample_equal_weighted(points, log_w, rng=rng)

    n_eff_reported = float(getattr(sampler, 'n_eff', ess))
    logz = float(sampler.log_z)
    logz_err = float(1.0 / np.sqrt(max(n_eff_reported, 1.0)))

    infer.logevidence = logz
    infer.logevidence_err = logz_err
    infer.posterior_sample = equal_samples

    if savepath_prefix is not None:
        np.savetxt(savepath_prefix + 'posterior_sample.txt', infer.posterior_sample)
        stats = {
            'sampler': 'nautilus',
            'converged': True,
            'nlive': int(nlive),
            'neff': float(neff),
            'n_eff': n_eff_reported,
            'ess': ess,
            'f_live': float(f_live),
            'discard_exploration': bool(discard_exploration),
            'logevidence': logz,
            'logevidence_err': logz_err,
        }
        with open(savepath_prefix + 'nautilus_stats.json', 'w') as f:
            json.dump(stats, f, indent=4, cls=JsonEncoder)

    return Posterior(infer)
