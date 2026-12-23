"""emcee affine-invariant ensemble MCMC driver with optional worker pool.

Note:
    - **Best for**: Fast local posterior exploration around a well-constrained
      starting point (e.g. initialised from
      :class:`~bayspec.infer.maxlike.MaxLikeFit`), diagnostic walker-trace
      inspection (``Plot.emcee_walker``), or unimodal problems where Bayesian
      evidence (``logZ``) is not needed.
    - **Parallelism**: Optional multiprocessing pool via ``n_workers > 1``
      (best for expensive likelihoods with ``>= 5 ms`` per evaluation; keep
      default ``n_workers=1`` on fast empirical models).
    - **Limitations**: Does not compute Bayesian evidence (``logZ``), sensitive
      to walker initialisation and multimodality, and inefficient on narrow
      curved ridges compared to nested samplers (:func:`run_nautilus` /
      :func:`run_ultranest`).
"""

from contextlib import ExitStack, suppress
import os
import warnings

import numpy as np

from ...util.tools import json_dump, validate_scalar
from ._mpi import require_single_rank
from ._pool import (
    InferPool,
    notify_resume,
    precompute_posterior,
    publish_posterior,
    safe_loglike_value,
    validate_n_workers,
    validate_savepath,
    validate_seed,
    worker_logprob,
)


def _save_autocorr_time(emcee_sampler, savepath_prefix):
    """Write ``1-autocorr_time.json`` when ``tau`` can be estimated."""

    with suppress(Exception):
        json_dump(emcee_sampler.get_autocorr_time(), savepath_prefix + 'autocorr_time.json')


def run_emcee(
    infer,
    nstep=3000,
    discard=500,
    n_workers=1,
    resume=True,
    verbose=False,
    savepath='./',
    random_seed=None,
    sampler_kwargs=None,
    run_kwargs=None,
):
    """Run ``emcee.EnsembleSampler`` on ``infer`` and return a :class:`Posterior`.

    ``run_kwargs`` defaults ``progress`` to ``bool(verbose)`` so ``verbose=False``
    stays silent while explicit ``run_kwargs={'progress': ...}`` overrides it. A
    resumed chain is reused as saved, so ``1-nstep.json`` records its actual
    length, with a warning when that differs from ``nstep``.
    """

    random_seed = validate_seed(random_seed)
    savepath = validate_savepath(savepath, 'emcee')
    n_workers = validate_n_workers(n_workers)
    nstep = validate_scalar('nstep', nstep, int, ge=1)
    discard = validate_scalar('discard', discard, int, ge=0)

    sampler_opts = dict(sampler_kwargs or {})
    run_opts = dict(run_kwargs or {})
    run_opts.setdefault('progress', bool(verbose))

    import emcee

    require_single_rank(n_workers, 'emcee')

    savepath_prefix = os.path.join(savepath, '1-')
    chain_path = savepath_prefix + '.npz'
    will_run = (not resume) or (not os.path.exists(chain_path))
    ndim = infer.free_nparams
    if will_run:
        if discard >= nstep:
            raise ValueError(
                f'discard ({discard}) must be strictly less than nstep ({nstep}) so at least '
                'one post-burn-in step remains'
            )
    else:
        mcmc_chain = np.load(chain_path)['chain']
        if mcmc_chain.ndim != 3 or mcmc_chain.shape[2] != ndim:
            raise ValueError(
                f'Resumed chain parameter dimension ({mcmc_chain.shape[-1]}) does not match '
                f'current free_nparams ({ndim}); set resume=False or use a new savepath'
            )
        if discard >= mcmc_chain.shape[0]:
            raise ValueError(
                f'discard ({discard}) must be strictly less than the resumed chain length ({mcmc_chain.shape[0]})'
            )
        if mcmc_chain.shape[0] != nstep:
            msg = (
                f'resumed chain has {mcmc_chain.shape[0]} steps, not the requested {nstep}; '
                'set resume=False to run a new chain'
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
        notify_resume('emcee', chain_path, completed=True)

    infer._begin_sampler_run('mcmc')

    os.makedirs(savepath, exist_ok=True)

    rng = np.random.default_rng(random_seed)
    nwalkers = 32 if 2 * ndim < 32 else 2 * ndim
    pos = infer.free_pvalues + 1e-4 * rng.standard_normal((nwalkers, ndim))

    with ExitStack() as stack:
        infer_pool = None
        if n_workers > 1:
            infer_pool = stack.enter_context(InferPool(infer, n_workers, probe_mode='logprob'))

        if will_run:
            if infer_pool is not None:
                emcee_sampler = emcee.EnsembleSampler(
                    nwalkers, ndim, worker_logprob, pool=infer_pool.pool, **sampler_opts
                )
            else:

                def safe_logprob(theta):
                    return safe_loglike_value(infer.calc_logprob(theta))

                emcee_sampler = emcee.EnsembleSampler(nwalkers, ndim, safe_logprob, **sampler_opts)

            if random_seed is not None:
                emcee_sampler.random_state = np.random.RandomState(random_seed).get_state()

            emcee_sampler.run_mcmc(pos, nstep, **run_opts)
            mcmc_chain = emcee_sampler.get_chain()
            np.savez(chain_path, chain=mcmc_chain)
            _save_autocorr_time(emcee_sampler, savepath_prefix)

        infer.mcmc_chain = mcmc_chain
        infer.posterior_sample = mcmc_chain[discard:, :, :].reshape(-1, ndim)
        precomputed = precompute_posterior(infer, infer.posterior_sample, infer_pool)

    np.savetxt(savepath_prefix + 'posterior_sample.txt', infer.posterior_sample)
    json_dump(int(mcmc_chain.shape[0]), savepath_prefix + 'nstep.json')
    json_dump(discard, savepath_prefix + 'discard.json')

    return publish_posterior(infer, precomputed)
