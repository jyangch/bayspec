"""emcee affine-invariant ensemble MCMC driver with optional worker pool.

When to use emcee
-----------------
- **Best for**: Fast local posterior exploration around a well-constrained
  starting point (e.g. initialised from :class:`~bayspec.infer.maxlike.MaxLikeFit`),
  diagnostic walker-trace inspection (``Plot.emcee_walker``), or unimodal
  problems where Bayesian evidence (``logZ``) is not needed.
- **Parallelism**: Optional multiprocessing pool via ``n_workers > 1`` (best
  for expensive likelihoods with ``>= 5 ms`` per evaluation; keep default
  ``n_workers=1`` on fast empirical models).
- **Limitations**: Does not compute Bayesian evidence (``logZ``), sensitive to
  walker initialisation and multimodality, and inefficient on narrow curved
  ridges compared to nested samplers (:func:`run_nautilus` /
  :func:`run_ultranest`).
"""

import json
import os

import numpy as np

from ...util.tools import JsonEncoder
from ._mpi import check_mpi_worker_conflict, get_mpi_context, reject_uncoordinated_mpi
from ._pool import (
    InferPool,
    attach_precomputed_posterior_eval,
    can_precompute_posterior,
    safe_logprob_value,
    validate_n_workers,
    worker_logprob,
)


def run_emcee(
    infer,
    nstep=1000,
    discard=100,
    resume=True,
    savepath='./',
    random_seed=None,
    n_workers=1,
):
    """Run ``emcee.EnsembleSampler`` on ``infer`` and return a :class:`Posterior`."""

    import emcee

    from ..analyzer import Posterior

    n_workers = validate_n_workers(n_workers)
    _, rank, size = get_mpi_context()
    check_mpi_worker_conflict(n_workers, size, 'emcee')
    reject_uncoordinated_mpi(rank, size, 'emcee')

    infer._clear_sampler_outputs()
    infer.sampler_type = 'mcmc'

    infer._you_free()

    savepath_prefix = os.path.join(savepath, '1-')
    os.makedirs(savepath, exist_ok=True)

    rng = np.random.default_rng(random_seed)
    ndim = infer.free_nparams
    nwalkers = 32 if 2 * ndim < 32 else 2 * ndim
    pos = infer.free_pvalues + 1e-4 * rng.standard_normal((nwalkers, ndim))

    precomputed = None
    chain_path = savepath_prefix + '.npz'
    if (not resume) or (not os.path.exists(chain_path)):
        # emcee proposals draw from numpy's global RNG; seed it only on opt-in.
        if random_seed is not None:
            np.random.seed(int(random_seed))

        if n_workers > 1:
            with InferPool(infer, n_workers, probe_mode='logprob') as infer_pool:
                emcee_sampler = emcee.EnsembleSampler(
                    nwalkers, ndim, worker_logprob, pool=infer_pool.pool
                )
                emcee_sampler.run_mcmc(pos, nstep, progress=True)
                mcmc_chain = emcee_sampler.get_chain()
                np.savez(chain_path, chain=mcmc_chain)

                try:
                    autocorr_time = emcee_sampler.get_autocorr_time()
                    with open(savepath_prefix + 'autocorr_time.json', 'w') as f:
                        json.dump(autocorr_time, f, indent=4, cls=JsonEncoder)
                except Exception:
                    pass

                infer.mcmc_chain = mcmc_chain
                infer.posterior_sample = infer.mcmc_chain[discard:, :, :].reshape(-1, ndim)
                if can_precompute_posterior(infer) and len(infer.posterior_sample) > 0:
                    pw_loglike, logprior = infer_pool.eval_posterior_sample(infer.posterior_sample)
                    precomputed = (infer.posterior_sample, pw_loglike, logprior)
        else:

            def safe_logprob(theta):
                return safe_logprob_value(infer.calc_logprob(theta))

            emcee_sampler = emcee.EnsembleSampler(nwalkers, ndim, safe_logprob)
            emcee_sampler.run_mcmc(pos, nstep, progress=True)
            mcmc_chain = emcee_sampler.get_chain()
            np.savez(chain_path, chain=mcmc_chain)

            try:
                autocorr_time = emcee_sampler.get_autocorr_time()
                with open(savepath_prefix + 'autocorr_time.json', 'w') as f:
                    json.dump(autocorr_time, f, indent=4, cls=JsonEncoder)
            except Exception:
                pass

            infer.mcmc_chain = mcmc_chain
            infer.posterior_sample = infer.mcmc_chain[discard:, :, :].reshape(-1, ndim)
    else:
        mcmc_chain = np.load(chain_path)['chain']
        posterior_sample = mcmc_chain[discard:, :, :].reshape(-1, ndim)
        if n_workers > 1 and can_precompute_posterior(infer) and len(posterior_sample) >= n_workers:
            with InferPool(infer, n_workers, probe_mode='logprob') as infer_pool:
                pw_loglike, logprior = infer_pool.eval_posterior_sample(posterior_sample)
                precomputed = (posterior_sample, pw_loglike, logprior)
        infer.mcmc_chain = mcmc_chain
        infer.posterior_sample = posterior_sample

    np.savetxt(savepath_prefix + 'posterior_sample.txt', infer.posterior_sample)
    with open(savepath_prefix + 'nstep.json', 'w') as f:
        json.dump(nstep, f, indent=4, cls=JsonEncoder)
    with open(savepath_prefix + 'discard.json', 'w') as f:
        json.dump(discard, f, indent=4, cls=JsonEncoder)

    with attach_precomputed_posterior_eval(infer, precomputed):
        return Posterior(infer)
