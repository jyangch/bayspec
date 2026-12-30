from importlib import import_module
import sys
from types import SimpleNamespace

import numpy as np

from bayspec.infer.infer import BayesInfer

analyzer_module = import_module('bayspec.infer.analyzer')


class FakeSampler:
    def __init__(self, nwalkers, ndim, logprob):
        self.chain = np.arange(3 * nwalkers * ndim, dtype=float).reshape(3, nwalkers, ndim)

    def run_mcmc(self, pos, nstep, progress):
        pass

    def get_chain(self):
        return self.chain

    def get_autocorr_time(self):
        raise RuntimeError


def test_emcee_retains_the_unflattened_walker_chain(tmp_path, monkeypatch):
    infer = object.__new__(BayesInfer)
    infer._free_nparams = 1
    infer._free_par = {1: SimpleNamespace(val=0.0)}
    infer._rebuild_free_caches = lambda: None
    infer.calc_logprob = lambda theta: 0.0

    monkeypatch.setitem(sys.modules, 'emcee', SimpleNamespace(EnsembleSampler=FakeSampler))
    monkeypatch.setattr(analyzer_module, 'Posterior', lambda sampled_infer: sampled_infer)

    result = infer.emcee(nstep=3, discard=1, resume=False, savepath=str(tmp_path))

    np.testing.assert_array_equal(result.mcmc_chain, FakeSampler(32, 1, None).chain)
    np.testing.assert_array_equal(
        result.posterior_sample,
        result.mcmc_chain[1:].reshape(-1, 1),
    )
