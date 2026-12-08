"""Modular Bayesian sampler drivers for :class:`~bayspec.infer.bayes.BayesInfer`.

- :func:`run_multinest`: Fast, mature ellipsoidal nested sampling with native
  Fortran ``mpirun`` parallelism. Best for fast-to-medium (``< 1 ms`` to
  ``~10 ms``/eval) low-to-moderate dimensional (``~2-6D``) spectral models and
  ``mpirun`` batch scripts.
- :func:`run_nautilus`: Neural-network-guided importance nested sampling with
  vectorised ``(N, D)`` batch evaluation and multi-core ``n_workers`` directly
  in Python/Jupyter. Best for expensive (``>= 10 ms``/eval, especially
  ``>= 100 ms``/eval) or strongly curved high-D physical models (e.g.
  multi-epoch ``uzsync`` / ``eatssync``), and whenever ``mpirun`` is absent.
- :func:`run_ultranest`: Reactive nested sampling with conservative bootstrap
  evidence errors, insertion-order convergence diagnostics, and native
  ``mpirun`` / batch support. Best for fast low-D empirical models, multimodal
  posteriors, and referee-grade verification (add ``step_sampler='slice'`` for
  curved ``>= 5D`` targets).
- :func:`run_dynesty`: Pure-Python static or dynamic nested sampling with
  flexible bounding/sampling schemes and ``n_workers`` pools. Best when tuning
  posterior-vs-evidence sample allocation (``dynamic=True``) or avoiding
  compiled C/Fortran dependencies.
- :func:`run_emcee`: Affine-invariant ensemble MCMC with full walker-chain
  diagnostics and optional ``n_workers`` pools. Best for fast local posterior
  exploration around a good start when Bayesian evidence (``logZ``) is not
  required.
"""

from .dynesty import run_dynesty
from .emcee import run_emcee
from .multinest import (
    get_multinest_ev_niter,
    get_multinest_evidence_from_plain,
    get_multinest_evidence_from_stats,
    run_multinest,
)
from .nautilus import run_nautilus
from .ultranest import run_ultranest

__all__ = [
    'get_multinest_ev_niter',
    'get_multinest_evidence_from_plain',
    'get_multinest_evidence_from_stats',
    'run_dynesty',
    'run_emcee',
    'run_multinest',
    'run_nautilus',
    'run_ultranest',
]
