"""Parallel Bayesian spectral fitting with multiprocessing and MPI.

Demonstrates the two parallelism modes supported by bayspec 0.5+:

1. Single-machine multiprocessing (``n_workers > 1``) for ``nautilus``,
   ``ultranest``, ``dynesty``, and ``emcee``::

       OMP_NUM_THREADS=1 python parallel.py nautilus 4
       OMP_NUM_THREADS=1 python parallel.py ultranest 4
       OMP_NUM_THREADS=1 python parallel.py dynesty 4
       OMP_NUM_THREADS=1 python parallel.py emcee 4

2. Native MPI across CPU cores or cluster nodes (keep ``n_workers=1``)::

       OMP_NUM_THREADS=1 mpirun -np 4 python parallel.py multinest
       OMP_NUM_THREADS=1 mpirun -np 4 python -m mpi4py parallel.py ultranest

Notes:
    - Keep all sampler entry points under ``if __name__ == '__main__':`` so
      macOS/Windows ``spawn`` worker pools do not re-execute the script.
    - Set ``OMP_NUM_THREADS=1`` to avoid BLAS/Numba oversubscription across
      workers or MPI ranks.
    - Do not combine ``mpirun`` with ``n_workers > 1``; bayspec rejects nested
      MPI + multiprocessing pools explicitly.
    - Under MPI, guard ``post.save`` and plotting so only rank 0 writes files.
"""

import os
import sys
import time

import matplotlib

matplotlib.use('Agg')

from bayspec import BayesInfer, Data, DataUnit, Plot
from bayspec.model.local import cpl


def _mpi_rank():
    """Return the active MPI rank, or ``0`` when running without MPI."""

    try:
        from mpi4py import MPI
    except ImportError:
        return 0

    return MPI.COMM_WORLD.Get_rank()


def build_infer():
    """Load the quickstart ME + HE dataset and build a ``cpl`` inference object."""

    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(here, 'data', 'quickstart')

    me = DataUnit(
        src=os.path.join(data_dir, 'me.src'),
        bkg=os.path.join(data_dir, 'me.bkg'),
        rsp=os.path.join(data_dir, 'me.rsp'),
        notc=[8, 900],
        stat='pgstat',
        rebn={'min_sigma': 3, 'max_bin': 20},
    )

    he = DataUnit(
        src=os.path.join(data_dir, 'he.src'),
        bkg=os.path.join(data_dir, 'he.bkg'),
        rsp=os.path.join(data_dir, 'he.rsp'),
        notc=[300, 38000],
        stat='pgstat',
        rebn={'min_sigma': 3, 'max_bin': 20},
    )

    data = Data([('ME', me), ('HE', he)])
    model = cpl()

    return BayesInfer([(data, model)])


def run_sampler(infer, sampler, n_workers, savepath):
    """Dispatch ``sampler`` with the requested worker count and return a ``Posterior``."""

    if sampler == 'nautilus':
        return infer.nautilus(
            nlive=400,
            neff=1500,
            n_workers=n_workers,
            resume=False,
            savepath=savepath,
            random_seed=42,
        )

    if sampler == 'ultranest':
        return infer.ultranest(
            nlive=400,
            n_workers=n_workers,
            resume=False,
            savepath=savepath,
            random_seed=42,
        )

    if sampler == 'dynesty':
        return infer.dynesty(
            nlive=400,
            n_workers=n_workers,
            resume=False,
            savepath=savepath,
            random_seed=42,
        )

    if sampler == 'emcee':
        return infer.emcee(
            n_workers=n_workers,
            resume=False,
            savepath=savepath,
            random_seed=42,
        )

    if sampler == 'multinest':
        if n_workers > 1:
            raise ValueError(
                'multinest uses native MPI (mpirun -np N) rather than n_workers; pass n_workers=1'
            )

        return infer.multinest(
            nlive=400,
            resume=False,
            savepath=savepath,
            random_seed=42,
        )

    supported = ('nautilus', 'ultranest', 'dynesty', 'emcee', 'multinest')
    raise ValueError(f'unknown sampler {sampler!r}, expected one of {supported}')


def main():
    """Parse CLI arguments, run the selected sampler, and write rank-0 outputs."""

    sampler = sys.argv[1] if len(sys.argv) > 1 else 'nautilus'
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    savepath = sys.argv[3] if len(sys.argv) > 3 else os.path.join('./parallel', sampler)

    rank = _mpi_rank()
    infer = build_infer()

    t0 = time.perf_counter()
    post = run_sampler(infer, sampler, n_workers, savepath)
    elapsed = time.perf_counter() - t0

    if rank == 0:
        post.save(savepath)
        print(post)
        print(f'\n[{sampler}] n_workers={n_workers}, elapsed={elapsed:.2f} s, saved to {savepath}')

        fig = Plot.infer(post, style='CE', ploter='matplotlib')
        fig.save(os.path.join(savepath, 'ctsspec'))


if __name__ == '__main__':
    main()
