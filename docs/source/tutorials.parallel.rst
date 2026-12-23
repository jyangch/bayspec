Parallelism: Multiprocessing & MPI
==================================

*BaySpec* 0.5+ supports two complementary parallelism modes for both sampling
and post-sampling posterior evaluation (source script: ``examples/parallel.py``):

1. **Single-machine multiprocessing** (``n_workers > 1``) — works directly in
   scripts and Jupyter notebooks for ``nautilus``, ``ultranest``, ``dynesty``,
   and ``emcee`` without installing MPI.
2. **Native MPI** (``mpirun -np N``) — scales across CPU cores or cluster nodes
   for ``multinest`` and ``ultranest`` (keep ``n_workers=1``).


Command-line usage
------------------

Run from the ``examples/`` directory:

.. code:: bash

   # Single-machine multiprocessing (nautilus / ultranest / dynesty / emcee)
   OMP_NUM_THREADS=1 python parallel.py nautilus 4
   OMP_NUM_THREADS=1 python parallel.py ultranest 4
   OMP_NUM_THREADS=1 python parallel.py dynesty 4
   OMP_NUM_THREADS=1 python parallel.py emcee 4

   # Native MPI across cores or cluster nodes (keep n_workers=1)
   OMP_NUM_THREADS=1 mpirun -np 4 python parallel.py multinest
   OMP_NUM_THREADS=1 mpirun -np 4 python -m mpi4py parallel.py ultranest


Practical guidelines
--------------------

- **Guard the entry point**: put sampler calls inside
  ``if __name__ == '__main__':`` so macOS and Windows ``spawn`` worker pools do
  not re-execute the script.
- **Prevent thread oversubscription**: set ``OMP_NUM_THREADS=1`` when running
  multiple workers or MPI ranks so BLAS/OpenMP/Numba threads do not contend for
  the same CPU cores.
- **When multiprocessing helps**: keep ``n_workers=1`` for ultra-fast empirical
  models (``< 1 ms``/eval) where inter-process communication outweighs the
  likelihood cost; set ``n_workers`` to the physical core count for expensive
  physical models (``>= 10 ms``/eval, e.g. synchrotron models).
- **Do not nest MPI and multiprocessing**: never combine ``mpirun`` with
  ``n_workers > 1``; *BaySpec* rejects nested pools explicitly.
- **Rank-0 I/O under MPI**: guard ``post.save(...)``, plotting, and printing
  with ``if rank == 0:`` so only the root rank writes summary files.
- **Safe MPI aborts with UltraNest**: launch UltraNest via
  ``python -m mpi4py parallel.py ultranest`` so ``mpi4py`` aborts peer ranks
  cleanly if any rank raises an unhandled exception.


Complete example script
-----------------------

.. literalinclude:: ../../examples/parallel.py
   :language: python
