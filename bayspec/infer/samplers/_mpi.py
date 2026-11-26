"""Lightweight optional MPI helpers for multi-rank sampler runs.

Avoids importing ``mpi4py`` unless the process was launched under an MPI
runner (``mpirun``, ``mpiexec``, ``srun``) or ``mpi4py.MPI`` is already
loaded, so non-MPI scripts and interactive notebooks never pay OpenMPI
initialisation overhead or suffer fork/spawn conflicts.
"""

import os
import sys

import numpy as np

_MPI_RANK_ENVS = (
    'OMPI_COMM_WORLD_RANK',
    'PMI_RANK',
    'PMIX_RANK',
    'MV2_COMM_WORLD_RANK',
    'SLURM_PROCID',
)

_MPI_SIZE_ENVS = (
    'OMPI_COMM_WORLD_SIZE',
    'PMI_SIZE',
    'PMIX_SIZE',
    'MV2_COMM_WORLD_SIZE',
    'SLURM_STEP_NUM_TASKS',
)


def _parse_int_env(names):
    """Return the first parseable integer environment variable among ``names``."""

    for var in names:
        raw = os.environ.get(var)
        if raw is not None:
            try:
                return int(raw)
            except ValueError:
                continue
    return None


def _mpi_env_active():
    """Return True when the current process appears to run under MPI."""

    if 'mpi4py.MPI' in sys.modules:
        return True
    return any(var in os.environ for var in _MPI_RANK_ENVS) or any(
        var in os.environ for var in _MPI_SIZE_ENVS
    )


def get_mpi_context():
    """Return ``(comm, rank, size)`` for an active multi-rank MPI world.

    Returns ``(None, 0, 1)`` for non-MPI or single-rank runs. Raises
    :class:`RuntimeError` if launcher environment variables indicate a
    multi-rank MPI job (``size > 1`` or ``rank > 0``) while ``mpi4py``
    cannot be imported, preventing multiple ranks from silently writing to
    the same output files as independent ``rank=0`` processes.
    """

    env_rank = _parse_int_env(_MPI_RANK_ENVS)
    env_size = _parse_int_env(_MPI_SIZE_ENVS)
    # Plain SLURM_NTASKS is a batch allocation limit (often set for single-process
    # multiprocessing jobs); treat it as MPI size only when SLURM_PROCID is also present.
    if env_size is None and 'SLURM_PROCID' in os.environ:
        env_size = _parse_int_env(('SLURM_NTASKS',))
    multi_rank_env = (env_size is not None and env_size > 1) or (
        env_rank is not None and env_rank > 0
    )

    if not multi_rank_env and not _mpi_env_active():
        return None, 0, 1

    try:
        from mpi4py import MPI
    except ImportError as e:
        if multi_rank_env:
            raise RuntimeError(
                f'Detected multi-rank MPI environment (rank={env_rank}, size={env_size}), '
                'but mpi4py could not be imported. Install mpi4py built against your '
                'system MPI library or run without mpirun.'
            ) from e
        return None, 0, 1

    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    if size <= 1:
        if multi_rank_env:
            raise RuntimeError(
                f'MPI launcher reported multi-rank job (rank={env_rank}, size={env_size}) '
                'but mpi4py.MPI.COMM_WORLD has size=1 (likely an MPI library mismatch).'
            )
        return None, 0, 1
    return comm, rank, size


def is_root(rank):
    """Return True on MPI rank 0 (or in non-MPI runs)."""

    return rank == 0


def mpi_barrier(comm):
    """Synchronise all MPI ranks when running with ``size > 1``."""

    if comm is not None and comm.Get_size() > 1:
        comm.Barrier()


def run_on_root_and_sync(comm, rank, fn, broadcast_result=False):
    """Execute ``fn()`` on rank 0 and broadcast success or failure to all ranks.

    Prevents non-root ranks from hanging indefinitely at a collective when a
    root-only filesystem or summary operation raises an exception.
    """

    if comm is None or comm.Get_size() <= 1:
        return fn()

    error_info = None
    local_exc = None
    result = None
    if is_root(rank):
        try:
            result = fn()
        except Exception as e:
            local_exc = e
            error_info = (type(e).__name__, str(e))

    error_info = comm.bcast(error_info, root=0)
    if error_info is not None:
        if local_exc is not None:
            raise local_exc
        exc_name, exc_msg = error_info
        raise RuntimeError(f'MPI root rank failed ({exc_name}): {exc_msg}')

    if broadcast_result:
        return comm.bcast(result, root=0)
    return result


def ensure_dir(path, comm=None, rank=0):
    """Create ``path`` on rank 0 and synchronise outcome across all ranks."""

    if path is None:
        return
    run_on_root_and_sync(comm, rank, lambda: os.makedirs(path, exist_ok=True))


def check_mpi_worker_conflict(n_workers, size, sampler_name):
    """Reject nested multiprocessing inside an active multi-rank MPI run."""

    if size > 1 and n_workers > 1:
        raise ValueError(
            f'{sampler_name} cannot combine n_workers={n_workers} with MPI '
            f'(size={size}); either run via mpirun with n_workers=1 or '
            'run without mpirun and set n_workers > 1.'
        )


def reject_uncoordinated_mpi(rank, size, sampler_name):
    """Abort non-root ranks when a non-MPI sampler is launched under bare mpirun."""

    if size > 1 and not is_root(rank):
        raise RuntimeError(
            f'{sampler_name} does not parallelise automatically under bare mpirun '
            f'(rank {rank}/{size}). Run plain python with n_workers=N instead, '
            'use multinest/ultranest for native mpirun parallelism, or guard the '
            'call with ``if rank == 0:``.'
        )


def eval_posterior_sample_mpi(infer, param_sample, comm, rank, size):
    """Shard ``param_sample`` across MPI ranks and gather ``(pw_loglike, logprior)``.

    Preserves exact row ordering and bit-for-bit values relative to serial
    evaluation while eliminating redundant per-rank post-processing. Any
    rank-local error is propagated via ``allgather`` so no peer hangs.
    """

    arr = np.asarray(param_sample, dtype=float)
    if arr.ndim != 2 or len(arr) == 0:
        raise ValueError(f'param_sample must be a non-empty 2D array, got shape {arr.shape}')

    chunks = np.array_split(arr, size)
    local_chunk = chunks[rank]

    par_now = None
    local_exc = None
    try:
        par_now = [par.val for par in infer.free_par.values()]
        if len(local_chunk) == 0:
            local_payload = ('ok', (None, np.empty(0, dtype=float)))
        else:
            local_pw_loglike = np.vstack(
                [
                    np.array(infer.calc_pointwise_loglike(row), dtype=float, copy=True)
                    for row in local_chunk
                ]
            )
            local_logprior = np.asarray(
                [infer.calc_logprior(row) for row in local_chunk], dtype=float
            )
            local_payload = ('ok', (local_pw_loglike, local_logprior))
    except Exception as e:
        local_exc = e
        local_payload = ('err', (rank, type(e).__name__, str(e)))
    finally:
        if par_now is not None:
            try:
                infer.at_par(par_now)
            except Exception as restore_exc:
                if local_exc is None:
                    local_exc = restore_exc
                    local_payload = (
                        'err',
                        (rank, type(restore_exc).__name__, str(restore_exc)),
                    )

    gathered = comm.allgather(local_payload)
    for status, detail in gathered:
        if status == 'err':
            if local_exc is not None:
                raise local_exc
            err_rank, exc_name, exc_msg = detail
            raise RuntimeError(
                f'MPI rank {err_rank} failed during posterior evaluation ({exc_name}): {exc_msg}'
            )

    pw_loglike = np.vstack([detail[0] for _, detail in gathered if detail[0] is not None])
    logprior = np.concatenate([detail[1] for _, detail in gathered])
    return pw_loglike, logprior
