"""MultiNest nested-sampling driver with MPI rank-0 I/O coordination.

Note:
    - **Best for**: Fast-to-medium (``< 1 ms`` to ``~10 ms``/eval)
      low-to-moderate dimensional (``~2-6D``) spectral models (e.g. ``pl``,
      ``cpl``, ``band``, ``bb``, and 6D ``uzsync``) launched via batch
      ``mpirun -np N`` jobs.
    - **Parallelism**: Native Fortran MPI (``OMP_NUM_THREADS=1 mpirun -np N
      python run.py``). Under multi-rank MPI, post-sampling
      :class:`~bayspec.infer.analyzer.Posterior` pointwise evaluations are also
      sharded across all ranks automatically. Cannot parallelise inside
      interactive notebooks without ``mpirun``.
    - **Limitations**: Ellipsoidal bounding loses sampling efficiency on
      strongly curved/banana-shaped high-dimensional physical posteriors
      (``>= 100 ms``/eval, e.g. 7D ``eatssync``), where :func:`run_nautilus` is
      typically >2x faster on multi-core CPUs.
"""

from contextlib import suppress
import json
import os
import sys
import traceback
import warnings

import numpy as np

from ...util.tools import JsonEncoder, validate_scalar
from ._mpi import (
    ensure_dir,
    eval_posterior_sample_mpi,
    get_mpi_context,
    mpi_barrier,
    run_on_root_and_sync,
)
from ._pool import attach_precomputed_posterior_eval, can_precompute_posterior, validate_seed


def get_multinest_evidence_from_plain(stats_file):
    """Parse plain NS global log-evidence and its error from ``stats.dat``.

    Used as a fallback when INS writes an unparseable subnormal evidence that
    breaks ``pymultinest.Analyzer.get_stats()``.
    """

    try:
        with open(stats_file) as f:
            line = f.readline()
        value, error = line.split(':', 1)[1].split('+/-', 1)
        return float(value), float(error)
    except (OSError, IndexError, ValueError):
        return None


def get_multinest_evidence_from_stats(posterior_stats, ins):
    """Return matching log-evidence and error from MultiNest statistics."""

    ins_logz = posterior_stats.get('nested importance sampling global log-evidence')
    ins_logz_err = posterior_stats.get('nested importance sampling global log-evidence error')
    if (
        ins
        and ins_logz is not None
        and ins_logz_err is not None
        and np.isfinite(ins_logz)
        and np.isfinite(ins_logz_err)
    ):
        return ins_logz, ins_logz_err

    return (
        posterior_stats['nested sampling global log-evidence'],
        posterior_stats['nested sampling global log-evidence error'],
    )


def get_multinest_ev_niter(savepath_prefix):
    """Return the number of rejected points recorded in ``ev.dat``."""

    ev_path = savepath_prefix + 'ev.dat'
    if not os.path.exists(ev_path):
        return 0
    with open(ev_path) as f:
        return sum(1 for _ in f)


def _check_resume_ndim(savepath_prefix, ndim):
    """Reject resuming saved live points whose dimension differs from ``ndim``.

    MultiNest itself stops the interpreter or spins forever on such a resume.
    ``phys_live.points`` holds the parameters, the log-likelihood and the mode index.
    """

    live_path = savepath_prefix + 'phys_live.points'
    if not os.path.exists(live_path):
        return
    with open(live_path) as f:
        saved_ndim = len(f.readline().split()) - 2
    if saved_ndim != ndim:
        raise ValueError(
            f'Resumed MultiNest parameter dimension ({saved_ndim}) does not match current '
            f'free_nparams ({ndim}); set resume=False or use a new savepath'
        )


def _make_multinest_callbacks(infer, comm=None, rank=0, size=1, abort_on_mpi_error=False):
    """Build ctypes-safe MultiNest prior and log-likelihood callbacks.

    Records serialisable error diagnostics in closure state because ctypes
    cannot propagate exceptions across the Fortran/C callback boundary. Under
    native multi-rank MPI, immediately aborts the communicator on callback
    failure so peer ranks cannot hang forever inside Fortran collectives.
    """

    callback_info = [None]
    local_exc = [None]

    def record_error(stage, error):
        if callback_info[0] is None:
            callback_info[0] = (rank, stage, type(error).__name__, str(error))
            local_exc[0] = error
        if abort_on_mpi_error and comm is not None and size > 1 and hasattr(comm, 'Abort'):
            sys.stderr.write(
                f'MultiNest {stage} callback failed on MPI rank {rank}: '
                f'{type(error).__name__}: {error}\n'
            )
            traceback.print_exception(type(error), error, error.__traceback__, file=sys.stderr)
            sys.stderr.flush()
            comm.Abort(1)

    def safe_prior_transform(cube, ndim, nparams):
        try:
            cube_arr = np.array([cube[i] for i in range(ndim)])
            theta_arr = infer.prior_transform(cube_arr)
            for i in range(ndim):
                cube[i] = theta_arr[i]
        except Exception as e:
            record_error('prior', e)

    def safe_calc_loglike(cube, ndim, nparams, lnew):
        if callback_info[0] is not None:
            return -2e100
        try:
            cube_arr = np.array([cube[i] for i in range(ndim)])
            ll = float(infer.calc_loglike(cube_arr))
            if not np.isfinite(ll):
                return -2e100
            return ll
        except Exception as e:
            record_error('loglikelihood', e)
            return -2e100

    return safe_prior_transform, safe_calc_loglike, lambda: (callback_info[0], local_exc[0])


def run_multinest(
    infer,
    nlive=500,
    resume=True,
    verbose=False,
    max_iter=None,
    ins=True,
    savepath='./',
    random_seed=None,
):
    """Run MultiNest on ``infer`` and return a :class:`Posterior`.

    Coordinates directory creation, stale warning removal, callback-error
    checks, and summary-file writes across MPI ranks when launched under
    ``mpirun``. Passing ``max_iter=0`` matches MultiNest's native unlimited
    iteration mode.
    """

    # MultiNest takes the seed as a C int
    random_seed = validate_seed(random_seed, upper=2**31 - 1)
    nlive = validate_scalar('nlive', nlive, int, ge=1)
    if max_iter is None:
        max_iter = nlive * 50
    elif isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, (int, np.integer)):
        raise ValueError(f'max_iter must be an integer >= 0 (0 means unlimited), got {max_iter!r}')
    else:
        max_iter = int(max_iter)
        if max_iter < 0:
            raise ValueError(f'max_iter must be >= 0 (0 means unlimited), got {max_iter}')

    import pymultinest

    from ..analyzer import Posterior

    comm, rank, size = get_mpi_context()

    savepath_prefix = os.path.join(savepath, '1-')
    if resume:
        run_on_root_and_sync(
            comm, rank, lambda: _check_resume_ndim(savepath_prefix, infer.free_nparams)
        )

    infer._clear_sampler_outputs()
    infer.sampler_type = 'nested'

    infer._you_free()

    max_iter_warning_path = savepath_prefix + 'max_iter_warning.txt'

    ensure_dir(savepath, comm=comm, rank=rank)

    capped = run_on_root_and_sync(
        comm,
        rank,
        lambda: bool(resume and os.path.exists(max_iter_warning_path)),
        broadcast_result=True,
    )

    if capped:

        def _warn_capped():
            warnings.warn(
                'Previous MultiNest run hit max_iter without converging; '
                'reusing saved outputs (no further sampling). '
                'Delete 1-max_iter_warning.txt or set resume=False to rerun.',
                stacklevel=5,
            )

        run_on_root_and_sync(comm, rank, _warn_capped)
    else:

        def _clear_stale_warning():
            with suppress(FileNotFoundError):
                os.remove(max_iter_warning_path)

        run_on_root_and_sync(comm, rank, _clear_stale_warning)

        native_run = getattr(pymultinest.run, '__module__', '').startswith('pymultinest')
        safe_prior, safe_loglike, get_callback_error = _make_multinest_callbacks(
            infer, comm=comm, rank=rank, size=size, abort_on_mpi_error=native_run
        )
        pymultinest.run(
            LogLikelihood=safe_loglike,
            Prior=safe_prior,
            n_dims=infer.free_nparams,
            resume=resume,
            verbose=verbose,
            n_live_points=nlive,
            outputfiles_basename=savepath_prefix,
            sampling_efficiency=0.3,
            importance_nested_sampling=ins,
            multimodal=False,
            max_iter=max_iter,
            seed=-1 if random_seed is None else random_seed,
        )

        cb_info, local_exc = get_callback_error()
        if comm is not None and size > 1:
            all_errors = comm.allgather(cb_info)
            cb_info = next((err for err in all_errors if err is not None), None)
        if cb_info is not None:
            _, stage, _, msg = cb_info
            if local_exc is not None:
                raise RuntimeError(f'MultiNest {stage} callback failed: {msg}') from local_exc
            raise RuntimeError(f'MultiNest {stage} callback failed: {msg}')

        mpi_barrier(comm)

    niter = run_on_root_and_sync(
        comm,
        rank,
        lambda: get_multinest_ev_niter(savepath_prefix),
        broadcast_result=True,
    )

    if not capped and max_iter > 0 and niter >= max_iter:
        capped = True
        msg = (
            f'MultiNest stopped at the max_iter cap ({max_iter} iterations) '
            'without reaching the evidence tolerance: the posterior and '
            'evidence are unreliable. Check for likelihood plateaus or overly '
            'wide priors, or rerun with a larger max_iter.'
        )

        def _write_cap_warning():
            warnings.warn(msg, stacklevel=5)
            with open(max_iter_warning_path, 'w') as f:
                f.write(msg + '\n')

        run_on_root_and_sync(comm, rank, _write_cap_warning)

    def _analyze_and_write_outputs():
        multinest_analyzer = pymultinest.Analyzer(
            outputfiles_basename=savepath_prefix, n_params=infer.free_nparams
        )

        try:
            posterior_stats = multinest_analyzer.get_stats()
        except ValueError as e:
            # get_stats() chokes when INS writes a subnormal evidence without an
            # exponent marker (e.g. ``0.19...-322``) into stats.dat: a sign the INS
            # evidence is garbage from a posterior pinned to a prior boundary. The
            # plain NS evidence is on a separate, well-formed line, so recover that
            # and carry on rather than failing the whole run.
            posterior_stats = None
            evidence = get_multinest_evidence_from_plain(savepath_prefix + 'stats.dat')
            if evidence is None:
                raise RuntimeError(
                    f'pymultinest could not parse the MultiNest stats file ({e}), and '
                    'the plain nested-sampling evidence was also unreadable. This '
                    'usually means the run did not converge and the posterior '
                    'collapsed onto a prior boundary. '
                    + (f'The max_iter cap ({max_iter}) was also hit. ' if capped else '')
                    + 'Inspect the model and priors for this dataset.'
                ) from e
            logz, logz_err = evidence
            warnings.warn(
                'INS evidence in stats.dat was unparseable (likely a boundary-pinned, '
                'non-converged posterior); falling back to the plain nested-sampling '
                'log-evidence.',
                stacklevel=5,
            )
        else:
            logz, logz_err = get_multinest_evidence_from_stats(posterior_stats, ins)
            ins_logz = posterior_stats.get('nested importance sampling global log-evidence')
            ins_logz_err = posterior_stats.get(
                'nested importance sampling global log-evidence error'
            )
            if ins and (
                ins_logz is None
                or ins_logz_err is None
                or not np.isfinite(ins_logz)
                or not np.isfinite(ins_logz_err)
            ):
                # INS entry was parseable but non-finite (e.g. NaN); avoid writing NaN JSON.
                posterior_stats = None

        if not (np.isfinite(logz) and np.isfinite(logz_err)):
            raise RuntimeError(
                f'MultiNest produced non-finite log-evidence ({logz} +/- {logz_err}); '
                'neither INS nor plain nested sampling yielded a finite evidence. '
                'Inspect the model and priors for this dataset.'
            )

        equal_weighted_posterior = multinest_analyzer.get_equal_weighted_posterior()
        posterior_sample = equal_weighted_posterior[:, : infer.free_nparams]

        np.savetxt(savepath_prefix + 'posterior_sample.txt', posterior_sample)
        with open(savepath_prefix + 'nlive.json', 'w') as f:
            json.dump(nlive, f, indent=4, cls=JsonEncoder)
        stats_payload = (
            posterior_stats
            if posterior_stats is not None
            else {
                'nested sampling global log-evidence': float(logz),
                'nested sampling global log-evidence error': float(logz_err),
                'ins_fallback': True,
            }
        )
        with open(savepath_prefix + 'posterior_stats.json', 'w') as f:
            json.dump(stats_payload, f, indent=4, cls=JsonEncoder)

        return float(logz), float(logz_err), posterior_sample

    logz, logz_err, posterior_sample = run_on_root_and_sync(
        comm, rank, _analyze_and_write_outputs, broadcast_result=True
    )
    infer.logevidence = logz
    infer.logevidence_err = logz_err
    infer.posterior_sample = posterior_sample

    precomputed = None
    if (
        comm is not None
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
