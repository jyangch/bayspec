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
import os
import sys
import traceback
import warnings

import numpy as np

from ...util.tools import json_dump, validate_scalar
from ._mpi import ensure_dir, get_mpi_context, is_root, mpi_barrier, run_on_root_and_sync
from ._pool import (
    notify_resume,
    precompute_posterior,
    publish_posterior,
    silence_stdout_fd,
    validate_savepath,
    validate_seed,
)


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


def _get_ins_evidence(posterior_stats):
    """Return finite INS ``(logz, logz_err)`` from MultiNest stats, else ``None``."""

    logz = posterior_stats.get('nested importance sampling global log-evidence')
    logz_err = posterior_stats.get('nested importance sampling global log-evidence error')
    if logz is None or logz_err is None or not (np.isfinite(logz) and np.isfinite(logz_err)):
        return None

    return logz, logz_err


def get_multinest_evidence_from_stats(posterior_stats, ins):
    """Return matching log-evidence and error from MultiNest statistics."""

    ins_evidence = _get_ins_evidence(posterior_stats) if ins else None
    if ins_evidence is not None:
        return ins_evidence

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


def _check_resume_points(savepath_prefix, ndim, nlive):
    """Reject resuming live points whose dimension or count differs from this run.

    MultiNest itself stops the interpreter (exit code 0) or spins forever on such a
    resume. ``phys_live.points`` holds one row per live point, with the parameters,
    the log-likelihood and the mode index.
    """

    live_path = savepath_prefix + 'phys_live.points'
    if not os.path.exists(live_path):
        return
    with open(live_path) as f:
        rows = [line.split() for line in f if line.strip()]
    saved_ndim = len(rows[0]) - 2 if rows else ndim
    if saved_ndim != ndim:
        raise ValueError(
            f'Resumed MultiNest parameter dimension ({saved_ndim}) does not match current '
            f'free_nparams ({ndim}); set resume=False or use a new savepath'
        )
    if rows and len(rows) != nlive:
        raise ValueError(
            f'Resumed MultiNest live points ({len(rows)}) do not match nlive ({nlive}); '
            'pass the original nlive, set resume=False or use a new savepath'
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
                f'MultiNest {stage} callback failed on MPI rank {rank}: {type(error).__name__}: {error}\n'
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
    max_iter=None,
    ins=True,
    resume=True,
    verbose=False,
    savepath='./',
    random_seed=None,
    run_kwargs=None,
):
    """Run MultiNest on ``infer`` and return a :class:`Posterior`.

    Coordinates directory creation, stale warning removal, callback-error
    checks, and summary-file writes across MPI ranks when launched under
    ``mpirun``. Passing ``max_iter=0`` matches MultiNest's native unlimited
    iteration mode. ``run_kwargs`` defaults ``sampling_efficiency`` to ``0.3``
    (the MultiNest value for evidence work) and ``multimodal`` to ``False``.
    """

    random_seed = validate_seed(random_seed, upper=2**31 - 1)
    savepath = validate_savepath(savepath, 'MultiNest')
    nlive = validate_scalar('nlive', nlive, int, ge=1)
    max_iter = nlive * 50 if max_iter is None else validate_scalar('max_iter', max_iter, int, ge=0)

    run_opts = dict(run_kwargs or {})
    run_opts.setdefault('sampling_efficiency', 0.3)
    run_opts.setdefault('multimodal', False)

    import pymultinest

    comm, rank, size = get_mpi_context()

    savepath_prefix = os.path.join(savepath, '1-')
    if resume:
        run_on_root_and_sync(
            comm, rank, lambda: _check_resume_points(savepath_prefix, infer.free_nparams, nlive)
        )

    infer._begin_sampler_run('nested')

    max_iter_warning_path = savepath_prefix + 'max_iter_warning.txt'

    ensure_dir(savepath, comm=comm, rank=rank)

    capped = run_on_root_and_sync(
        comm,
        rank,
        lambda: bool(resume and os.path.exists(max_iter_warning_path)),
        broadcast_result=True,
    )

    if capped:
        notify_resume('multinest', savepath, completed=True, rank=rank)

        def _warn_capped():
            warnings.warn(
                'Previous MultiNest run hit max_iter without converging; '
                'reusing saved outputs (no further sampling). '
                'Delete 1-max_iter_warning.txt or set resume=False to rerun.',
                stacklevel=5,
            )

        run_on_root_and_sync(comm, rank, _warn_capped)
    else:
        if resume and is_root(rank) and os.path.exists(savepath_prefix + 'resume.dat'):
            notify_resume('multinest', savepath, rank=rank)

        def _clear_stale_warning():
            with suppress(FileNotFoundError):
                os.remove(max_iter_warning_path)

        run_on_root_and_sync(comm, rank, _clear_stale_warning)

        native_run = getattr(pymultinest.run, '__module__', '').startswith('pymultinest')
        safe_prior, safe_loglike, get_callback_error = _make_multinest_callbacks(
            infer, comm=comm, rank=rank, size=size, abort_on_mpi_error=native_run
        )
        pmn_mod = sys.modules.get(getattr(pymultinest.run, '__module__', ''))
        pmn_lib = getattr(pmn_mod, 'lib', None) if pmn_mod is not None else None
        with silence_stdout_fd(enabled=not verbose, extra_libs=(pmn_lib,)):
            pymultinest.run(
                LogLikelihood=safe_loglike,
                Prior=safe_prior,
                n_dims=infer.free_nparams,
                resume=resume,
                verbose=verbose,
                n_live_points=nlive,
                outputfiles_basename=savepath_prefix,
                importance_nested_sampling=ins,
                max_iter=max_iter,
                seed=-1 if random_seed is None else random_seed,
                **run_opts,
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
            outputfiles_basename=savepath_prefix,
            n_params=infer.free_nparams,
            verbose=verbose,
        )

        try:
            posterior_stats = multinest_analyzer.get_stats()
        except ValueError as e:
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
            if ins and _get_ins_evidence(posterior_stats) is None:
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
        json_dump(nlive, savepath_prefix + 'nlive.json')
        stats_payload = (
            posterior_stats
            if posterior_stats is not None
            else {
                'nested sampling global log-evidence': float(logz),
                'nested sampling global log-evidence error': float(logz_err),
                'ins_fallback': True,
            }
        )
        json_dump(stats_payload, savepath_prefix + 'posterior_stats.json')

        return float(logz), float(logz_err), posterior_sample

    logz, logz_err, posterior_sample = run_on_root_and_sync(
        comm, rank, _analyze_and_write_outputs, broadcast_result=True
    )
    infer.logevidence = logz
    infer.logevidence_err = logz_err
    infer.posterior_sample = posterior_sample

    precomputed = precompute_posterior(
        infer, infer.posterior_sample, comm=comm, rank=rank, size=size
    )

    return publish_posterior(infer, precomputed)
