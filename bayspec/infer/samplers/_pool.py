"""Shared worker pool, batch evaluation, posterior hand-off, and resampling.

Provides a cross-platform worker pool (``spawn`` by default on every platform,
safe with Numba/OpenBLAS/CUDA threads), one-time ``Infer`` serialisation via ``dill`` (with
``recurse=True`` to capture runtime globals by value, plus stdlib ``pickle``
fallback), runtime BLAS/OpenMP single-thread pinning, startup
parent-vs-worker likelihood equivalence verification, targeted Apple
Accelerate BLAS warning suppression, posterior-term evaluation on pool workers
or MPI ranks for the final ``Posterior`` hand-off, and low-variance systematic
equal-weight posterior resampling.
"""

from contextlib import contextmanager, nullcontext, suppress
import ctypes
import multiprocessing as mp
import os
import pickle
import sys
import tempfile
import threading
import time
import warnings

import numpy as np

from ...model import apply_xspec_state, capture_xspec_state
from ...util.tools import validate_scalar

_WORKER_INFER = None
_WORKER_NONFINITE = -np.inf
_WORKER_INIT_ERROR = None
_THREAD_STATE = threading.local()
_ENV_LOCK = threading.Lock()
_ENV_PIN_COUNT = 0
_ENV_SAVED = None

_THREAD_ENV_VARS = (
    'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
    'NUMBA_NUM_THREADS',
)


def validate_n_workers(n_workers):
    """Validate and return ``n_workers`` as a positive integer."""

    return validate_scalar('n_workers', n_workers, int, ge=1)


def validate_savepath(savepath, sampler):
    """Return ``savepath`` after checking it names a directory path.

    Used by samplers that always write their chain to disk (emcee, MultiNest);
    the others accept ``savepath=None`` and run in memory.

    Raises:
        ValueError: If ``savepath`` is not a ``str`` or ``os.PathLike`` path.
    """

    if not isinstance(savepath, (str, os.PathLike)):
        raise ValueError(f'{sampler} needs a savepath directory for its chain, got {savepath!r}')

    return savepath


def validate_seed(random_seed, upper=2**32 - 1):
    """Validate and return ``random_seed`` as ``None`` or an integer in ``[0, upper]``."""

    return validate_scalar('random_seed', random_seed, int, allow_none=True, ge=0, le=upper)


def notify_resume(sampler, path, completed=False, rank=0):
    """Print a single-line notice on rank 0 when reusing or resuming saved outputs.

    Args:
        sampler: Canonical sampler name (e.g. ``'multinest'``, ``'emcee'``).
        path: Checkpoint file or run directory being loaded or resumed.
        completed: If ``True``, report that saved results are being analysed
            directly without further sampling.
        rank: Active MPI rank; non-zero ranks stay silent.
    """

    if rank != 0:
        return

    action = 'analysing data from' if completed else 'resuming from'
    print(f'[{sampler}] {action} {os.fspath(path)}')


def flush_native_stdout(extra_libs=()):
    """Flush Python, C stdio, and gfortran unit-6 stdout buffers.

    Args:
        extra_libs: Optional ``ctypes.CDLL`` handles (such as ``pymultinest``'s
            loaded ``libmultinest``) to probe first for ``_gfortran_flush_i4`` so
            a library's own linked ``libgfortran`` is flushed even when another
            package (e.g. ``scipy``) loaded a separate copy first.
    """

    with suppress(Exception):
        sys.stdout.flush()

    with suppress(Exception):
        libc = ctypes.CDLL(None)
        fflush = getattr(libc, 'fflush', None)
        if fflush is not None:
            fflush(None)

    unit = ctypes.c_int32(6)
    seen_addrs = set()
    for lib in extra_libs:
        if lib is None:
            continue
        with suppress(Exception):
            gf_flush = getattr(lib, '_gfortran_flush_i4', None)
            if gf_flush is not None:
                addr = ctypes.cast(gf_flush, ctypes.c_void_p).value
                if addr not in seen_addrs:
                    seen_addrs.add(addr)
                    gf_flush(ctypes.byref(unit))

    with suppress(Exception):
        gf_flush = getattr(ctypes.CDLL(None), '_gfortran_flush_i4', None)
        if gf_flush is not None:
            addr = ctypes.cast(gf_flush, ctypes.c_void_p).value
            if addr not in seen_addrs:
                gf_flush(ctypes.byref(unit))


@contextmanager
def silence_stdout_fd(enabled=True, extra_libs=()):
    """Redirect OS file descriptor 1 to ``os.devnull`` while ``enabled`` is True.

    Used around compiled C/Fortran libraries (such as MultiNest) that write
    directly to fd 1 and bypass ``contextlib.redirect_stdout``. Flushes native
    buffers before and after switching descriptors so buffered output neither
    leaks into the silent block nor spills out after restoring fd 1.
    """

    if not enabled:
        try:
            yield
        finally:
            flush_native_stdout(extra_libs=extra_libs)
        return

    flush_native_stdout(extra_libs=extra_libs)
    try:
        saved_fd = os.dup(1)
    except OSError:
        yield
        return

    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_fd, 1)
        try:
            yield
        finally:
            flush_native_stdout(extra_libs=extra_libs)
    finally:
        os.dup2(saved_fd, 1)
        os.close(saved_fd)
        os.close(devnull_fd)


def safe_loglike_value(loglike, nonfinite=-np.inf):
    """Convert ``loglike`` to float and map non-finite values to ``nonfinite``."""

    val = float(loglike)
    if not np.isfinite(val):
        return float(nonfinite)
    return val


def eval_prior_batch(infer, u):
    """Apply ``infer.prior_transform`` to 1D ``(D,)`` or 2D ``(N, D)`` input."""

    arr = np.asarray(u, dtype=float)
    if arr.ndim == 1:
        return np.array(infer.prior_transform(arr.copy()), dtype=float, copy=True)

    # vstack copies, so a transform that returns or reuses its own buffer cannot alias the result
    return np.vstack([np.asarray(infer.prior_transform(row.copy()), dtype=float) for row in arr])


def eval_loglike_serial_batch(infer, thetas, nonfinite=-np.inf):
    """Evaluate 1D ``(D,)`` or 2D ``(N, D)`` log-likelihoods in process."""

    arr = np.asarray(thetas, dtype=float)
    if arr.ndim == 1:
        return safe_loglike_value(infer.calc_loglike(arr), nonfinite)
    out = np.empty(len(arr), dtype=float)
    for i, row in enumerate(arr):
        out[i] = safe_loglike_value(infer.calc_loglike(row), nonfinite)
    return out


def eval_posterior_terms(infer, rows):
    """Evaluate ``(pointwise_loglike, logprior)`` for 2D ``(N, D)`` rows in process.

    Each pointwise row is copied so buffer-reusing ``loglike_func`` callbacks
    stay isolated. ``pointwise_loglike`` is ``None`` for an empty ``rows``.
    """

    arr = np.asarray(rows, dtype=float)
    if len(arr) == 0:
        return None, np.empty(0, dtype=float)
    pw_loglike = np.vstack(
        [np.array(infer.calc_pointwise_loglike(row), dtype=float, copy=True) for row in arr]
    )
    logprior = np.asarray([infer.calc_logprior(row) for row in arr], dtype=float)
    return pw_loglike, logprior


def stack_posterior_terms(parts):
    """Merge ordered :func:`eval_posterior_terms` chunks, skipping empty ones."""

    pw_loglike = np.vstack([pw for pw, _ in parts if pw is not None])
    logprior = np.concatenate([lp for _, lp in parts])
    return pw_loglike, logprior


def _ignore_blas_warnings():
    """Filter spurious Apple Accelerate matmul warnings raised inside sklearn/scipy."""

    for mod in (r'sklearn(\.|$)', r'scipy(\.|$)'):
        warnings.filterwarnings(
            'ignore',
            message=r'^(divide by zero|overflow|invalid value) encountered in matmul$',
            category=RuntimeWarning,
            module=mod,
        )


@contextmanager
def suppress_blas_warnings():
    """Suppress spurious Apple Accelerate matmul warnings from sklearn/scipy."""

    with warnings.catch_warnings():
        _ignore_blas_warnings()
        yield


def _serialize_infer(infer):
    """Serialise ``infer`` with dill (``recurse=True`` preferred), else stdlib pickle."""

    try:
        import dill
    except ImportError:
        try:
            return pickle.dumps(infer), False
        except Exception as e:
            raise RuntimeError(
                'Failed to pickle BayesInfer for multiprocessing workers. '
                'Install dill (`pip install dill`) to serialise custom callbacks, '
                'or run with n_workers=1.'
            ) from e

    try:
        return dill.dumps(infer, recurse=True), True
    except Exception:
        try:
            return dill.dumps(infer, recurse=False), True
        except Exception as e:
            raise RuntimeError(
                'Failed to serialise BayesInfer for multiprocessing workers; '
                'run with n_workers=1 or ensure custom callbacks are picklable.'
            ) from e


def _deserialize_infer(blob, use_dill):
    """Deserialise ``infer`` inside a worker process."""

    if use_dill:
        import dill

        return dill.loads(blob)
    return pickle.loads(blob)


def _pin_worker_threads():
    """Enforce single-threaded BLAS/OpenMP execution inside workers."""

    numba_loaded = 'numba' in sys.modules
    for var in _THREAD_ENV_VARS:
        if var == 'NUMBA_NUM_THREADS' and numba_loaded:
            continue
        os.environ[var] = '1'

    with suppress(Exception):
        import threadpoolctl

        threadpoolctl.threadpool_limits(limits=1)


@contextmanager
def _pin_spawn_env():
    """Pin single-thread env vars across concurrent pool spawns and restore cleanly."""

    global _ENV_PIN_COUNT, _ENV_SAVED
    with _ENV_LOCK:
        if _ENV_PIN_COUNT == 0:
            _ENV_SAVED = {var: os.environ.get(var) for var in _THREAD_ENV_VARS}
            for var in _THREAD_ENV_VARS:
                os.environ[var] = '1'
        _ENV_PIN_COUNT += 1
    try:
        yield
    finally:
        with _ENV_LOCK:
            _ENV_PIN_COUNT -= 1
            if _ENV_PIN_COUNT == 0 and _ENV_SAVED is not None:
                for var, prev in _ENV_SAVED.items():
                    if prev is None:
                        os.environ.pop(var, None)
                    else:
                        os.environ[var] = prev
                _ENV_SAVED = None


def _init_worker(blob_path, use_dill, nonfinite_loglike, xspec_state=None):
    """Initialise per-worker state once without letting Pool respawn forever on error."""

    global _WORKER_INFER, _WORKER_NONFINITE, _WORKER_INIT_ERROR
    _WORKER_INIT_ERROR = None
    _WORKER_INFER = None
    _WORKER_NONFINITE = float(nonfinite_loglike)

    _pin_worker_threads()
    _ignore_blas_warnings()

    try:
        with open(blob_path, 'rb') as f:
            _WORKER_INFER = _deserialize_infer(f.read(), use_dill)
        apply_xspec_state(xspec_state)
        _pin_worker_threads()
    except Exception as e:
        _WORKER_INIT_ERROR = (type(e).__name__, str(e))


def _get_worker_state():
    """Return active worker state, preferring thread-local bindings."""

    if getattr(_THREAD_STATE, 'active', False):
        return _THREAD_STATE.infer, _THREAD_STATE.nonfinite, _THREAD_STATE.init_error
    return _WORKER_INFER, _WORKER_NONFINITE, _WORKER_INIT_ERROR


def _ensure_worker_ready():
    """Return ``(infer, nonfinite)`` or raise cleanly if worker initialisation failed."""

    infer, nonfinite, init_error = _get_worker_state()
    if init_error is not None:
        exc_name, exc_msg = init_error
        raise RuntimeError(f'Worker initialisation failed ({exc_name}): {exc_msg}')
    if infer is None:
        raise RuntimeError('Worker Infer instance is not initialised.')
    return infer, nonfinite


@contextmanager
def bind_worker_infer(infer, nonfinite_loglike=-np.inf):
    """Temporarily bind ``infer`` in thread-local worker state for the caller thread.

    Enables top-level picklable callbacks (e.g. ``dynesty`` checkpointing) in
    ``n_workers=1`` runs while keeping concurrent threads completely isolated.
    """

    prev_active = getattr(_THREAD_STATE, 'active', False)
    prev_infer = getattr(_THREAD_STATE, 'infer', None)
    prev_nonfinite = getattr(_THREAD_STATE, 'nonfinite', -np.inf)
    prev_init_error = getattr(_THREAD_STATE, 'init_error', None)
    _THREAD_STATE.active = True
    _THREAD_STATE.infer = infer
    _THREAD_STATE.nonfinite = float(nonfinite_loglike)
    _THREAD_STATE.init_error = None
    try:
        yield
    finally:
        _THREAD_STATE.active = prev_active
        _THREAD_STATE.infer = prev_infer
        _THREAD_STATE.nonfinite = prev_nonfinite
        _THREAD_STATE.init_error = prev_init_error


def _probe_worker(args):
    """Verify worker initialisation and evaluate probe points for consistency check."""

    probe_thetas, probe_u, probe_mode = args
    infer, nonfinite, init_error = _get_worker_state()
    if init_error is not None:
        return ('init_error', init_error)
    if infer is None:
        return ('init_error', ('RuntimeError', 'Worker Infer instance is not initialised.'))

    try:
        if probe_mode == 'logprob':
            values = [safe_loglike_value(infer.calc_logprob(th)) for th in probe_thetas]
        else:
            values = [safe_loglike_value(infer.calc_loglike(th), nonfinite) for th in probe_thetas]
        points = [np.array(infer.prior_transform(u), dtype=float, copy=True) for u in probe_u]
        return ('ok', (values, points))
    except Exception as e:
        return ('eval_error', (type(e).__name__, str(e)))


def worker_prior_transform(u):
    """Top-level worker callable for ``prior_transform``."""

    infer, _ = _ensure_worker_ready()
    return np.array(infer.prior_transform(np.array(u, copy=True)), dtype=float, copy=True)


def worker_loglike(theta):
    """Top-level worker callable for scalar ``calc_loglike``."""

    infer, nonfinite = _ensure_worker_ready()
    return safe_loglike_value(infer.calc_loglike(theta), nonfinite)


def worker_loglike_batch(thetas):
    """Top-level worker callable evaluating a ``(M, D)`` batch of log-likelihoods."""

    infer, nonfinite = _ensure_worker_ready()
    return eval_loglike_serial_batch(infer, thetas, nonfinite)


def worker_logprob(theta):
    """Top-level worker callable for scalar ``calc_logprob`` (used by emcee)."""

    infer, _ = _ensure_worker_ready()
    return safe_loglike_value(infer.calc_logprob(theta))


def worker_posterior_eval_batch(thetas):
    """Top-level worker callable for ``(pointwise_loglike, logprior)`` on a batch."""

    infer, _ = _ensure_worker_ready()
    return eval_posterior_terms(infer, thetas)


def get_mp_context(start_method=None):
    """Return the multiprocessing context for worker pools, ``spawn`` by default.

    ``spawn`` is thread-safe on every platform and keeps ``Pool.map`` round trips
    short. ``forkserver``, the earlier Linux default, showed tail latencies of
    several milliseconds per ``Pool.map`` on Linux, which made fast likelihoods
    slower with workers than without; pass ``start_method`` to choose another.
    """

    return mp.get_context(start_method or 'spawn')


def _build_probe_inputs(infer, probe_mode, nonfinite_loglike):
    """Build deterministic probe points and evaluate reference values in the parent."""

    ndim = getattr(infer, 'free_nparams', 0)
    if ndim <= 0:
        return [], [], [], []

    probe_u = []
    probe_thetas = []
    has_free = hasattr(infer, 'free_par') and hasattr(infer, 'at_par')
    saved_vals = [pr.val for pr in infer.free_par.values()] if has_free else None

    try:
        if probe_mode != 'logprob' and hasattr(infer, 'prior_transform'):
            probe_u = [np.full(ndim, 0.37, dtype=float), np.full(ndim, 0.63, dtype=float)]
            ref_points = [
                np.array(infer.prior_transform(u.copy()), dtype=float, copy=True) for u in probe_u
            ]
            probe_thetas.extend(ref_points)
        else:
            ref_points = []

        if saved_vals is not None and len(saved_vals) == ndim:
            probe_thetas.append(np.asarray(saved_vals, dtype=float))

        if probe_mode == 'logprob':
            ref_values = [safe_loglike_value(infer.calc_logprob(th)) for th in probe_thetas]
        else:
            ref_values = [
                safe_loglike_value(infer.calc_loglike(th), nonfinite_loglike) for th in probe_thetas
            ]
    finally:
        if saved_vals is not None:
            infer.at_par(saved_vals)

    return probe_thetas, probe_u, ref_values, ref_points


def _is_value_close(ref_val, worker_val):
    """Return True when two scalar log-likelihood/log-prob values agree."""

    if ref_val == worker_val:
        return True
    if np.isfinite(ref_val) and np.isfinite(worker_val):
        return bool(np.isclose(ref_val, worker_val, rtol=1e-11, atol=1e-7))
    return False


class InferPool:
    """Context-managed worker pool holding a one-time serialised ``BayesInfer``.

    Exposes ``.pool`` for samplers accepting a standard ``multiprocessing.Pool``
    (e.g. ``dynesty``, ``emcee``, and Nautilus's neural-network trainer pool) as
    well as ``.eval_loglike_batch`` for vectorised ``(N, D) -> (N,)`` callers.
    """

    def __init__(
        self,
        infer,
        n_workers,
        nonfinite_loglike=-np.inf,
        start_method=None,
        probe_mode='loglike',
        startup_timeout=120.0,
    ):
        """Store the pool options; workers start on ``__enter__``.

        Args:
            infer: ``BayesInfer`` serialised once and shared with every worker.
            n_workers: Number of worker processes (positive integer).
            nonfinite_loglike: Value that replaces a non-finite log-likelihood.
            start_method: Optional multiprocessing start method; ``None``
                uses the ``spawn`` default of :func:`get_mp_context`.
            probe_mode: ``'loglike'`` or ``'logprob'``, the quantity workers
                are checked against the parent on startup.
            startup_timeout: Seconds to wait for every worker to start (s).
        """

        self.infer = infer
        self.n_workers = validate_n_workers(n_workers)
        self.nonfinite_loglike = float(nonfinite_loglike)
        self.start_method = start_method
        self.probe_mode = probe_mode
        self.startup_timeout = float(startup_timeout)
        self.pool = None
        self._bind_ctx = None
        self._blob_path = None

    def _verify_workers(self):
        """Confirm workers initialised cleanly and agree with parent evaluations."""

        probe_thetas, probe_u, ref_values, ref_points = _build_probe_inputs(
            self.infer, self.probe_mode, self.nonfinite_loglike
        )
        payload = (probe_thetas, probe_u, self.probe_mode)
        workers = list(getattr(self.pool, '_pool', ()))
        async_res = self.pool.map_async(_probe_worker, [payload] * self.n_workers)
        deadline = time.monotonic() + self.startup_timeout
        while not async_res.ready():
            exit_codes = [proc.exitcode for proc in workers if proc.exitcode is not None]
            if exit_codes:
                raise RuntimeError(
                    f'Worker process exited during startup (exit code {exit_codes[0]}). '
                    'Scripts using n_workers > 1 must run the fit under '
                    "``if __name__ == '__main__':``; otherwise run with n_workers=1."
                )
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f'Timed out after {self.startup_timeout:g}s waiting for worker pool startup.'
                )
            async_res.wait(0.2)
        outcomes = async_res.get()

        for status, detail in outcomes:
            if status == 'init_error':
                exc_name, exc_msg = detail
                raise RuntimeError(
                    f'Failed to initialise multiprocessing worker ({exc_name}): {exc_msg}'
                )
            if status == 'eval_error':
                exc_name, exc_msg = detail
                raise RuntimeError(
                    f'Worker startup likelihood probe failed ({exc_name}): {exc_msg}'
                )

        for _, (worker_values, worker_points) in outcomes:
            for ref_pt, worker_pt in zip(ref_points, worker_points, strict=True):
                if not np.allclose(ref_pt, worker_pt, rtol=1e-7, atol=1e-7, equal_nan=True):
                    raise RuntimeError(
                        'Worker prior_transform output disagrees with the parent process '
                        '(likely due to uncaptured mutable global state). Pass state via '
                        'closure arguments or run with n_workers=1.'
                    )
            for ref_val, worker_val in zip(ref_values, worker_values, strict=True):
                if not _is_value_close(ref_val, worker_val):
                    raise RuntimeError(
                        f'Worker {self.probe_mode} ({worker_val}) disagrees with the parent process '
                        f'({ref_val}), likely due to mutable global state not captured across '
                        'processes. Pass runtime state explicitly or run with n_workers=1.'
                    )

    def _remove_blob(self):
        """Delete the serialised-infer file handed to workers, if any."""

        if self._blob_path is not None:
            with suppress(FileNotFoundError):
                os.remove(self._blob_path)
            self._blob_path = None

    def __enter__(self):
        """Start the worker pool, verify worker parity, and return ``self``."""

        if getattr(mp.current_process(), '_inheriting', False):
            raise RuntimeError(
                'InferPool was started while a worker process re-imported the main script. '
                'Scripts using n_workers > 1 must run the fit under '
                "``if __name__ == '__main__':``; otherwise run with n_workers=1."
            )

        blob, use_dill = _serialize_infer(self.infer)
        xspec_state = capture_xspec_state()
        self._bind_ctx = bind_worker_infer(self.infer, self.nonfinite_loglike)
        self._bind_ctx.__enter__()

        try:
            fd, self._blob_path = tempfile.mkstemp(prefix='bayspec_infer_', suffix='.pkl')
            with os.fdopen(fd, 'wb') as f:
                f.write(blob)
            ctx = get_mp_context(self.start_method)
            pin_ctx = _pin_spawn_env() if ctx.get_start_method() == 'spawn' else nullcontext()
            with pin_ctx:
                self.pool = ctx.Pool(
                    self.n_workers,
                    initializer=_init_worker,
                    initargs=(self._blob_path, use_dill, self.nonfinite_loglike, xspec_state),
                )
            self._verify_workers()
        except BaseException:
            if self.pool is not None:
                self.pool.terminate()
                self.pool.join()
                self.pool = None
            self._remove_blob()
            self._bind_ctx.__exit__(*sys.exc_info())
            self._bind_ctx = None
            raise

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Shut down the worker pool and restore parent-process bindings."""

        if self.pool is not None:
            if exc_type is not None:
                self.pool.terminate()
            else:
                self.pool.close()
            self.pool.join()
            self.pool = None
        self._remove_blob()
        if self._bind_ctx is not None:
            self._bind_ctx.__exit__(exc_type, exc_val, exc_tb)
            self._bind_ctx = None
        return False

    def eval_loglike_batch(self, thetas):
        """Evaluate a 1D ``(D,)`` or 2D ``(N, D)`` batch across the worker pool."""

        arr = np.asarray(thetas, dtype=float)
        if arr.ndim == 1:
            return safe_loglike_value(self.infer.calc_loglike(arr), self.nonfinite_loglike)
        n = arr.shape[0]
        if n == 0:
            return np.empty(0, dtype=float)
        if n == 1:
            return np.array(
                [safe_loglike_value(self.infer.calc_loglike(arr[0]), self.nonfinite_loglike)],
                dtype=float,
            )
        n_chunks = min(self.n_workers, n)
        chunks = [chunk for chunk in np.array_split(arr, n_chunks) if len(chunk) > 0]
        parts = self.pool.map(worker_loglike_batch, chunks)
        return np.concatenate(parts)

    def eval_posterior_sample(self, param_sample):
        """Evaluate ``(pointwise_loglike_sample, logprior_sample)`` across the worker pool."""

        arr = np.asarray(param_sample, dtype=float)
        if arr.ndim != 2 or len(arr) == 0:
            raise ValueError(f'param_sample must be a non-empty 2D array, got shape {arr.shape}')
        n = len(arr)
        n_chunks = n if n < self.n_workers else min(n, self.n_workers * 4)
        chunks = [chunk for chunk in np.array_split(arr, n_chunks) if len(chunk) > 0]
        return stack_posterior_terms(self.pool.map(worker_posterior_eval_batch, chunks))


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
        local_payload = ('ok', eval_posterior_terms(infer, local_chunk))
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

    return stack_posterior_terms([detail for _, detail in gathered])


def can_precompute_posterior(infer):
    """Return True when ``infer`` has full state to evaluate posterior draws."""

    if not hasattr(infer, '_free_par'):
        return False
    return getattr(infer, '_loglike_func', None) is not None or (
        hasattr(infer, 'Pair') and len(infer.Pair) > 0
    )


@contextmanager
def attach_precomputed_posterior_eval(infer, precomputed):
    """Temporarily attach precomputed posterior evaluations for ``Posterior(infer)``.

    Cleared unconditionally on exit so stale caches can never linger on ``infer``
    even if ``Posterior`` is monkeypatched or raises partway through.
    """

    if precomputed is not None:
        infer._precomputed_posterior_eval = precomputed
    try:
        yield
    finally:
        infer.__dict__.pop('_precomputed_posterior_eval', None)


def precompute_posterior(infer, sample, infer_pool=None, comm=None, rank=0, size=1):
    """Evaluate the posterior terms of ``sample`` on an open pool or MPI world.

    Args:
        infer: Sampled inference object.
        sample: Equal-weight posterior draws of shape ``(N, D)``.
        infer_pool: Open :class:`InferPool`, or ``None``.
        comm: MPI communicator, or ``None``.
        rank: MPI rank of this process.
        size: MPI world size.

    Returns:
        ``(sample, pointwise_loglike, logprior)`` for :func:`publish_posterior`,
        or ``None`` without a pool or multi-rank ``comm``, for an empty
        ``sample``, or when ``infer`` cannot evaluate posterior draws.
    """

    if len(sample) == 0 or not can_precompute_posterior(infer):
        return None
    if infer_pool is not None:
        pw_loglike, logprior = infer_pool.eval_posterior_sample(sample)
    elif comm is not None and size > 1:
        pw_loglike, logprior = eval_posterior_sample_mpi(infer, sample, comm, rank, size)
    else:
        return None

    return sample, pw_loglike, logprior


def publish_posterior(infer, precomputed):
    """Return ``Posterior(infer)``, reusing ``precomputed`` terms when given."""

    from ..analyzer import Posterior

    with attach_precomputed_posterior_eval(infer, precomputed):
        return Posterior(infer)


def resample_equal_weighted(samples, log_weights, rng=None, n_draws=None):
    """Draw equal-weighted posterior samples via low-variance systematic resampling.

    By default draws ``round(ESS)`` samples (capped at ``len(samples)``) so
    that downstream :class:`~bayspec.infer.analyzer.Posterior` evaluations
    avoid excessive row duplication while keeping sample count near Kish's
    effective sample size (note: high-weight draws can still repeat).

    Args:
        samples: Weighted parameter draws of shape ``(M, D)``.
        log_weights: Unnormalised log importance weights of shape ``(M,)``;
            ``-inf`` represents zero weight, while ``NaN`` and ``+inf`` are
            rejected as invalid.
        rng: Optional NumPy random generator for reproducible draws.
        n_draws: Optional explicit number of draws; defaults to ``round(ESS)``.

    Returns:
        Tuple ``(posterior_sample, ess)`` where ``posterior_sample`` has shape
        ``(n_draws, D)`` and ``ess`` is Kish's effective sample size.
    """

    points = np.asarray(samples, dtype=float)
    log_weights = np.asarray(log_weights, dtype=float)
    if points.ndim != 2 or len(points) == 0:
        raise ValueError(f'samples must be a non-empty 2D array, got shape {points.shape}')
    if log_weights.shape != (len(points),):
        raise ValueError(
            f'log_weights shape {log_weights.shape} does not match samples {points.shape}'
        )

    if np.any(np.isnan(log_weights)) or np.any(np.isposinf(log_weights)):
        raise ValueError('log_weights contains NaN or +inf, expected finite values or -inf')

    finite = np.isfinite(log_weights)
    if not np.any(finite):
        raise RuntimeError('sampler produced no finite posterior weights')

    points = points[finite]
    log_weights = log_weights[finite]

    # a huge spread overflows the difference to -inf, whose weight is exactly 0
    with np.errstate(over='ignore'):
        weights = np.exp(log_weights - np.max(log_weights))
    weights /= np.sum(weights)

    ess = float(1.0 / np.sum(weights * weights))
    n_draws = max(1, min(len(points), round(ess))) if n_draws is None else max(1, int(n_draws))

    rng = np.random.default_rng() if rng is None else rng
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    positions = (rng.random() + np.arange(n_draws, dtype=float)) / n_draws
    indices = np.searchsorted(cdf, positions, side='right')
    indices = np.clip(indices, 0, len(points) - 1)
    return points[indices].copy(), ess
