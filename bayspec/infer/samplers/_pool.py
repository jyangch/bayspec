"""Shared multiprocessing pool, batch evaluation, and resampling utilities.

Provides a cross-platform worker pool (``forkserver`` on Linux to stay safe
with Numba/OpenBLAS/CUDA while minimising startup latency; ``spawn`` on
macOS/Windows), one-time ``Infer`` serialisation via ``dill`` (with
``recurse=True`` to capture runtime globals by value, plus stdlib ``pickle``
fallback), runtime BLAS/OpenMP/Numba single-thread pinning, startup
parent-vs-worker likelihood equivalence verification, targeted Apple
Accelerate BLAS warning suppression, and low-variance systematic equal-weight
posterior resampling.
"""

from contextlib import contextmanager, nullcontext
import multiprocessing as mp
import os
import pickle
import sys
import warnings

import numpy as np

_WORKER_INFER = None
_WORKER_NONFINITE = -np.inf
_WORKER_INIT_ERROR = None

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

    if isinstance(n_workers, bool) or not isinstance(n_workers, (int, np.integer)):
        raise ValueError(f'n_workers must be a positive integer, got {n_workers!r}')
    n_workers = int(n_workers)
    if n_workers < 1:
        raise ValueError(f'n_workers must be >= 1, got {n_workers}')
    return n_workers


def safe_loglike_value(loglike, nonfinite=-np.inf):
    """Convert ``loglike`` to float and map non-finite values to ``nonfinite``."""

    val = float(loglike)
    if not np.isfinite(val):
        return float(nonfinite)
    return val


def safe_logprob_value(logprob):
    """Convert ``logprob`` to float and map non-finite values to ``-inf``."""

    val = float(logprob)
    if not np.isfinite(val):
        return -np.inf
    return val


@contextmanager
def suppress_blas_warnings():
    """Suppress spurious Apple Accelerate matmul warnings from sklearn/scipy."""

    with warnings.catch_warnings():
        for mod in (r'sklearn(\.|$)', r'scipy(\.|$)'):
            warnings.filterwarnings(
                'ignore',
                message=r'^(divide by zero|overflow|invalid value) encountered in matmul$',
                category=RuntimeWarning,
                module=mod,
            )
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
    """Enforce single-threaded BLAS/OpenMP/Numba execution inside workers."""

    for var in _THREAD_ENV_VARS:
        os.environ[var] = '1'

    try:
        import threadpoolctl

        threadpoolctl.threadpool_limits(limits=1)
    except Exception:
        pass

    if 'numba' in sys.modules:
        try:
            import numba

            numba.set_num_threads(1)
        except Exception:
            pass


def _init_worker(blob, use_dill, nonfinite_loglike):
    """Initialise per-worker state once without letting Pool respawn forever on error."""

    global _WORKER_INFER, _WORKER_NONFINITE, _WORKER_INIT_ERROR
    _WORKER_INIT_ERROR = None
    _WORKER_INFER = None
    _WORKER_NONFINITE = float(nonfinite_loglike)

    _pin_worker_threads()
    for mod in (r'sklearn(\.|$)', r'scipy(\.|$)'):
        warnings.filterwarnings(
            'ignore',
            message=r'^(divide by zero|overflow|invalid value) encountered in matmul$',
            category=RuntimeWarning,
            module=mod,
        )

    try:
        _WORKER_INFER = _deserialize_infer(blob, use_dill)
        # Re-apply thread limits in case deserialisation imported numba/OpenMP libs.
        _pin_worker_threads()
    except Exception as e:
        _WORKER_INIT_ERROR = (type(e).__name__, str(e))


def _ensure_worker_ready():
    """Raise cleanly inside a worker task if worker initialisation failed."""

    if _WORKER_INIT_ERROR is not None:
        exc_name, exc_msg = _WORKER_INIT_ERROR
        raise RuntimeError(f'Worker initialisation failed ({exc_name}): {exc_msg}')
    if _WORKER_INFER is None:
        raise RuntimeError('Worker Infer instance is not initialised.')


def _worker_probe(args):
    """Verify worker initialisation and evaluate probe points for consistency check."""

    probe_thetas, probe_u, probe_mode = args
    if _WORKER_INIT_ERROR is not None:
        return ('init_error', _WORKER_INIT_ERROR)
    if _WORKER_INFER is None:
        return ('init_error', ('RuntimeError', 'Worker Infer instance is not initialised.'))

    try:
        if probe_mode == 'logprob':
            values = [safe_logprob_value(_WORKER_INFER.calc_logprob(th)) for th in probe_thetas]
        else:
            values = [
                safe_loglike_value(_WORKER_INFER.calc_loglike(th), _WORKER_NONFINITE)
                for th in probe_thetas
            ]
        points = [np.asarray(_WORKER_INFER.prior_transform(u), dtype=float) for u in probe_u]
        return ('ok', (values, points))
    except Exception as e:
        return ('eval_error', (type(e).__name__, str(e)))


def worker_prior_transform(u):
    """Top-level worker callable for ``prior_transform``."""

    _ensure_worker_ready()
    return _WORKER_INFER.prior_transform(u)


def worker_loglike(theta):
    """Top-level worker callable for scalar ``calc_loglike``."""

    _ensure_worker_ready()
    return safe_loglike_value(_WORKER_INFER.calc_loglike(theta), _WORKER_NONFINITE)


def worker_loglike_batch(thetas):
    """Top-level worker callable evaluating a ``(M, D)`` batch of log-likelihoods."""

    _ensure_worker_ready()
    arr = np.asarray(thetas, dtype=float)
    out = np.empty(len(arr), dtype=float)
    for i, row in enumerate(arr):
        out[i] = safe_loglike_value(_WORKER_INFER.calc_loglike(row), _WORKER_NONFINITE)
    return out


def worker_logprob(theta):
    """Top-level worker callable for scalar ``calc_logprob`` (used by emcee)."""

    _ensure_worker_ready()
    return safe_logprob_value(_WORKER_INFER.calc_logprob(theta))


def worker_posterior_eval_batch(thetas):
    """Top-level worker callable for ``(pointwise_loglike, logprior)`` on a batch."""

    _ensure_worker_ready()
    arr = np.asarray(thetas, dtype=float)
    if len(arr) == 0:
        return None, np.empty(0, dtype=float)
    pw_loglike = np.vstack(
        [np.array(_WORKER_INFER.calc_pointwise_loglike(row), dtype=float, copy=True) for row in arr]
    )
    logprior = np.asarray([_WORKER_INFER.calc_logprior(row) for row in arr], dtype=float)
    return pw_loglike, logprior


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
        infer._precomputed_sample_eval = precomputed
    try:
        yield
    finally:
        infer.__dict__.pop('_precomputed_sample_eval', None)


@contextmanager
def bind_worker_infer(infer, nonfinite_loglike=-np.inf):
    """Temporarily bind ``_WORKER_INFER`` in the current process.

    Enables top-level picklable callbacks (e.g. ``dynesty`` checkpointing)
    even in single-process ``n_workers=1`` runs.
    """

    global _WORKER_INFER, _WORKER_NONFINITE, _WORKER_INIT_ERROR
    prev_infer = _WORKER_INFER
    prev_nonfinite = _WORKER_NONFINITE
    prev_init_error = _WORKER_INIT_ERROR
    _WORKER_INFER = infer
    _WORKER_NONFINITE = float(nonfinite_loglike)
    _WORKER_INIT_ERROR = None
    try:
        yield
    finally:
        _WORKER_INFER = prev_infer
        _WORKER_NONFINITE = prev_nonfinite
        _WORKER_INIT_ERROR = prev_init_error


def get_mp_context(start_method=None):
    """Pick a thread-safe multiprocessing context for the current platform."""

    if start_method is not None:
        return mp.get_context(start_method)
    if sys.platform.startswith('linux') and 'forkserver' in mp.get_all_start_methods():
        return mp.get_context('forkserver')
    return mp.get_context('spawn')


def _build_probe_inputs(infer, probe_mode, nonfinite_loglike):
    """Build deterministic probe points and evaluate reference values in the parent."""

    ndim = getattr(infer, 'free_nparams', 0)
    if ndim <= 0:
        return [], [], [], []

    probe_u = []
    probe_thetas = []
    temp_ctx = infer._temp_state() if hasattr(infer, '_temp_state') else nullcontext()

    with temp_ctx:
        if probe_mode != 'logprob' and hasattr(infer, 'prior_transform'):
            probe_u = [np.full(ndim, 0.37, dtype=float), np.full(ndim, 0.63, dtype=float)]
            ref_points = [np.asarray(infer.prior_transform(u), dtype=float) for u in probe_u]
            probe_thetas.extend(ref_points)
        else:
            ref_points = []

        free_pvalues = getattr(infer, 'free_pvalues', None)
        if free_pvalues is not None and len(free_pvalues) == ndim:
            probe_thetas.append(np.asarray(free_pvalues, dtype=float))

        if probe_mode == 'logprob':
            ref_values = [safe_logprob_value(infer.calc_logprob(th)) for th in probe_thetas]
        else:
            ref_values = [
                safe_loglike_value(infer.calc_loglike(th), nonfinite_loglike) for th in probe_thetas
            ]

    return probe_thetas, probe_u, ref_values, ref_points


def _values_match(ref_val, worker_val):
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
        self.infer = infer
        self.n_workers = validate_n_workers(n_workers)
        self.nonfinite_loglike = float(nonfinite_loglike)
        self.start_method = start_method
        self.probe_mode = probe_mode
        self.startup_timeout = float(startup_timeout)
        self.pool = None
        self._prev_infer = None
        self._prev_nonfinite = -np.inf
        self._prev_init_error = None

    def _restore_parent_binding(self):
        global _WORKER_INFER, _WORKER_NONFINITE, _WORKER_INIT_ERROR
        _WORKER_INFER = self._prev_infer
        _WORKER_NONFINITE = self._prev_nonfinite
        _WORKER_INIT_ERROR = self._prev_init_error

    def _verify_workers(self):
        """Confirm workers initialised cleanly and agree with parent evaluations."""

        probe_thetas, probe_u, ref_values, ref_points = _build_probe_inputs(
            self.infer, self.probe_mode, self.nonfinite_loglike
        )
        payload = (probe_thetas, probe_u, self.probe_mode)
        async_res = self.pool.map_async(_worker_probe, [payload] * self.n_workers)
        try:
            outcomes = async_res.get(timeout=self.startup_timeout)
        except mp.TimeoutError as e:
            raise RuntimeError(
                f'Timed out after {self.startup_timeout:g}s waiting for worker pool startup.'
            ) from e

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
                if not _values_match(ref_val, worker_val):
                    raise RuntimeError(
                        f'Worker {self.probe_mode} ({worker_val}) disagrees with the parent process '
                        f'({ref_val}), likely due to mutable global state not captured across '
                        'processes. Pass runtime state explicitly or run with n_workers=1.'
                    )

    def __enter__(self):
        global _WORKER_INFER, _WORKER_NONFINITE, _WORKER_INIT_ERROR
        blob, use_dill = _serialize_infer(self.infer)
        self._prev_infer = _WORKER_INFER
        self._prev_nonfinite = _WORKER_NONFINITE
        self._prev_init_error = _WORKER_INIT_ERROR
        _WORKER_INFER = self.infer
        _WORKER_NONFINITE = self.nonfinite_loglike
        _WORKER_INIT_ERROR = None

        saved_env = {var: os.environ.get(var) for var in _THREAD_ENV_VARS}
        try:
            # Pin thread env vars BEFORE launching workers so spawned OpenBLAS/OpenMP
            # runtimes initialise single-threaded before numpy is imported.
            for var in _THREAD_ENV_VARS:
                os.environ[var] = '1'
            ctx = get_mp_context(self.start_method)
            self.pool = ctx.Pool(
                self.n_workers,
                initializer=_init_worker,
                initargs=(blob, use_dill, self.nonfinite_loglike),
            )
            self._verify_workers()
        except BaseException:
            if self.pool is not None:
                self.pool.terminate()
                self.pool.join()
                self.pool = None
            self._restore_parent_binding()
            raise
        finally:
            for var, prev in saved_env.items():
                if prev is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = prev

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.pool is not None:
            if exc_type is not None:
                self.pool.terminate()
            else:
                self.pool.close()
            self.pool.join()
            self.pool = None
        self._restore_parent_binding()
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
        parts = self.pool.map(worker_posterior_eval_batch, chunks)
        pw_loglike = np.vstack([p[0] for p in parts if p[0] is not None])
        logprior = np.concatenate([p[1] for p in parts])
        return pw_loglike, logprior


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
        raise ValueError('log_weights contains invalid NaN or +inf values.')

    finite = np.isfinite(log_weights)
    if not np.any(finite):
        raise RuntimeError('Sampler produced no finite posterior weights.')

    points = points[finite]
    log_weights = log_weights[finite]

    max_log_weight = float(np.max(log_weights))
    # Avoid float64 overflow in (log_weights - max_log_weight) when values span >1e308:
    # if log_weights < 0 < max_log_weight and either magnitude exceeds 750, exp(...) == 0.
    safe_sub = ~(
        (log_weights < 0.0)
        & (max_log_weight > 0.0)
        & ((max_log_weight > 750.0) | (log_weights < -750.0))
    )
    weights = np.zeros_like(log_weights, dtype=float)
    if np.any(safe_sub):
        diff = log_weights[safe_sub] - max_log_weight
        weights[safe_sub] = np.where(diff >= -750.0, np.exp(np.maximum(diff, -750.0)), 0.0)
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
