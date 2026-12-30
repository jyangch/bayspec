"""Tests for InferPool worker execution, buffer isolation, local absorption pools, and MPI guards."""

import builtins
from concurrent.futures import ThreadPoolExecutor
import copy
import multiprocessing as mp
import os
import pickle
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from _test_support import example_path, subprocess_env
from bayspec import BayesInfer, Data, DataUnit
from bayspec.infer import analyzer as analyzer_module
from bayspec.infer.samplers import (
    _mpi,
    _pool,
    multinest as multinest_mod,
    ultranest as ultranest_mod,
)
from bayspec.model.local import cpl, phabs, pl, tbabs, tinvabs, wabs


def _make_real_cpl_infer():
    me = DataUnit(
        src=example_path('quickstart', 'me.src'),
        bkg=example_path('quickstart', 'me.bkg'),
        rsp=example_path('quickstart', 'me.rsp'),
        notc=[8, 900],
        stat='pgstat',
        grpg={'min_evt': 20},
    )

    return BayesInfer([(Data([('me', me)]), cpl())])


def _make_stub_infer(ndim=2):
    infer = object.__new__(BayesInfer)
    infer._free_nparams = ndim
    infer._free_par = {i + 1: SimpleNamespace(val=0.0) for i in range(ndim)}
    infer._rebuild_free_caches = lambda: None
    infer.prior_transform = lambda u: 4.0 * np.asarray(u, dtype=float) - 2.0
    infer.calc_loglike = lambda th: -0.5 * float(np.sum(np.asarray(th, dtype=float) ** 2))
    infer.calc_logprob = infer.calc_loglike

    return infer


class _BrokenUnpickleInfer:
    """Pickles in the parent, fails during worker deserialization."""

    free_nparams = 2
    free_pvalues = (0.0, 0.0)

    def __getstate__(self):
        return {'ok': True}

    def __setstate__(self, state):
        raise RuntimeError('worker cannot restore transient resource')

    def prior_transform(self, u):
        return np.asarray(u, dtype=float)

    def calc_loglike(self, theta):
        return -0.5 * float(np.sum(np.asarray(theta, dtype=float) ** 2))


class _DriftingWorkerInfer:
    """Deliberately computes a shifted likelihood after deserialization."""

    free_nparams = 2
    free_pvalues = (0.0, 0.0)

    def __init__(self, shift=0.0):
        self.shift = shift

    def __getstate__(self):
        return {'shift': self.shift}

    def __setstate__(self, state):
        self.shift = state['shift'] + 50.0

    def prior_transform(self, u):
        return 2.0 * np.asarray(u, dtype=float) - 1.0

    def calc_loglike(self, theta):
        return self.shift - 0.5 * float(np.sum(np.asarray(theta, dtype=float) ** 2))


class _ReusingBufferLogLike:
    """Callable loglike_func that writes into and returns the same NumPy buffer each call."""

    def __init__(self, npoint):
        self.buf = np.empty(npoint, dtype=float)

    def __call__(self, infer, theta):
        th = np.asarray(theta, dtype=float)
        idx = np.arange(len(self.buf), dtype=float)
        self.buf[:] = -0.02 * ((th[0] + 1.0) ** 2 + (th[1] - 2.0) ** 2 + th[2] ** 2) - (
            1e-4 * idx * (th[0] - 0.5 * th[2])
        )

        return self.buf


def _worker_thread_report(_):
    """Inspect runtime BLAS and OpenMP thread counts inside a worker process."""

    import threadpoolctl

    info = [(d['internal_api'], d['num_threads']) for d in threadpoolctl.threadpool_info()]
    env = {
        'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS'),
        'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
    }

    return env, info


class FakeComm:
    """Minimal MPI communicator stub for rank-0, broadcast, and barrier tests."""

    def __init__(self, rank, size, gathered=None, bcast_seq=None):
        self._rank = rank
        self._size = size
        self._gathered = gathered
        self._bcast_iter = iter(bcast_seq) if bcast_seq is not None else None
        self.barriers = 0
        self.aborted = []

    def Get_rank(self):
        return self._rank

    def Get_size(self):
        return self._size

    def Barrier(self):
        self.barriers += 1

    def Abort(self, code=1):
        self.aborted.append(code)

    def bcast(self, value, root=0):
        if self._bcast_iter is not None:
            return next(self._bcast_iter)

        return value

    def allgather(self, value):
        if self._gathered is not None:
            return list(self._gathered)

        return [value] * self._size


def test_validate_n_workers_accepts_positive_ints_and_rejects_invalid():
    assert _pool.validate_n_workers(1) == 1
    assert _pool.validate_n_workers(np.int64(4)) == 4
    for bad in (0, -2, True, False, 1.5, '2'):
        with pytest.raises(ValueError, match='n_workers'):
            _pool.validate_n_workers(bad)


def test_safe_loglike_value_maps_nonfinite():
    assert _pool.safe_loglike_value(-12.5) == -12.5
    assert _pool.safe_loglike_value(np.nan) == -np.inf
    assert _pool.safe_loglike_value(np.inf) == -np.inf
    assert _pool.safe_loglike_value(-np.inf, nonfinite=-1e100) == -1e100


def test_resample_equal_weighted_preserves_mean_and_sizes_to_ess():
    rng = np.random.default_rng(123)
    samples = rng.normal(loc=[1.0, -2.0], scale=[0.5, 0.25], size=(5000, 2))
    # strongly peaked importance weights on a Gaussian target centered at (1.5, -1.8)
    log_w = -0.5 * (((samples[:, 0] - 1.5) / 0.2) ** 2 + ((samples[:, 1] + 1.8) / 0.15) ** 2)
    log_w[:100] = -np.inf

    eq1, ess = _pool.resample_equal_weighted(samples, log_w, rng=np.random.default_rng(7))
    eq2, ess2 = _pool.resample_equal_weighted(samples, log_w, rng=np.random.default_rng(7))

    np.testing.assert_array_equal(eq1, eq2)
    assert ess == pytest.approx(ess2)
    assert eq1.shape == (round(ess), 2)
    assert eq1.shape[0] < len(samples)
    finite = np.isfinite(log_w)
    w = np.exp(log_w[finite] - np.max(log_w[finite]))
    w /= np.sum(w)
    target_mean = np.sum(samples[finite] * w[:, None], axis=0)
    np.testing.assert_allclose(np.mean(eq1, axis=0), target_mean, atol=0.05)


def test_resample_equal_weighted_rejects_invalid_and_handles_extreme_scales():
    pts = np.arange(8, dtype=float).reshape(4, 2)
    with pytest.raises(RuntimeError, match='no finite posterior weights'):
        _pool.resample_equal_weighted(pts, np.full(4, -np.inf))
    with pytest.raises(ValueError, match='NaN or \\+inf'):
        _pool.resample_equal_weighted(pts, np.array([-np.inf, np.inf, 0.0, 1.0]))
    with pytest.raises(ValueError, match='NaN or \\+inf'):
        _pool.resample_equal_weighted(pts, np.array([np.nan, 0.0, 1.0, 2.0]))

    # must not emit overflow RuntimeWarning on [-1e308, +1e308, +1e308, +1e308]
    eq, ess = _pool.resample_equal_weighted(
        pts, np.array([-1e308, 1e308, 1e308, 1e308]), rng=np.random.default_rng(0)
    )
    assert ess == pytest.approx(3.0)
    assert eq.shape == (3, 2)
    assert np.all(eq[:, 0] >= 2.0)


def test_infer_pool_batch_matches_serial_loglike():
    infer = _make_real_cpl_infer()
    thetas = np.array(
        [
            infer.free_pvalues,
            [-1.5, 2.3, 2.2],
            [-1.2, 2.5, 1.8],
            [-1.8, 2.1, 2.6],
        ],
        dtype=float,
    )
    serial = np.array([infer.calc_loglike(row) for row in thetas], dtype=float)

    with _pool.InferPool(infer, n_workers=2) as infer_pool:
        batched = infer_pool.eval_loglike_batch(thetas)
        single = infer_pool.eval_loglike_batch(thetas[0])
        one_row = infer_pool.eval_loglike_batch(thetas[:1])
        empty = infer_pool.eval_loglike_batch(np.empty((0, 3)))

    np.testing.assert_allclose(batched, serial, rtol=0.0, atol=0.0)
    assert single == serial[0]
    np.testing.assert_allclose(one_row, serial[:1], rtol=0.0, atol=0.0)
    assert empty.shape == (0,)


def test_infer_pool_init_failure_exits_promptly_and_restores_parent_binding():
    sentinel = object()
    _pool._WORKER_INFER = sentinel
    try:
        with (
            pytest.raises(RuntimeError, match='worker cannot restore transient resource'),
            _pool.InferPool(_BrokenUnpickleInfer(), n_workers=2, startup_timeout=15.0),
        ):
            pass
        assert _pool._WORKER_INFER is sentinel
    finally:
        _pool._WORKER_INFER = None


def test_infer_pool_detects_parent_worker_likelihood_divergence():
    with (
        pytest.raises(RuntimeError, match='disagrees with the parent process'),
        _pool.InferPool(_DriftingWorkerInfer(shift=0.0), n_workers=2, startup_timeout=15.0),
    ):
        pass

    # tight tolerance must reject a +4 logL drift on a -1e8 baseline
    assert not _pool._is_value_close(-1e8, -1e8 + 4.0)
    assert _pool._is_value_close(-1e8, -1e8 + 1e-6)


def test_infer_pool_verify_workers_checks_all_outcomes():
    infer = _DriftingWorkerInfer(shift=0.0)
    p = _pool.InferPool(infer, n_workers=2)
    _, _, ref_vals, ref_pts = _pool._build_probe_inputs(infer, 'loglike', -np.inf)
    bad_vals = [v + 11.25 for v in ref_vals]

    class FakeAsyncRes:
        def ready(self):
            return True

        def get(self, timeout=None):
            return [('ok', (ref_vals, ref_pts)), ('ok', (bad_vals, ref_pts))]

    p.pool = SimpleNamespace(_pool=[], map_async=lambda fn, items: FakeAsyncRes())
    with pytest.raises(RuntimeError, match='disagrees with the parent process'):
        p._verify_workers()


@pytest.mark.sampler
def test_infer_pool_runtime_globals_in_main_script_match_serial(tmp_path):
    pytest.importorskip('dynesty')
    # module global mutated inside __main__ before spawning workers must propagate to workers
    src = example_path('quickstart', 'me.src')
    bkg = example_path('quickstart', 'me.bkg')
    rsp = example_path('quickstart', 'me.rsp')
    script = tmp_path / 'runtime_global_check.py'
    script.write_text(
        'import numpy as np\n'
        'from bayspec import BayesInfer, Data, DataUnit\n'
        'from bayspec.model.local import cpl\n'
        'offset = 10.0\n'
        'if __name__ == "__main__":\n'
        '    offset = -1.25\n'
        '    def fn(infer, theta):\n'
        '        vals = np.zeros(infer.npoint)\n'
        '        vals[0] = offset - 0.001 * np.sum(np.asarray(theta) ** 2)\n'
        '        return vals\n'
        f'    me = DataUnit(src={src!r}, bkg={bkg!r}, rsp={rsp!r}, '
        'notc=[8, 900], stat="pgstat", grpg={"min_evt": 20})\n'
        '    res = []\n'
        '    for w in (1, 2):\n'
        '        inf = BayesInfer([(Data([("me", me)]), cpl())])\n'
        '        inf.loglike_func = fn\n'
        '        post = inf.dynesty(n_workers=w, savepath=None, random_seed=42, nlive=40, dlogz=1.5)\n'
        '        res.append(float(post.logevidence))\n'
        '    assert res[0] <= -1.25 and res[1] <= -1.25, f"stale global leaked: {res}"\n'
        '    assert abs(res[0] - res[1]) < 0.5, f"1c/2c mismatch: {res}"\n',
        encoding='utf-8',
    )
    subprocess.run([sys.executable, str(script)], check=True, timeout=120, env=subprocess_env())


def test_unguarded_script_with_workers_fails_fast_with_guard_message(tmp_path):
    src = example_path('quickstart', 'me.src')
    bkg = example_path('quickstart', 'me.bkg')
    rsp = example_path('quickstart', 'me.rsp')
    script = tmp_path / 'unguarded_fit.py'
    script.write_text(
        'from bayspec import BayesInfer, Data, DataUnit\n'
        'from bayspec.model.local import cpl\n'
        f'me = DataUnit(src={src!r}, bkg={bkg!r}, rsp={rsp!r}, notc=[8, 900], stat="pgstat")\n'
        'infer = BayesInfer([(Data([("me", me)]), cpl())])\n'
        f'infer.emcee(nstep=4, discard=1, resume=False, n_workers=2, savepath={str(tmp_path)!r})\n',
        encoding='utf-8',
    )
    run = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=60,
        env=subprocess_env(),
    )

    assert run.returncode != 0
    assert 'Worker process exited during startup' in run.stderr
    assert "if __name__ == '__main__':" in run.stderr
    assert not list(tmp_path.glob('1-*'))


def test_infer_pool_removes_worker_blob_file_on_exit_and_on_error(monkeypatch):
    blob_paths = []
    orig_mkstemp = tempfile.mkstemp

    def recording_mkstemp(**kwargs):
        fd, path = orig_mkstemp(**kwargs)
        blob_paths.append(path)

        return fd, path

    monkeypatch.setattr(_pool.tempfile, 'mkstemp', recording_mkstemp)
    with _pool.InferPool(_make_real_cpl_infer(), n_workers=2):
        assert os.path.exists(blob_paths[0])
    with (
        pytest.raises(RuntimeError, match='worker cannot restore transient resource'),
        _pool.InferPool(_BrokenUnpickleInfer(), n_workers=2, startup_timeout=15.0),
    ):
        pass

    assert len(blob_paths) == 2
    assert not any(os.path.exists(path) for path in blob_paths)


def test_infer_pool_enforces_runtime_single_thread_blas_and_openmp(monkeypatch):
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '6')
    monkeypatch.setenv('OMP_NUM_THREADS', '6')
    infer = _make_real_cpl_infer()
    with _pool.InferPool(infer, n_workers=2) as infer_pool:
        reports = infer_pool.pool.map(_worker_thread_report, [0, 1])

    for env, info in reports:
        assert env['OPENBLAS_NUM_THREADS'] == '1'
        assert env['OMP_NUM_THREADS'] == '1'
        for api, n_threads in info:
            assert n_threads == 1, f'{api} ran with {n_threads} threads inside worker'
    assert os.environ['OPENBLAS_NUM_THREADS'] == '6'
    assert os.environ['OMP_NUM_THREADS'] == '6'


def test_concurrent_infer_pool_spawns_restore_omp_threads(monkeypatch):
    monkeypatch.setenv('OMP_NUM_THREADS', '4')
    inf_p1 = _make_real_cpl_infer()
    inf_p2 = _make_real_cpl_infer()
    probe = np.array([[-1.0, 2.0, 0.0]])
    expected = [inf_p1.calc_loglike(probe[0]), inf_p2.calc_loglike(probe[0])]
    start_bar = threading.Barrier(2)

    def spawn_pool(inf):
        start_bar.wait(timeout=10)
        with _pool.InferPool(inf, n_workers=2) as pool:
            return pool.eval_loglike_batch(probe)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(spawn_pool, inf) for inf in (inf_p1, inf_p2)]
        results = [future.result() for future in futures]

    for got, ref in zip(results, expected, strict=True):
        assert got.shape == (1,) and np.isfinite(got[0])
        np.testing.assert_allclose(got, [ref], rtol=1e-12)
    assert os.environ.get('OMP_NUM_THREADS') == '4'


def test_forkserver_infer_pool_pins_workers_without_polluting_plain_pools(tmp_path):
    if 'forkserver' not in mp.get_all_start_methods():
        pytest.skip('forkserver start method is unavailable on this platform')

    src = example_path('quickstart', 'me.src')
    bkg = example_path('quickstart', 'me.bkg')
    rsp = example_path('quickstart', 'me.rsp')
    probe_script = tmp_path / 'forkserver_probe.py'
    probe_script.write_text(
        'import multiprocessing as mp\n'
        'import os\n'
        'from bayspec import BayesInfer, Data, DataUnit\n'
        'from bayspec.infer.samplers._pool import InferPool\n'
        'from bayspec.model.local import cpl\n\n'
        'def get_threads(_unused):\n'
        '    return int(os.environ["OMP_NUM_THREADS"])\n\n'
        'if __name__ == "__main__":\n'
        '    os.environ["OMP_NUM_THREADS"] = "4"\n'
        '    unit = DataUnit(\n'
        f'        src={src!r}, bkg={bkg!r}, rsp={rsp!r},\n'
        '        notc=[8, 900], stat="pgstat", grpg={"min_evt": 20},\n'
        '    )\n'
        '    fit = BayesInfer([(Data([("me", unit)]), cpl())])\n'
        '    with InferPool(fit, 2, start_method="forkserver") as pool:\n'
        '        bs = pool.pool.map(get_threads, [None, None])\n'
        '    with mp.get_context("forkserver").Pool(2) as other:\n'
        '        plain = other.map(get_threads, [None, None])\n'
        '    assert bs == [1, 1], bs\n'
        '    assert plain == [4, 4], plain\n'
        '    assert os.environ["OMP_NUM_THREADS"] == "4"\n',
        encoding='utf-8',
    )
    subprocess.run(
        [sys.executable, str(probe_script)],
        check=True,
        timeout=120,
        env=subprocess_env(),
    )


def test_precomputed_posterior_eval_parity_consumption_and_fallback(monkeypatch):
    infer_serial = _make_real_cpl_infer()
    rng = np.random.default_rng(42)
    samples = np.column_stack(
        [
            rng.uniform(-1.5, -0.5, size=12),
            rng.uniform(1.5, 2.5, size=12),
            rng.uniform(-1.0, 0.5, size=12),
        ]
    )
    infer_serial.sampler_type = 'nested'
    infer_serial.posterior_sample = samples.copy()
    post_serial = analyzer_module.Posterior(infer_serial)

    infer_par = _make_real_cpl_infer()
    infer_par.sampler_type = 'nested'
    infer_par.posterior_sample = samples.copy()
    with _pool.InferPool(infer_par, n_workers=2) as infer_pool:
        pw_pool, lp_pool = infer_pool.eval_posterior_sample(samples)

    np.testing.assert_array_equal(pw_pool, post_serial.pointwise_loglike_sample)
    np.testing.assert_array_equal(lp_pool, post_serial.logprior_sample)

    # verify Posterior(infer) consumes the precomputed cache with zero serial evaluations
    def _forbid_serial(self):
        raise AssertionError('Serial posterior evaluation should have been bypassed')

    monkeypatch.setattr(
        analyzer_module.SampleAnalyzer, '_calc_pointwise_loglike_sample', _forbid_serial
    )
    monkeypatch.setattr(analyzer_module.SampleAnalyzer, '_calc_logprior_sample', _forbid_serial)

    with _pool.attach_precomputed_posterior_eval(infer_par, (samples, pw_pool, lp_pool)):
        post_par = analyzer_module.Posterior(infer_par)

    assert '_precomputed_posterior_eval' not in infer_par.__dict__
    assert '_precomputed_posterior_eval' not in post_par.__dict__
    np.testing.assert_array_equal(
        post_par.pointwise_loglike_sample, post_serial.pointwise_loglike_sample
    )
    np.testing.assert_array_equal(post_par.logprior_sample, post_serial.logprior_sample)
    np.testing.assert_array_equal(post_par.loglike_sample, post_serial.loglike_sample)
    np.testing.assert_array_equal(post_par.logprob_sample, post_serial.logprob_sample)
    assert post_par.waic()['elpd_waic'] == pytest.approx(post_serial.waic()['elpd_waic'])

    # mismatched reference sample falls back to serial recomputation
    monkeypatch.undo()
    infer_fallback = _make_real_cpl_infer()
    infer_fallback.sampler_type = 'nested'
    infer_fallback.posterior_sample = samples.copy()
    stale_pw = np.zeros_like(pw_pool)
    with _pool.attach_precomputed_posterior_eval(
        infer_fallback, (samples + 0.1, stale_pw, lp_pool)
    ):
        post_fb = analyzer_module.Posterior(infer_fallback)
    assert '_precomputed_posterior_eval' not in infer_fallback.__dict__
    assert '_precomputed_posterior_eval' not in post_fb.__dict__
    np.testing.assert_array_equal(
        post_fb.pointwise_loglike_sample, post_serial.pointwise_loglike_sample
    )

    with (
        pytest.raises(RuntimeError, match='boom'),
        _pool.attach_precomputed_posterior_eval(infer_fallback, (samples, pw_pool, lp_pool)),
    ):
        raise RuntimeError('boom')
    assert '_precomputed_posterior_eval' not in infer_fallback.__dict__


def test_precomputed_cache_rejects_wrong_channel_count():
    infer = _make_real_cpl_infer()
    rng = np.random.default_rng(7)
    samples = np.column_stack(
        [
            rng.uniform(-1.5, -0.5, size=8),
            rng.uniform(1.5, 2.5, size=8),
            rng.uniform(-0.5, 0.5, size=8),
        ]
    )
    infer.sampler_type = 'nested'
    infer.posterior_sample = samples.copy()
    bad_pw = np.zeros((len(samples), 2), dtype=float)
    bad_lp = np.zeros(len(samples), dtype=float)

    with _pool.attach_precomputed_posterior_eval(infer, (samples, bad_pw, bad_lp)):
        post = analyzer_module.Posterior(infer)

    assert post.npoint == infer.npoint
    assert post.dof == infer.npoint - infer.free_nparams
    assert post.pointwise_loglike_sample.shape == (len(samples), infer.npoint)


def test_reused_loglike_buffer_is_isolated_across_serial_pool_and_mpi(tmp_path):
    infer_ref = _make_real_cpl_infer()
    npoint = infer_ref.npoint
    rng = np.random.default_rng(101)
    samples = np.column_stack(
        [
            rng.uniform(-1.5, -0.5, size=24),
            rng.uniform(1.5, 2.5, size=24),
            rng.uniform(-0.8, 0.8, size=24),
        ]
    )

    reusing_cb = _ReusingBufferLogLike(npoint)
    expected_pw = np.vstack([reusing_cb(infer_ref, row).copy() for row in samples])

    # serial Posterior(infer) must not alias the reused buffer across rows
    infer_ser = _make_real_cpl_infer()
    infer_ser.loglike_func = _ReusingBufferLogLike(npoint)
    infer_ser.sampler_type = 'nested'
    infer_ser.posterior_sample = samples.copy()
    post_ser = analyzer_module.Posterior(infer_ser)
    np.testing.assert_array_equal(post_ser.pointwise_loglike_sample, expected_pw)

    # InferPool.eval_posterior_sample matches serial and reference bit-for-bit
    infer_pool_obj = _make_real_cpl_infer()
    infer_pool_obj.loglike_func = _ReusingBufferLogLike(npoint)
    with _pool.InferPool(infer_pool_obj, n_workers=2) as infer_pool:
        pw_pool, lp_pool = infer_pool.eval_posterior_sample(samples)
    np.testing.assert_array_equal(pw_pool, expected_pw)
    np.testing.assert_array_equal(lp_pool, post_ser.logprior_sample)

    # eval_posterior_sample_mpi isolates reused buffers inside each rank shard
    infer_mpi = _make_real_cpl_infer()
    infer_mpi.loglike_func = _ReusingBufferLogLike(npoint)
    chunks = np.array_split(samples, 2)
    payloads = []
    for chunk in chunks:
        sub_infer = _make_real_cpl_infer()
        sub_infer.loglike_func = _ReusingBufferLogLike(npoint)
        sub_comm = FakeComm(rank=0, size=1)
        sub_pw, sub_lp = _pool.eval_posterior_sample_mpi(sub_infer, chunk, sub_comm, 0, 1)
        payloads.append(('ok', (sub_pw, sub_lp)))
    comm = FakeComm(rank=0, size=2, gathered=payloads)
    pw_mpi, lp_mpi = _pool.eval_posterior_sample_mpi(infer_mpi, samples, comm, 0, 2)
    np.testing.assert_array_equal(pw_mpi, expected_pw)
    np.testing.assert_array_equal(lp_mpi, post_ser.logprior_sample)

    # real emcee single-worker, multi-worker, and resumed match exact WAIC
    infer_mc1 = _make_real_cpl_infer()
    infer_mc1.loglike_func = _ReusingBufferLogLike(npoint)
    post_mc1 = infer_mc1.emcee(
        nstep=6,
        discard=2,
        resume=False,
        savepath=str(tmp_path / 'mc1'),
        random_seed=31,
        n_workers=1,
    )
    infer_mc2 = _make_real_cpl_infer()
    infer_mc2.loglike_func = _ReusingBufferLogLike(npoint)
    post_mc2 = infer_mc2.emcee(
        nstep=6,
        discard=2,
        resume=False,
        savepath=str(tmp_path / 'mc2'),
        random_seed=31,
        n_workers=2,
    )
    post_mc2_resumed = infer_mc2.emcee(
        nstep=6, discard=2, resume=True, savepath=str(tmp_path / 'mc2'), random_seed=31, n_workers=2
    )
    np.testing.assert_array_equal(post_mc1.posterior_sample, post_mc2.posterior_sample)
    np.testing.assert_array_equal(
        post_mc1.pointwise_loglike_sample, post_mc2.pointwise_loglike_sample
    )
    np.testing.assert_array_equal(
        post_mc2.pointwise_loglike_sample, post_mc2_resumed.pointwise_loglike_sample
    )
    assert post_mc1.waic()['elpd_waic'] == pytest.approx(post_mc2.waic()['elpd_waic'])
    assert post_mc2.waic()['elpd_waic'] == pytest.approx(post_mc2_resumed.waic()['elpd_waic'])


def test_prior_batch_buffer_reuse_with_nautilus(monkeypatch):
    class _BatchCheckNautilus:
        def __init__(self, prior, likelihood, n_dim, **kwargs):
            self._prior = prior
            self._likelihood = likelihood
            self._pts = None

        def run(self, **kwargs):
            u_grid = np.array([[0.1, 0.2], [0.5, 0.5], [0.9, 0.8]], dtype=float)
            self._pts = self._prior(u_grid)
            _ = self._likelihood(self._pts)

            return True

        def posterior(self, equal_weight=True):
            return self._pts, np.zeros(len(self._pts)), np.zeros(len(self._pts))

        log_z = -210.0
        n_like = 3
        n_eff = 3.0

    monkeypatch.setitem(sys.modules, 'nautilus', SimpleNamespace(Sampler=_BatchCheckNautilus))

    def run_prior_mode(fresh):
        inf = _make_real_cpl_infer()
        inf.Model[0].params[r'$\alpha$'].frozen_at(-1.0)
        buf = np.empty(2, dtype=float)

        def transform(_self, cube):
            u_arr = np.asarray(cube, dtype=float)
            vals = np.array([1.0 + 2.0 * u_arr[0], -2.0 + 4.0 * u_arr[1]], dtype=float)
            if fresh:
                return vals
            buf[:] = vals

            return buf

        inf.prior_transform_func = transform
        batch = _pool.eval_prior_batch(inf, np.array([[0.1, 0.2], [0.5, 0.5], [0.9, 0.8]]))
        np.testing.assert_allclose(
            batch, [[1.2, -1.2], [2.0, 0.0], [2.8, 1.2]], rtol=1e-14, atol=0.0
        )

        return inf.nautilus(
            nlive=25, sampler_kwargs={'n_batch': 25}, savepath=None, random_seed=123, n_workers=1
        )

    post_fresh = run_prior_mode(True)
    post_reused = run_prior_mode(False)
    assert np.unique(post_reused.param_sample, axis=0).shape[0] == 3
    np.testing.assert_allclose(post_reused.param_sample, post_fresh.param_sample, rtol=1e-14)
    np.testing.assert_allclose(post_reused.loglike_sample, post_fresh.loglike_sample, rtol=1e-14)


def test_prior_buffer_reuse_in_infer_pool():
    inf = _make_real_cpl_infer()
    inf.Model[0].params[r'$\alpha$'].frozen_at(-1.0)
    buf = np.empty(2, dtype=float)

    def transform(_self, cube):
        u_arr = np.asarray(cube, dtype=float)
        buf[:] = np.array([1.5 + u_arr[0], -1.0 + 2.0 * u_arr[1]], dtype=float)

        return buf

    inf.prior_transform_func = transform
    with _pool.InferPool(inf, n_workers=2) as pool:
        pts = pool.pool.map(
            _pool.worker_prior_transform,
            [np.array([0.2, 0.3]), np.array([0.7, 0.8])],
        )
    np.testing.assert_allclose(pts, [[1.7, -0.4], [2.2, 0.6]], rtol=1e-14)


def test_inplace_prior_transform_preserves_caller_unit_cube():
    inf_ip = _make_real_cpl_infer()
    bounds_ip = np.array([[-1.9, 0.5], [0.5, 3.0], [-4.0, 2.0]], dtype=float)

    def inplace_prior(s, cube):
        cube[:] = bounds_ip[:, 0] + cube * (bounds_ip[:, 1] - bounds_ip[:, 0])

        return cube

    inf_ip.prior_transform_func = inplace_prior
    inf_ip.at_par([-1.2, 1.8, -0.5])
    raw_u = np.array([[0.25, 0.5, 0.75], [0.5, 0.25, 0.5]])
    raw_u_orig = raw_u.copy()
    batch_pts = _pool.eval_prior_batch(inf_ip, raw_u)
    np.testing.assert_array_equal(raw_u, raw_u_orig)
    assert batch_pts.shape == (2, 3)

    with _pool.InferPool(inf_ip, n_workers=2) as pool:
        pts = pool.pool.map(
            _pool.worker_prior_transform,
            [np.array([0.25, 0.5, 0.75]), np.array([0.5, 0.25, 0.5])],
        )
        assert len(pts) == 2 and pts[0].shape == (3,)
    # InferPool startup probe restores parent free-parameter values on exit
    assert [float(p.val) for p in inf_ip.free_par.values()] == pytest.approx([-1.2, 1.8, -0.5])

    class InplacePriorSubclass(BayesInfer):
        def prior_transform(self, cube):
            cube *= 0.4
            cube += 0.3

            return cube

    sub_ip = InplacePriorSubclass([(Data([('me', inf_ip.Data[0]['me'])]), pl())])
    sub_u = np.array([[0.2, 0.8], [0.6, 0.4]])
    sub_u_orig = sub_u.copy()
    _ = _pool.eval_prior_batch(sub_ip, sub_u)
    np.testing.assert_array_equal(sub_u, sub_u_orig)


def test_local_absorption_models_serialize_and_run_in_infer_pool():
    e_grid = np.array([0.05, 0.2, 1.0, 5.0, 20.0])
    t_grid = np.ones_like(e_grid)
    for abs_cls in (wabs, phabs, tbabs, tinvabs):
        mo = abs_cls()
        assert not hasattr(mo, 'xsect_data')
        if abs_cls is tinvabs:
            mo.config['redshift'].val = 0.5
        ref = mo.func(e_grid, T=t_grid)
        assert ref.shape == e_grid.shape and np.all(np.isfinite(ref))
        for clone_fn in (
            lambda obj: pickle.loads(pickle.dumps(obj)),
            copy.deepcopy,
        ):
            cloned = clone_fn(mo)
            np.testing.assert_allclose(cloned.func(e_grid, T=t_grid), ref, rtol=1e-14, atol=0.0)

    me = DataUnit(
        src=example_path('quickstart', 'me.src'),
        bkg=example_path('quickstart', 'me.bkg'),
        rsp=example_path('quickstart', 'me.rsp'),
        notc=[8, 900],
        stat='pgstat',
        grpg={'min_evt': 20},
    )
    inf_abs = BayesInfer([(Data([('me', me)]), tbabs() * cpl())])
    theta_abs = np.array([[0.5, -1.0, 2.0, 0.0], [1.2, -1.2, 2.2, -0.2]])
    serial_abs = np.array([inf_abs.calc_loglike(row) for row in theta_abs])
    with _pool.InferPool(inf_abs, n_workers=2) as pool:
        pool_abs = pool.eval_loglike_batch(theta_abs)
    np.testing.assert_allclose(pool_abs, serial_abs, rtol=1e-12)


def test_local_absorption_models_dill_roundtrip():
    dill = pytest.importorskip('dill')
    e_grid = np.array([0.05, 0.2, 1.0, 5.0, 20.0])
    t_grid = np.ones_like(e_grid)
    for abs_cls in (wabs, phabs, tbabs, tinvabs):
        mo = abs_cls()
        if abs_cls is tinvabs:
            mo.config['redshift'].val = 0.5
        ref = mo.func(e_grid, T=t_grid)
        cloned = dill.loads(dill.dumps(mo))
        np.testing.assert_allclose(cloned.func(e_grid, T=t_grid), ref, rtol=1e-14, atol=0.0)


def test_tinvabs_optically_thin_late_time_matches_tbabs():
    mo_tinv = tinvabs()
    mo_tinv.params[r'$N_{H,0}$'].val = 1.0
    mo_tinv.params[r'$\tau$'].val = 10.0
    mo_tb = tbabs()
    times = np.array([80.0, 100.0, 120.0])
    got_tinv = mo_tinv.func(np.ones(3), times)
    ref_tb = np.array(
        [
            (setattr(mo_tb.params[r'$N_H$'], 'val', np.exp(-t / 10.0)) or mo_tb.func(1.0))
            for t in times
        ]
    )

    assert np.all(np.isfinite(got_tinv))
    np.testing.assert_allclose(got_tinv, ref_tb, rtol=1e-14, atol=0.0)


def test_mpi_context_defaults_without_env_vars(monkeypatch):
    for var in (*_mpi._MPI_RANK_ENVS, *_mpi._MPI_SIZE_ENVS):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delitem(sys.modules, 'mpi4py.MPI', raising=False)

    comm, rank, size = _mpi.get_mpi_context()
    assert comm is None
    assert rank == 0
    assert size == 1
    assert 'mpi4py.MPI' not in sys.modules


def test_mpi_context_raises_when_multirank_env_lacks_mpi4py(monkeypatch):
    monkeypatch.setenv('OMPI_COMM_WORLD_SIZE', '2')
    monkeypatch.setenv('OMPI_COMM_WORLD_RANK', '1')
    monkeypatch.delitem(sys.modules, 'mpi4py', raising=False)
    monkeypatch.delitem(sys.modules, 'mpi4py.MPI', raising=False)

    real_import = builtins.__import__

    def fail_mpi4py(name, *args, **kwargs):
        if name == 'mpi4py' or name.startswith('mpi4py.'):
            raise ImportError('mpi4py missing')

        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', fail_mpi4py)
    with pytest.raises(RuntimeError, match='mpi4py could not be imported'):
        _mpi.get_mpi_context()


def test_mpi_context_ignores_bare_slurm_ntasks_allocation(monkeypatch):
    for var in (*_mpi._MPI_RANK_ENVS, *_mpi._MPI_SIZE_ENVS, 'SLURM_NTASKS'):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delitem(sys.modules, 'mpi4py.MPI', raising=False)
    monkeypatch.setenv('SLURM_NTASKS', '16')

    comm, rank, size = _mpi.get_mpi_context()
    assert comm is None
    assert rank == 0
    assert size == 1


def test_mpi_context_returns_none_for_singleton_loaded_mpi4py(monkeypatch):
    for var in (*_mpi._MPI_RANK_ENVS, *_mpi._MPI_SIZE_ENVS):
        monkeypatch.delenv(var, raising=False)
    singleton_comm = FakeComm(rank=0, size=1)
    monkeypatch.setitem(
        sys.modules, 'mpi4py', SimpleNamespace(MPI=SimpleNamespace(COMM_WORLD=singleton_comm))
    )
    monkeypatch.setitem(sys.modules, 'mpi4py.MPI', SimpleNamespace(COMM_WORLD=singleton_comm))

    comm, rank, size = _mpi.get_mpi_context()
    assert comm is None
    assert rank == 0
    assert size == 1


def test_mpi_run_on_root_and_sync_propagates_root_errors_to_nonroot():
    comm_root = FakeComm(rank=0, size=2)
    with pytest.raises(IsADirectoryError, match='cannot write'):
        _mpi.run_on_root_and_sync(
            comm_root, 0, lambda: (_ for _ in ()).throw(IsADirectoryError('cannot write'))
        )

    comm_peer = FakeComm(rank=1, size=2, bcast_seq=[('IsADirectoryError', 'cannot write')])
    with pytest.raises(RuntimeError, match='MPI root rank failed \\(IsADirectoryError\\)'):
        _mpi.run_on_root_and_sync(comm_peer, 1, lambda: None)


def test_mpi_guards_reject_nested_workers_and_uncoordinated_nonroot():
    with pytest.raises(ValueError, match='cannot combine n_workers=4 with MPI'):
        _mpi.check_mpi_worker_conflict(4, 8, 'nautilus')

    _mpi.reject_uncoordinated_mpi(0, 8, 'nautilus')
    with pytest.raises(RuntimeError, match='bare mpirun'):
        _mpi.reject_uncoordinated_mpi(3, 8, 'nautilus')


def test_require_single_rank_combines_both_mpi_guards(monkeypatch):
    _mpi.require_single_rank(4, 'emcee')

    monkeypatch.setattr(_mpi, 'get_mpi_context', lambda: (FakeComm(rank=0, size=8), 0, 8))
    _mpi.require_single_rank(1, 'emcee')
    with pytest.raises(ValueError, match='cannot combine n_workers=4 with MPI'):
        _mpi.require_single_rank(4, 'emcee')

    monkeypatch.setattr(_mpi, 'get_mpi_context', lambda: (FakeComm(rank=3, size=8), 3, 8))
    with pytest.raises(RuntimeError, match='bare mpirun'):
        _mpi.require_single_rank(1, 'emcee')


@pytest.mark.parametrize('rank', [0, 2])
def test_multinest_mpi_only_root_writes_files_and_syncs_results(tmp_path, monkeypatch, rank):
    equal_weighted = np.array([[1.0, 2.0, -5.0], [1.5, 2.5, -6.0]])
    bcast_seq = None
    if rank != 0:
        # bcast order in run_multinest for non-root:
        # ensure_dir err, capped err, capped val, clear_warn err, niter err, niter val,
        # analyze_and_write err, analyze_and_write result
        bcast_seq = [
            None,
            None,
            False,
            None,
            None,
            0,
            None,
            (-9.8, 0.05, equal_weighted[:, :2]),
        ]
    comm = FakeComm(rank=rank, size=4, bcast_seq=bcast_seq)
    monkeypatch.setattr(multinest_mod, 'get_mpi_context', lambda: (comm, rank, 4))
    monkeypatch.setattr(analyzer_module, 'Posterior', lambda inf: inf)

    stats = {
        'nested sampling global log-evidence': -10.0,
        'nested sampling global log-evidence error': 0.2,
        'nested importance sampling global log-evidence': -9.8,
        'nested importance sampling global log-evidence error': 0.05,
    }

    class FakeAnalyzer:
        def __init__(self, **kwargs):
            pass

        def get_stats(self):
            return stats

        def get_equal_weighted_posterior(self):
            return equal_weighted

    monkeypatch.setitem(
        sys.modules,
        'pymultinest',
        SimpleNamespace(run=lambda **kwargs: None, Analyzer=FakeAnalyzer),
    )

    out_dir = tmp_path / 'mn_mpi'
    if rank != 0:
        out_dir.mkdir()
    infer = _make_stub_infer(ndim=2)
    result = infer.multinest(nlive=20, resume=False, savepath=str(out_dir))

    assert comm.barriers >= 1
    np.testing.assert_allclose(result.posterior_sample, equal_weighted[:, :2])
    assert result.logevidence == pytest.approx(-9.8)

    sample_file = out_dir / '1-posterior_sample.txt'
    nlive_file = out_dir / '1-nlive.json'
    stats_file = out_dir / '1-posterior_stats.json'
    if rank == 0:
        assert sample_file.exists()
        assert nlive_file.exists()
        assert stats_file.exists()
    else:
        assert not sample_file.exists()
        assert not nlive_file.exists()
        assert not stats_file.exists()


def test_multinest_mpi_propagates_serializable_callback_error_and_aborts_native(
    tmp_path, monkeypatch
):
    comm = FakeComm(rank=0, size=4, gathered=[None, (1, 'loglikelihood', 'LocalErr', 'rank1 boom')])
    monkeypatch.setattr(multinest_mod, 'get_mpi_context', lambda: (comm, 0, 4))
    monkeypatch.setitem(
        sys.modules,
        'pymultinest',
        SimpleNamespace(run=lambda **kwargs: None, Analyzer=None),
    )

    infer = _make_stub_infer(ndim=2)
    with pytest.raises(RuntimeError, match='MultiNest loglikelihood callback failed: rank1 boom'):
        infer.multinest(nlive=10, resume=False, savepath=str(tmp_path))

    # native multi-rank callback errors invoke comm.Abort(1)
    abort_comm = FakeComm(rank=1, size=2)
    infer_fail = _make_stub_infer(ndim=2)
    infer_fail.calc_loglike = lambda th: (_ for _ in ()).throw(ValueError('bad eval'))
    _, safe_ll, _ = multinest_mod._make_multinest_callbacks(
        infer_fail, comm=abort_comm, rank=1, size=2, abort_on_mpi_error=True
    )
    safe_ll([0.0, 0.0], 2, 2, 0.0)
    assert abort_comm.aborted == [1]


def test_eval_posterior_sample_mpi_sharding_empty_rank_and_error_propagation():
    infer = _make_real_cpl_infer()
    orig_vals = [p.val for p in infer.free_par.values()]
    samples = np.array(
        [
            [-1.1, 2.0, -0.2],
            [-0.9, 2.2, 0.1],
            [-1.3, 1.8, -0.5],
            [-0.8, 2.4, 0.2],
            [-1.0, 2.1, -0.1],
        ],
        dtype=float,
    )
    ref_pw = np.vstack([infer.calc_pointwise_loglike(row) for row in samples])
    ref_lp = np.asarray([infer.calc_logprior(row) for row in samples], dtype=float)
    infer.at_par(orig_vals)

    # test both size=3 (non-empty shards) and size=7 (empty shards on trailing ranks)
    for size in (3, 7):
        chunks = np.array_split(samples, size)
        payloads = []
        for chunk in chunks:
            if len(chunk) == 0:
                payloads.append(('ok', (None, np.empty(0, dtype=float))))
            else:
                payloads.append(
                    (
                        'ok',
                        (
                            np.vstack([infer.calc_pointwise_loglike(r) for r in chunk]),
                            np.asarray([infer.calc_logprior(r) for r in chunk], dtype=float),
                        ),
                    )
                )
        infer.at_par(orig_vals)

        for rank in range(size):
            comm = FakeComm(rank=rank, size=size, gathered=payloads)
            pw, lp = _pool.eval_posterior_sample_mpi(infer, samples, comm, rank, size)
            np.testing.assert_array_equal(pw, ref_pw)
            np.testing.assert_array_equal(lp, ref_lp)
            assert [p.val for p in infer.free_par.values()] == orig_vals

    # rank-local error must propagate to failing rank and peers without hanging
    err_payloads = [
        ('ok', (ref_pw[:2], ref_lp[:2])),
        ('err', (1, 'ValueError', 'bad theta')),
    ]
    comm_peer = FakeComm(rank=0, size=2, gathered=err_payloads)
    with pytest.raises(RuntimeError, match='MPI rank 1 failed during posterior evaluation'):
        _pool.eval_posterior_sample_mpi(infer, samples, comm_peer, 0, 2)
    assert [p.val for p in infer.free_par.values()] == orig_vals

    def _boom(_theta):
        raise ValueError('bad theta')

    infer_fail = _make_real_cpl_infer()
    orig_fail_vals = [p.val for p in infer_fail.free_par.values()]
    infer_fail.calc_pointwise_loglike = _boom
    comm_fail = FakeComm(rank=1, size=2, gathered=err_payloads)
    with pytest.raises(ValueError, match='bad theta'):
        _pool.eval_posterior_sample_mpi(infer_fail, samples, comm_fail, 1, 2)
    assert [p.val for p in infer_fail.free_par.values()] == orig_fail_vals


def test_eval_posterior_sample_mpi_propagates_at_par_restore_error_via_allgather():
    infer = _make_real_cpl_infer()
    samples = np.array([[-1.1, 2.0, -0.2], [-0.9, 2.2, 0.1]], dtype=float)

    orig_at_par = infer.at_par
    call_count = [0]

    def fail_on_restore(theta):
        call_count[0] += 1
        # rank 1 evaluates 1 sample (2 calls), then fails on the finally restore call (call 3)
        if call_count[0] >= 3:
            raise RuntimeError('restore failed')

        return orig_at_par(theta)

    infer.at_par = fail_on_restore

    sent_payloads = []

    class RecordingComm(FakeComm):
        def allgather(self, value):
            sent_payloads.append(value)

            return [('ok', (np.zeros((1, infer.npoint)), np.zeros(1))), value]

    comm_r1 = RecordingComm(rank=1, size=2)
    with pytest.raises(RuntimeError, match='restore failed'):
        _pool.eval_posterior_sample_mpi(infer, samples, comm_r1, 1, 2)

    assert len(sent_payloads) == 1
    assert sent_payloads[0] == ('err', (1, 'RuntimeError', 'restore failed'))

    infer_peer = _make_real_cpl_infer()
    comm_r0 = FakeComm(
        rank=0,
        size=2,
        gathered=[('ok', (np.zeros((1, infer_peer.npoint)), np.zeros(1))), sent_payloads[0]],
    )
    with pytest.raises(RuntimeError, match='MPI rank 1 failed during posterior evaluation'):
        _pool.eval_posterior_sample_mpi(infer_peer, samples, comm_r0, 0, 2)


def test_ultranest_mpi_v45_without_comm_kwarg_and_v46_with_comm_kwarg(tmp_path, monkeypatch):
    comm_v45 = FakeComm(rank=1, size=4)
    monkeypatch.setattr(ultranest_mod, 'get_mpi_context', lambda: (comm_v45, 1, 4))
    monkeypatch.setattr(analyzer_module, 'Posterior', lambda inf: inf)

    class StrictV45Sampler:
        def __init__(
            self,
            param_names,
            loglike,
            transform=None,
            log_dir=None,
            resume='resume',
            vectorized=False,
        ):
            self.called = True

        def run(self, **kwargs):
            return {
                'logz': -3.0,
                'logzerr': 0.1,
                'ncall': 100,
                'ess': 10.0,
                'samples': np.zeros((10, 2)),
            }

    monkeypatch.setitem(
        sys.modules,
        'ultranest',
        SimpleNamespace(ReactiveNestedSampler=StrictV45Sampler),
    )

    infer = _make_stub_infer(ndim=2)
    seed_calls = []
    real_seed = np.random.seed
    saved_state = np.random.get_state()
    try:
        monkeypatch.setattr(np.random, 'seed', lambda s=None: seed_calls.append(s) or real_seed(s))
        res_v45 = infer.ultranest(savepath=str(tmp_path), random_seed=100)
    finally:
        np.random.set_state(saved_state)

    assert seed_calls[-1] == 101
    assert res_v45.logevidence == pytest.approx(-3.0)
    assert not (tmp_path / '1-posterior_sample.txt').exists()

    captured = {}

    class ModernV46Sampler:
        def __init__(self, param_names, loglike, transform=None, comm=None, **kwargs):
            captured['comm'] = comm

        def run(self, **kwargs):
            return {
                'logz': -3.5,
                'logzerr': 0.1,
                'ncall': 100,
                'ess': 10.0,
                'samples': np.zeros((10, 2)),
            }

    monkeypatch.setitem(
        sys.modules,
        'ultranest',
        SimpleNamespace(ReactiveNestedSampler=ModernV46Sampler),
    )
    res_v46 = infer.ultranest(savepath=str(tmp_path))
    assert captured['comm'] is comm_v45
    assert res_v46.logevidence == pytest.approx(-3.5)


def test_ultranest_mpi_seed_wraps_uint32_max_and_rejects_out_of_range(monkeypatch):
    class TinySampler:
        def __init__(self, param_names, loglike, transform=None, **kwargs):
            pass

        def run(self, **kwargs):
            return {
                'logz': -2.0,
                'logzerr': 0.1,
                'ncall': 10,
                'ess': 4.0,
                'samples': np.zeros((4, 2)),
            }

    monkeypatch.setitem(
        sys.modules, 'ultranest', SimpleNamespace(ReactiveNestedSampler=TinySampler)
    )
    monkeypatch.setattr(analyzer_module, 'Posterior', lambda inf: inf)

    comm_r1 = FakeComm(rank=1, size=2)
    monkeypatch.setattr(ultranest_mod, 'get_mpi_context', lambda: (comm_r1, 1, 2))
    seed_calls = []
    real_seed = np.random.seed
    saved_state = np.random.get_state()
    try:
        monkeypatch.setattr(np.random, 'seed', lambda s=None: seed_calls.append(s) or real_seed(s))
        infer = _make_stub_infer(ndim=2)
        infer.ultranest(savepath=None, random_seed=2**32 - 1)
    finally:
        np.random.set_state(saved_state)

    assert seed_calls[-1] == 0
    for bad_seed in (-1, 2**32):
        with pytest.raises(ValueError, match='random_seed'):
            infer.ultranest(savepath=None, random_seed=bad_seed)


def test_ultranest_respects_custom_subcomm(monkeypatch):
    world_comm = FakeComm(rank=1, size=4)
    sub_comm = FakeComm(rank=0, size=1)
    monkeypatch.setattr(
        ultranest_mod,
        'get_mpi_context',
        lambda: (_ for _ in ()).throw(AssertionError('COMM_WORLD queried despite custom comm')),
    )

    class _SubcommSampler:
        def __init__(self, param_names, loglike, transform=None, **kwargs):
            assert kwargs.get('comm') is sub_comm

        def run(self, **kwargs):
            return {
                'logz': -3.5,
                'logzerr': 0.05,
                'ncall': 12,
                'ess': 4.0,
                'samples': np.array([[-1.0, 2.0, 0.0], [-1.1, 2.1, 0.1]]),
            }

    monkeypatch.setitem(
        sys.modules, 'ultranest', SimpleNamespace(ReactiveNestedSampler=_SubcommSampler)
    )
    inf_u = _make_real_cpl_infer()
    post_u = inf_u.ultranest(savepath=None, sampler_kwargs={'comm': sub_comm})
    assert world_comm.barriers == 0
    assert post_u.lnZ == pytest.approx(-3.5)


def test_ultranest_comm_none_falls_back_to_mpi_context(monkeypatch):
    monkeypatch.setitem(sys.modules, 'ultranest', SimpleNamespace(ReactiveNestedSampler=object))
    mpi_comm = FakeComm(rank=1, size=2, bcast_seq=[_make_real_cpl_infer()])
    monkeypatch.setattr(ultranest_mod, 'get_mpi_context', lambda: (mpi_comm, 1, 2))
    with pytest.raises(ValueError, match=r'cannot combine n_workers=2 with MPI'):
        _make_real_cpl_infer().ultranest(savepath=None, n_workers=2, sampler_kwargs={'comm': None})
