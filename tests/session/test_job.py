"""Tests for detached sampling workers, status locking, and the job lifecycle."""

import contextlib
import copy
import json
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from _test_support import subprocess_env
from bayspec.session import Session, job, worker

QUICK = {'nstep': 300, 'discard': 100}


def _plan(session, name, **settings):
    session.plan_sampling('fit1', sampler='emcee', settings=settings, name=name)

    return job.job_dir_of(session.workdir, name)


def _wait(job_dir, states, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = job.read_status(job_dir)
        if status['state'] in states:
            return status
        time.sleep(0.5)
    raise AssertionError(f'job still {status["state"]} after {timeout} s: {status}')


def _wait_phase(job_dir, phase, timeout=60):
    """Wait until a running job reports ``phase`` (the worker started for real)."""

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = job.read_status(job_dir)
        if status['state'] == 'running' and status.get('phase') == phase:
            return status
        time.sleep(0.2)
    raise AssertionError(f'job never reached phase {phase!r}: {job.read_status(job_dir)}')


def _reap(pid):
    """Collect a child worker started by this test process so it leaves no zombie."""

    with contextlib.suppress(ChildProcessError):
        os.waitpid(pid, 0)


def _stop(pid):
    """Kill a worker process group and reap it regardless of current state."""

    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)
    _reap(pid)


def _gone(pid, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not job.is_alive(pid):
            return True
        time.sleep(0.2)

    return False


def _history_ops(session):
    with open(os.path.join(session.workdir, 'history.jsonl')) as f:
        return [json.loads(line)['op'] for line in f]


def _until_done(session, job_id, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        env = session.check_job(job_id)
        if env['result']['state'] != 'running':
            return env
        time.sleep(0.5)
    raise AssertionError(f'job {job_id} still running after {timeout} s')


def _finish(session, name, timeout=120):
    job_dir = job.job_dir_of(session.workdir, name)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = job.read_status(job_dir)
        if status['state'] != 'running':
            return status
        time.sleep(0.5)
    raise AssertionError(f'job {name} still running after {timeout} s')


def _plan_and_finish(s, name='r1'):
    s.plan_sampling('fit1', sampler='emcee', settings=QUICK, name=name)
    job_dir = job.job_dir_of(s.workdir, name)
    job.write_json(os.path.join(job_dir, 'summary.json'), {'summary': {}, 'checks': []})
    job.update_status(job_dir, state='done')

    return job_dir


def _write_status(job_dir, **status):
    os.makedirs(job_dir, exist_ok=True)
    job.write_json(os.path.join(job_dir, 'status.json'), status)


def _running_job(tmp_path, pid):
    job_dir = str(tmp_path / 'job')
    _write_status(job_dir, state='running', pid=pid)

    return job_dir


def _fake_worker(job_dir):
    """Start a process whose command line resembles a worker of ``job_dir``."""

    code = 'import time; time.sleep(30)'

    return subprocess.Popen([sys.executable, '-c', code, '-m', 'bayspec.session.worker', job_dir])


def _until(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)

    return False


@pytest.fixture
def stale_outside_lock(monkeypatch):
    """Make status reads outside the status lock return a stale snapshot."""

    real_read = job.read_raw_status
    stale = {}

    def read(job_dir):
        if job._STATUS_LOCK.locked() or job_dir not in stale:
            return real_read(job_dir)

        return copy.deepcopy(stale[job_dir])

    monkeypatch.setattr(job, 'read_raw_status', read)
    monkeypatch.setattr(job, '_CANCEL_GRACE_S', 2)

    return stale


def test_worker_runs_emcee_job(me_cpl_session, capfd):
    job_dir = _plan(me_cpl_session, 'quick', nstep=300, discard=100)
    pid = job.spawn_worker(job_dir)
    assert job.read_status(job_dir)['pid'] == pid
    status = _wait(job_dir, ('done', 'failed'), 120)
    assert status['state'] == 'done', status
    savepath = os.path.join(me_cpl_session.workdir, 'results', 'quick')
    assert os.path.exists(os.path.join(savepath, '1-posterior_sample.txt'))
    assert os.path.getsize(os.path.join(job_dir, 'stdout.log')) > 0
    report = job.read_json(os.path.join(job_dir, 'summary.json'))
    assert report['summary']['nsample'] > 0 and report['summary']['lnZ'] is None
    assert isinstance(report['checks'], list)
    assert capfd.readouterr().out == ''


def test_failed_job_reports_error(me_cpl_session):
    job_dir = _plan(me_cpl_session, 'broken', nstep=50, discard=100)
    job.spawn_worker(job_dir)
    status = _wait(job_dir, ('done', 'failed'), 120)
    assert status['state'] == 'failed'
    assert 'discard' in status['error']
    with open(os.path.join(job_dir, 'stdout.log')) as f:
        assert 'Traceback' in f.read()


def test_dead_worker_is_reported_failed(me_cpl_session):
    job_dir = _plan(me_cpl_session, 'killed', nstep=200000, discard=100)
    pid = job.spawn_worker(job_dir)
    try:
        _wait_phase(job_dir, 'sampling')
        os.kill(pid, signal.SIGKILL)
        _reap(pid)
        assert _gone(pid)
    finally:
        _stop(pid)
    status = job.read_status(job_dir)
    assert status['state'] == 'failed'
    assert 'without reporting' in status['error']


def test_cancel_stops_worker(me_cpl_session):
    job_dir = _plan(me_cpl_session, 'long', nstep=200000, discard=100)
    pid = job.spawn_worker(job_dir)
    try:
        _wait_phase(job_dir, 'sampling')
        job.cancel(job_dir)
        _reap(pid)
        assert _gone(pid)
    finally:
        _stop(pid)
    assert job.read_status(job_dir)['state'] == 'cancelled'


def test_heartbeat_updates_status(me_cpl_session):
    job_dir = _plan(me_cpl_session, 'beat', nstep=200000, discard=100)
    pid = job.spawn_worker(job_dir)
    try:
        first = _wait_phase(job_dir, 'sampling', timeout=30)
        deadline = time.monotonic() + 3 * job.HEARTBEAT_S
        status = first
        while time.monotonic() < deadline and status.get('updated') == first.get('updated'):
            time.sleep(0.5)
            status = job.read_status(job_dir)
        assert status['updated'] != first.get('updated')
        assert status['phase'] == 'sampling' and status['elapsed'] > 0
        assert isinstance(status['log_tail'], list)
    finally:
        job.cancel(job_dir)
        _gone(pid)
        _stop(pid)


def test_start_refuses_stale_plan(me_cpl_session):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', name='stale')
    me_cpl_session.update_params(
        [{'address': 'm1/cpl/alpha', 'prior': {'name': 'unif', 'args': [-3, 1]}}]
    )
    with pytest.raises(ValueError, match='changed after this plan'):
        me_cpl_session.start_sampling('stale')


def test_only_one_job_runs(me_cpl_session):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings={'nstep': 200000}, name='first')
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings=QUICK, name='second')
    job_dir = job.job_dir_of(me_cpl_session.workdir, 'first')
    me_cpl_session.start_sampling('first')
    try:
        _wait_phase(job_dir, 'sampling')
        with pytest.raises(ValueError, match="'first' is running"):
            me_cpl_session.start_sampling('second')
        with pytest.raises(ValueError, match='running'):
            me_cpl_session.start_sampling('first')
    finally:
        me_cpl_session.cancel_job('first')


def test_finished_job_is_registered_once(me_cpl_session):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings=QUICK, name='quick')
    env = me_cpl_session.start_sampling('quick', wait=True)
    assert env['result']['state'] == 'done'
    me_cpl_session.check_job('quick')
    me_cpl_session.list_jobs()
    entry = me_cpl_session._spec['results']['quick']
    assert entry['kind'] == 'posterior' and entry['sampler'] == 'emcee'
    assert entry['summary']['nsample'] > 0 and entry['job'] == 'quick'
    assert set(entry['data_fingerprint']) == {'me'}
    assert set(entry['data_fingerprint']['me']) == {'hashes', 'notc', 'grpg', 'stat', 'weight'}
    assert 'bayspec' in entry['versions'] and entry['init_values'] is None
    assert _history_ops(me_cpl_session).count('register_job') == 1
    with pytest.raises(ValueError, match='done'):
        me_cpl_session.start_sampling('quick')
    assert me_cpl_session.export_script()['files']


def test_job_survives_session_restart(workdir, me_files):
    s = Session.open(str(workdir))
    try:
        s.add_data_unit('me', **me_files, notc=[8, 900])
        s.build_data('d', ['me'])
        s.build_model('m1', 'cpl')
        s.setup_infer('fit1', [['d', 'm1']])
        s.plan_sampling('fit1', sampler='emcee', settings=QUICK, name='quick')
        s.start_sampling('quick')
    finally:
        s.close()

    s2 = Session.open(str(workdir))
    try:
        assert _until_done(s2, 'quick')['result']['state'] == 'done'
        assert 'quick' in s2._spec['results']
        jobs_listed = {j['job_id']: j['state'] for j in s2.status()['result']['jobs']}
        assert jobs_listed == {'quick': 'done'}
    finally:
        s2.close()


def test_wait_returns_running_after_timeout(me_cpl_session, monkeypatch):
    monkeypatch.setattr(Session, '_START_WAIT_S', 1)
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings={'nstep': 200000}, name='long')
    job_dir = job.job_dir_of(me_cpl_session.workdir, 'long')
    start = time.monotonic()
    env = me_cpl_session.start_sampling('long', wait=True)
    try:
        assert env['result']['state'] == 'running'
        assert time.monotonic() - start < 10
        _wait_phase(job_dir, 'sampling')
    finally:
        me_cpl_session.cancel_job('long')


def test_restart_after_cancel_resumes(me_cpl_session):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings={'nstep': 200000}, name='long')
    job_dir = job.job_dir_of(me_cpl_session.workdir, 'long')
    me_cpl_session.start_sampling('long')
    pids = []
    try:
        pids.append(_wait_phase(job_dir, 'sampling')['pid'])
        assert me_cpl_session.cancel_job('long')['result']['state'] == 'cancelled'
        _reap(pids[0])
        assert me_cpl_session.start_sampling('long')['result']['state'] == 'running'
        pids.append(_wait_phase(job_dir, 'sampling')['pid'])
        assert pids[1] != pids[0]
        me_cpl_session.cancel_job('long')
    finally:
        me_cpl_session.cancel_job('long')
        for pid in pids:
            _stop(pid)


def test_delete_posterior_result_removes_job(me_cpl_session):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings=QUICK, name='quick')
    me_cpl_session.start_sampling('quick', wait=True)
    savepath = me_cpl_session._spec['results']['quick']['savepath']
    me_cpl_session.delete_object('quick')
    assert 'quick' not in me_cpl_session._spec['results']
    assert not os.path.exists(job.job_dir_of(me_cpl_session.workdir, 'quick'))
    assert os.path.exists(os.path.join(savepath, '1-posterior_sample.txt'))


def test_delete_infer_refused_while_its_job_runs(me_cpl_session):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings={'nstep': 200000}, name='long')
    job_dir = job.job_dir_of(me_cpl_session.workdir, 'long')
    me_cpl_session.start_sampling('long')
    try:
        _wait_phase(job_dir, 'sampling')
        with pytest.raises(ValueError, match='running'):
            me_cpl_session.delete_object('fit1')
    finally:
        me_cpl_session.cancel_job('long')


def test_import_refuses_posterior_outside_workdir(me_cpl_session, tmp_path):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings=QUICK, name='quick')
    me_cpl_session.start_sampling('quick', wait=True)
    path = str(tmp_path / 'moved.json')
    me_cpl_session.export_spec(path)
    with open(path) as f:
        spec = json.load(f)
    spec['results']['quick']['savepath'] = str(tmp_path / 'elsewhere')
    with open(path, 'w') as f:
        json.dump(spec, f)
    with pytest.raises(ValueError, match='inside the session'):
        me_cpl_session.import_spec(path)


def test_reopen_with_moved_posterior_still_opens(workdir, me_files):
    s = Session.open(str(workdir))
    try:
        s.add_data_unit('me', **me_files, notc=[8, 900])
        s.build_data('d', ['me'])
        s.build_model('m1', 'cpl')
        s.setup_infer('fit1', [['d', 'm1']])
        s.plan_sampling('fit1', sampler='emcee', settings=QUICK, name='quick')
        s.start_sampling('quick', wait=True)
    finally:
        s.close()

    path = os.path.join(str(workdir), 'session.json')
    with open(path) as f:
        spec = json.load(f)
    spec['results']['quick']['savepath'] = '/elsewhere/results/quick'
    with open(path, 'w') as f:
        json.dump(spec, f)
    s2 = Session.open(str(workdir))
    try:
        assert 'quick' in s2._spec['results']
    finally:
        s2.close()


def test_new_object_cannot_take_a_running_job_name(me_cpl_session):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings={'nstep': 200000}, name='run1')
    job_dir = job.job_dir_of(me_cpl_session.workdir, 'run1')
    me_cpl_session.start_sampling('run1')
    try:
        _wait_phase(job_dir, 'sampling')
        with pytest.raises(ValueError, match="job 'run1' is running"):
            me_cpl_session.build_model('run1', 'pl')
    finally:
        me_cpl_session.cancel_job('run1')


def test_finished_job_with_a_taken_name_keeps_session_openable(me_cpl_session, workdir):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings=QUICK, name='run1')
    me_cpl_session.start_sampling('run1')
    job_dir = job.job_dir_of(str(workdir), 'run1')
    deadline = time.monotonic() + 120
    while job.read_raw_status(job_dir)['state'] == 'running' and time.monotonic() < deadline:
        time.sleep(0.5)
    # an imported snapshot can introduce an object with the same name before registration
    snapshot = os.path.join(str(workdir), 'snap.json')
    me_cpl_session.export_spec(snapshot)
    with open(snapshot) as f:
        spec = json.load(f)
    spec['models']['run1'] = {'expr': 'pl'}
    with open(snapshot, 'w') as f:
        json.dump(spec, f)
    me_cpl_session.import_spec(snapshot)
    env = _until_done(me_cpl_session, 'run1')
    assert env['result']['state'] == 'done'
    assert 'job_name_taken' in [c['code'] for c in env['checks']]
    assert 'run1' not in me_cpl_session._spec['results']
    me_cpl_session.close()
    reopened = Session.open(str(workdir))
    try:
        assert 'run1' in reopened._spec['models']
    finally:
        reopened.close()


def test_is_worker_tells_sessions_with_same_job_name_apart(tmp_path):
    ours, theirs = tmp_path / 'a' / 'jobs' / 'run1', tmp_path / 'b' / 'jobs' / 'run1'
    for folder in (ours, theirs):
        os.makedirs(folder)
    process = _fake_worker(str(theirs))
    try:
        assert _until(lambda: job.is_worker(process.pid, str(theirs)))
        assert not job.is_worker(process.pid, str(ours))
    finally:
        process.kill()
        process.wait()


def test_is_worker_accepts_a_symlinked_session_path(tmp_path):
    real = tmp_path / 'real' / 'jobs' / 'run1'
    os.makedirs(real)
    os.symlink(tmp_path / 'real', tmp_path / 'alias')
    process = _fake_worker(str(real))
    try:
        assert _until(lambda: job.is_worker(process.pid, str(tmp_path / 'alias' / 'jobs' / 'run1')))
    finally:
        process.kill()
        process.wait()


def test_maxlike_cannot_take_a_running_job_name(me_cpl_session):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings={'nstep': 200000}, name='run1')
    job_dir = job.job_dir_of(me_cpl_session.workdir, 'run1')
    me_cpl_session.start_sampling('run1')
    try:
        _wait_phase(job_dir, 'sampling')
        with pytest.raises(ValueError, match="job 'run1' is running"):
            me_cpl_session.run_maxlike('fit1', name='run1')
    finally:
        me_cpl_session.cancel_job('run1')


def test_maxlike_can_still_rerun_its_own_name(me_cpl_session):
    me_cpl_session.run_maxlike('fit1')
    assert me_cpl_session.run_maxlike('fit1')['result']['name'] == 'fit1_maxlike'


def test_job_dir_refuses_a_path_as_job_id(tmp_path):
    with pytest.raises(ValueError):
        job.job_dir_of(str(tmp_path), '../../victim')


def test_cancel_kills_a_worker_that_claimed_the_job_after_the_first_read(
    tmp_path, stale_outside_lock
):
    job_dir = str(tmp_path / 'jobs' / 'r1')
    sleeper = subprocess.Popen(
        [sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True
    )
    try:
        started = job.now_iso()
        _write_status(job_dir, state='running', pid=sleeper.pid, started=started)
        stale_outside_lock[job_dir] = {'state': 'running', 'pid': None, 'started': started}
        status = job.cancel(job_dir)
        assert status['state'] == 'cancelled'
        assert sleeper.wait(timeout=5) is not None
    finally:
        if sleeper.poll() is None:
            sleeper.kill()
            sleeper.wait()


def test_cancel_keeps_a_job_that_finished_meanwhile(tmp_path, stale_outside_lock):
    job_dir = str(tmp_path / 'jobs' / 'r1')
    gone = subprocess.Popen([sys.executable, '-c', 'pass'])
    gone.wait()
    _write_status(job_dir, state='done', pid=gone.pid)
    stale_outside_lock[job_dir] = {'state': 'running', 'pid': gone.pid, 'started': job.now_iso()}
    assert job.cancel(job_dir)['state'] == 'done'
    assert job.read_json(os.path.join(job_dir, 'status.json'))['state'] == 'done'


def test_read_status_keeps_a_job_that_finished_meanwhile(tmp_path, stale_outside_lock):
    job_dir = str(tmp_path / 'jobs' / 'r1')
    gone = subprocess.Popen([sys.executable, '-c', 'pass'])
    gone.wait()
    _write_status(job_dir, state='done', pid=gone.pid)
    stale_outside_lock[job_dir] = {'state': 'running', 'pid': gone.pid, 'started': job.now_iso()}
    assert job.read_status(job_dir)['state'] == 'done'
    assert job.read_json(os.path.join(job_dir, 'status.json'))['state'] == 'done'


def test_import_spec_refuses_while_a_job_runs(me_cpl_session, tmp_path):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings=QUICK, name='r1')
    job_dir = job.job_dir_of(me_cpl_session.workdir, 'r1')
    job.update_status(job_dir, state='running', pid=None, started=job.now_iso())
    path = tmp_path / 'copy.json'
    path.write_text(json.dumps(me_cpl_session._spec))
    with pytest.raises(ValueError, match='running'):
        me_cpl_session.import_spec(str(path))


def test_finished_job_of_a_replaced_inference_is_not_registered(me_cpl_session, he_files, tmp_path):
    _plan_and_finish(me_cpl_session)
    spec = copy.deepcopy(me_cpl_session._spec)
    me_cpl_session.add_data_unit('me', **he_files, notc=[30, 250])
    path = tmp_path / 'other.json'
    path.write_text(json.dumps(me_cpl_session._spec))
    me_cpl_session.import_spec(str(path))
    envelope = me_cpl_session.list_jobs()
    assert 'r1' not in me_cpl_session._spec['results']
    assert any(c['code'] == 'job_orphaned' for c in envelope['checks'])
    assert spec['data_units']['me']['hashes'] != me_cpl_session._spec['data_units']['me']['hashes']


def test_deleting_an_inference_removes_its_finished_unregistered_jobs(me_cpl_session):
    job_dir = _plan_and_finish(me_cpl_session)
    me_cpl_session.delete_object('fit1')
    assert not os.path.exists(job_dir)
    me_cpl_session.setup_infer('fit1', [['d', 'm1']])
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings=QUICK, name='r1')


def test_delete_object_removes_an_orphaned_job_directory(me_cpl_session, tmp_path):
    job_dir = _plan_and_finish(me_cpl_session)
    spec = copy.deepcopy(me_cpl_session._spec)
    del spec['infers']['fit1']
    path = tmp_path / 'no_infer.json'
    path.write_text(json.dumps(spec))
    me_cpl_session.import_spec(str(path))
    assert me_cpl_session.delete_object('r1')['result']['kind'] == 'jobs'
    assert not os.path.exists(job_dir)


def test_root_owned_pid_reads_failed(tmp_path):
    assert job.read_status(_running_job(tmp_path, 1))['state'] == 'failed'


def test_reused_pid_reads_failed_and_is_never_signalled(tmp_path):
    impostor = subprocess.Popen(
        [sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True
    )
    try:
        job_dir = _running_job(tmp_path, impostor.pid)
        assert job.read_status(job_dir)['state'] == 'failed'
        _write_status(job_dir, state='running', pid=impostor.pid)
        assert job.cancel(job_dir)['state'] != 'running'
        assert impostor.poll() is None
    finally:
        impostor.kill()
        impostor.wait()


def test_status_writes_from_two_threads_do_not_collide(tmp_path):
    job_dir = str(tmp_path)
    _write_status(job_dir, state='running')
    errors = []

    def hammer():
        try:
            for i in range(400):
                job.update_status(job_dir, count=i)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=hammer) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert job.read_raw_status(job_dir)['state'] == 'running'


def test_run_marker_tells_inferences_apart(tmp_path):
    plan = {
        'savepath': str(tmp_path / 'results' / 'p'),
        'fit_hash': 'sha256:x',
        'infer': 'fit_me',
        'free_params': ['m1/cpl/$\\alpha$'],
        'sampler': 'emcee',
        'settings': QUICK,
        'seed': 42,
        'init_values': None,
    }
    job.write_run_marker(plan)
    (tmp_path / 'results' / 'p' / 'chain.txt').write_text('x')
    job.check_result_dir(plan)
    with pytest.raises(ValueError, match='different run'):
        job.check_result_dir({**plan, 'infer': 'fit_he'})
    with pytest.raises(ValueError, match='different run'):
        job.check_result_dir({**plan, 'free_params': ['m1/cpl/log$E_p$']})


def test_spawn_never_overwrites_a_status_the_worker_wrote(tmp_path, monkeypatch):
    job_dir = str(tmp_path / 'jobs' / 'p')
    job.write_plan(job_dir, {'job_id': 'p'})

    class FastWorker:
        def __init__(self, *args, **kwargs):
            job.update_status(job_dir, state='done', phase='done', pid=4242)
            self.pid = 4242

    monkeypatch.setattr(job.subprocess, 'Popen', FastWorker)
    job.spawn_worker(job_dir)
    assert job.read_raw_status(job_dir)['state'] == 'done'


def test_starting_job_without_pid_is_not_failed_yet(tmp_path):
    job_dir = str(tmp_path / 'jobs' / 'p')
    job.write_plan(job_dir, {'job_id': 'p'})
    job.update_status(job_dir, state='running', phase='starting', started=job.now_iso())
    assert job.read_status(job_dir)['state'] == 'running'


def test_status_updates_hold_a_file_lock(tmp_path):
    job_dir = str(tmp_path / 'jobs' / 'p')
    job.write_plan(job_dir, {'job_id': 'p'})
    job.update_status(job_dir, phase='x')
    assert os.path.exists(os.path.join(job_dir, 'status.lock'))


def test_start_refuses_a_name_taken_by_a_maxlike_result(me_cpl_session):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings=QUICK, name='run1')
    with pytest.raises(ValueError, match='sampling job'):
        me_cpl_session.run_maxlike('fit1', name='run1')
    me_cpl_session._spec['results']['run1'] = {
        'kind': 'maxlike',
        'infer': 'fit1',
        'method': 'iminuit',
        'summary': {'best': {}},
    }
    with pytest.raises(ValueError, match='maxlike'):
        me_cpl_session.start_sampling('run1')


def test_finished_job_with_a_maxlike_name_is_not_registered(me_cpl_session):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings=QUICK, name='p')
    me_cpl_session.start_sampling('p')
    assert _finish(me_cpl_session, 'p')['state'] == 'done'
    me_cpl_session._spec['results']['p'] = {
        'kind': 'maxlike',
        'infer': 'fit1',
        'summary': {'best': {}},
    }
    envelope = me_cpl_session.check_job('p')
    assert 'job_name_taken' in [c['code'] for c in envelope['checks']]
    assert envelope['result']['summary'] is None
    assert me_cpl_session._spec['results']['p']['kind'] == 'maxlike'


def test_check_job_relays_the_posterior_checks(me_cpl_session):
    me_cpl_session.plan_sampling('fit1', sampler='emcee', settings=QUICK, name='p')
    me_cpl_session.start_sampling('p')
    assert _finish(me_cpl_session, 'p')['state'] == 'done'
    envelope = me_cpl_session.check_job('p')
    stored = [c['code'] for c in me_cpl_session._spec['results']['p']['checks']]
    codes = [c['code'] for c in envelope['checks']]
    assert stored and all(code in codes for code in stored)
    assert envelope['next'] == ['summarize_posterior', 'plot', 'export_script']
    again = me_cpl_session.check_job('p')
    assert [c['code'] for c in again['checks']] == codes


def test_worker_cancelled_before_it_started_does_not_run(tmp_path):
    job_dir = str(tmp_path / 'jobs' / 'p')
    job.write_plan(job_dir, {'job_id': 'p', 'savepath': str(tmp_path / 'results' / 'p')})
    job.update_status(job_dir, state='running', phase='starting', started=job.now_iso())
    assert job.cancel(job_dir)['state'] == 'cancelled'
    assert worker.main(job_dir) == 1
    assert job.read_raw_status(job_dir)['state'] == 'cancelled'


def test_worker_selects_agg_before_pyplot(tmp_path):
    code = (
        'import os; os.environ["MPLBACKEND"] = "svg"; '
        'import bayspec.session.worker, matplotlib; print(matplotlib.get_backend())'
    )
    out = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=120,
        env=subprocess_env(),
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().lower() == 'agg', out.stderr
