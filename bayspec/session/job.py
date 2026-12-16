"""Job directories for background sampling runs.

A job lives in ``<workdir>/jobs/<job_id>/`` (the job id is the result name):

- ``plan.json``: what will run, written by ``Session.plan_sampling``;
- ``status.json``: ``state`` (``planned``, ``running``, ``done``, ``failed``,
  ``cancelled``) and progress, written by the session and the worker;
- ``summary.json``: the posterior summary, written by the worker on success;
- ``stdout.log``: everything the worker printed.

The sampler files go to ``<workdir>/results/<job_id>/`` together with
``bayspec_run.json``, which names the plan they belong to, so a later plan
of the same name cannot silently resume another run's files.

Every file is written atomically, so a reader never sees half a file.
"""

import contextlib
from datetime import datetime, timezone
import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time

from .snapshot import check_name

PLAN_FORMAT = 'bayspec-plan'
PLAN_VERSION = 1

# seconds between status rewrites by a running worker
HEARTBEAT_S = 5

# seconds a cancelled worker gets to exit on SIGTERM, and then on SIGKILL
_CANCEL_GRACE_S = 10

# file in a result directory naming the run its sampler files belong to
RUN_MARKER = 'bayspec_run.json'
_RUN_KEYS = ('fit_hash', 'infer', 'free_params', 'sampler', 'settings', 'seed', 'init_values')

# seconds a job may stay 'running' without a pid while its worker starts
_START_GRACE_S = 30

# serialises status rewrites of the threads of one process; status.lock does so across processes
_STATUS_LOCK = threading.Lock()


def job_dir_of(workdir, job_id):
    """Return the directory of job ``job_id`` in ``workdir``.

    Raises:
        ValueError: If ``job_id`` is not a valid name, so no id can point
            outside ``jobs/``.
    """

    check_name(job_id)

    return os.path.join(workdir, 'jobs', job_id)


def write_json(path, obj):
    """Write ``obj`` as JSON to ``path`` atomically."""

    tmp_path = f'{path}.{os.getpid()}.{threading.get_ident()}.tmp'
    with open(tmp_path, 'w') as f:
        json.dump(obj, f, indent=4)
    os.replace(tmp_path, path)


def read_json(path):
    """Read a JSON file."""

    with open(path) as f:
        return json.load(f)


def write_plan(job_dir, plan):
    """Create ``job_dir`` and write ``plan.json`` plus a ``planned`` status."""

    os.makedirs(job_dir, exist_ok=True)
    write_json(os.path.join(job_dir, 'plan.json'), plan)
    write_json(os.path.join(job_dir, 'status.json'), {'state': 'planned'})


def read_plan(job_dir):
    """Read ``plan.json`` of a job.

    Raises:
        ValueError: If the directory holds no plan.
    """

    path = os.path.join(job_dir, 'plan.json')
    if not os.path.exists(path):
        raise ValueError(f'no sampling plan in {job_dir}')

    return read_json(path)


def check_result_dir(plan):
    """Refuse a result directory that holds sampler files of a different run.

    Samplers resume from the files in ``plan['savepath']``. They may do so
    only for the same run: same fit, inference, free parameters, sampler,
    settings, seed and start values, as recorded in ``RUN_MARKER``.

    Raises:
        ValueError: If the directory holds files and no marker of this run.
    """

    savepath = plan['savepath']
    if not os.path.isdir(savepath) or not os.listdir(savepath):
        return
    marker = os.path.join(savepath, RUN_MARKER)
    identity = json.loads(json.dumps({k: plan[k] for k in _RUN_KEYS}))
    if os.path.exists(marker) and read_json(marker) == identity:
        return
    raise ValueError(
        f'{savepath} already holds sampler files from a different run, which the sampler '
        'would resume; choose another name, or ask the user to remove that directory'
    )


def write_run_marker(plan):
    """Record in the result directory which run its sampler files belong to."""

    os.makedirs(plan['savepath'], exist_ok=True)
    write_json(os.path.join(plan['savepath'], RUN_MARKER), {k: plan[k] for k in _RUN_KEYS})


def read_raw_status(job_dir):
    """Read ``status.json`` as written, or ``None`` when the job has none."""

    path = os.path.join(job_dir, 'status.json')

    return read_json(path) if os.path.exists(path) else None


def now_iso():
    """Return the current UTC time as an ISO-8601 string."""

    return datetime.now(timezone.utc).isoformat(timespec='seconds')  # noqa: UP017


@contextlib.contextmanager
def _lock_status(job_dir):
    """Hold the status lock of ``job_dir`` for this thread and for other processes."""

    with _STATUS_LOCK, open(os.path.join(job_dir, 'status.lock'), 'a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def update_status(job_dir, **fields):
    """Merge ``fields`` into ``status.json`` and stamp ``updated``.

    The session and the worker both rewrite the file, so every rewrite
    holds ``status.lock``; neither can lose the other's update.
    """

    with _lock_status(job_dir):
        status = read_raw_status(job_dir) or {}
        status.update(fields, updated=now_iso())
        write_json(os.path.join(job_dir, 'status.json'), status)

    return status


def claim_job(job_dir, pid):
    """Record ``pid`` as the job's worker unless the job was stopped before it started.

    Returns:
        Whether the job still runs and now belongs to ``pid``.
    """

    with _lock_status(job_dir):
        status = read_raw_status(job_dir) or {}
        if status.get('state') != 'running':
            return False
        status.update(pid=pid, phase='building', elapsed=0.0, updated=now_iso())
        write_json(os.path.join(job_dir, 'status.json'), status)

    return True


def _end_running(job_dir, pid, **fields):
    """Merge ``fields`` into the status only while the job still runs under ``pid``.

    The state is read again under ``status.lock``, so a worker that claimed
    the job, finished or failed since the caller looked keeps its status.

    Returns:
        The status after the call, unchanged when the job moved on.
    """

    with _lock_status(job_dir):
        status = read_raw_status(job_dir) or {}
        if status.get('state') != 'running' or status.get('pid') != pid:
            return status
        status.update(fields, updated=now_iso())
        write_json(os.path.join(job_dir, 'status.json'), status)

    return status


def _elapsed_seconds_since(stamp):
    """Return the seconds since an ISO-8601 time stamp, or infinity without one."""

    if stamp is None:
        return float('inf')
    elapsed = datetime.now(timezone.utc) - datetime.fromisoformat(stamp)  # noqa: UP017

    return elapsed.total_seconds()


def is_alive(pid):
    """Return whether process ``pid`` of this user is running.

    Reaps the process first when it is an exited child of this process, so a
    finished worker is not mistaken for a live zombie. A process of another
    user counts as not running: it cannot be one of our workers.
    """

    try:
        done, _ = os.waitpid(pid, os.WNOHANG)
        if done == pid:
            return False
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return False

    return True


def is_worker(pid, job_dir):
    """Return whether ``pid`` is the live sampling worker of ``job_dir``.

    A recorded pid outlives its process: after a crash or a reboot it may
    belong to another program, which must neither keep the job ``running``
    nor receive our signals. The worker's command line ends with its job
    directory, compared by real path so that two sessions with the same job
    name differ while a symlinked session path still matches; ``-ww`` keeps
    ``ps`` from cutting long command lines.
    """

    if not is_alive(pid):
        return False
    listing = subprocess.run(
        ['ps', '-ww', '-o', 'command=', '-p', str(pid)], capture_output=True, text=True, check=False
    )
    command = listing.stdout.strip()
    marker = 'bayspec.session.worker '
    if marker not in command:
        return False
    worker_dir = command.split(marker, 1)[1]

    return os.path.realpath(worker_dir) == os.path.realpath(job_dir)


def spawn_worker(job_dir):
    """Start the sampling worker for ``job_dir`` in its own process group.

    The worker writes everything it prints to ``stdout.log`` and imports
    the same bayspec as this process (``PYTHONPATH`` points at it), so a
    site-packages copy cannot shadow the one being developed.

    The job is marked ``running`` before the worker starts, and its pid is
    filled in afterwards only while the job still runs without one: a
    worker that already finished, failed or wrote its own pid keeps its
    status.

    Returns:
        The worker's pid.
    """

    import bayspec

    package_parent = os.path.dirname(os.path.dirname(os.path.abspath(bayspec.__file__)))
    paths = [package_parent] + [
        entry for entry in os.environ.get('PYTHONPATH', '').split(os.pathsep) if entry
    ]
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(paths), 'MPLBACKEND': 'Agg'}
    update_status(
        job_dir, state='running', phase='starting', started=now_iso(), pid=None, error=None
    )
    with open(os.path.join(job_dir, 'stdout.log'), 'ab') as log:
        process = subprocess.Popen(
            [sys.executable, '-m', 'bayspec.session.worker', job_dir],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )
    with _lock_status(job_dir):
        status = read_raw_status(job_dir)
        if status['state'] == 'running' and status.get('pid') is None:
            status.update(pid=process.pid, updated=now_iso())
            write_json(os.path.join(job_dir, 'status.json'), status)

    return process.pid


def read_status(job_dir):
    """Read a job's status, marking a vanished worker as failed.

    A job still starting (no pid yet) counts as alive for ``_START_GRACE_S``
    seconds after it was started. The job is marked failed only if it still
    runs under the pid that was checked (see :func:`_end_running`).

    Raises:
        ValueError: If the directory holds no job.
    """

    status = read_raw_status(job_dir)
    if status is None:
        raise ValueError(f'no sampling job in {job_dir}')
    if status['state'] != 'running':
        return status
    pid = status.get('pid')
    if pid is None and _elapsed_seconds_since(status.get('started')) < _START_GRACE_S:
        return status
    if pid is not None and is_worker(pid, job_dir):
        return status
    error = (
        'the worker stopped without reporting (killed, out of memory, or the computer '
        'restarted); see stdout.log'
    )

    return _end_running(job_dir, pid, state='failed', error=error)


def _signal_group(pid, signum):
    """Send ``signum`` to the process group led by ``pid``, ignoring a gone group."""

    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signum)


def cancel(job_dir):
    """Stop a running worker: SIGTERM to its group, then SIGKILL after a grace period.

    Sampler checkpoint files stay in the result directory, so planning the
    same run again resumes from them.

    The pid is read under ``status.lock``: a job not yet claimed is
    cancelled there, so its worker's :func:`claim_job` fails, and a job a
    worker claimed meanwhile has that worker stopped. A job that finished
    while the signals were sent keeps its final state.

    Returns:
        The new status.
    """

    status = read_status(job_dir)
    if status['state'] != 'running':
        return status

    with _lock_status(job_dir):
        status = read_raw_status(job_dir)
        if status['state'] != 'running':
            return status
        pid = status.get('pid')
        if pid is None:
            status.update(state='cancelled', updated=now_iso())
            write_json(os.path.join(job_dir, 'status.json'), status)
            return status
    for signum in (signal.SIGTERM, signal.SIGKILL):
        _signal_group(pid, signum)
        deadline = time.monotonic() + _CANCEL_GRACE_S
        while is_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        if not is_alive(pid):
            break

    return _end_running(job_dir, pid, state='cancelled')


def read_log_tail(job_dir, nline=20):
    """Return the last ``nline`` lines of a job's ``stdout.log``."""

    path = os.path.join(job_dir, 'stdout.log')
    if not os.path.exists(path):
        return []
    with open(path, 'rb') as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 8192))
        text = f.read().decode('utf-8', errors='replace')

    return [line for line in text.splitlines() if line.strip()][-nline:]
