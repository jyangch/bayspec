"""Job directories for background sampling runs.

A job lives in ``<workdir>/jobs/<job_id>/`` (the job id is the result name):

- ``plan.json``: what will run, written by ``Session.plan_sampling``;
- ``status.json``: ``state`` (``planned``, ``running``, ``done``, ``failed``,
  ``cancelled``) and progress, written by the session and the worker;
- ``summary.json``: the posterior summary, written by the worker on success;
- ``stdout.log``: everything the worker printed.

Every file is written atomically, so a reader never sees half a file.
"""

import contextlib
from datetime import datetime, timezone
import json
import os
import signal
import subprocess
import sys
import time

PLAN_FORMAT = 'bayspec-plan'
PLAN_VERSION = 1

# seconds between status rewrites by a running worker
HEARTBEAT_S = 5

# seconds a cancelled worker gets to exit on SIGTERM before SIGKILL
_CANCEL_GRACE_S = 10


def job_dir_of(workdir, job_id):
    """Return the directory of job ``job_id`` in ``workdir``."""

    return os.path.join(workdir, 'jobs', job_id)


def write_json(path, obj):
    """Write ``obj`` as JSON to ``path`` atomically."""

    tmp = f'{path}.{os.getpid()}.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=4)
    os.replace(tmp, path)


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


def read_raw_status(job_dir):
    """Read ``status.json`` as written, or ``None`` when the job has none."""

    path = os.path.join(job_dir, 'status.json')

    return read_json(path) if os.path.exists(path) else None


def now_iso():
    """Return the current UTC time as an ISO-8601 string."""

    return datetime.now(timezone.utc).isoformat(timespec='seconds')  # noqa: UP017


def update_status(job_dir, **fields):
    """Merge ``fields`` into ``status.json`` and stamp ``updated``."""

    status = read_raw_status(job_dir) or {}
    status.update(fields, updated=now_iso())
    write_json(os.path.join(job_dir, 'status.json'), status)

    return status


def is_alive(pid):
    """Return whether process ``pid`` is running.

    Reaps the process first when it is an exited child of this process, so a
    finished worker is not mistaken for a live zombie.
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
        return True

    return True


def spawn_worker(job_dir):
    """Start the sampling worker for ``job_dir`` in its own process group.

    The worker writes everything it prints to ``stdout.log`` and imports
    the same bayspec as this process (``PYTHONPATH`` points at it), so a
    site-packages copy cannot shadow the one being developed.

    Returns:
        The worker's pid.
    """

    import bayspec

    package_parent = os.path.dirname(os.path.dirname(os.path.abspath(bayspec.__file__)))
    paths = [package_parent] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p]
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(paths), 'MPLBACKEND': 'Agg'}
    with open(os.path.join(job_dir, 'stdout.log'), 'ab') as log:
        process = subprocess.Popen(
            [sys.executable, '-m', 'bayspec.session.worker', job_dir],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )
    update_status(job_dir, state='running', pid=process.pid, phase='starting', started=now_iso())

    return process.pid


def read_status(job_dir):
    """Read a job's status, marking a vanished worker as failed.

    Raises:
        ValueError: If the directory holds no job.
    """

    status = read_raw_status(job_dir)
    if status is None:
        raise ValueError(f'no sampling job in {job_dir}')
    if status['state'] != 'running' or is_alive(status['pid']):
        return status

    # the worker may have finished between the two reads
    status = read_raw_status(job_dir)
    if status['state'] == 'running':
        status = update_status(job_dir, state='failed', error='worker exited without reporting')

    return status


def cancel(job_dir):
    """Stop a running worker: SIGTERM to its group, then SIGKILL after a grace period.

    Sampler checkpoint files stay in the result directory, so planning the
    same run again resumes from them.

    Returns:
        The new status.
    """

    status = read_status(job_dir)
    if status['state'] != 'running':
        return status

    pid = status['pid']
    _signal_group(pid, signal.SIGTERM)
    deadline = time.monotonic() + _CANCEL_GRACE_S
    while is_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    if is_alive(pid):
        _signal_group(pid, signal.SIGKILL)
        while is_alive(pid):
            time.sleep(0.1)

    return update_status(job_dir, state='cancelled')


def _signal_group(pid, signum):
    """Send ``signum`` to the process group led by ``pid``, ignoring a gone group."""

    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, signum)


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
