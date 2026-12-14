"""Job directories for background sampling runs.

A job lives in ``<workdir>/jobs/<job_id>/`` (the job id is the result name):

- ``plan.json``: what will run, written by ``Session.plan_sampling``;
- ``status.json``: ``state`` (``planned``, ``running``, ``done``, ``failed``,
  ``cancelled``) and progress, written by the session and the worker;
- ``summary.json``: the posterior summary, written by the worker on success;
- ``stdout.log``: everything the worker printed.

Every file is written atomically, so a reader never sees half a file.
"""

import json
import os

PLAN_FORMAT = 'bayspec-plan'
PLAN_VERSION = 1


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
