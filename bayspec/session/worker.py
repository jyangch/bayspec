"""Run one sampling job in a detached process.

Usage: ``python -m bayspec.session.worker <job_dir>``. ``job.spawn_worker``
starts it with stdout and stderr sent to ``<job_dir>/stdout.log``. The
worker rebuilds the fit from the plan's frozen snapshot, runs the sampler,
writes ``summary.json`` and ends with ``status.json`` ``state`` set to
``done`` or ``failed``. A heartbeat thread rewrites ``status.json`` every
``job.HEARTBEAT_S`` seconds while it runs.
"""

import os
import sys
import threading
import time
import traceback

import matplotlib
import numpy as np

# a worker draws no window; bayspec may import pyplot before this module, so force Agg
matplotlib.use('Agg')


def run_job(job_dir):
    """Run the plan in ``job_dir`` and write its summary and checks.

    Returns:
        ``{'summary', 'checks'}`` as written to ``summary.json``.

    Raises:
        ValueError: If ``emcee`` start values fall outside the prior support.
    """

    from ..infer import BayesInfer
    from . import job
    from .build import build_objects
    from .model import list_param_addresses
    from .result import summarize_posterior

    plan = job.read_plan(job_dir)
    objects = build_objects(plan['spec'])
    infer = BayesInfer(objects['infers'][plan['infer']])
    if plan['init_values']:
        rows = dict(list_param_addresses(objects['models'], objects['data_units']))
        for address, value in plan['init_values'].items():
            rows[address].val = value
    if plan['sampler'] == 'emcee':
        theta = [par.val for par in infer.free_par.values()]
        if not np.isfinite(infer.calc_logprior(theta)):
            raise ValueError(
                'the start values lie outside the prior support, so emcee walkers would never '
                'move; fix the values or priors and plan again'
            )

    job.update_status(job_dir, phase='sampling')
    sampler = getattr(infer, plan['sampler'])
    posterior = sampler(
        **plan['settings'],
        savepath=plan['savepath'],
        random_seed=plan['seed'],
        resume=True,
    )

    job.update_status(job_dir, phase='summarizing')
    summary, checks = summarize_posterior(
        posterior, plan['free_params'], plan['sampler'], plan['savepath']
    )
    report = {'summary': summary, 'checks': checks}
    job.write_json(os.path.join(job_dir, 'summary.json'), report)

    return report


def beat(job_dir, stop, started):
    """Rewrite ``status.json`` every heartbeat until ``stop`` is set."""

    from . import job

    while not stop.wait(job.HEARTBEAT_S):
        job.update_status(
            job_dir,
            elapsed=round(time.monotonic() - started, 1),
            log_tail=job.read_log_tail(job_dir),
        )


def main(job_dir):
    """Run the job with a heartbeat and record how it ended."""

    from . import job

    started = time.monotonic()
    plan = job.read_plan(job_dir)
    resumed = os.path.isdir(plan['savepath']) and any(
        f != job.RUN_MARKER for f in os.listdir(plan['savepath'])
    )
    if not job.claim_job(job_dir, os.getpid()):
        print(f'job in {job_dir} was stopped before its worker started', flush=True)
        return 1

    stop = threading.Event()
    heart = threading.Thread(target=beat, args=(job_dir, stop, started), daemon=True)
    heart.start()
    try:
        run_job(job_dir)
    except Exception as exc:
        traceback.print_exc()
        error = f'{type(exc).__name__}: {exc}'
        if resumed:
            error += (
                f' (the run resumed from files in {plan["savepath"]}; if they are left over '
                'from a killed run, plan again under a new name or remove that directory)'
            )
        state = {'state': 'failed', 'error': error}
    else:
        state = {'state': 'done', 'phase': 'done'}
    stop.set()
    heart.join()
    sys.stdout.flush()
    job.update_status(
        job_dir,
        **state,
        elapsed=round(time.monotonic() - started, 1),
        log_tail=job.read_log_tail(job_dir),
    )

    return 0 if state['state'] == 'done' else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
