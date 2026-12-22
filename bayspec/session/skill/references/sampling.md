# Bayesian Sampling, Background Jobs, and Convergence

Use this guide when choosing a sampler, reviewing a sampling plan, running
background sampling jobs, or assessing posterior convergence.

## 1. Before Sampling

1. Run `bayspec_run_maxlike` first to verify that the data, energy ranges,
   model, and priors produce a sensible fit. It returns best-fit values with
   1-sigma `errors` (and asymmetric `minos_errors` for `iminuit`) plus an
   inline CE fit plot without changing session parameter values.
2. Call `bayspec_get_capabilities` if you need to check which samplers
   (`ultranest`, `nautilus`, `dynesty`, `multinest`, `emcee`), plotting
   backends, and CPU cores are available on this machine.

## 2. Choosing a Sampler

`bayspec_plan_sampling` measures three `calc_loglike` evaluations and
recommends an installed sampler based on free-parameter dimension (`nfree`)
and single-likelihood cost (`loglike_ms`):

- **`nfree == 1`**: `nautilus` cannot run (raises a `ValueError` requiring at
  least 2 free parameters). Even for slow 1-D likelihoods, `plan_sampling`
  falls back to `ultranest` (then `dynesty`, `multinest`, or `emcee` if only
  `emcee` is installed, noting that `emcee` does not compute `lnZ`).
- **`nfree <= 5` and `loglike_ms < 5` ms** (typical empirical models like
  `pl`, `cpl`, `band`, `tbabs*cpl`): recommends **`ultranest`** (alternatives:
  `dynesty`, `multinest`).
- **`nfree >= 6` or `loglike_ms >= 5` ms** (multi-component models or
  physical synchrotron models such as `eatssync`, `uzsync`, `zxhsync`,
  `katu`): recommends **`nautilus`**, whose ~15–70 s neural-network training
  overhead pays off once likelihoods are slow or higher-dimensional.

| Sampler | Key settings & defaults | Evidence `lnZ`? | Practical notes |
|---|---|---|---|
| `ultranest` | `nlive=400`, `dlogz=0.5`, `step_sampler=None`, `n_workers=1` | Yes | Robust reactive nested sampling. For curved/banana posteriors in $\ge 5$–$6$ D, consider `step_sampler='slice'`. Note: `n_workers > 1` does not speed up `step_sampler='slice'` (single-point proposals; use MPI in scripts for slice scaling). |
| `dynesty` | `nlive=500`, `dynamic=False`, `sample='auto'`, `dlogz=0.5`, `n_workers=1` | Yes | Static nested sampling by default; set `dynamic=True` when higher posterior sample density matters more than pure evidence accuracy. |
| `nautilus` | `nlive=1000`, `neff=3000`, `n_workers=1` | Yes | Importance nested sampling; requires `nfree >= 2`. Best default for slow physical models and higher dimensions. |
| `multinest` | `nlive=500`, `max_iter=None`, `ins=True` | Yes | Requires optional `pymultinest` + MultiNest C/Fortran library. Set `ins=False` if parameters press against hard prior boundaries and INS evidence diverges (`Posterior.load` honours `ins=False`). |
| `emcee` | `nstep=3000`, `discard=500`, `n_workers=1` | **No** | Affine-invariant ensemble MCMC starting near `init_values`. Fast for unimodal posteriors, but cannot compute `lnZ` and struggles with separated modes. |

## 3. Plan, Confirm, Run, Poll, Cancel/Resume

1. **Plan**: call `bayspec_plan_sampling(infer, sampler=None, settings=None,
   name=None, seed=42)`.
   - `settings` accepts the sampler's own arguments; `savepath`, `resume`,
     `random_seed`, and `verbose` are managed by the session and rejected if
     passed in `settings`.
   - `name` defaults to `<infer>_<sampler>` and cannot collide with a local
     model name, an existing session object, a non-posterior result, or a
     `running`/`done` job.
   - **Start values (`init_values`)**: adopted from the newest `maxlike` fit of
     the same `infer` only if its `free_params` match and every value lies
     inside the current prior support (otherwise `init_values=None` with
     `heuristic:no_maxlike_prefit`). For `emcee`, if the starting values still
     fall outside the prior support, the worker fails immediately (`start
     values lie outside the prior support`).
   - **High-dimensional warning (`heuristic:high_dim_multimodal`)**: emitted
     when `nfree >= 6` — ask the user whether to expect multimodality before
     confirming the sampler and live-point budget.
   - **Result-folder ownership (`bayspec_run.json`)**: `results/<name>/`
     records which plan owns its checkpoint files (fit, inference, free
     parameters, sampler, settings, seed, and start values). Deleting a
     posterior with `bayspec_delete_object` keeps `results/<name>/` on disk; if
     that folder holds files from a *different* plan (any change in inference,
     priors, settings, seed, or start values), `plan_sampling`/`start_sampling`
     refuses rather than silently reusing old samples — pick a new name or ask
     the user whether they want to delete the old folder (never delete result
     folders on your own).
   - Present the full plan (`plan_id`, `sampler`, `recommended`, `reason`,
     `settings`, `seed`, `free_params`, `init_values`, `loglike_ms`,
     `savepath`, and every `warn`) and wait for an explicit yes. Confirmation
     is strictly **per plan**: a yes to one plan never covers a subsequent
     plan, even with identical settings or when the user asked for the
     follow-up fit in advance. **Never invent a total runtime estimate.**
2. **Start**: call `bayspec_start_sampling(plan_id, wait=False)` (or
   `wait=True` to wait up to 30 s for fast fits; if still running it returns
   `state='running'` without cancelling).
   - Sampling runs in a detached worker subprocess (`stdout.log` isolated from
     MCP stdio). Only **one** job may run per workdir at a time.
   - If the session changed after planning, `start_sampling` refuses — call
     `bayspec_plan_sampling` again and re-confirm.
3. **Poll & recover**: call `bayspec_check_job(job_id)` or
   `bayspec_list_jobs()`.
   - Workers write a heartbeat every 5 s (`elapsed`, `phase`, `log_tail`).
     While `state == 'running'`, report elapsed time to the user and check
     again later rather than polling in a tight loop.
   - Jobs survive MCP client restarts; worker liveness checks the process
     command line (so laptop sleep does not cause false timeouts, and a
     rebooted/reused PID is safely reported `state='failed'` with `job_failed`
     and `"the worker stopped without reporting (killed, out of memory, or the
     computer restarted); see stdout.log"` without signalling unrelated
     processes).
   - When `state == 'done'`, both `check_job` and `list_jobs` register the
     posterior once in `session.json` (and relay registration warnings such as
     `job_name_taken` or `job_orphaned`). However, only `check_job` (as well
     as `start_sampling(wait=True)` and `summarize_posterior`) relays all
     posterior convergence and fit warnings — and `check_job` also returns the
     corner plot inline. Whenever `list_jobs` shows a newly finished job,
     follow up with `bayspec_check_job(job_id)` or
     `bayspec_summarize_posterior(name)` so no convergence warnings are missed.
   - Job-stage warnings to relay verbatim:
     - `job_failed`: worker stopped or raised an error (inspect `error` and
       `log_tail`).
     - `job_orphaned`: job finished, but its inference was deleted or its
       sampled inputs changed beforehand, so it cannot be registered as a
       result; remove the orphaned job record with
       `bayspec_delete_object(job_id)` to free its name (its files under
       `results/<job_id>` stay on disk).
     - `job_name_taken`: job finished, but another object or non-posterior
       result now holds its name, so it is not registered (its files stay in
       `jobs/<job_id>`).
     - `plot_failed`: the fit or job step committed, only the inline figure
       failed to render.
4. **Cancel & resume**: call `bayspec_cancel_job(job_id)` only when the user
   asks. Checkpoints are preserved so restarting the *same* `plan_id` after
   `failed` or `cancelled` resumes (`resume=True`). If a forced kill corrupted
   an in-progress checkpoint and resume fails, re-plan under a new name or
   ask the user to delete the interrupted folder.

## 4. Assessing Convergence (Verified Diagnostics)

**Never compute Gelman–Rubin or rank-normalized $\widehat{R}$ on a single
`emcee` ensemble or a nested-sampling run.**

- Why: rank-normalized split-$\widehat{R} < 1.01$ and Bulk/Tail-ESS $> 400$
  (Vehtari et al. 2021, *Bayesian Analysis* 16, 667–718, Sec. 2 & 3.2) require
  multiple **independent** MCMC chains. `emcee` walkers interact inside one
  ensemble and are not independent (`emcee` official `tutorials/autocorr`
  explicitly forbids computing Gelman–Rubin across walkers in one ensemble);
  nested samplers produce weighted draws mapped to a single chain (`chain=1`).

Use the sampler-appropriate diagnostics returned by
`bayspec_summarize_posterior`:

- **Nested samplers (`ultranest`, `dynesty`, `nautilus`, `multinest`)**:
  - `nested_not_converged` (`warn`): emitted when `multinest` writes
    `1-max_iter_warning.txt` or a sampler's stats file reports
    `converged=false` — increase live points or call budget and re-run under a
    new result name (or ask the user before deleting the old result folder).
    (Note: when `nautilus` stops short of its stopping criterion, it raises an
    error and finishes as `state='failed'` with `job_failed`. Restarting the
    *same* `plan_id` only resumes with unchanged `settings`; increasing
    `nlive`/`neff`/`n_like_max` creates a different plan, so re-plan under a
    new `name` or ask the user before removing the old folder.)
  - `low_ess` (`warn`): Kish effective sample size
    $\text{ESS} = (\sum w_i)^2 / \sum w_i^2 < 400$ (Buchner 2023, *Statistics
    Surveys* 17, 169–215 for Kish ESS; Vehtari et al. 2021 Sec. 2 /
    `ultranest` default `min_ess=400` target for stable tail quantiles and
    MCSE; checked for `ultranest`, `dynesty`, and `nautilus` — not currently
    checked for `multinest`) — increase `nlive` (or `neff` for `nautilus`, or
    `dynamic=True` for `dynesty`).
  - `heuristic:large_lnz_err` (`warn`): `lnZ_err > 0.5` (contributes $> 1$
    uncertainty to $2\ln B$ from a single model) — increase `nlive` or tighten
    `dlogz` before drawing strong Bayes-factor conclusions.
- **`emcee`**:
  - `emcee_short_chain` (`warn`): `1-autocorr_time.json` is missing
    (`AutocorrError`) or chain length $N < 50\,\max(\tau)$ (`emcee` official
    `tutorials/autocorr` default `tol=50`) — increase `nstep` and re-run.
  - `heuristic:emcee_burnin` (`warn`): `discard < 2 * max(tau)` (`emcee`
    official `tutorials/monitor` rule of thumb) — increase `discard` to remove
    burn-in transient.
