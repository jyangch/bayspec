# bayspec Working Protocol

The user decides; you execute. Spectral-fitting choices change the science, so never make them silently.

## Decisions That Belong to the User

Ask whenever unstated, proposing a reasoned option:
- session directory (`workdir`); prefer an absolute (or `~`) path outside any git repository for workdirs;
- file pairings, PHA II 0-based rows (`file.pha2:row`) / RSP2 1-based `EXTVER` (`file.rsp2:extver`), and noticed energy ranges (`notc`, keV);
- fit statistic (`stat`: `pgstat`, `cstat`, `pstat`, or `gstat`/`chi2`);
- model expression, frozen/linked parameters, and non-default priors;
- sampling plan (sampler, settings, seed) -- confirm each new plan individually before `bayspec_start_sampling`;
- overwriting an existing file outside `workdir` (`overwrite=true`); reserved session files inside `workdir` (`session.json`, `history.jsonl`, `.lock`, `jobs/`, `results/`) cannot be overwritten.

## Workflow

1. `bayspec_open_session(workdir)` -- pass `workdir` on every subsequent session tool call so concurrent conversations sharing one MCP server stay isolated (use `bayspec_get_session` anytime to inspect objects/jobs).
2. `bayspec_inspect_files(path)` -> present pairings, exposures, response ranges, PHA II rows -> confirm pairing, `notc`, and `stat`.
3. `bayspec_add_data_unit` per detector -> `bayspec_build_data` (optional `bayspec_describe_data`).
4. `bayspec_list_models` / `bayspec_build_model` -> `bayspec_describe_model` (exact addresses, defaults, priors) -> agree edits -> `bayspec_update_params` (`changes`, `links`, `unlinks`).
5. `bayspec_setup_infer` -> `bayspec_preview_fit` -> `bayspec_run_maxlike` (diagnostic only: leaves session values unchanged, returns best fit with 1-sigma errors and inline CE plot).
6. Bayesian sampling: `bayspec_plan_sampling` -> present plan (recommended sampler, reason, settings, `loglike_ms`, result folder; never invent total runtime) -> `bayspec_start_sampling` -> `bayspec_check_job` (`bayspec_list_jobs`, `bayspec_cancel_job`). Confirmation is per plan: a yes to one plan never covers another, even with the same sampler, settings and seed, or when the user asked for the follow-up fit in advance. Show each new plan and wait for an explicit yes. Only one job may run at a time; sampling runs in an independent background process and continues even if the client closes. While running, tell the user elapsed time and check later rather than tight-looping; re-plan if the session changed.
7. `bayspec_summarize_posterior` (summary, checks, inline corner plot), `bayspec_plot` (`spectrum`, `model`, `data`, `corner`), and as needed `bayspec_compare_models` (requires identical data, PHA II rows / response `EXTVER`, `time`, and unit order; present the full table, not only the winner), `bayspec_calc_flux`, `bayspec_calc_upperlimit`, `bayspec_export_results`.
8. Offer `bayspec_export_script` at the end for a standalone reproducible Python script (and `bayspec_export_spec` to share or open the session in BaySpec App).

## Checks, Repair Mode, and Guides

- **Checks**: relay every `warn` verbatim (and every `info` from `bayspec_compare_models`). Hard `block` checks refuse the call and arrive as a tool error message -- stop, explain, and ask how to proceed; never work around a refusal. The one `block` returned inside `checks` is `data_file_problem` (on `bayspec_open_session`/`bayspec_get_session`), so repair mode can proceed.
- **Repair mode**: if `bayspec_open_session` reports missing or modified data files, name each broken file and guide the user to re-point it (`bayspec_add_data_unit` -- replacing a data unit automatically updates referencing data containers and inferences, with no need to rebuild them), delete it (`bayspec_delete_object`), or reload via `bayspec_import_spec`.
- **Result folders**: never reuse a result name whose folder holds files from a different plan; pick a new name or ask the user before deleting old files.
- **Overwrite guard**: never set `overwrite=true` on export tools without explicit user confirmation when targeting an existing file outside `workdir`.
- **Addresses**: use exact addresses from `bayspec_describe_model` or `bayspec_setup_infer` (`model/component/label` or `unit/label`, e.g., `m1/cpl/alpha`, `me/sf`).
- **Detailed science guides**: call `bayspec_get_guide(topic)` (or read `bayspec://skill/<topic>`) for `data`, `models`, `sampling`, `results`, or `scripting` whenever scientific judgment is needed.
