---
name: bayspec
description: Fit, compare, and plot X-ray and gamma-ray spectra (GRBs, transients, OGIP PHA I/II and Fermi-GBM data) with bayspec 0.5+, via bayspec MCP tools or standalone Python scripts.
---

# bayspec Spectral Fitting

Use this skill whenever the user wants to load high-energy spectral files,
build and fit spectral models, run Bayesian posterior sampling, compare
candidate models, compute fluxes or upper limits, or write/extend `bayspec`
analysis scripts.

## Choose Your Mode

- **MCP tools (`bayspec_*`) — default for interactive fitting.** Use MCP
  tools for single-spectrum or multi-detector joint fits, exploratory model
  comparisons, and whenever the client cannot run local Python code. Every
  step is validated, persisted to `session.json`, plots are returned inline,
  and the session can be exported to a reproducible script at any point.
- **Standalone Python scripts (`bayspec` API).** Use scripts for batch
  time-resolved slice loops, custom user models, XSPEC/astromodels models
  (not exposed in MCP v1), or publication-layout figures. If an MCP session
  already exists, start from `bayspec_export_script` instead of rewriting
  from scratch.

## Topic Guides

Read `references/protocol.md` before the first tool call. Fetch the other
guides on demand via `bayspec_get_guide(topic)` or resource
`bayspec://skill/<topic>`:

| Topic | Read when |
|---|---|
| `protocol` | **Always first** — user decisions, tool sequence, checks, repair mode, overwrite guard. |
| `data` | Inspecting FITS files, picking `notc`, `stat` (`pgstat`/`cstat`/`pstat`/`gstat`), `grpg` vs `rebn`, PHA II rows, or `sf`/`bf`/`rf`. |
| `models` | Choosing empirical or physical models (`pl` -> `cpl` -> `band` -> `+bb` -> synchrotron), absorption, `vfv_peak`, cross-calibration, and priors. |
| `sampling` | Choosing and configuring a sampler (`ultranest`, `dynesty`, `multinest`, `nautilus`, `emcee`), running/polling/cancelling background jobs, and judging convergence. |
| `results` | Interpreting posteriors, goodness-of-fit, model comparison (`lnZ`, `BIC`, `AICc`, `WAIC`, `LOO`), fluxes, upper limits, and reporting results. |
| `scripting` | Deciding when to leave MCP for Python, continuing from an exported script, or writing `bayspec 0.5+` scripts directly. |
