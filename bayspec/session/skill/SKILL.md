---
name: bayspec
description: Fit X-ray and gamma-ray spectra (GRBs, transients, OGIP PHA and Fermi GBM data) with bayspec, through the bayspec MCP tools or by writing bayspec scripts.
---

# bayspec spectral fitting

Use this skill when a user wants to fit, compare or plot high-energy
spectra with bayspec: load spectrum, background and response files, build
a model such as `cpl` or `tbabs*(cpl+bb)`, fit it, and report the result.

## Two ways to work

- **MCP tools** (`bayspec_*`). The default for an ordinary fit, and the
  only way in clients that cannot run code. Each tool checks its inputs,
  records every step in the session directory, and can export the work
  as a script.
- **Scripts.** For batches of time slices, custom models or paper
  figures, write a bayspec script. If the user already has an MCP
  session, start from `bayspec_export_script` rather than writing a new
  script from scratch.

## References

Read `references/protocol.md` before the first tool call. It says which
choices belong to the user and the order of the tools.

| Topic | Read it when |
|---|---|
| `protocol` | Always, first. |
