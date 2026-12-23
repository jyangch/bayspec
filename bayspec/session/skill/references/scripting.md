# Working with bayspec Python Scripts

Use this guide when deciding between MCP tools and Python scripts, extending
a script exported from an MCP session, or writing standalone `bayspec 0.5+`
code directly.

## 1. When to Use MCP Tools vs Scripts

| Task | Recommended mode | Reason |
|---|---|---|
| Single spectrum or multi-detector joint fit | **MCP tools** | Interactive checks, inline plots, session snapshot, reproducible export. |
| Exploratory model comparison (`pl`/`cpl`/`band`/`+bb`) | **MCP tools** | Enforces identical-data guard and verified comparison scales automatically. |
| Batch time-resolved spectroscopy (many time slices) | **Python script** | Loop over slice folders (`int%02d`), fan out jobs cleanly. |
| XSPEC (`XS_*`) or astromodels (`AS_*`) models | **Python script** | Not exposed in MCP v1 (requires HEASoft / astromodels environment). |
| Custom Python `Model` subclasses or `BalrogResponse` | **Python script** | MCP never executes arbitrary user code (`exec` is disabled by design). |
| MPI multi-rank nested sampling (`mpirun`) | **Python script** | Needed for multi-node or `ultranest` `step_sampler='slice'` parallel scaling. |
| Publication-layout multi-panel figures | **Python script** | Full control over `matplotlib` gridspec, fonts, annotations, and panel labels. |

## 2. Continuing from an MCP Session

If the user already has an MCP session, **always start from
`bayspec_export_script`** rather than writing a new script from scratch. The
exported script preserves:

- exact absolute data paths (and PHA II `:row` / RSP2 `:extver` selectors), `notc`, `stat`,
  `grpg`, `rebn`, `time`, and `weight`;
- exact model expressions, shared component references, and rebuild order
  (`cfg -> links -> priors/values/frozen`);
- `init_values`, sampler settings, and explicit `random_seed` (with
  `if __name__ == '__main__':` when `n_workers > 1`), reproducing the session
  posterior bit-for-bit on `n_workers=1`;
- relative `./bayspec_results` output directory so the script runs cleanly
  from any working directory.

Watch for the `script_differs_from_posterior` warn: if session settings were
edited after a posterior was sampled, the exported script reflects the current
session settings rather than that earlier posterior's frozen plan. Modify the
exported script incrementally (e.g., parameterizing slice index `sys.argv[1]`,
swapping in `XS_*` components, or adding custom plots) instead of rewriting
the data/model setup.

## 3. `bayspec 0.5+` API Quick Reference

### Imports

```python
from bayspec import Data, DataUnit, Pair, MaxLikeFit, BayesInfer, Posterior, Plot
from bayspec.model.local import cpl, band, bb, tbabs, const
from bayspec.util.prior import unif, norm, truncnorm
```

- Import model subpackages explicitly (`bayspec.model.local`,
  `bayspec.model.xspec`, `bayspec.model.astro`); `bayspec.__init__` does not
  eagerly import XSPEC or astromodels.
- `bayspec.session` and `bayspec.mcp` are also kept out of top-level
  `import bayspec`.

### Core Pipeline

```python
# 1. Data units and container
me = DataUnit(
    src='/abs/path/me.src',
    bkg='/abs/path/me.bkg',
    rsp='/abs/path/me.rsp',
    notc=[8, 900],
    stat='pgstat',
    rebn={'min_sigma': 3, 'max_bin': 10},
)
data = Data([('me', me)])

# 2. Model, configs, priors, links
mo = tbabs() * cpl()
mo.cdicts['tbabs']['redshift'].val = 0.0
mo.pdicts['cpl'][r'$\alpha$'].prior = unif(-2, 1)
# Optional cross-calibration (fixed at 1.0 by default; prefer const * mo when needed):
# cal = const()
# cal.pdicts['const'][r'$C$'].val = 1.0
# cal.pdicts['const'][r'$C$'].prior = unif(0.5, 1.5)
# mo_det2 = cal * mo

# 3. Diagnostic max-likelihood fit
ml = MaxLikeFit([(data, mo)])
boot = ml.iminuit(savepath='./fit_ml')

# 4. Bayesian sampling (guard with __main__ when n_workers > 1)
infer = BayesInfer([(data, mo)])
post = infer.ultranest(nlive=400, dlogz=0.5, random_seed=42, savepath='./fit_un')
post.save('./fit_un')

# 5. Reloading a saved posterior later (new public API in 0.5+; ins applies to multinest)
post_reloaded = Posterior.load(BayesInfer([(data, mo)]), './fit_un', sampler='ultranest')
```

### Key `0.5+` Rules and Gotchas

- **No background with `cstat`/`ppstat` raises `ValueError`** when a
  `DataUnit` joins a `Data` container — use `stat='pstat'` when there is no
  background file. Passing `bkg` with `stat='pstat'` emits a `UserWarning`
  because `bayspec`'s `pstat` ignores `bkg` (for an exact zero-error
  background, use `stat='pgstat'` with `STAT_ERR=0`).
- **Time-averaged spectra**: pass `time=(t1, t2)` and `ntgrid=5` (increase
  `ntgrid` if the model varies sharply within `[t1, t2]`) to `DataUnit` for
  time-dependent models (`eatssync`, `uzsync`, `zxhsync`, `katu`, `hlecpl`,
  `hleband`, `tinvabs`).
- **Multiprocessing and MPI**:
  - `bayspec 0.5+` defaults worker pools (`n_workers > 1`) to `spawn` on all
    platforms — always put sampling calls inside `if __name__ == '__main__':`.
  - Never set `n_workers > 1` under `mpirun` (raises `ValueError`).
  - Only `multinest` and `ultranest` support native multi-rank `mpirun`;
    `ultranest` with `step_sampler='slice'` scales with MPI ranks, not
    `n_workers > 1`.
- **Plotting backends**:
  - `Plot.infer(post, ploter='matplotlib'|'plotly', style='CE'|'vFv')`
  - `Plot.data(data, ploter='matplotlib'|'plotly', style='CC'|'CE')`
  - `Plot.post_corner(post, ploter='cornerpy'|'plotly'|'getdist')` (note:
    `post_corner` does **not** accept `'matplotlib'`; use `'cornerpy'` for a
    matplotlib figure).
  - `mp = Plot.model(ploter='matplotlib', style='vFv', post=True); mp.add_model(post.Model[0], E=E); fig = mp.get_fig()`.
  - `Figure.save` writes `.html` (plus `.json` when `fig_data` is set) for
    `plotly` without needing `kaleido`, and `.pdf` for `matplotlib`,
    `cornerpy`, and `getdist`.
- **XSPEC models (`bayspec.model.xspec`)**:
  - Require HEASoft (`HEADAS` sourced) and `xspec-models-cxc`.
  - In `0.5.0`, XSPEC components are evaluated on micro-bins around the
    photon-energy quadrature points; smooth continua are accurate, while very
    narrow spectral lines (e.g., `XS_apec`, ultra-narrow `XS_gaussian`,
    `XS_nteea`) are approximate (documented in `bayspec/model/xspec/__init__.py`).
- **Model comparison helper**:
  `from bayspec.util.tools import select_model` accepts a dict of
  `{name: post.ic_criteria}` bundles. Note that `select_model`'s default
  thresholds use Jeffreys' scale for `BIC`/`lnZ` (`ln(10)` / `0.5 ln(10)`),
  while `Posterior.ic_criteria` intentionally omits `LOOIC` (compute via
  `post.loo(scale='deviance')` when needed).
