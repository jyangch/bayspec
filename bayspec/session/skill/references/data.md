# Data Preparation, Inspection, and Statistics

Use this guide when inspecting FITS files, proposing detector pairings,
choosing noticed energy ranges (`notc`), selecting fit statistics (`stat`),
or configuring grouping (`grpg`) and plotting rebinning (`rebn`).

## 1. File Inspection and Pairing

Call `bayspec_inspect_files(path)` before adding any data unit. Prefer
absolute (or `~`) paths so resolution does not depend on the server working
directory (when no session is open, relative paths resolve against `root_dir`).

- **Pairing rules**: `bayspec_inspect_files` pairs files using OGIP header
  keywords (`BACKFILE`, `RESPFILE`, `ANCRFILE`, per OGIP/92-007) whenever they
  are present and not `NONE`, and falls back to matching shared filename stems
  in the same directory.
- **Response files (`rsp` vs `rmf` + `arf`)**:
  - Pass `rsp` when the detector provides a combined response matrix (e.g.,
    Fermi-GBM `.rsp`/`.rsp2`, GECAM/HXMT combined `.rsp`).
  - Pass `rmf` and `arf` when redistribution and effective area are split
    (e.g., Swift-XRT, XMM-Newton, Chandra, EP-FXT/WXT).
  - Never pass `rsp` together with `arf` or `rmf` -- `bayspec_add_data_unit`
    refuses those combinations so `arf`/`rmf` is never silently ignored by
    core `DataUnit`.
- **PHA II multi-spectrum files and multi-matrix responses**:
  - When `bayspec_inspect_files` reports `pha2_rows is not None` (e.g.,
    Fermi-GBM CSPEC/TTE slices or `.src2`/`.bkg2`), `:ii` on `src` (and on
    `bkg` if also type-II) is a **0-based row index** (`"file.pha2:0"` is the
    first row).
  - For multi-matrix responses (`.rsp2`, `.rmf2`, `.arf2`), `:ii` is the
    **1-based FITS `EXTVER`** (NOT a 0-based row index: `:0` fails, and `:1`
    selects matrix 1). Never copy a 0-based PHA II row index blindly onto a
    response file; check the matrix count from `bayspec_inspect_files`, match
    by time interval, and confirm both selectors with the user.

## 2. Noticed Energy Ranges (`notc`, keV)

Always check each detector's `energy_range` from `bayspec_inspect_files` and
confirm `notc` with the user. `notc` accepts `[lo, hi]` for one window or
`[[lo1, hi1], [lo2, hi2]]` when excluding an internal calibration feature.

Common starting conventions to propose (verify against the actual response
`EBOUNDS` and instrument calibration status for the observation):

| Instrument / Detector | Typical starting `notc` (keV) | Common notes |
|---|---|---|
| Fermi-GBM NaI | `[[8, 30], [40, 900]]` (default) | Exclude 30–40 keV by default to avoid the iodine K-edge. |
| Fermi-GBM BGO | `[300, 38000]` (or `[250, 35000]`) | Confirm high-energy overflow channels against `EBOUNDS`. |
| Swift-XRT (WT/PC) | `[0.3, 10]` (or `[0.5, 10]` for WT) | Check low-energy calibration and soft absorption. |
| Swift-BAT | `[15, 150]` | Mask-weighted Gaussian errors (`chi2`/`gstat`, usually no separate `bkg`). |
| EP-WXT | `[0.5, 4.0]` | Soft X-ray lobster-eye optics; check `EBOUNDS`. |
| EP-FXT | `[0.5, 10.0]` | Soft/medium X-ray; check `rmf` + `arf`. |
| GECAM / HXMT / other | Propose from `energy_range` | Ask the user for mission-calibrated cutoffs. |

An interval completely outside the response range is **refused** (hard block,
returned as a tool error); a partially overlapping interval emits a `warn`
(`notc_clipped`) and is clipped to the response range.

## 3. Choosing the Fit Statistic (`stat`)

Match `stat` to the actual error distribution of the source and background
files (OGIP/92-007 `POISSERR` / `STAT_ERR`; NASA HEASARC XSPEC Manual
Appendix B):

| `bayspec` `stat` | Source / Background model | Use when | Critical `bayspec` rules & caveats |
|---|---|---|---|
| `pgstat` | Poisson source + Gaussian background (XSPEC App. B Eqs. B.17–B.21) | Raw Poisson counts in `src`, modeled/fitted Gaussian background in `bkg` (`POISSERR=F` with `STAT_ERR`, e.g., Fermi-GBM polynomial background, GECAM/HXMT modeled background). | When `sigma_B == 0`, `bayspec`'s `pgstat` reduces to an **exact known background** `B / tb` (which is what XSPEC calls `pstat`, and uses known-background Poisson significance cleanly). If `bkg` is actually low-count Poisson (`POISSERR=T`), prefer `cstat`. |
| `cstat` / `ppstat` | Poisson source + Poisson background (profiled W-statistic, XSPEC App. B Eqs. B.6–B.14) | Raw Poisson counts in both `src` and observed off-source `bkg` (`POISSERR=T`, e.g., Swift-XRT, XMM-Newton, Chandra, EP-FXT/WXT). | **Requires `bkg`**: `bkg=None` with `cstat`/`ppstat` is **refused** (hard block, returned as a tool error) in `bayspec 0.5+` (profiling a synthetic zero background absorbs source counts). For very sparse backgrounds, XSPEC App. B warns of Neyman–Scott bias and recommends grouping (`grpg`) so each background bin has at least 1 count. |
| `pstat` | Pure Poisson source, **no background** (Cash 1979; XSPEC App. B Eqs. B.3–B.5) | Poisson `src` with no `bkg` file (or truly negligible background not loaded). | **Differs from XSPEC**: `bayspec`'s `pstat` completely ignores any loaded `bkg` file (`pstat_ignores_background` warn). Never confuse it with XSPEC's known-background `pstat`. |
| `gstat` / `chi2` | Gaussian source (+ optional Gaussian background, XSPEC App. B Eq. B.2) | Pre-subtracted or Gaussian-error spectra (e.g., Swift-BAT mask-weighted PHA), or heavily grouped spectra. | XSPEC App. B notes the traditional folk minimum of at least 5 counts/bin and shows standard $\chi^2$ biases best-fit slopes downward at low/moderate counts (Humphrey et al. 2009). Prefer `cstat` or `pgstat` for raw Poisson spectra. |

## 4. Grouping (`grpg`) vs Rebinning (`rebn`)

Never confuse these two parameters (XSPEC App. B, "Low Count Spectra"):

- **`grpg` changes the fit**: combines channels before evaluating the
  likelihood, changing the number of fitted data points (`dof`), `BIC`,
  `WAIC`, and `LOO`.
  - Threshold grouping (default): supports `min_evt` (minimum source counts),
    `min_nevt` (minimum net counts), `min_sigma`, and `max_bin`.
    - For soft X-ray `cstat` spectra (e.g., EP-WXT, Swift-XRT), prefer a
      practical starting group such as `{"min_nevt": 5}`–`10` (or
      `{"min_evt": 5}`–`10`) rather than `{"min_evt": 1}` (which leaves
      excessively noisy 1-count bins; `min_evt=1` is only the XSPEC App. B
      minimum floor for ultra-sparse backgrounds).
    - For `chi2`/`gstat`, use `{"min_evt": 20}` (at least `>= 5`).
    - Optionally cap merged bin width with `max_bin`, e.g.,
      `{"min_sigma": 3, "max_bin": 10}`.
  - Optimal grouping (Kaastra & Bleeker 2016): `{"method": "optimal"}` (can
    optionally combine with threshold keys to coarsen further).
  - OGIP `GROUPING` column (OGIP/92-007 Table 1): `1` starts a bin, `-1`
    continues it; an all-zero column is treated as ungrouped.
- **`rebn` is display-only**: merges bins strictly for spectrum and residual
  plots (analogous to XSPEC `setplot rebin`), with zero effect on the fit.
  Default `rebn=None` follows `grpg`. Example:
  `rebn={"min_sigma": 3, "max_bin": 10}`.

## 5. Data-Side Parameters, Time Tags, and Weights

- **Calibration factors (`sf`, `bf`, `rf`)**: each `DataUnit` exposes frozen
  multiplicative scale parameters addressed as `<unit>/sf` (source factor),
  `<unit>/bf` (background factor), and `<unit>/rf` (response/effective-area
  factor). All three start frozen at `1.0` with `prior=None` and are kept
  fixed at `1.0` by default; if inter-detector cross-calibration is needed,
  prefer multiplying secondary detectors by the `const` model (see `models`),
  or optionally unfreeze `<unit>/rf` with a strictly positive prior (`> 0`,
  lower bound `<= 0` is refused) before or in the same `bayspec_update_params`
  call.
- **Time tag (`time`)**: required for time-dependent models (`eatssync`,
  `uzsync`, `zxhsync`, `katu`, `hlecpl`, `hleband`, `tinvabs`). Pass either a
  scalar midpoint time `t` (s) or an interval `[t1, t2]` (`t1 < t2`) for
  Gauss-Legendre time-averaged convolution.
- **Likelihood weight (`weight`)**: default `1`. Non-unit weights create a
  power likelihood (useful only for specialized sensitivity tests) and emit a
  `power_likelihood` warn on posterior summaries and model comparisons.

## 6. Interpreting Data-Stage Checks

Always relay every `warn` verbatim to the user:

- `bkg_gaussian_with_cstat`: background header has `POISSERR=F` while `stat`
  is `cstat`/`ppstat`; confirm the background origin with the user (usually
  `pgstat`).
- `bkg_poisson_with_pgstat`: background header has `POISSERR=T` **and**
  `> 50%` of noticed background channels have `< 5` counts under `pgstat`
  (high-count Poisson backgrounds do not trigger this warning); confirm
  whether `cstat` is better suited.
- `pstat_ignores_background`: a background file was provided with `pstat`;
  confirm whether the user meant `cstat`, `pgstat`, or dropping `bkg`.
- `low_counts_with_chi2`: noticed channels with `< 5` counts under
  `gstat`/`chi2`; suggest `cstat`/`pgstat` or `grpg`.
- `heuristic:low_snr` (net significance `< 3 sigma`) and
  `heuristic:high_bkg_fraction` (scaled background `> 90%` of source counts):
  parameters may be weakly constrained; consider wider bins or computing an
  upper limit (`bayspec_calc_upperlimit`).
- `data_file_problem` (`block`): returned by `bayspec_open_session` /
  `bayspec_get_session` when a data file is missing or modified (follow repair
  mode in `protocol`). In a healthy session `bayspec_import_spec` refuses
  snapshots with broken files or blocked statistics (and always refuses while
  a sampling job is running); in repair mode it accepts valid edits and keeps
  repair mode active until every broken unit is resolved.
