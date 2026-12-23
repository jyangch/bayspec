# Posterior Diagnostics, Model Comparison, Fluxes, and Reporting

Use this guide after sampling completes: inspecting posteriors, comparing
competing models, computing fluxes and upper limits, and presenting final
scientific results.

## 1. Posterior Inspection and Fit Checks

Call `bayspec_summarize_posterior(name)` (returns `summary` with per-parameter
`{median, low, high, best}` at `interval=0.6827`, `lnZ`/`lnZ_err`,
`WAIC`/`WAIC_err`, `LOO`/`LOO_err`/`LOO_scale`, `AIC`, `AICc`, `BIC`, `stat`,
`dof`, `nsample`, sampler diagnostics `ess`/`ncall`/`max_tau`, checks, and the
inline corner plot). Also inspect spectrum
and model plots via `bayspec_plot`:

- `kind='corner'`, `style='default'`: posterior corner plot.
- `kind='spectrum'`, `style='CE'` or `'vFv'`: data, posterior-median model,
  and sigma residuals.
- `kind='model'`, `style='vFv'` (or `'NE'`, `'Fv'`, `'NoU'`): model curve with
  1-sigma posterior credible band.

Relay every `warn` verbatim:

- **Prior-boundary hitting (`heuristic:boundary_hit`)**: a parameter's 16th or
  84th percentile lies within `min(2% of prior width, 0.5 * posterior 1-sigma
  width)` of a finite bound (or on the bound itself). Check the corner plot:
  - if the posterior climbs toward the boundary, the prior may be truncating a
    real tail — ask the user whether to widen the prior;
  - if the parameter is flat across the prior, the data do not constrain it —
    consider fixing it, simplifying the model, or reporting a limit.
- **Systematic residual runs (`heuristic:residual_run`)**: $\ge 7$ consecutive
  noticed channels with same-sign residuals and combined significance
  $|\sum r_i| / \sqrt{L} \ge 3.5\sigma$ at the median parameters. Inspect the
  residual panel for an unmodeled break, thermal hump, absorption edge, or
  inter-detector calibration offset.
- **Goodness-of-fit `stat / dof` (`heuristic:stat_per_dof`)**:
  - Flagged as `warn` when `stat / dof > 2.0`, or `< 0.5` **only** for
    `gstat`/`chi2`.
  - **Low-count Poisson caveat (Kaastra 2017, *A&A* 605, A51, Sec. 2–3)**:
    for `cstat`/`pstat`/`pgstat` when expected counts per bin $\mu_i \lesssim
    1$, the expected statistic $E[C] = \sum_i C_{e,i}(\mu_i)$ is
    **significantly smaller than `dof`** (it approaches $\chi^2_{\text{dof}}$
    only in the high-count limit; XSPEC App. B Eq. B.14). Never interpret
    `cstat / dof < 1` on a low-count spectrum as overfitting.
- **Predictive-criterion warnings**:
  - `waic_unreliable`: at least one channel has posterior log-likelihood
    variance $V_{s=1}^S(\log p(y_i \mid \theta^s)) > 0.4$ (Vehtari et al.
    2017, *Stat. Comput.* 27, Sec. 2.2). Prefer `LOO` and inspect influential
    channels.
  - `loo_unreliable`: PSIS tail shape $\hat{k}_i > \min(1 - 1/\log_{10}(S),
    0.7)$ (Vehtari et al. 2024, *JMLR* 25(72), Alg. 1 & Table 1; reaches `0.7`
    for $S \ge 2155$, exact $10^{10/3} \approx 2154.4$) or PSIS tail fit failed
    for at least one channel. Inspect outlier/influential channels before
    trusting LOO differences.
  - `power_likelihood`: emitted when any data unit has `weight != 1`, because
    weighted likelihoods alter standard `WAIC`/`LOO` interpretation.

## 2. Model Comparison (`bayspec_compare_models`)

### Hard Precondition

Models are comparable **only** if every posterior was fitted to the exact same
data units in the **same unit order** (including repeated units), with
identical file hashes, PHA II row and response `EXTVER` selectors, `notc`,
`grpg`, `stat`, `weight`, and `time` when set (Burnham & Anderson 2002
Sec. 2.11.1). `bayspec_compare_models` refuses comparisons across differing
datasets or unit orders with an error (`not fitted to the same data`).

### Verified Interpretation Scales

`bayspec_compare_models(names, criterion='WAIC')` accepts `criterion` in
`'lnZ'`, `'BIC'`, `'AIC'`, `'AICc'`, `'WAIC'`, or `'LOOIC'` and returns
`criterion`, `best_model`, `selection_status`, `n_data_points`, and a `table`
ordered by `lnZ`, `BIC`, `AICc` (or `AIC` when requested / `AICc` is
undefined), `WAIC`, and `LOOIC`.
Present the **full table** (not only the winner) and relay every `warn`
(`lnz_difference_within_error`, `power_likelihood`) and `info`
(`criterion_unavailable`, `predictive_difference_small`, `few_channels`,
`selection_provisional`). Pay strict attention to **scale conventions**:

1. **Bayesian Evidence `lnZ` — Bayes Factor (Kass & Raftery 1995, *JASA* 90,
   Sec. 3.2, p. 777)**:
   - `bayspec` stores **natural log** `lnZ` (higher is better). In
     `bayspec_compare_models`, the `lnZ` row's `delta` is **already**
     $2\Delta\ln Z = 2(\ln Z_1 - \ln Z_0)$ and `delta_error` is **already**
     $2\sqrt{\sigma_{\ln Z_1}^2 + \sigma_{\ln Z_0}^2}$ — do **not** multiply
     those tool outputs by 2 again (only multiply by 2 if computing manually
     from raw `lnZ` values in `bayspec_summarize_posterior`):

   | $2\ln B_{10}$ (= $2\Delta\ln Z$) | $\Delta\ln Z$ | $B_{10}$ | Evidence against $H_0$ |
   |---|---|---|---|
   | `0` to `2` | `0` to `1` | `1` to `3` | Not worth more than a bare mention |
   | `2` to `6` | `1` to `3` | `3` to `20` | Positive |
   | `6` to `10` | `3` to `5` | `20` to `150` | Strong |
   | `> 10` | `> 5` | `> 150` | Very strong |

   - If $|2\Delta\ln Z| < 2\,\sigma_{2\Delta\ln Z}$ (`lnz_difference_within_error`),
     do not claim a preference — increase `nlive` or tighten `dlogz`.
   - `lnZ` depends on prior volume (Occam penalty; Kass & Raftery 1995 Sec.
     5); ensure shared parameters use identical priors across compared models.
   - `emcee` does not compute `lnZ` (skipped cleanly with `criterion_unavailable`).

2. **`BIC` (Kass & Raftery 1995, Sec. 4.1.3, pp. 778–779, Eq. 9)**:
   - `BIC = -2 ln L_max + k ln n` (lower is better). $\Delta\text{BIC} =
     \text{BIC}_i - \text{BIC}_{\min}$ is **already on the $2\ln B$ scale**
     (`0–2 / 2–6 / 6–10 / >10`).
   - Caveat: $\Delta\text{BIC}$ is an asymptotic approximation ($O(1)$ error on
     $B_{10}$ unless unit-information priors hold) and depends on bin count
     $n$ (`n_data_points`).

3. **`AIC` and `AICc` (Burnham & Anderson 2002, Sec. 2.4 p. 66 & Sec. 2.6
   p. 70; 2004, *SMR* 33, p. 271)**:
   - Use **`AICc`** whenever $n / K < 40$ (undefined when $n \le K + 1$, in
     which case `AIC` is shown with a note). Lower is better.
   - For $\Delta_i = \text{AIC}_{(c),i} - \text{AIC}_{(c),\min}$:
     - `[0, 2)`: Substantial empirical support
     - `[2, 4)`: Transitional
     - `[4, 7)`: Considerably less support
     - `[7, 10)`: Transitional
     - `>= 10`: Essentially no support

4. **`WAIC` and `LOOIC` / `PSIS-LOO` (Vehtari et al. 2017, Sec. 5.1–5.2
   Eq. 23; Sivula et al. 2020/2025, *Bayesian Analysis*, arXiv:2008.10296,
   Sec. 6–7)**:
   - **Watch the scale**: `bayspec`'s `WAIC` (and `LOOIC` in the comparison
     table) uses **deviance scale** (`-2 * elpd`, lower is better), whereas
     `summarize_posterior`'s `LOO` is reported on **log scale** (`elpd_loo`,
     higher is better, labelled in `LOO_scale`).
   - Difference uncertainties are computed from **pointwise paired
     differences** $\text{SE}(\Delta\text{elpd}) = \sqrt{n\,\text{Var}_i
     (\Delta\text{elpd}_i)}$, never by quadrature of marginal SEs.
   - **Calibration caveats (Sivula et al. 2020/2025, Sec. 6–7)**:
     - $|\Delta\widehat{\text{elpd}}| < 4$ (equivalently **$|\Delta\text{WAIC}|
       < 8$** or **$|\Delta\text{LOOIC}| < 8$** on deviance scale;
       `predictive_difference_small`): practical predictive difference is small
       and the normal SE approximation is skewed — do not over-interpret.
     - $n < 100$ noticed channels (`few_channels`): SE calibration is less
       reliable; interpret with extra caution.
     - Always inspect fit residuals first (model misspecification with
       outliers can bias LOO/WAIC differences).

- **When criteria disagree**: `AICc`/`WAIC`/`LOOIC` evaluate out-of-sample
  predictive accuracy, while `BIC` and `lnZ` penalize extra parameters / prior
  volume more strongly. State the disagreement clearly and highlight the
  physical plausibility of the extra component (residuals, parameter
  constraints, boundary hitting) rather than forcing a single verdict.

## 3. Derived Fluxes and Upper Limits

- **Model flux (`bayspec_calc_flux`)**:
  `bayspec_calc_flux(name, emin, emax, kind='erg'|'pht', model=None,
  negrid=300, time=None)` returns `{name, model, kind, emin, emax, unit,
  median, low, high, interval}` ($\text{erg}\,\text{cm}^{-2}\,\text{s}^{-1}$
  for `erg`, $\text{photons}\,\text{cm}^{-2}\,\text{s}^{-1}$ for `pht`).
  - Always state the energy band `[emin, emax]` keV, units, and whether the
    evaluated model includes absorption (absorbed vs unabsorbed flux).
  - For multi-model inferences, pass `model` explicitly; for time-dependent
    models, pass `time` if evaluating at a specific epoch or interval.
- **Detection upper limits (`bayspec_calc_upperlimit`)**:
  `bayspec_calc_upperlimit(unit, cl=0.9)` returns `{unit, cl, net_counts,
  net_ctsrate}` (accounting for `corr_alpha = alpha * sf / bf`). Report `cl`,
  `notc`, exposure, and units (`counts`, `counts/s`).

## 4. Reporting and Exporting

- Export parameter tables with `bayspec_export_results(name, format='csv'|
  'json'|'latex', path=None, overwrite=False)` (default
  `exports/<name>.csv|.json|.tex`; confirm before setting `overwrite=true`
  outside `workdir`).
- A complete scientific report to the user should include:
  1. Detectors, PHA II row indices (if any), `notc` (keV), `stat`, and `grpg`;
  2. Model expression, fixed/linked parameters, configs (`redshift`,
     `pivot_energy`, `vfv_peak`), and any non-default priors;
  3. Sampler, key settings (`nlive`/`dlogz`/`nstep`/`discard`/`seed`), and
     convergence diagnostics (ESS or $\tau$);
  4. Posterior medians with 68.27% credible intervals (`$v_{-lo}^{+hi}$`) and
     `stat / dof`;
  5. Full model-comparison table (if multiple models were fitted) with scales
     and uncertainties;
  6. Derived fluxes or upper limits with energy bands and units;
  7. Every `warn` check emitted along the way, plus paths to exported tables,
     figures, and script.
