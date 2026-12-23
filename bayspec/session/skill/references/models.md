# Spectral Models, Conventions, and Priors

Use this guide when proposing candidate models, translating astrophysical
requests into `bayspec` expressions, configuring `Cfg` options, or checking
parameter priors and cross-calibration setups.

## 1. Local Model Catalog (MCP v1)

MCP v1 exposes the local models in `bayspec.model.local` (`zxhsync` and `katu`
require optional local binary assets and are listed only when installed; XSPEC
`XS_*` and astromodels `AS_*` models are available via Python scripts; see
`scripting`).
Always call `bayspec_describe_model(name)` before calling
`bayspec_update_params`: for a built session model, every parameter and config
row returns its exact `address` (plus value, prior, and frozen state for
parameters; passing a bare local model name like `'cpl'` inspects its defaults
without session addresses).

| Category | Model names (`type`) | Typical use |
|---|---|---|
| Empirical power-law / GRB continua | `pl`, `cpl`, `band`, `sbpl`, `sb2pl`, `cband`, `dband`, `csbpl`, `csb2pl`, `dsbpl`, `sb3pl`, `sb4pl`, `tsbpl` (`add`) | Prompt GRB and broadband non-thermal continua (1 to 4 power-law segments or exponential cutoff). |
| Thermal continua | `bb`, `mbb` (`add`) | Single-temperature or multicolor blackbody (photospheric emission, soft X-ray thermal excess). |
| Curvature / high-latitude | `hlecpl`, `hleband` (`add`) | Time-dependent high-latitude curvature emission (requires `DataUnit.time`). |
| Physical synchrotron | `uzsync`, `eatssync`, `zxhsync`, `katu` (`add`) | Time-evolving synchrotron radiation models (7–10 free params; requires `DataUnit.time`; slower per likelihood call — see `sampling`). |
| ISM / X-ray absorption | `tbabs`, `phabs`, `wabs`, `tinvabs` (`mul`) | Photoelectric X-ray absorption (`tbabs` uses Wilms et al. 2000 `wilm` abundances; `tinvabs` is time-evolving). |
| Dust extinction & cutoff | `redden`, `zdust`, `hecut` (`mul`) | Galactic/host optical–UV dust extinction (`redden`, `zdust`); multiplicative exponential high-energy cutoff (`hecut`). |
| Cross-calibration | `const` (`math`) | Multiplicative constant factor (preferred when inter-detector cross-calibration is needed; default `C=0`, `unif(-10, 10)` — set `value=1.0` and a positive prior). |

## 2. Model-Selection Ladder

Propose models from simple to complex, checking residuals (`bayspec_plot`)
before adding components:

1. **Gamma-ray prompt emission (e.g., GBM / GECAM / HXMT)**:
   - Start with `pl` (baseline) and `cpl` (3 free params).
   - Test `band` (4 free params) if high-energy residuals show a power-law
     tail above $E_p$ rather than an exponential cutoff.
   - Add `+ bb` (`cpl+bb` or `band+bb`) if low/mid-energy residuals indicate
     a narrow thermal hump.
   - Test a low-energy break (`cband`, `dband`, `csbpl`, `dsbpl`) when the
     sub-peak slope bends (e.g., synchrotron cooling break).
   - Move to physical synchrotron models (`uzsync`, `eatssync`) when testing
     physical jet/magnetic-field evolution across time slices.
2. **Soft X-ray and broadband X-ray + gamma-ray (e.g., Swift-XRT / EP-WXT /
   EP-FXT + GBM)**:
   - Include Galactic photoelectric absorption: `tbabs*pl`, `tbabs*cpl`, or
     `tbabs*band`. Fix Galactic `$N_H$` to the known line-of-sight value if
     available, or add a second redshifted host absorber (`tbabs*(tbabs*cpl)`
     with the host component's `redshift` set to $z$).
   - Check soft-excess residuals for `+ bb` (`tbabs*(pl+bb)`).
3. **Optical/UV + X-ray**: combine `redden` / `zdust` with `tbabs` and the
   intrinsic continuum.

## 3. Critical `bayspec` Conventions (Avoid Common Pitfalls)

- **Photon index sign ($\alpha < 0$)**: `bayspec` defines power-law photon
  flux as $N(E) = A (E / E_{\text{piv}})^{\alpha}$. Falling spectra therefore
  have **negative** indices (typical GRB $\alpha \approx -1$,
  $\beta \approx -2.5$; X-ray afterglow $\alpha \approx -2$), opposite in sign
  to XSPEC's `powerlaw` $\Gamma = -\alpha > 0$.
- **Base-10 log parameters**: `log$E_p$`, `log$E_c$`, `log$E_b$`, `log$kT$`,
  and `log$A$` are $\log_{10}$ values (energies in keV; $A$ in
  $\text{photons}\,\text{cm}^{-2}\,\text{s}^{-1}\,\text{keV}^{-1}$ at
  `pivot_energy`). Negative prior lower bounds on `log$A$` or `log$kT$` are
  completely normal.
- **`vfv_peak` config (`cpl`, `csbpl`, `csb2pl`, `sbpl`, `sb2pl`, `dsbpl`)**:
  - Default `vfv_peak=True` parameterizes the high-energy turnover via the
    $\nu F_\nu$ peak `log$E_p$`, which requires the spectrum to rise in
    $\nu F_\nu$ below $E_p$ (e.g., $\alpha > -2$ for `cpl` via
    $E_c = E_p / (2 + \alpha)$; $\alpha_2 > -2$ for `csbpl`/`csb2pl`;
    $\alpha > -2 > \beta$ for `sbpl`/`sb2pl`; $\alpha_1 > -2$ and
    $\alpha_2 > -2 > \beta$ for `dsbpl`); outside that domain the model
    returns `NaN`.
  - When fitting a soft or monotonic spectrum where the $\nu F_\nu$ peak
    constraint fails, propose setting `vfv_peak=False`, which switches the
    parameter table to the non-peak parameterization:
    - `cpl`, `csbpl`, `csb2pl`: `log$E_p$` $\to$ `log$E_c$` (exponential
      cutoff energy);
    - `sbpl`, `sb2pl`: `($\alpha$, $\beta$, log$E_p$, log$A$)` $\to$
      `($\alpha_1$, $\alpha_2$, log$E_b$, log$A$)` (break energy);
    - `dsbpl`: `($\alpha_1$, $\alpha_2$, $\beta$, log$E_b$, log$E_p$, log$A$)`
      $\to$ `($\alpha_1$, $\alpha_2$, $\alpha_3$, log$E_{b1}$, log$E_{b2}$,
      log$A$)`.
  - Always call `bayspec_describe_model` after changing `vfv_peak` to inspect
    the updated parameter addresses and default priors.
- **Absorption column density `$N_H$`**: linear, in units of
  **$10^{22}\,\text{cm}^{-2}$** (`tbabs`, `phabs`, `wabs`, `tinvabs`).
- **`pivot_energy` config**: defaults to `100.0` keV on `band`/`hleband` and
  `1.0` keV on `pl`/`cpl`/`sbpl`/`cband`/`dband`. Setting `pivot_energy` near
  the geometric center of the noticed band (e.g., `100` keV for GBM) reduces
  correlation between $\alpha$ and `log$A$`.
- **`redshift` config**: defaults to `0.0` on empirical models (`1.0` on
  `eatssync`, `uzsync`, `zxhsync`, `katu`). Always confirm whether the user
  wants observer-frame (`redshift=0.0`) or rest-frame parameters when $z$ is
  known.

## 4. Expressions, Shared Components, and Cross-Calibration

- **Safe expression grammar**: `bayspec_build_model(name, expr)` allows `+`,
  `-`, `*`, `/`, parentheses, numeric constants, local model names, and
  previously built session model names. Repeated local models auto-number
  (`cpl`, `cpl_2`, ...). Session object names share one namespace and cannot
  collide with local model names.
- **Sharing a model across detectors or composites**: referencing an existing
  session model name inside a new expression shares the underlying component
  parameters by reference. Place an existing session model on the **left** if
  combining it with a new instance of the same local model (e.g., `base+cpl`,
  not `cpl+base`), so `bayspec` renames the new leaf rather than mutating the
  existing model.
- **Multi-detector cross-calibration**: **keep cross-calibration fixed at `1.0`
  by default** (do not recommend freeing a calibration factor in an initial
  joint fit). Only propose adding a free cross-calibration factor when the
  residual plot shows a systematic amplitude offset between detectors or when
  combining instruments with known cross-calibration uncertainty (e.g.,
  different missions). When cross-calibration is needed, keep one reference
  detector fixed at `1.0` and vary secondary detectors within a physically
  plausible positive range (e.g., `unif(0.5, 1.5)` or a tight `truncnorm`
  centered on `1.0`):
  - **Preferred (`const` model)**: build a shared base continuum `base`, put
    each detector (or detector group) in its own `Data` container, and pair
    secondary detectors with `m_det2 = const * base` in `bayspec_setup_infer`
    (keeping the same detector ordering so `bayspec_compare_models` still
    matches the fixed-calibration fit). Note that `const`'s default is
    `value=0` with `unif(-10, 10)` — always set `value=1.0` and a positive
    prior such as `unif(0.5, 1.5)` on `<model>/const/$C$`.
  - **Alternative (data-side `rf`)**: unfreeze a secondary detector's
    `<unit>/rf` via `bayspec_update_params` with a strictly positive prior in
    the same call.

## 5. Priors and Atomic Parameter Updates

- **Available priors** (`bayspec_list_priors`): `unif(min, max)`,
  `logunif(min, max)`, `norm(loc, scale)`, `truncnorm(a, b, loc, scale)`,
  `lognorm(s, loc, scale)`, `cauchy(loc, scale)`, `cosine(loc, scale)`,
  `beta(a, b, loc, scale)`, `gamma(a, loc, scale)`, `expon(loc, scale)`,
  `plaw(a, loc, scale)`.
  - **Watch `truncnorm` arguments**: `a` and `b` are in **standardized**
    units, i.e., `a = (low - loc) / scale`, `b = (high - loc) / scale`
    (matching `scipy.stats.truncnorm`).
  - **Avoid unbounded `norm` on strictly positive parameters** (such as `sf`,
    `bf`, `rf`, `$N_H$`): use `unif` or `truncnorm` truncated at `> 0` (or
    `>= 0`) so nested samplers never draw unphysical negative values.
- **Atomic batch updates**: `bayspec_update_params(changes, links=...,
  unlinks=...)` applies `changes` first (all `cfg` entries first — using the
  full config address from `bayspec_describe_model`, e.g.,
  `{"address": "m1/cpl/pivot_energy", "cfg": 100}` — then parameter settings
  `prior`/`value`/`frozen`; a single change dict cannot mix `cfg` with
  `value`/`prior`/`frozen`), then `links`, then `unlinks`, and rolls back
  completely if any check blocks or an address is invalid.
  - A link group takes its first member's value and prior, and is frozen if
    any member was frozen; `link_settings_replaced` (`warn`) lists every
    member whose own setting was replaced. Agree the shared setting with the
    user before linking.
  - `unlinks` takes addresses out of their groups; each keeps the group's
    current value, prior and frozen flag.
  - Unfreezing a parameter with `prior=None` (such as data-side `sf`, `bf`,
    `rf`) is refused unless a valid prior is set in the same call or earlier.
  - `settings_dropped` (`warn`): changing a `cfg` (e.g., `vfv_peak`) dropped
    stale settings belonging to removed parameters.
  - `value_outside_prior` (`warn`): a parameter's current value lies outside
    its prior support (update the value before running `emcee`).
  - `result_stale` (`warn`): editing a model, data unit, or link used by a
    saved result means new fits or scripts will differ from that earlier result.
- **Hard blocks vs heuristic warnings**:
  - **Hard blocks (refused as tool errors)**: lower bound `< 0` on `$N_H$`,
    `$N_{H,0}$`, `$E(B-V)$`, `$\tau$`; lower bound `<= 0` on `sf`, `bf`, `rf`;
    unfreezing a parameter with no prior; invalid numeric `cfg` values (e.g.,
    `redshift < 0`, `pivot_energy <= 0`).
  - **Warnings (`heuristic:range_*`)**: prior bounds extending beyond typical
    astrophysical ranges (checked in linear space after converting `log`
    parameters). Relay verbatim and ask the user whether to tighten or keep.
- **Nested-sampling prior sensitivity**: unlike `BIC`/`AICc`, the Bayesian
  evidence `lnZ` depends directly on prior volume (Occam penalty; Kass &
  Raftery 1995 Sec. 5). When comparing two models with `lnZ`, keep priors on
  shared parameters identical and physically motivated rather than arbitrarily
  wide.
