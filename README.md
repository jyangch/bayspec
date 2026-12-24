<p align="center">
  <a href="https://pypi.org/project/bayspec/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jyangch/bayspec/main/docs/source/_static/logo-dark.svg">
      <img src="https://raw.githubusercontent.com/jyangch/bayspec/main/docs/source/_static/logo.svg" alt="BaySpec" width="360">
    </picture>
  </a>
</p>

<p align="center">
  <strong>Bayesian inference-based spectral fitting for high-energy astrophysical data.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/bayspec/"><img alt="PyPI" src="https://img.shields.io/pypi/v/bayspec?color=4F46E5&labelColor=1f2937&logo=pypi&logoColor=white"></a>
  <a href="https://bayspec.readthedocs.io/"><img alt="Documentation" src="https://img.shields.io/badge/docs-readthedocs-06B6D4?labelColor=1f2937"></a>
  <a href="https://huggingface.co/spaces/jyangch/bayspec"><img alt="BaySpec App on Hugging Face Spaces" src="https://img.shields.io/badge/web%20UI-BaySpec%20App-FFD21E?labelColor=1f2937"></a>
  <a href="https://doi.org/10.5281/zenodo.23291372"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.23291372.svg"></a>
  <a href="https://www.gnu.org/licenses/gpl-3.0"><img alt="License GPL-3.0" src="https://img.shields.io/badge/license-GPL--3.0-9CA3AF?labelColor=1f2937"></a>
</p>

---

`BaySpec` is a Python library for Bayesian inference on high-energy
astrophysical spectra. It pairs MCMC and nested-sampling backends with
multi-spectrum, multi-model fitting machinery, reads OGIP FITS data out
of the box, and bridges to local, [`astromodels`](https://astromodels.readthedocs.io/),
and [`Xspec`](https://heasarc.gsfc.nasa.gov/xanadu/xspec/manual/Models.html)
model libraries.


## Features

- **Inference backends.** Posterior sampling via MCMC
  ([`emcee`](https://emcee.readthedocs.io/)) or nested sampling
  ([`MultiNest`](https://github.com/rjw57/MultiNest) via
  [`pymultinest`](https://johannesbuchner.github.io/PyMultiNest/),
  [`nautilus`](https://nautilus-sampler.readthedocs.io/),
  [`UltraNest`](https://johannesbuchner.github.io/UltraNest/), or
  [`dynesty`](https://dynesty.readthedocs.io/));
  maximum-likelihood fits via
  [`lmfit`](https://lmfit.github.io/lmfit-py/) or
  [`iminuit`](https://iminuit.readthedocs.io/) for quick checks.
- **Parallel runs.** Multi-core worker pools (`n_workers`) or `mpirun`
  ranks, for sampling and for the posterior evaluations that follow it.
- **OGIP Type I & II FITS.** Source and background `PHA`/`PHA2`
  spectra, plus `RMF`, `RSP`/`RSP2`, and `ARF`/`ARF2` responses —
  multi-extension archives are row-indexed so individual spectra plug in
  directly.
- **Multi-dimensional.** Time-evolving spectra fit with time-dependent
  physical models, such as the synchrotron models `uzsync` (decaying
  magnetic field) and `eatssync` (equal-arrival-time surface). A spectrum
  can carry a single time or a `(t1, t2)` interval, over which the model
  is averaged.
- **Multi-wavelength.** Joint fitting across spectra at different
  wavelengths.
- **Multi-spectrum, multi-model.** Simultaneously fit any number of
  `(data, model)` pairs; combine, freeze, or link parameters across
  pairs.
- **Pluggable model libraries.** A local set plus optional
  `astromodels` and `Xspec` bridges. Register your own Python functions
  as new components.
- **Browser workbench (optional).** [BaySpec App](#bayspec-app) is a
  FastAPI + HTMX front-end that exposes the same fitting machinery
  through a web UI.
- **Chat assistants (optional).** [`bayspec-mcp`](#chat-assistants-mcp)
  connects MCP-compatible chat assistants to the same fitting engine and
  exports reproducible Python scripts.


## Installation

`BaySpec` requires Python 3.10+ and is available on PyPI:

```bash
pip install bayspec
```

The base installation includes `emcee`, `lmfit`, `iminuit`, and the
`pymultinest` interface. To install all pure-pip optional dependencies
(the `nautilus`, `UltraNest`, and `dynesty` samplers together with
`bayspec-mcp`):

```bash
pip install "bayspec[all]"
```

Compiled or external tools (`MultiNest`, `mpi4py`, `astromodels`, and
`Xspec`) are installed separately as described below.

### Optional: `nautilus`, `UltraNest`, and `dynesty` samplers

```bash
pip install "bayspec[samplers]"
```

installs all three; `bayspec[nautilus]`, `bayspec[ultranest]`, or
`bayspec[dynesty]` installs one. MPI runs also need
[`mpi4py`](https://mpi4py.readthedocs.io/).

### Optional: chat assistants (MCP)

```bash
pip install "bayspec[mcp]"
```

installs the `bayspec-mcp` server together with all pure-pip samplers
(`nautilus`, `UltraNest`, and `dynesty`). See
[Chat assistants (MCP)](#chat-assistants-mcp) below for client setup.

### Optional: `MultiNest` sampler

To enable [`MultiNest`](https://github.com/rjw57/MultiNest) for nested
sampling, follow the
[`pymultinest`](https://johannesbuchner.github.io/PyMultiNest/) install
guide.

### Optional: `astromodels` components

To pull components from
[`astromodels`](https://astromodels.readthedocs.io/en/latest/notebooks/function_list.html),
install `astromodels` in your Python environment.

### Optional: `Xspec` components

To pull components from
[`Xspec`](https://heasarc.gsfc.nasa.gov/xanadu/xspec/manual/Models.html):

1. Install `HEASoft` and `Xspec v12.12.1+`.
2. After initialising the `HEASoft` environment, install
   [`xspec-models-cxc`](https://github.com/cxcsds/xspec-models-cxc).

> Note: `bayspec` currently supports only `Additive` and
> `Multiplicative` `Xspec` models. `xspec-models-cxc` starts with
> `h0 = 0`, so models that use the cosmology (such as `zkerrbb`) return
> `NaN` until it is set, for example to the `Xspec` defaults with
> `from bayspec.model.xspec import cosmo; cosmo({'h0': 70.0, 'q0': 0.0, 'lambda0': 0.73})`.


## BaySpec App

[**BaySpec App**](https://github.com/jyangch/bayspec_app) is the
browser front-end for `bayspec` — a FastAPI + HTMX workbench that loads
OGIP spectra, composes models, and runs inference without notebook glue.
A public, hosted deployment runs on Hugging Face Spaces:

[![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/jyangch/bayspec)


## Chat assistants (MCP)

`bayspec-mcp` lets you fit spectra by talking to a chat assistant
(Claude Desktop, Claude Code, Cursor, Antigravity, and other MCP apps)
instead of writing code. The assistant asks you before it chooses energy
ranges, statistics, models, priors, or sampling plans, and every session
exports a standalone script that reproduces the fit.

```bash
pip install "bayspec[mcp]"   # also includes nautilus, UltraNest, and dynesty
which bayspec-mcp            # absolute path for the app's configuration
```

For Claude Desktop, add to `claude_desktop_config.json`
(*Settings > Developer > Edit Config*) and restart the app:

```json
{"mcpServers": {"bayspec": {"command": "/abs/path/to/bayspec-mcp"}}}
```

The [chat assistant guide](https://bayspec.readthedocs.io/en/latest/mcp.html)
covers the other apps, server options, and the *BaySpec* skill.


## Documentation

Read the [full documentation](https://bayspec.readthedocs.io) or browse
the [examples](https://github.com/jyangch/bayspec/tree/main/examples)
for typical workflows end to end.


## Citation

If you use `BaySpec` in your research, please cite the software version
used in your analysis. Citation metadata are provided in
[`CITATION.cff`](https://github.com/jyangch/bayspec/blob/main/CITATION.cff),
and a reusable BibTeX entry is available in
[`CITATION.bib`](https://github.com/jyangch/bayspec/blob/main/CITATION.bib).
For version 0.4.5:

> Yang, J. (2026). *BaySpec: Bayesian inference for high-energy astrophysical
> spectra* (Version 0.4.5) [Computer software].
> Zenodo. https://doi.org/10.5281/zenodo.23291373

```bibtex
@software{bayspec,
  author  = {Yang, Jun},
  title   = {{BaySpec}: Bayesian inference for high-energy astrophysical spectra},
  version = {0.4.5},
  year    = {2026},
  month   = oct,
  date    = {2026-10-11},
  publisher = {Zenodo},
  doi     = {10.5281/zenodo.23291373},
  url     = {https://doi.org/10.5281/zenodo.23291373}
}
```

Cite the version-specific DOI for the version used in your analysis.
The [all-versions DOI](https://doi.org/10.5281/zenodo.23291372) identifies
BaySpec across releases and links to the latest archived version.


## License

`BaySpec` is distributed under the
[GPL-3.0](https://www.gnu.org/licenses/gpl-3.0-standalone.html) license.
