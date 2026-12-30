# Testing BaySpec

Run the test suite from the repository root with Python 3.10 or later. Use a
virtual environment so tests run against the checkout and its dependencies.

```bash
python -m pip install -e ".[all]" pytest mpmath ruff
MPLBACKEND=Agg python -m pytest -q -rs -m "not slow"
```

The base installation (`pip install -e .`) covers core data handling, response
matrices, spectral statistics, pure-Python/Numba models (including synchrotron
physics), maximum-likelihood fitting, `emcee`, session workflows, and skill
export. Optional Python samplers (`dynesty`, `nautilus-sampler`, `ultranest`,
`h5py`, `dill`) and the MCP server (`bayspec[mcp]`) are installed via
`pip install -e ".[all]"`.

Native scientific toolchains (HEASoft/`ftgrouppha`, compiled XSPEC models via
`xspec_models_cxc`, native `libmultinest` for `pymultinest`, and `astromodels`)
are optional. Tests requiring unavailable optional packages or native libraries
skip cleanly with explicit reasons rather than failing collection.

## Test layout

| Directory | Scope |
| --- | --- |
| `tests/` | Top-level package imports, lazy loading, and shared constants |
| `tests/util/` | Priors, parameters, significance, model selection, plotting, and helpers |
| `tests/data/` | Spectra, responses, grouping, time-interval averaging, and live updates |
| `tests/model/` | Local additive/multiplicative/synchrotron models, XSPEC/astromodels wrappers |
| `tests/infer/` | Statistics, `MaxLikeFit`, `Posterior`/`Bootstrap`, worker pools, MPI, and samplers |
| `tests/session/` | Session persistence, diagnostics, job workers, model comparison, and script export |
| `tests/mcp/` | `bayspec-mcp` CLI, stdio isolation, MCP server tools, and wheel/sdist packaging |
| `tests/integration/` | External HEASoft cross-checks (`ftgrouppha` optimal grouping parity) |

## Pytest markers and common commands

Markers are registered with `--strict-markers` in [pyproject.toml](../pyproject.toml):

- `sampler`: tests that execute optional pure-Python nested samplers (`dynesty`, `nautilus`, `ultranest`).
- `multinest`: tests that require `pymultinest` with a usable native `libmultinest` library.
- `xspec`: tests that require `xspec_models_cxc` with initialized HEASoft XSPEC models.
- `astromodels`: tests that require optional `astromodels`.
- `heasoft`: integration tests calling HEASoft CLI tools (`ftgrouppha`).
- `mcp`: tests requiring `bayspec[mcp]` (`mcp` and `anyio`).
- `anyio`: async MCP server and stdio tests driven by `anyio`.
- `slow`: full wheel and sdist build verification tests.

| Goal | Command |
| --- | --- |
| Base suite without optional extras | `MPLBACKEND=Agg python -m pytest -q -rs -m "not slow"` |
| Full pure-Python suite (`[all]`) | `MPLBACKEND=Agg python -m pytest -q -rs -m "not slow"` |
| Packaging wheel/sdist tests | `python -m pip install build setuptools wheel && python -m pytest -q -rs -m slow` |
| XSPEC & HEASoft tests (after `headas-init.sh`) | `MPLBACKEND=Agg python -m pytest -q -rs -m "xspec or heasoft"` |
| Native MultiNest tests | `MPLBACKEND=Agg python -m pytest -q -rs -m multinest` |
| MCP server and CLI tests | `MPLBACKEND=Agg python -m pytest -q -rs tests/mcp` |

Run as a regular (non-root) user so directory-permission tests are exercised.
In a full HEASoft environment (with `headas-init.sh` sourced),
`-m "xspec or heasoft"` should execute all 26 tests with zero skips.
`test_legacy_v046_archive_pickle_unpickles_cleanly` in
`tests/infer/test_analyzer_replay_and_compat.py` requires full Git history
containing commit `1ef04ea` and skips automatically on shallow checkouts
(including default GitHub Actions clones).

## Matching CI

GitHub Actions ([ci.yml](../.github/workflows/ci.yml)) runs on Linux with
Python 3.10 and 3.12 across three jobs:

1. `quality`: checks lint and formatting with pinned Ruff (`ruff==0.17.8`).
2. `package`: builds both wheel and sdist in a clean temporary directory,
   verifies that development files, tests, and local private model directories
   are excluded while cross-section tables and skill files match the source
   byte-for-byte, installs the wheel into an isolated virtual environment
   without optional extras, and runs the base test suite against the installed
   wheel.
3. `test`: installs `-e ".[all]"`, runs the full pure-Python test suite
   (`-m "not slow"`), builds a wheel, installs `"${wheel}[mcp]"` into a clean
   isolated virtual environment, and verifies `bayspec-mcp` CLI commands and
   live stdio handshake.

To reproduce the local lint and format checks:

```bash
ruff check bayspec tests setup.py
ruff format --check bayspec tests setup.py
```
