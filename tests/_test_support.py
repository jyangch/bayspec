"""Shared path constants, optional-dependency guards, and synthetic fixtures."""

import importlib
import importlib.util
import os
import shutil
import sys

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
EXAMPLE_DIR = os.path.join(REPO_ROOT, 'examples')
EXAMPLE_DATA_DIR = os.path.join(EXAMPLE_DIR, 'data')


def example_path(*parts):
    """Return the absolute path to a file under ``examples/data``."""

    return os.path.join(EXAMPLE_DATA_DIR, *parts)


def example_triplet(folder, stem):
    """Return ``src``/``bkg``/``rsp`` paths for a bundled example dataset."""

    base = os.path.join(EXAMPLE_DIR, folder, stem)

    return {'src': base + '.src', 'bkg': base + '.bkg', 'rsp': base + '.rsp'}


def subprocess_env(extra=None, remove=()):
    """Return a subprocess environment importing the same ``bayspec`` as the parent.

    When tests run against an installed distribution (for example a wheel under
    ``site-packages``), ``REPO_ROOT`` is omitted from ``PYTHONPATH`` so child
    processes also import the installed wheel rather than the source checkout.
    When tests run from the repository checkout, ``REPO_ROOT`` is prepended to
    ``PYTHONPATH`` so child processes launched in temporary working directories
    continue importing the checkout.
    """

    import bayspec

    env = os.environ.copy()
    for key in remove:
        env.pop(key, None)

    pkg_parent = os.path.realpath(
        os.path.dirname(os.path.dirname(os.path.abspath(bayspec.__file__)))
    )
    repo_real = os.path.realpath(REPO_ROOT)
    existing = env.get('PYTHONPATH')
    entries = [p for p in existing.split(os.pathsep) if p] if existing else []

    if pkg_parent == repo_real:
        if not any(os.path.realpath(p) == repo_real for p in entries):
            entries.insert(0, REPO_ROOT)
        env['PYTHONPATH'] = os.pathsep.join(entries)
    elif entries:
        filtered = [p for p in entries if os.path.realpath(p) != repo_real]
        if filtered:
            env['PYTHONPATH'] = os.pathsep.join(filtered)
        else:
            env.pop('PYTHONPATH', None)

    if extra:
        env.update(extra)

    return env


def has_xspec_models():
    """Return whether ``xspec_models_cxc`` is installed with compiled XSPEC models."""

    try:
        import xspec_models_cxc as xsp
    except (ImportError, OSError):
        return False

    return hasattr(xsp, 'powerlaw') and hasattr(xsp, 'TBabs')


def require_xspec():
    """Return ``bayspec.model.xspec`` or skip if compiled XSPEC models are unavailable."""

    if not has_xspec_models():
        pytest.skip('xspec_models_cxc with initialized HEASoft models is not available')

    return importlib.import_module('bayspec.model.xspec')


def has_multinest():
    """Return whether ``pymultinest`` and its native ``libmultinest`` library are usable."""

    try:
        importlib.import_module('pymultinest')
    except (ImportError, OSError, SystemExit):
        return False

    pmn_run = sys.modules.get('pymultinest.run')
    lib = getattr(pmn_run, 'lib', None)

    return lib is not None and hasattr(lib, 'run')


def require_multinest():
    """Return ``pymultinest`` or skip if the native MultiNest library is unavailable."""

    if not has_multinest():
        pytest.skip('native MultiNest shared library is not available')

    return sys.modules['pymultinest']


def require_astromodels():
    """Return ``bayspec.model.astro`` or skip if ``astromodels`` is unavailable."""

    pytest.importorskip('astromodels')

    return importlib.import_module('bayspec.model.astro')


def has_mcp():
    """Return whether the optional ``bayspec[mcp]`` stack (``mcp`` and ``anyio``) is installed."""

    try:
        has_sdk = importlib.util.find_spec('mcp.server.fastmcp') is not None
        has_anyio = importlib.util.find_spec('anyio') is not None
    except ModuleNotFoundError:
        return False

    return has_sdk and has_anyio


def require_ruff():
    """Return the path to the ``ruff`` CLI or skip if it is not on ``PATH``."""

    executable = shutil.which('ruff')
    if executable is None:
        pytest.skip('ruff CLI is not available')

    return executable


def make_minimal_katu_docs(tmp_path):
    """Create a synthetic ``katu/prompt.toml`` tree matching the public wrapper keys."""

    katu_dir = tmp_path / 'katu'
    katu_dir.mkdir(parents=True, exist_ok=True)
    (katu_dir / 'prompt.toml').write_text(
        '[Flux]\n'
        'z = 1.0\n\n'
        '[General]\n'
        't_obs_start = 0.0\n'
        't_obs_end = 20.0\n\n'
        '[Prompt]\n'
        'B_0 = 1.0\n'
        'alpha = 1.0\n'
        'prompt_gmin = 5.0\n'
        'Gamma_init = 2.0\n'
        'prompt_p = 3.0\n'
        't_inj = 10.0\n'
        'R_0 = 15.0\n'
        'Q_0 = 40.0\n',
        encoding='utf-8',
    )

    return str(tmp_path)
