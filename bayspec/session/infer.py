"""Fit-statistic preview, the maximum-likelihood fit and sampling plans.

The maximum-likelihood fit is a diagnostic: it reports the best fit but
leaves every parameter value as it found it (see :func:`run_maxlike`).
Sampling itself runs in a worker process (``worker.py``); this module only
validates settings, times the likelihood and recommends a sampler.
"""

import ctypes
import ctypes.util
import importlib.util
import inspect
import json
import math
import os
import sys
import time
from types import MappingProxyType

import numpy as np

from ..infer import BayesInfer

MAXLIKE_METHODS = ('iminuit', 'lmfit')
SAMPLERS = ('multinest', 'nautilus', 'ultranest', 'dynesty', 'emcee')

# python module that provides each sampler
SAMPLER_MODULES = MappingProxyType(
    {
        'multinest': 'pymultinest',
        'nautilus': 'nautilus',
        'ultranest': 'ultranest',
        'dynesty': 'dynesty',
        'emcee': 'emcee',
    }
)

# pip distribution that installs each sampler (its version is recorded in plans)
SAMPLER_DISTRIBUTIONS = MappingProxyType(
    {
        'multinest': 'pymultinest',
        'nautilus': 'nautilus-sampler',
        'ultranest': 'ultranest',
        'dynesty': 'dynesty',
        'emcee': 'emcee',
    }
)

# arguments the session sets itself, never taken from the user's settings
_RESERVED_SETTINGS = ('self', 'savepath', 'resume', 'random_seed', 'verbose')

# below these thresholds, nested samplers beat nautilus's network-training overhead
_FAST_NFREE = 5
_FAST_LOGLIKE_MS = 5.0


def _read_sampler_defaults():
    """Return bayspec's own default settings per sampler, from the method signatures."""

    defaults = {}
    for sampler in SAMPLERS:
        params = inspect.signature(getattr(BayesInfer, sampler)).parameters
        defaults[sampler] = MappingProxyType(
            {k: param.default for k, param in params.items() if k not in _RESERVED_SETTINGS}
        )

    return MappingProxyType(defaults)


SAMPLER_DEFAULTS = _read_sampler_defaults()


def _is_multinest_available():
    """Return whether ``pymultinest`` and its native MultiNest library are usable.

    Probes the shared library via ``ctypes`` before importing ``pymultinest``
    so a missing native library neither prints PyMultiNest's stdout error
    banner nor calls ``sys.exit(1)``, and avoids the macOS ``LoadLibrary(None)``
    false positive when ``find_library('multinest')`` returns ``None``.
    """

    pmn_run = sys.modules.get('pymultinest.run')
    if pmn_run is not None:
        lib = getattr(pmn_run, 'lib', None)

        return lib is not None and hasattr(lib, 'run')

    try:
        has_pkg = importlib.util.find_spec('pymultinest') is not None
    except (ImportError, ValueError):
        return False

    if not has_pkg:
        return False

    if sys.platform == 'darwin':
        lib_path = ctypes.util.find_library('multinest')
        if not lib_path:
            return False
    elif sys.platform in ('win32', 'cygwin'):
        lib_path = 'libmultinest.dll'
    else:
        lib_path = 'libmultinest.so'

    try:
        lib = ctypes.cdll.LoadLibrary(lib_path)
    except OSError:
        return False

    return hasattr(lib, 'run')


def installed_samplers():
    """Return ``{sampler: installed}`` for the five bayspec samplers.

    MultiNest counts as installed only when ``pymultinest`` and its native
    MultiNest shared library are both available.
    """

    installed = {}
    for sampler, module in SAMPLER_MODULES.items():
        if sampler == 'multinest':
            installed[sampler] = _is_multinest_available()
        else:
            installed[sampler] = importlib.util.find_spec(module) is not None

    return installed


def _matches_default_type(value, default):
    """Return whether ``value`` has the type of a sampler default.

    An int default takes an int, a float default any real number, a bool or
    str default its own type (a bool is never a number here); a ``None``
    default takes any JSON value.
    """

    if default is None:
        return True
    if isinstance(default, bool) or isinstance(value, bool):
        return isinstance(value, bool) and isinstance(default, bool)
    if isinstance(default, int):
        return isinstance(value, int)
    if isinstance(default, float):
        return isinstance(value, (int, float))

    return isinstance(value, type(default))


def check_sampler_settings(sampler, settings):
    """Merge ``settings`` over bayspec's defaults for ``sampler``.

    Args:
        sampler: One of :data:`SAMPLERS`.
        settings: Dict of keyword arguments for the sampler method, or ``None``.

    Returns:
        The merged settings dict.

    Raises:
        ValueError: On an unknown sampler, a key the sampler does not take
            (``savepath``, ``resume``, ``random_seed`` and ``verbose`` are set
            by the session), a value of another type than the default's (see
            :func:`_matches_default_type`), or a value that is not plain JSON.
    """

    if sampler not in SAMPLERS:
        raise ValueError(f'sampler should be one of {SAMPLERS}, got {sampler!r}')
    defaults = SAMPLER_DEFAULTS[sampler]
    settings = dict(settings or {})
    unknown = sorted(set(settings) - set(defaults))
    if unknown:
        raise ValueError(
            f'{sampler} does not take {", ".join(unknown)}; allowed settings: {", ".join(defaults)}'
        )
    for key, value in settings.items():
        if not _matches_default_type(value, defaults[key]):
            raise ValueError(
                f'{sampler} setting {key} should be a {type(defaults[key]).__name__}, got {value!r}'
            )
    try:
        json.dumps(settings, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'sampler settings should be plain JSON values: {exc}') from None

    return {**defaults, **settings}


def time_loglike(infer, ncall=3):
    """Return the median time of one likelihood evaluation, in ms.

    Evaluates at the current free values (tiny offsets defeat caching), after
    one warm-up call. Moves the parameters of ``infer``; pass a private copy.
    """

    theta = np.asarray(infer.free_pvalues, dtype=float)
    infer.calc_loglike(theta)
    times = []
    for i in range(1, ncall + 1):
        start = time.perf_counter()
        infer.calc_loglike(theta * (1 + 1e-9 * i))
        times.append((time.perf_counter() - start) * 1e3)

    return float(np.median(times))


def recommend_sampler(nfree, loglike_ms, installed):
    """Recommend a sampler from the dimension and likelihood cost.

    Args:
        nfree: Number of free parameters.
        loglike_ms: Time of one likelihood evaluation, ms.
        installed: ``{sampler: bool}`` as from :func:`installed_samplers`.

    Returns:
        ``(sampler, reason)``.

    Raises:
        ValueError: If no usable sampler is installed.
    """

    fast = nfree <= _FAST_NFREE and loglike_ms < _FAST_LOGLIKE_MS
    if fast:
        order = ('ultranest', 'dynesty', 'multinest', 'nautilus', 'emcee')
    else:
        order = ('nautilus', 'ultranest', 'dynesty', 'multinest', 'emcee')
    usable = [s for s in order if installed.get(s) and not (s == 'nautilus' and nfree < 2)]
    if not usable:
        raise ValueError('no usable sampler is installed; install ultranest or dynesty')

    sampler = usable[0]
    cost = f'{nfree} free parameters and {loglike_ms:.2g} ms per likelihood'
    if sampler == 'nautilus':
        why = f'{cost}: nautilus pays off for slow or high-dimensional problems'
    elif sampler == 'emcee':
        why = f'{cost}: emcee is the only usable sampler installed; it gives no evidence (lnZ)'
    elif fast:
        why = f'{cost}: a nested sampler is fastest and gives the evidence'
    else:
        missing = 'needs two free parameters' if nfree < 2 else 'is not installed'
        why = f'{cost}: nautilus would pay off but {missing}, so the next nested sampler'

    return sampler, why


def sampler_version(sampler):
    """Return the installed version of ``sampler``'s package, or ``None``."""

    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(SAMPLER_DISTRIBUTIONS[sampler])
    except PackageNotFoundError:
        return None


def _format_free_rows(infer, addresses):
    """Return ``[{'address', 'value'}]`` for the free parameters, in fit order."""

    return [{'address': addresses[id(par)], 'value': par.val} for par in infer.free_par.values()]


def preview_fit(infer, addresses):
    """Evaluate the fit statistic at the current parameter values.

    Args:
        infer: A bayspec ``Infer``.
        addresses: Map from ``id(Par)`` to its session address.

    Returns:
        Dict with ``stat``, ``dof``, ``stat_per_dof`` (``None`` when
        ``dof <= 0``) and ``free_params``.
    """

    stat, dof = float(infer.stat), int(infer.dof)

    return {
        'stat': stat,
        'dof': dof,
        'stat_per_dof': stat / dof if dof > 0 else None,
        'free_params': _format_free_rows(infer, addresses),
    }


def _to_finite_float(value):
    """Return ``value`` as a float, or ``None`` when it is missing or not finite."""

    if value is None or not math.isfinite(value):
        return None

    return float(value)


def read_maxlike_errors(savepath, names):
    """Read the parameter errors bayspec wrote for a maximum-likelihood fit.

    Args:
        savepath: Directory holding bayspec's ``1-maxlike_res.json``.
        names: Addresses of the free parameters, in fit order.

    Returns:
        ``(errors, minos_errors)``: ``errors`` maps each address to its
        symmetric error (Hesse for iminuit, ``stderr`` for lmfit; ``None``
        when it could not be estimated); ``minos_errors`` maps each address
        to ``[lower, upper]`` (iminuit only, else ``None``).
    """

    with open(os.path.join(savepath, '1-maxlike_res.json')) as f:
        saved = json.load(f)
    errors = {name: _to_finite_float(err) for name, err in zip(names, saved['errors'], strict=True)}
    minos = saved.get('minos_errors')
    if minos is not None:
        minos = {
            name: [_to_finite_float(low), _to_finite_float(high)]
            for name, (low, high) in zip(names, minos, strict=True)
        }

    return errors, minos


def run_maxlike(maxlike, method, savepath, addresses):
    """Run a maximum-likelihood fit and restore every parameter afterwards.

    Args:
        maxlike: A bayspec ``MaxLikeFit``.
        method: ``'iminuit'`` or ``'lmfit'``.
        savepath: Directory for the bootstrap sample and fit summary.
        addresses: Map from ``id(Par)`` to its session address.

    Returns:
        ``(bootstrap, summary)``: the bayspec ``Bootstrap`` (its stored
        truth is the best fit) and ``{'method', 'best', 'errors',
        'minos_errors', 'stat', 'dof'}`` with ``best`` mapping addresses to
        best-fit values (errors: see :func:`read_maxlike_errors`).

    Raises:
        ValueError: If ``method`` is not supported.
    """

    if method not in MAXLIKE_METHODS:
        raise ValueError(f'method should be one of {MAXLIKE_METHODS}, got {method!r}')

    saved = [(par, par.val) for par in maxlike.par.values()]
    try:
        bootstrap = getattr(maxlike, method)(savepath=savepath)
        best_values = {
            row['address']: float(row['value']) for row in _format_free_rows(maxlike, addresses)
        }
        errors, minos_errors = read_maxlike_errors(savepath, list(best_values))
        summary = {
            'method': method,
            'best': best_values,
            'errors': errors,
            'minos_errors': minos_errors,
            'stat': float(maxlike.stat),
            'dof': int(maxlike.dof),
        }
    finally:
        for par, value in saved:
            par.val = value

    return bootstrap, summary
