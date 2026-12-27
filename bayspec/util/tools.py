"""General-purpose helpers shared across the package.

Sections, top to bottom:
    - Naming and FITS inputs: variable-name lookup and path/``BytesIO``
      normalization for (indexed) FITS readers.
    - JSON: numpy-aware encoder and ``json_dump``.
    - Containers: 1-based ``SuperDict`` and picklable ``WeakRefSet``.
    - Caching: argument-keyed ``memoized`` methods and dependency-aware
      ``memoized_property``.
    - Numerics: ``log_cosh``, energy/time grids, numba trapezoidal
      integrators, and cached Gauss-Legendre nodes.
    - Validation and time: ``validate_scalar``, ``parse_time``, ``parse_negrid``,
      ``parse_ntgrid``, ``build_time_quadrature``.
    - Posterior summary and model selection: ``sample_statistic`` and
      ``select_model``.
"""

from collections import OrderedDict
from collections.abc import Mapping
import copy
from datetime import date, datetime
import functools
import hashlib
import inspect
from io import BytesIO
from itertools import islice
import json
from numbers import Integral
import operator
import os
import warnings
import weakref

import numba as nb
import numpy as np

_MEMOIZED_PREFIX = '_memoized_'
_MEMOIZED_CACHE_SIZE = 10
_MEMOIZED_PROPERTY_PREFIX = '_cached_'
_MISSING = object()
_PLAIN_SCALAR_TYPES = frozenset({int, float, str, np.int64, np.float64})


def _is_user_var_name(name):
    """Return ``True`` for ordinary Python identifiers excluding IPython cache keys."""

    if not name.isidentifier():
        return False

    return name not in ('_', '__', '___') and not (
        len(name) > 1 and name[0] == '_' and name[1:].isdigit()
    )


def get_obj_name(obj):
    """Walk call frames and return the outermost local name bound to ``obj``.

    Used to label spectra, responses, data units and ``Data`` containers by the
    variable name the user chose. Skips synthetic locals and IPython
    display-history cache entries (``_``, ``__``, ``___``, ``_<digits>``), and
    takes the earliest binding in each frame so later aliases do not mask the
    original name.

    Args:
        obj: Object to look up by identity in each frame's locals.

    Returns:
        The name found in the outermost frame, or ``None`` if ``obj`` is not
        bound to any eligible local name.
    """

    found = None
    frame = inspect.currentframe()
    try:
        frame = frame.f_back if frame is not None else None
        while frame is not None:
            for name, val in frame.f_locals.items():
                if val is obj and _is_user_var_name(name):
                    found = name
                    break
            frame = frame.f_back
    finally:
        del frame

    return found


def _split_row_index(path):
    """Split ``"path:ii"`` into ``(path, ii)``, or return ``(path, None)``.

    Only a final ``:`` followed by an integer marks a row index, so a path
    with colons elsewhere (such as a ``12:00:00`` directory) stays whole.
    """

    head, sep, tail = path.rpartition(':')
    if sep:
        try:
            return head.strip(), int(tail)
        except ValueError:
            pass

    return path, None


def resolve_fits_input(file_obj, ii=None, label='file', indexed=False):
    """Normalize a FITS input given as a path or ``BytesIO`` plus a row index.

    A ``BytesIO`` is deep-copied so that reading never moves the caller's
    stream position. For indexed (type II) inputs the row index comes from
    ``ii`` or, when ``ii`` is None, from a ``"path:ii"`` suffix on a string
    path; an explicit ``ii`` leaves the path untouched.

    Args:
        file_obj: Path string or ``BytesIO`` holding the FITS bytes.
        ii: 0-based row index (PHA2) or 1-based ``EXTVER`` (RSP2/ARF2) for
            indexed inputs; ignored otherwise.
        label: Input name used in error messages, e.g. ``'src_file'``.
        indexed: Whether the input is a multi-row (type II) file.

    Returns:
        ``(file_obj, ii)``, with ``ii`` an ``int`` for indexed inputs and
        ``None`` otherwise.

    Raises:
        ValueError: If ``file_obj`` is neither a string nor ``BytesIO``.
        TypeError: If an indexed input has no integer row index.
    """

    if isinstance(file_obj, BytesIO):
        file_obj = copy.deepcopy(file_obj)
    elif isinstance(file_obj, str):
        if indexed and ii is None:
            file_obj, ii = _split_row_index(file_obj)
    else:
        raise ValueError(f'unsupported {label} type')

    if not indexed:
        return file_obj, None

    if isinstance(ii, (bool, np.bool_)) or not isinstance(ii, (int, np.integer)):
        raise TypeError(f'ii should be int, got {type(ii).__name__}')

    return file_obj, int(ii)


def dispatch_fits_loader(file_obj, ii, load_single, load_indexed):
    """Call ``load_indexed`` for an index or ``"path:ii"``, else ``load_single``.

    A path counts as ``"path:ii"`` only when it ends in ``:`` plus an integer
    (see :func:`resolve_fits_input`).

    Args:
        file_obj: Path string or ``BytesIO`` holding the FITS bytes.
        ii: Row or extension index, or ``None``.
        load_single: Loader for single-row (type I) files, called as ``load_single(file_obj)``.
        load_indexed: Loader for multi-row (type II) files, called as ``load_indexed(file_obj, ii)``.

    Returns:
        Whatever the selected loader returns.
    """

    if ii is not None or (isinstance(file_obj, str) and _split_row_index(file_obj)[1] is not None):
        return load_indexed(file_obj, ii)

    return load_single(file_obj)


class JsonEncoder(json.JSONEncoder):
    """JSON encoder that understands numpy, set, datetime, and ``todict``-ables.

    Falls back to the default encoder for anything else, so ``TypeError``
    is still raised on unsupported objects.
    """

    def default(self, obj):
        """Serialize numpy scalars/arrays, sets, dates, ``todict``-ables, and ``BytesIO``."""

        if isinstance(obj, np.generic):
            return obj.item()

        if isinstance(obj, np.ndarray):
            return obj.tolist()

        if isinstance(obj, set):
            return list(obj)

        if isinstance(obj, (datetime, date)):
            return obj.isoformat()

        if hasattr(obj, 'todict') and callable(obj.todict):
            return obj.todict()

        if isinstance(obj, BytesIO):
            return getattr(obj, 'name', None)

        return super().default(obj)


def json_dump(data, filepath, indent=4, ensure_ascii=False):
    """Write ``data`` to ``filepath`` as JSON using :class:`JsonEncoder`.

    Creates missing parent directories. Uses UTF-8 and leaves non-ASCII
    characters intact by default.

    Args:
        data: Serializable payload; may contain numpy and datetime values.
        filepath: Target path; parents are created if absent.
        indent: Indentation width for pretty-printing.
        ensure_ascii: When ``True``, escape non-ASCII characters.
    """

    dirpath = os.path.dirname(os.fspath(filepath))
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=indent, ensure_ascii=ensure_ascii, cls=JsonEncoder)


class SuperDict(OrderedDict):
    """``OrderedDict`` that also supports 1-based positional indexing.

    Integer keys are interpreted as ordinal positions; every other key
    type falls through to the underlying dictionary.
    """

    def __getitem__(self, key):
        """Look up by ordinal position when ``key`` is an integer, else by key.

        Booleans are not positions, so ``True`` is looked up as a key.

        Raises:
            IndexError: If an integer ``key`` is outside ``[1, len(self)]``.
        """

        if isinstance(key, (int, np.integer)) and not isinstance(key, (bool, np.bool_)):
            real_index = int(key) - 1

            if real_index < 0 or real_index >= len(self):
                raise IndexError('index out of range')

            actual_key = next(islice(self.keys(), real_index, None))

            return super().__getitem__(actual_key)

        return super().__getitem__(key)


class WeakRefSet:
    """Picklable weak-reference set that reconstructs empty on deserialization."""

    def __init__(self):

        self._refs = weakref.WeakSet()

    def add(self, item):
        """Add ``item`` to the weak-reference set."""

        self._refs.add(item)

    def discard(self, item):
        """Remove ``item`` from the set if present."""

        self._refs.discard(item)

    def __iter__(self):
        """Iterate over a snapshot of currently live items."""

        return iter(tuple(self._refs))

    def __len__(self):
        """Return the number of currently live items."""

        return len(self._refs)

    def __contains__(self, item):
        """Return whether ``item`` is currently in the set."""

        return item in self._refs

    def __reduce__(self):

        return (type(self), ())


def get_fingerprint(x):
    """Recursively build a hashable fingerprint of ``x``.

    Used as cache-key material for :func:`memoized` and
    :func:`memoized_property`. The output is a nested tuple containing
    only hashable leaves, so it can be used directly as a ``dict`` key.

    Handling by type:
        - ``np.ndarray``: ``(tag, shape, dtype, blake2b(content))`` for
          numeric/fixed-width buffers (zero-copy when C-contiguous), or
          element-wise recursion when ``dtype.hasobject`` is true.
          Content hashing means identical buffers hit the cache and
          in-place modifications correctly invalidate it.
        - ``np.void``: recursed field-wise for structured scalars, else
          tagged raw bytes.
        - ``bool`` / ``np.bool_``: tagged, so ``True`` and ``1`` (equal
          and equally hashed) give different fingerprints.
        - Scalar ``NaN`` (``float`` / ``np.floating``): tagged as
          ``('float_nan',)`` so identical ``NaN`` keys match.
        - ``list`` / ``tuple``: recursed element-wise; the container
          type is preserved in the tag so a list and a tuple with the
          same items produce different fingerprints. A flat sequence of
          non-``NaN`` plain scalars skips recursion and gives the same
          result.
        - ``set`` / ``frozenset``: recursed element-wise into a
          ``frozenset``, so element order does not matter.
        - ``dict``: recursed key- and value-wise into a ``frozenset`` of
          pairs, so insertion order and mixed key types do not matter.
        - Anything else: returned as-is. The caller is responsible for
          ensuring it is hashable; unhashable values will raise when
          the fingerprint is used as a key.

    Args:
        x: Any object to fingerprint.

    Returns:
        A hashable (possibly nested) structure uniquely identifying
        ``x`` for caching purposes.
    """

    if isinstance(x, np.ndarray):
        if x.dtype.hasobject:
            return (
                'ndarray_obj',
                x.shape,
                x.dtype,
                tuple(get_fingerprint(elem) for elem in x.flat),
            )

        buf = x if x.flags.c_contiguous else np.ascontiguousarray(x)

        return (
            'ndarray',
            x.shape,
            x.dtype,
            hashlib.blake2b(buf, digest_size=16).digest(),
        )

    if isinstance(x, np.void):
        if x.dtype.names:
            return (
                'np_void',
                x.dtype,
                tuple(get_fingerprint(x[name]) for name in x.dtype.names),
            )
        return ('np_void', x.dtype, bytes(x))

    if isinstance(x, (bool, np.bool_)):
        return ('bool', bool(x))

    if isinstance(x, (float, np.floating)) and np.isnan(x):
        return ('float_nan',)

    if isinstance(x, (list, tuple)):
        if all(type(elem) in _PLAIN_SCALAR_TYPES and (elem == elem) for elem in x):
            return (type(x).__name__, tuple(x))
        return (type(x).__name__, tuple(get_fingerprint(elem) for elem in x))

    if isinstance(x, (set, frozenset)):
        return (type(x).__name__, frozenset(get_fingerprint(elem) for elem in x))

    if isinstance(x, dict):
        return (
            'dict',
            frozenset((get_fingerprint(k), get_fingerprint(v)) for k, v in x.items()),
        )

    return x


def memoized(func):
    """Memoize a method per instance, keyed on its call arguments.

    Each decorated method gets a per-instance LRU cache of at most
    ``_MEMOIZED_CACHE_SIZE`` entries, keyed on a fingerprint of the arguments
    normalized by the method signature. Equivalent positional, keyword, and
    omitted-default calls therefore share one entry. Numpy arrays are
    fingerprinted by content hash (BLAKE2b) along with shape and dtype, so
    identical contents hit the cache and in-place modifications correctly
    invalidate it. Apply it as ``@memoized``.

    Args:
        func: Method to memoize.

    Returns:
        The memoized method.
    """

    cache_attr = f'{_MEMOIZED_PREFIX}{func.__name__}'
    signature = inspect.signature(func)

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):

        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        fingerprint = tuple(
            (name, get_fingerprint(value)) for name, value in tuple(bound.arguments.items())[1:]
        )

        cache = getattr(self, cache_attr, None)
        if cache is None:
            cache = OrderedDict()
            setattr(self, cache_attr, cache)

        if fingerprint in cache:
            cache.move_to_end(fingerprint)

            return cache[fingerprint]

        result = func(self, *args, **kwargs)

        cache[fingerprint] = result
        if len(cache) > _MEMOIZED_CACHE_SIZE:
            cache.popitem(last=False)

        return result

    return wrapper


def clear_memoized(obj, *names):
    """Drop :func:`memoized` caches from ``obj``.

    Args:
        obj: Instance whose caches should be cleared.
        *names: Method names to clear; clears every memoized method when
            empty.
    """

    if names:
        for name in names:
            attr = f'{_MEMOIZED_PREFIX}{name}'
            if hasattr(obj, attr):
                delattr(obj, attr)
    else:
        for attr in list(vars(obj).keys()):
            if attr.startswith(_MEMOIZED_PREFIX):
                delattr(obj, attr)


def memoized_property(dep_getter=None):
    """Per-instance memoized-property decorator with optional dependency tracking.

    The property counterpart of :func:`memoized`. Apply it with parentheses,
    ``@memoized_property()`` or ``@memoized_property(dep_getter)``, since a
    ``dep_getter`` is itself a one-argument callable.

    On each access, ``dep_getter(self)`` is reduced to a fingerprint via
    :func:`get_fingerprint` (numpy arrays are content-hashed by BLAKE2b
    along with shape and dtype). When the fingerprint differs from the
    last observed one, the cache is invalidated and the method is re-run.

    Cache state lives on the instance as ``_cached_<name>`` and
    ``_cached_dep_<name>``; drop it with :func:`clear_memoized_property`.
    The ``_cached_`` prefix predates the rename from ``cached_property`` and
    is kept so that older pickles still restore.

    Args:
        dep_getter: Callable mapping ``self`` to the dependency value.
            When ``None``, the property caches forever after the first
            access.

    Returns:
        A ``property`` whose getter memoizes the underlying method.
    """

    if dep_getter is None:

        def dep_getter(self):
            return None

    def decorator(func):

        cache_attr = f'{_MEMOIZED_PROPERTY_PREFIX}{func.__name__}'
        dep_attr = f'{_MEMOIZED_PROPERTY_PREFIX}dep_{func.__name__}'

        @property
        @functools.wraps(func)
        def wrapper(self):
            current_dep = get_fingerprint(dep_getter(self))
            last_dep = getattr(self, dep_attr, _MISSING)

            if last_dep is _MISSING or last_dep != current_dep:
                value = func(self)
                setattr(self, cache_attr, value)
                setattr(self, dep_attr, current_dep)

            return getattr(self, cache_attr)

        return wrapper

    return decorator


def clear_memoized_property(obj, *names):
    """Drop :func:`memoized_property` caches from ``obj``.

    Args:
        obj: Instance whose caches should be cleared.
        *names: Property names to clear; clears every cached property
            when empty.
    """

    if names:
        for name in names:
            for attr in (
                f'{_MEMOIZED_PROPERTY_PREFIX}{name}',
                f'{_MEMOIZED_PROPERTY_PREFIX}dep_{name}',
            ):
                if hasattr(obj, attr):
                    delattr(obj, attr)
    else:
        for attr in list(vars(obj).keys()):
            if attr.startswith(_MEMOIZED_PROPERTY_PREFIX):
                delattr(obj, attr)


def log_cosh(x):
    """Return ``ln(cosh(x))`` without overflow for large ``|x|``."""

    return np.logaddexp(x, -x) - np.log(2.0)


def match_energy_time(E, T):
    """Return ``E`` and ``T`` as matching 1-D arrays plus a scalar-input flag.

    Args:
        E: Photon energy in keV, scalar or array.
        T: Time in s, scalar or array with the same shape as ``E``.

    Returns:
        ``(E, T, scalar)``: both inputs as arrays of equal shape (scalars are
        promoted to shape ``(1,)``) and whether the inputs were scalars.

    Raises:
        ValueError: If ``T`` is or contains ``None`` (a time-dependent model
            needs numeric times), if only one of ``E`` and ``T`` is a scalar,
            or if their shapes differ.
    """

    E, T = np.asarray(E), np.asarray(T)
    if T.dtype == object and any(t is None for t in T.ravel()):
        raise ValueError('T is or contains None; a time-dependent model needs numeric times')
    scalar = E.ndim == 0
    if scalar != (T.ndim == 0):
        raise ValueError('E and T must both be scalars or both be arrays')
    if scalar:
        return E[np.newaxis], T[np.newaxis], True
    if E.shape != T.shape:
        raise ValueError('E and T must have the same shape')

    return E, T, False


def build_energy_time_grid(ebin, negrid, tnodes):
    """Build the flattened energy and time evaluation grid of binned photon energies.

    Each photon bin gets ``negrid`` evenly spaced energies (clipped below at
    1e-10 keV) at every time node. The flattened order is bin, then time node,
    then energy point, matching the layout expected by :meth:`Model.integ`.

    Args:
        ebin: Photon bin edges in keV, shape ``(nebin, 2)``.
        negrid: Number of energy points per bin (>= 2).
        tnodes: Time nodes in s, 1-D array of length ``ntnode``.

    Returns:
        ``(egrid, tgrid)``, two float arrays of length ``nebin * ntnode * negrid``.
    """

    scale = np.linspace(0.0, 1.0, negrid, dtype=float)
    egrid = ebin[:, [0]] + (ebin[:, [1]] - ebin[:, [0]]) * scale
    np.maximum(egrid, 1e-10, out=egrid)
    egrid = np.repeat(egrid[:, None, :], len(tnodes), axis=1).ravel()
    tgrid = np.tile(np.repeat(tnodes, negrid), len(ebin))

    return egrid, tgrid


@nb.njit(fastmath=True, cache=True)
def trapz_1d(y, x):
    """Integrate ``y`` over ``x`` with the trapezoidal rule (numba-accelerated).

    Args:
        y: 1D array of integrand values.
        x: 1D array of sample points; must match ``y`` in length.

    Returns:
        The trapezoidal integral of ``y`` over ``x``.
    """

    acc = 0.0
    for i in range(len(y) - 1):
        acc += 0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i])

    return acc


@nb.njit(fastmath=True, cache=True)
def trapz_2d(y, x):
    """Row-wise trapezoidal integration of a 2D array (numba-accelerated).

    Args:
        y: 2D array; integration runs along columns for each row.
        x: 2D array of matching shape holding the sample points.

    Returns:
        1D array of row integrals, length equal to ``y.shape[0]``.
    """

    nrow, ncol = y.shape
    out = np.empty(nrow, dtype=np.float64)

    for i in range(nrow):
        acc = 0.0
        for j in range(ncol - 1):
            acc += 0.5 * (y[i, j] + y[i, j + 1]) * (x[i, j + 1] - x[i, j])
        out[i] = acc

    return out


@functools.lru_cache(maxsize=64)
def _leggauss_cached(n):
    """Return cached ``n``-point Gauss-Legendre nodes and weights on ``[-1, 1]``."""

    return np.polynomial.legendre.leggauss(n)


def _is_real_scalar(value):
    """Return ``True`` for finite real numeric scalars (excluding booleans)."""

    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and bool(np.isfinite(value))
    )


def validate_scalar(
    name,
    value,
    dtype=float,
    *,
    allow_none=False,
    gt=None,
    ge=None,
    lt=None,
    le=None,
):
    """Validate a scalar parameter or config value against type and bounds.

    Args:
        name: Parameter or config key name used in error messages.
        value: Candidate value to validate.
        dtype: Expected scalar type (``bool``, ``int``, or ``float``).
        allow_none: Whether ``None`` is accepted and returned as-is.
        gt: Optional strict lower bound (``value > gt``).
        ge: Optional inclusive lower bound (``value >= ge``).
        lt: Optional strict upper bound (``value < lt``).
        le: Optional inclusive upper bound (``value <= le``).

    Returns:
        Normalized Python ``bool``, ``int``, ``float``, or ``None``.

    Raises:
        ValueError: If ``dtype`` or a bound is invalid, or ``value`` fails
            type, finiteness, or bound checks.
    """

    if dtype not in (bool, int, float):
        raise ValueError(f'unsupported scalar dtype {dtype!r}; expected bool, int, or float')
    if not isinstance(allow_none, (bool, np.bool_)):
        raise ValueError(f"flag 'allow_none' must be bool, got {allow_none!r}")

    bounds = (
        ('gt', gt, operator.gt, '>'),
        ('ge', ge, operator.ge, '>='),
        ('lt', lt, operator.lt, '<'),
        ('le', le, operator.le, '<='),
    )
    if dtype is bool and any(bound is not None for _, bound, _, _ in bounds):
        raise ValueError('numeric bounds are not supported when dtype is bool')

    if allow_none and value is None:
        return None

    if dtype is bool:
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"'{name}' must be bool, got {value!r}")

        return bool(value)

    if dtype is int:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"'{name}' must be an integer, got {value!r}")
        out = int(value)
    else:
        if not _is_real_scalar(value):
            raise ValueError(f"'{name}' must be a finite real number, got {value!r}")
        out = float(value)

    for bound_name, bound, holds, symbol in bounds:
        if bound is None:
            continue
        if not _is_real_scalar(bound):
            raise ValueError(f"bound '{bound_name}' must be a finite real number, got {bound!r}")
        if not holds(out, bound):
            raise ValueError(f"'{name}' must be {symbol} {bound}, got {value!r}")

    return out


def parse_time(time):
    """Validate and normalize a scalar time tag or ``(t1, t2)`` time interval.

    Args:
        time: ``None``, a finite real scalar, or a 2-element sequence
            ``(t1, t2)`` with ``t1 < t2``.

    Returns:
        ``None``, a Python ``int``/``float``, or a canonical
        ``(float(t1), float(t2))`` tuple.

    Raises:
        ValueError: If ``time`` is neither ``None``, a finite scalar, nor a
            valid ``(t1, t2)`` interval with ``t1 < t2``.
    """

    if time is None:
        return None

    if _is_real_scalar(time):
        return int(time) if isinstance(time, (int, np.integer)) else float(time)

    if isinstance(time, (tuple, list, np.ndarray)):
        if isinstance(time, np.ndarray) and time.ndim != 1:
            raise ValueError('<time> interval must be a 1D sequence of length 2')
        if len(time) != 2:
            raise ValueError('<time> interval must contain exactly two values (t1, t2)')
        t1, t2 = time[0], time[1]
        if not (_is_real_scalar(t1) and _is_real_scalar(t2)):
            raise ValueError('<time> interval bounds must be finite real numbers')
        t1, t2 = float(t1), float(t2)
        if not (t1 < t2):
            raise ValueError('<time> interval must satisfy t1 < t2')
        return (t1, t2)

    raise ValueError('<time> parameter should be None, int/float, or a (t1, t2) interval')


def parse_negrid(negrid):
    """Validate the number of energy grid points; returns a Python ``int`` (>= 2).

    Raises:
        ValueError: If ``negrid`` is not an integer or is below 2.
    """

    return validate_scalar('negrid', negrid, int, ge=2)


def parse_ntgrid(ntgrid):
    """Validate the number of time quadrature nodes; returns a Python ``int`` (>= 1).

    Raises:
        ValueError: If ``ntgrid`` is not an integer or is below 1.
    """

    return validate_scalar('ntgrid', ntgrid, int, ge=1)


def build_time_quadrature(time, ntgrid=5):
    """Build time evaluation nodes and normalized averaging weights.

    Like :func:`build_energy_time_grid`, this is a pure builder: callers pass
    inputs already checked by :func:`parse_time` and :func:`parse_ntgrid`.

    Args:
        time: ``None``, a scalar time, or a ``(t1, t2)`` tuple, as returned by
            :func:`parse_time`.
        ntgrid: Number of Gauss-Legendre nodes used when ``time`` is an
            interval (ignored for ``None`` or scalar times), as returned by
            :func:`parse_ntgrid`.

    Returns:
        A ``(tnodes, tweights)`` pair of 1D arrays with ``sum(tweights) == 1``.
    """

    if time is None:
        return np.array([None], dtype=object), np.array([1.0], dtype=float)

    if isinstance(time, tuple):
        t1, t2 = time
        xi, wi = _leggauss_cached(ntgrid)
        tnodes = 0.5 * ((1.0 - xi) * t1 + (1.0 + xi) * t2)
        tweights = 0.5 * wi
        return tnodes, tweights

    return np.array([float(time)], dtype=float), np.array([1.0], dtype=float)


def sample_statistic(sample):
    """Summarize posterior draws with mean, median, and central credible intervals.

    Args:
        sample: Array of draws, shape ``(nsample, ...)``; statistics run along
            axis 0.

    Returns:
        Dict with keys ``mean``, ``median``, ``Isigma``, ``IIsigma``,
        ``IIIsigma`` (central 68.27/95.45/99.73% intervals) and ``90%``; each
        interval has shape ``(2, ...)`` holding the lower and upper quantiles.
    """

    statistic = {'mean': np.mean(sample, axis=0), 'median': np.median(sample, axis=0)}
    for key, level in (('Isigma', 68.27), ('IIsigma', 95.45), ('IIIsigma', 99.73), ('90%', 90)):
        q = level / 100
        statistic[key] = np.quantile(sample, [0.5 - q / 2, 0.5 + q / 2], axis=0)

    return statistic


def _describe_ic_diagnostics(result, criterion, npoint):
    """Describe available predictive diagnostics without asserting convergence."""

    diagnostic = {'status': 'not_assessed', 'reasons': []}
    if criterion not in ('WAIC', 'LOOIC'):
        return diagnostic

    reasons = diagnostic['reasons']
    warning_flag = result.get('warning')
    incomplete = not isinstance(warning_flag, (bool, np.bool_))
    has_warning = bool(warning_flag) if not incomplete else False
    if incomplete:
        reasons.append('The criterion warning flag is missing or invalid.')
    if has_warning:
        reasons.append(f'{criterion} reports a diagnostic warning.')

    if criterion == 'LOOIC':
        masks = {}
        for name in ('nearly_constant', 'psis_failed'):
            mask = np.zeros(npoint, dtype=bool)
            if name in result:
                supplied = np.asarray(result[name])
                if supplied.shape == (npoint,) and supplied.dtype.kind == 'b':
                    mask = supplied
                else:
                    incomplete = True
                    reasons.append(f'{name} channel flags are invalid.')
            masks[name] = mask
            diagnostic[f'{name}_channels'] = np.flatnonzero(mask).tolist()
        if masks['nearly_constant'].any():
            reasons.append('Nearly constant channels used raw weights; no Pareto tail was fitted.')
        if masks['psis_failed'].any():
            has_warning = True
            reasons.append(
                'PSIS failed on nonconstant channels; raw-weight fallback is unreliable.'
            )

        try:
            pareto_k = np.asarray(result.get('pareto_k'), dtype=float)
            good_k = float(result.get('good_k'))
            k_metadata_valid = pareto_k.shape == (npoint,) and np.isfinite(good_k)
        except (TypeError, ValueError):
            k_metadata_valid = False
        if not k_metadata_valid:
            incomplete = True
            reasons.append('Pareto-k values or their diagnostic threshold are missing or invalid.')
        else:
            high_k = pareto_k > good_k
            unexplained_k = (np.isnan(pareto_k) | np.isneginf(pareto_k)) & ~(
                masks['nearly_constant'] | masks['psis_failed']
            )
            diagnostic['high_k_channels'] = np.flatnonzero(high_k).tolist()
            diagnostic['unexplained_k_channels'] = np.flatnonzero(unexplained_k).tolist()
            if high_k.any():
                has_warning = True
                reasons.append('Pareto-k exceeds good_k on one or more channels.')
            if unexplained_k.any():
                incomplete = True
                reasons.append('Undefined Pareto-k values have no recorded fallback explanation.')

    if has_warning:
        diagnostic['status'] = 'warning'
    elif incomplete:
        diagnostic['status'] = 'insufficient'
    else:
        diagnostic['status'] = 'no_warning'
    return diagnostic


def _parse_ic_float(value, message, *, gt=None, ge=None):
    """Convert an IC input to a finite float, rejecting booleans.

    Args:
        value: Candidate numeric value.
        message: Error message raised for any rejected input.
        gt: Optional strict lower bound (``value > gt``).
        ge: Optional inclusive lower bound (``value >= ge``).

    Returns:
        The value as a finite Python ``float``.

    Raises:
        ValueError: If ``value`` is boolean, non-numeric, nonfinite, or out of bounds.
    """

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if (
        not np.isfinite(value)
        or (gt is not None and value <= gt)
        or (ge is not None and value < ge)
    ):
        raise ValueError(message)

    return value


def _parse_ic_bundles(ic_by_model, criterion):
    """Return per-model IC records and the metadata every model must share.

    Args:
        ic_by_model: Mapping of model names to ``ic_criteria`` dictionaries.
        criterion: Requested criterion key.

    Returns:
        ``(models, metadata)``: records with ``value``, ``score`` and
        ``n_params`` per model, and ``(n_data_points, higher_is_better,
        scale)``.

    Raises:
        ValueError: If a bundle lacks ``criterion`` metadata, has invalid
            counts or values, or disagrees with another bundle on the number
            of data points, the direction or the scale.
    """

    models = {}
    common_metadata = None
    for model in sorted(ic_by_model):
        bundle = ic_by_model[model]

        try:
            n_params = bundle['n_params']
            n_data_points = bundle['n_data_points']
            result = bundle['criteria'][criterion]
            value = result['value']
            higher_is_better = result['higher_is_better']
            scale = result.get('scale')
        except (KeyError, TypeError) as exc:
            raise ValueError(f'{model}: missing or invalid {criterion} metadata: {exc}') from exc

        if not isinstance(higher_is_better, (bool, np.bool_)):
            raise ValueError(f'{model}: {criterion} higher_is_better must be boolean')
        for key, count in (('n_params', n_params), ('n_data_points', n_data_points)):
            if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
                raise ValueError(f'{model}: {key} must be a nonnegative integer')

        value = _parse_ic_float(value, f'{model}: {criterion} value must be finite')

        metadata = (n_data_points, higher_is_better, scale)
        if common_metadata is None:
            common_metadata = metadata
        elif metadata != common_metadata:
            raise ValueError(
                f'{model}: n_data_points, higher_is_better or scale differs between models'
            )

        models[model] = {
            'value': value,
            'score': value if higher_is_better else -value,
            'n_params': int(n_params),
        }

    return models, common_metadata


def _collect_ic_uncertainties(ic_by_model, models, criterion, n_data_points):
    """Return the inputs of the difference errors for ``criterion``.

    WAIC and LOOIC use pointwise values, lnZ uses each evidence error, and
    other criteria use neither.

    Returns:
        ``(pointwise, evidence_errors)``, two dicts keyed by model name.

    Raises:
        ValueError: If pointwise values are missing, misaligned, nonfinite or
            do not sum to the criterion value, or an lnZ error is invalid.
    """

    pointwise = {}
    evidence_errors = {}
    if criterion in ('WAIC', 'LOOIC'):
        if n_data_points < 2:
            raise ValueError(f'{criterion} selection requires at least two data points')
        for model, record in models.items():
            result = ic_by_model[model]['criteria'][criterion]
            try:
                values = np.asarray(result.get('pointwise'), dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{model}: invalid {criterion} pointwise values') from exc
            if values.shape != (n_data_points,) or not np.isfinite(values).all():
                raise ValueError(
                    f'{model}: {criterion} pointwise values must be finite and aligned'
                )
            if not np.isclose(values.sum(), record['value'], rtol=1e-10, atol=1e-10):
                raise ValueError(f'{model}: {criterion} pointwise sum differs from its value')
            pointwise[model] = values
    elif criterion == 'lnZ':
        for model in models:
            result = ic_by_model[model]['criteria'][criterion]
            evidence_errors[model] = _parse_ic_float(
                result.get('error'), f'{model}: lnZ error must be finite and nonnegative', ge=0
            )

    return pointwise, evidence_errors


def _compare_ic_models(
    models, reference_model, criterion, n_data_points, pointwise, evidence_errors
):
    """Return score differences and errors relative to ``reference_model``.

    Positive ``delta`` means worse than the reference.

    Raises:
        ValueError: If a difference or its error is nonfinite.
    """

    reference = models[reference_model]
    comparison_models = {}
    for model, record in models.items():
        status = 'not_assessed'
        error = None
        if criterion in ('WAIC', 'LOOIC'):
            statuses = (
                record['diagnostics']['status'],
                reference['diagnostics']['status'],
            )
            if 'warning' in statuses:
                status = 'warning'
            elif 'insufficient' in statuses:
                status = 'insufficient'
            else:
                status = 'no_warning'
        with np.errstate(over='ignore', invalid='ignore'):
            if criterion in ('WAIC', 'LOOIC'):
                difference = pointwise[model] - pointwise[reference_model]
                error = float(np.sqrt(n_data_points * np.var(difference, ddof=0)))
            elif criterion == 'lnZ':
                error = 0.0
                if model != reference_model:
                    error = float(
                        np.hypot(evidence_errors[model], evidence_errors[reference_model])
                    )
        if error is not None and not np.isfinite(error):
            raise ValueError(f'{model}: {criterion} difference error is nonfinite')
        delta = reference['score'] - record['score']
        if not np.isfinite(delta):
            raise ValueError(f'{model}: {criterion} score difference is nonfinite')
        comparison_models[model] = {
            'delta': delta,
            'delta_error': error,
            'comparison_status': status,
        }

    return {'reference_model': reference_model, 'models': comparison_models}


def select_model(ic_by_model, criterion='WAIC', threshold=None, sigma=2.0):
    """Select a model from named ``ic_criteria`` bundles.

    Score is the criterion value (higher-is-better) or its negative.
    Candidates satisfy ``delta < threshold`` or ``delta <= sigma * error``
    relative to the highest score. Select by fewest parameters, highest score,
    then lexicographically smallest name. Input bundles are not modified.

    Args:
        ic_by_model: Mapping of model names to ``ic_criteria`` dictionaries.
        criterion: Requested criterion key; must exist in every bundle.
        threshold: Positive finite difference in native criterion units. None
            uses 2 for AIC/AICc, ln(10) for BIC, ln(10)/2 for log-scale lnZ,
            and 8 for deviance-scale WAIC/LOOIC. Other criteria require a value.
        sigma: Positive finite difference-error multiplier (default 2).

    Returns:
        A dictionary containing ``best_model``, selection metadata, ``models``
        diagnostics, and ``comparisons`` grouped as ``selected`` and ``highest_score``.
        Each group has a ``reference_model`` and per-model ``models`` records;
        positive ``delta`` means worse than that reference.

    Raises:
        ValueError: Invalid inputs or inconsistent point counts, directions,
            scales, or pointwise sums.

    Note:
        Callers must ensure identical data/channel ordering and comparable
        likelihoods; data metadata is not checked. WAIC/LOOIC require at least
        two points and use paired error ``sqrt(N * var(pointwise_difference))``.
        lnZ uses ``hypot(error_model, error_reference)`` for independent evidence
        calculations (numerical uncertainty); self-comparison error is zero.
        Other criteria have no difference error. Diagnostic warnings or incomplete
        diagnostics emit warnings and mark selection ``provisional``, without
        excluding models. Thresholds are heuristics, not significance tests;
        diagnostic states do not establish convergence. See the model-selection
        guide in ``docs/source/bayspec.util.rst`` for statistical interpretation.
    """

    if not isinstance(ic_by_model, Mapping) or not ic_by_model:
        raise ValueError('ic_by_model must be a nonempty mapping of model names to IC bundles')
    if any(not isinstance(name, str) or not name for name in ic_by_model):
        raise ValueError('model names must be nonempty strings')
    if not isinstance(criterion, str) or not criterion:
        raise ValueError('criterion must be a nonempty string')

    use_default_threshold = threshold is None
    if use_default_threshold:
        defaults = {
            'AIC': 2.0,
            'AICc': 2.0,
            'BIC': np.log(10.0),
            'lnZ': 0.5 * np.log(10.0),
            'WAIC': 8.0,
            'LOOIC': 8.0,
        }
        if criterion not in defaults:
            raise ValueError(f'{criterion}: threshold must be provided explicitly')
        threshold = defaults[criterion]

    threshold = _parse_ic_float(threshold, 'threshold must be positive and finite', gt=0)
    sigma = _parse_ic_float(sigma, 'sigma must be positive and finite', gt=0)

    models, (n_data_points, higher_is_better, scale) = _parse_ic_bundles(ic_by_model, criterion)
    if use_default_threshold and criterion in ('WAIC', 'LOOIC', 'lnZ'):
        expected_scale = 'log' if criterion == 'lnZ' else 'deviance'
        if scale != expected_scale:
            raise ValueError(f'{criterion}: default threshold requires {expected_scale} scale')
        if higher_is_better != (criterion == 'lnZ'):
            raise ValueError(
                f'{criterion}: higher_is_better is incompatible with its default threshold'
            )

    pointwise, evidence_errors = _collect_ic_uncertainties(
        ic_by_model, models, criterion, n_data_points
    )

    selection_status = 'selected'
    for model, record in models.items():
        result = ic_by_model[model]['criteria'][criterion]
        diagnostic = _describe_ic_diagnostics(result, criterion, n_data_points)
        if result.get('warning', False) or diagnostic['status'] in ('warning', 'insufficient'):
            selection_status = 'provisional'
            warnings.warn(
                f'{model}: {criterion} has diagnostic warnings or incomplete diagnostics, '
                'model selection is provisional',
                UserWarning,
                stacklevel=2,
            )
        record['diagnostics'] = diagnostic

    highest_score_model = min(models, key=lambda model: (-models[model]['score'], model))
    highest_comparisons = _compare_ic_models(
        models, highest_score_model, criterion, n_data_points, pointwise, evidence_errors
    )

    candidates = []
    for model, comparison in highest_comparisons['models'].items():
        delta = comparison['delta']
        error = comparison['delta_error']
        if delta < threshold or (error is not None and delta <= sigma * error):
            candidates.append(model)

    best_model = min(
        candidates, key=lambda model: (models[model]['n_params'], -models[model]['score'], model)
    )
    best_comparisons = _compare_ic_models(
        models, best_model, criterion, n_data_points, pointwise, evidence_errors
    )

    return {
        'best_model': best_model,
        'candidate_models': candidates,
        'highest_score_model': highest_score_model,
        'criterion': criterion,
        'threshold': threshold,
        'sigma': sigma,
        'selection_status': selection_status,
        'models': models,
        'comparisons': {
            'selected': best_comparisons,
            'highest_score': highest_comparisons,
        },
    }
