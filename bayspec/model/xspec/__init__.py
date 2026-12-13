"""Bayspec wrappers for XSPEC additive and multiplicative models.

Walks the available ``xspec_models_cxc`` model list and synthesizes a
bayspec :class:`Model` subclass for each one under an ``XS_<name>``
alias. Additive XSPEC models get a ``logNorm`` parameter on top of the
XSPEC-native parameter set. Helper functions (``chatter``, ``abund``,
``xsect``, ``cosmo``) expose the XSPEC global state through wrappers.

``capture_state``, ``apply_state`` and ``state_context`` snapshot and restore
that state for worker processes and posterior replays. The inference layer
reaches them through the thin forwarders in :mod:`bayspec.model`, which stay
importable without XSPEC installed.

Note:
    Wrapped models evaluate XSPEC on narrow micro-bins (relative width
    ``1e-5``) around each integration node so they compose pointwise with
    native bayspec models. This approximation is accurate for smooth
    continua, but narrow emission-line or grid-sensitive models (such as
    ``apec``, very narrow ``gaussian`` lines, and ``nteea``) are not
    flux-conserved over detector energy bins in the current implementation.
"""

from collections import OrderedDict
from contextlib import contextmanager
import threading

import numpy as np
import xspec_models_cxc as xsp

from ...util.param import Cfg, Par
from ...util.prior import unif
from ..model import Model

# guard process-global XSPEC tables (abundance/cross-section/cosmology) and C++ model calls.
_XSPEC_LOCK = threading.RLock()

_REDSHIFT_LABELS = ('Redshift', 'redshift')
# nsmax's 'redshift' is the gravitational redshift 1 + zg (XSPEC manual), not a cosmological one.
_GRAVITATIONAL_REDSHIFT_MODELS = ('nsmax',)
# models whose 'z' is the cosmological source redshift (XSPEC manual); jet's 'zdiss' is a radius.
_SOURCE_Z_MODELS = ('grbcomp', 'jet', 'kerrdisk', 'zkerrbb')
# models whose 'z' is an absorber redshift that XSPEC lets vary, so it stays a free Par.
_ABSORBER_Z_MODELS = ('heilin', 'lyman', 'zbabs')


__all__ = []

model_classes = {}
model_types = {}
for mtype, xs_mtype in (('add', xsp.ModelType.Add), ('mul', xsp.ModelType.Mul)):
    for name in xsp.list_models(modeltype=xs_mtype):
        model_classes[name] = getattr(xsp, name)
        model_types[name] = mtype


def list_xspec_models():
    """Return the ``XS_<name>`` aliases of every wrapped XSPEC model."""

    return [f'XS_{name}' for name in model_classes]


__all__.append('list_xspec_models')


def chatter(val=None):
    """Read or set the XSPEC chatter (verbosity) level.

    Args:
        val: New chatter level; ``None`` returns the current level.
    """

    with _XSPEC_LOCK:
        if val is None:
            return xsp.chatter()
        xsp.chatter(val)


__all__.append('chatter')


def abund(val=None):
    """Read or set the XSPEC elemental abundance table.

    Args:
        val: One of ``'angr'``, ``'aspl'``, ``'feld'``, ``'aneb'``,
            ``'grsa'``, ``'wilm'``, ``'lodd'``, ``'lpgp'``, ``'lpgs'``.
            ``None`` returns the current table.

    Raises:
        ValueError: If ``val`` is not in the allowed list.
    """

    allowed_abund = ['angr', 'aspl', 'feld', 'aneb', 'grsa', 'wilm', 'lodd', 'lpgp', 'lpgs']
    with _XSPEC_LOCK:
        if val is None:
            return xsp.abundance()
        if val not in allowed_abund:
            msg = f'{val} is not allowed abundance'
            raise ValueError(msg)
        xsp.abundance(val)


__all__.append('abund')


def xsect(val=None):
    """Read or set the XSPEC photoelectric cross-section table.

    Args:
        val: One of ``'bcmc'``, ``'obcm'``, ``'vern'``; ``None`` returns
            the current table.

    Raises:
        ValueError: If ``val`` is not in the allowed list.
    """

    allowed_xsect = ['bcmc', 'obcm', 'vern']
    with _XSPEC_LOCK:
        if val is None:
            return xsp.cross_section()
        if val not in allowed_xsect:
            msg = f'{val} is not allowed cross section'
            raise ValueError(msg)
        xsp.cross_section(val)


__all__.append('xsect')


def cosmo(val=None):
    """Read or set the XSPEC cosmology.

    Args:
        val: Dict with keys ``h0``, ``lambda0``, ``q0``; ``None`` returns
            the current cosmology.

    Raises:
        ValueError: If ``val`` does not carry exactly those keys.
    """

    allowed_key = ['h0', 'lambda0', 'q0']
    with _XSPEC_LOCK:
        if val is None:
            return xsp.cosmology()
        if not isinstance(val, dict) or set(val.keys()) != set(allowed_key):
            msg = f'{val} should be dict with keys h0, lambda0 and q0'
            raise ValueError(msg)
        xsp.cosmology(**val)


__all__.append('cosmo')


# NOTE: the state helpers below are left out of __all__ so import * exposes models only
def capture_state():
    """Snapshot the abundance, cross-section, and cosmology settings.

    The three reads hold the XSPEC lock together, so another thread cannot
    change a table between them.

    Returns:
        ``(abund, xsect, cosmo)``, or ``None`` if the settings cannot be read.
    """

    try:
        with _XSPEC_LOCK:
            return (abund(), xsect(), dict(cosmo()))
    except Exception:  # NOTE: an unreadable state must not block pickling or posterior snapshots
        return None


def apply_state(xspec_state):
    """Restore the settings in ``xspec_state``, a snapshot from :func:`capture_state`."""

    with _XSPEC_LOCK:
        ab, xs, co = xspec_state
        if abund() != ab:
            abund(ab)
        if xsect() != xs:
            xsect(xs)
        if cosmo() != co:
            cosmo(co)


@contextmanager
def state_context(xspec_state):
    """Apply ``xspec_state`` under the XSPEC lock, then restore the prior state.

    The previous state is restored even when applying ``xspec_state`` fails
    part-way, so an invalid snapshot cannot leave a changed table behind.
    """

    with _XSPEC_LOCK:
        prev = capture_state()
        try:
            apply_state(xspec_state)
            yield
        finally:
            if prev is not None:
                apply_state(prev)


def make_init(name):
    """Closure that produces the ``__init__`` for the wrapped ``XS_<name>`` class.

    A native cosmological redshift parameter (``Redshift``, ``redshift``, or
    ``z`` of the source models in ``_SOURCE_Z_MODELS``) becomes
    ``config['redshift']`` and is passed to XSPEC as is. The absorber models in
    ``_ABSORBER_Z_MODELS`` keep ``z`` as a free ``Par`` and get no
    ``config['redshift']``. Other models get ``config['redshift']`` applied as
    an energy shift in ``func``.
    Switch and scale parameters without soft limits become ``Cfg`` entries,
    since a uniform prior needs both bounds.
    """

    def __init__(self):

        self.xsexpr = name
        self.expr = f'XS_{name}'
        self.type = model_types[name]
        self.comment = f'xspec model {name}'

        self.params = OrderedDict()
        self.config = OrderedDict()

        self.xsmodel_plabels = []
        self.xsmodel_zlabel = None
        for pr in xsp.info(name).parameters:
            pl = pr.name
            value = pr.default
            min_value = pr.softmin
            max_value = pr.softmax

            self.xsmodel_plabels.append(pl)
            is_redshift = pl in _REDSHIFT_LABELS and name not in _GRAVITATIONAL_REDSHIFT_MODELS
            if is_redshift or (pl == 'z' and name in _SOURCE_Z_MODELS):
                self.xsmodel_zlabel = pl
                self.config['redshift'] = Cfg(value)
            elif min_value is None or max_value is None:
                self.config[pl] = Cfg(value)
            else:
                self.params[pl] = Par(value, unif(min_value, max_value), frozen=pr.frozen)

        if self.type == 'add':
            self.params['logNorm'] = Par(0, unif(-10, 10))

        if self.xsmodel_zlabel is None and name not in _ABSORBER_Z_MODELS:
            self.config['redshift'] = Cfg(0)

    return __init__


def get_xsmodel(self):
    """Return the ``xspec_models_cxc`` callable that evaluates this wrapped model."""

    return model_classes[self.xsexpr]


def _eval_on_micro_bins(xs_fn, pars, E, rel_width):
    """Return mean XSPEC output on ``[E(1-w), E]`` and ``[E, E(1+w)]``.

    All finite positive energies go into one call on an interleaved grid
    ``lo_0, E_0, hi_0, lo_1, E_1, hi_1, ...``, whose gap bins are discarded, so
    models that normalise over or tabulate on the supplied grid (``diskline``,
    ``kerrdisk``, ``ismabs``) see the whole energy range. Repeated energies are
    evaluated once. When neighbouring micro bins would overlap, or an energy is
    not finite and positive, each energy is evaluated on its own grid instead.

    Args:
        xs_fn: ``xspec_models_cxc`` model callable.
        pars: XSPEC parameter values.
        E: 1D array of energies in keV.
        rel_width: Relative micro-bin width ``w``.

    Returns:
        1D array aligned with ``E`` holding the per-energy mean bin output.
    """

    if E.size == 0:
        return np.empty(0, dtype=float)

    def eval_each(energies):
        grids = energies.reshape(-1, 1) * [1 - rel_width, 1, 1 + rel_width]

        return np.array([np.mean(xs_fn(pars=pars, energies=grid)) for grid in grids])

    if not np.all(np.isfinite(E) & (E > 0)):
        return eval_each(E)

    E_unique, inverse = np.unique(E, return_inverse=True)
    lo, hi = E_unique * (1 - rel_width), E_unique * (1 + rel_width)
    if np.any(lo[1:] <= hi[:-1]):
        return eval_each(E)

    grid = np.column_stack((lo, E_unique, hi)).ravel()
    out = np.asarray(xs_fn(pars=pars, energies=grid))
    pairs = np.column_stack((out[0::3], out[1::3]))

    return np.mean(pairs, axis=1)[inverse]


def func(self, E, T=None, O=None):  # noqa: E741
    """Gather parameters, invoke the XSPEC backend, and rescale the result.

    The model is evaluated on micro bins of relative width ``1e-5`` around each
    energy (see :func:`_eval_on_micro_bins`); additive models divide by the bin
    width to return a photon spectrum. Narrow lines unresolved by the
    integration nodes (e.g. ``apec``, very narrow ``gaussian``) and
    grid-sensitive models (e.g. ``nteea``) remain point-sampled.
    """

    pars = [
        self.config['redshift'].value
        if pl == self.xsmodel_zlabel
        else (self.params[pl] if pl in self.params else self.config[pl]).value
        for pl in self.xsmodel_plabels
    ]

    norm = 10 ** self.params['logNorm'].value if self.type == 'add' else 1.0

    E = np.asarray(E, dtype=float)
    shape = E.shape
    E = E.ravel()

    if self.xsmodel_zlabel is None and 'redshift' in self.config:
        redshift = self.config['redshift'].value
        zi = 1 + redshift
        E = E * zi

    scale = 1e5
    with _XSPEC_LOCK:
        xsres = norm * _eval_on_micro_bins(self.xsmodel, pars, E, 1 / scale)
    if self.type == 'add':
        xsres = xsres / (E / scale)

    return xsres.reshape(shape) if shape else xsres[0]


for name in model_classes:
    new_class = type(
        f'XS_{name}',
        (Model,),
        {
            '__init__': make_init(name),
            'xsmodel': property(get_xsmodel),
            'func': func,
            '__doc__': f'XSPEC ``{name}`` model bridged into bayspec.',
        },
    )

    globals()[f'XS_{name}'] = new_class

    __all__.append(f'XS_{name}')


xspec_models = {
    name: cls
    for name, cls in globals().items()
    if isinstance(cls, type) and issubclass(cls, Model) and name[:2] == 'XS'
}
__all__.append('xspec_models')
