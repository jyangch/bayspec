"""Container types that pair spectra with responses and binning policy.

A :class:`DataUnit` bundles one source spectrum with its background,
response (RMF/ARF or combined), statistic choice, channel noticing,
grouping, optional rebinning, and time tag. A :class:`Data` holds an
ordered collection of ``DataUnit`` instances and exposes aggregated
views of their counts, count rates, binned spectra, and responses, which
the inference layer consumes.

Many ``Data`` properties are thin aggregators that broadcast the
identically-named property over every contained ``DataUnit`` -- consult
the ``DataUnit`` property of the same name for the underlying formula.
"""

from collections import OrderedDict
import copy
from io import BytesIO
from numbers import Real
import os
from types import MappingProxyType
import warnings

import astropy.io.fits as fits
import numpy as np
from scipy import special

from ..util.group import build_grouping, check_grouping_thresholds
from ..util.info import Info
from ..util.significance import pgsig_inv, ppsig_inv
from ..util.tools import (
    SuperDict,
    WeakRefSet,
    _split_row_index,
    build_energy_time_grid,
    build_time_quadrature,
    clear_memoized_property,
    get_obj_name,
    json_dump,
    memoized_property,
    parse_negrid,
    parse_ntgrid,
    parse_time,
    validate_scalar,
)
from .response import Auxiliary, BalrogResponse, Redistribution, Response
from .spectrum import Background, Source


class Data:
    """Ordered collection of :class:`DataUnit` objects.

    Indexing with a key returns the stored :class:`DataUnit`; assignment
    re-runs the aggregate update so cached views stay consistent.

    **Group docstring for aggregator properties.** Every list-valued
    property on this class is the per-unit concatenation of the
    same-named property on :class:`DataUnit`; for the formulas, read the
    unit-level property. The family covers these naming patterns (the
    ``_re_`` infix uses the re-binned channel grid; the ``_error`` suffix
    returns 1-sigma uncertainties; the ``_f64`` suffix forces ``float64``):

    - ``ebin``, ``ewidth``, ``nebin``, ``negrid``, ``ntgrid``, ``tnodes``,
      ``tweights``, ``egrid``, ``tgrid``, ``ebin_start``, ``ebin_stop``;
    - ``src_efficiency``, ``bkg_efficiency``, ``alpha``;
    - ``src_counts`` / ``src_counts_f64`` / ``src_re_counts`` /
      ``src_errors`` / ``src_errors_f64`` / ``src_re_errors``;
    - ``bkg_counts`` / ``bkg_counts_f64`` / ``bkg_re_counts`` /
      ``bkg_errors`` / ``bkg_errors_f64`` / ``bkg_re_errors``;
    - ``rsp_chbin``, ``rsp_re_chbin``, ``rsp_chbin_mean``,
      ``rsp_re_chbin_mean``, ``rsp_chbin_width``, ``rsp_re_chbin_width``;
    - ``rsp_drm``, ``rsp_re_drm``, ``corr_rsp_drm``, ``corr_rsp_re_drm``,
      ``corr_src_efficiency``/``_f64``, ``corr_bkg_efficiency``/``_f64``,
      ``corr_alpha``;
    - ``src_ctsrate``/``_error``, ``src_ctsspec``/``_error`` and their
      ``_re_`` variants; matching ``bkg_*`` and ``net_*`` families;
    - ``npoints``.

    ``deconv_{pht,flx,erg}spec``/``_error`` and their ``_re_`` variants
    are described on :attr:`deconv_phtspec`.

    Attributes:
        data: ``OrderedDict`` mapping names to :class:`DataUnit` instances.
        names: Names of every unit in insertion order.
        srcs/bkgs/rsps: Per-unit ``Source``/``Background``/``Response``.
        stats/notcs/grpgs/rebns/times/weights: Per-unit metadata lists.
        cdicts/pdicts: Per-unit config/parameter dictionaries.
    """

    def __init__(self, data=None):
        """Build a container from a list of ``(name, unit)`` tuples or a dict.

        Args:
            data: ``None``, a list of ``(name, DataUnit)`` tuples, or a
                dict mapping names to :class:`DataUnit` instances.

        Raises:
            TypeError: If any entry value is not a :class:`DataUnit`.
            ValueError: If ``data`` is not one of the supported types, or
                if any unit lacks a response.
        """

        self.data = data

    @staticmethod
    def _validate_unit(key, unit):
        """Check that ``unit`` can be stored under ``key``, before anything is mutated.

        Warns when ``unit`` uses ``pstat`` with a background file, which
        bayspec's ``pstat`` ignores (unlike XSPEC's ``pstat``).

        Raises:
            TypeError: If ``unit`` is not a :class:`DataUnit`.
            ValueError: If ``unit`` lacks a response, or uses ``cstat``/``ppstat``
                without a background file.
        """

        if not isinstance(unit, DataUnit):
            raise TypeError(f'data entry {key!r} should be DataUnit, got {type(unit).__name__}')

        if not unit.completeness:
            raise ValueError(
                f'DataUnit {key!r} is incomplete; set its response before adding it to Data'
            )

        DataUnit._check_stat_background(unit.stat, unit.bkg is not None, key)
        if unit.stat == 'pstat' and unit.bkg is not None:
            warnings.warn(
                f"DataUnit {key!r}: stat='pstat' ignores the background; use 'cstat' for a "
                "Poisson background or 'pgstat' for a Gaussian one",
                UserWarning,
                stacklevel=3,
            )

    def _attach_unit(self, key, unit):
        """Name ``unit`` after ``key`` and subscribe to its updates."""

        unit.name = key
        unit._register_container(self)

    def _detach_unit(self, unit):
        """Unsubscribe from ``unit`` unless it is still stored under another key."""

        if not any(existing is unit for existing in self._data.values()):
            unit._unregister_container(self)

    def _update(self):

        clear_memoized_property(self)

        self.names = list(self.data)
        self.srcs = [unit.src_ins for unit in self.data.values()]
        self.bkgs = [unit.bkg_ins for unit in self.data.values()]
        self.rsps = [unit.rsp_ins for unit in self.data.values()]
        self.stats = [unit.stat for unit in self.data.values()]
        self.notcs = [unit.notc for unit in self.data.values()]
        self.grpgs = [unit.grpg for unit in self.data.values()]
        self.rebns = [unit.rebn for unit in self.data.values()]
        self.weights = np.array([unit.weight for unit in self.data.values()])
        self.cdicts = OrderedDict([(name, unit.config) for name, unit in self.data.items()])
        self.pdicts = OrderedDict([(name, unit.params) for name, unit in self.data.items()])

    def _handle_unit_update(self, updated_unit):
        """Rebuild the aggregates after a subscribed ``updated_unit`` changed.

        Called back by :meth:`DataUnit._notify_containers`. The membership check
        guards against a stale subscription, e.g. after ``_data`` was edited
        directly instead of through the attach/detach helpers.
        """

        if any(unit is updated_unit for unit in self._data.values()):
            self._update()

    @property
    def data(self):

        return self._data

    @data.setter
    def data(self, new_data):
        """Replace the contents from ``None``, a list of tuples, or a dict.

        Validates every entry before mutating ``self`` or unit subscriptions.

        Raises:
            TypeError: If any entry value is not a :class:`DataUnit`.
            ValueError: If ``new_data`` is not ``None``, a list, or a dict, if
                any entry is not a ``(key, DataUnit)`` pair, or if any unit
                lacks a response.
        """

        if new_data is None:
            entries = []
        elif isinstance(new_data, list):
            entries = list(new_data)
        elif isinstance(new_data, dict):
            entries = list(new_data.items())
        else:
            raise ValueError('unsupported data type')

        candidate = OrderedDict()
        for item in entries:
            if not (isinstance(item, (tuple, list)) and len(item) == 2):
                raise ValueError('data entries should be (key, DataUnit) pairs')
            key, unit = item
            self._validate_unit(key, unit)
            candidate[key] = unit

        old_units = list(getattr(self, '_data', {}).values())
        self._data = candidate

        for key, unit in self._data.items():
            self._attach_unit(key, unit)

        for unit in old_units:
            self._detach_unit(unit)

        self._update()

    def __setstate__(self, state):

        state = dict(state)
        state.pop('times', None)
        self.__dict__.update(state)
        for unit in getattr(self, '_data', {}).values():
            unit._register_container(self)

    @memoized_property(
        lambda self: tuple(id(cg) for config in self.cdicts.values() for cg in config.values())
    )
    def cfg(self):
        """Flat :class:`SuperDict` of every config parameter across all units."""

        cfg = SuperDict()
        cfgs = (cg for config in self.cdicts.values() for cg in config.values())

        for cid, cg in enumerate(cfgs, 1):
            cfg[str(cid)] = cg

        return cfg

    @memoized_property(
        lambda self: tuple(id(pr) for params in self.pdicts.values() for pr in params.values())
    )
    def par(self):
        """Flat :class:`SuperDict` of every free/fixed parameter across all units."""

        par = SuperDict()
        pars = (pr for params in self.pdicts.values() for pr in params.values())

        for pid, pr in enumerate(pars, 1):
            par[str(pid)] = pr

        return par

    @property
    def pvalues(self):
        """Tuple of current parameter values, preserving ``par`` order."""

        return tuple([pr.value for unit in self.data.values() for pr in unit.params.values()])

    @property
    def all_config(self):
        """List of per-config rows with component, label, and value."""

        all_config = list()
        cfgs = ((expr, cl, cg) for expr, config in self.cdicts.items() for cl, cg in config.items())

        for cid, (expr, cl, cg) in enumerate(cfgs, 1):
            all_config.append(
                {'cfg#': str(cid), 'Component': expr, 'Parameter': cl, 'Value': cg.val}
            )

        return all_config

    @property
    def all_params(self):
        """List of per-parameter rows with value, prior, posterior, and frozen flag."""

        all_params = list()
        pars = ((expr, pl, pr) for expr, params in self.pdicts.items() for pl, pr in params.items())

        for pid, (expr, pl, pr) in enumerate(pars, 1):
            all_params.append(
                {
                    'par#': str(pid),
                    'Component': expr,
                    'Parameter': pl,
                    'Value': pr.val,
                    'Prior': f'{pr.prior_info}',
                    'Frozen': pr.frozen,
                    'Posterior': f'{pr.post_info}',
                }
            )

        return all_params

    @property
    def cfg_info(self):
        """Tabular :class:`Info` view of every configuration parameter."""

        return Info.from_list_dict(self.all_config)

    @property
    def par_info(self):
        """Tabular :class:`Info` view of parameters, posterior column dropped.

        An empty :class:`Data` yields an empty :class:`Info`.
        """

        all_params = [
            {key: value for key, value in row.items() if key != 'Posterior'}
            for row in self.all_params
        ]

        return Info.from_list_dict(all_params)

    @property
    def info(self):
        """Tabular :class:`Info` view of per-unit noticing, statistic, and time."""

        info = OrderedDict()
        info['Name'] = list(self.names)
        info['Noticing'] = list(self.notcs)
        info['Statistic'] = list(self.stats)
        info['Grouping'] = list(self.grpgs)
        info['Time'] = self.times

        return Info.from_dict(info)

    def save(self, savepath):
        """Dump the per-unit info table to ``<savepath>/data.json``.

        Args:
            savepath: Directory path (``str`` or path-like). Created if missing.
        """

        savepath = os.fspath(savepath)
        if not os.path.exists(savepath):
            os.makedirs(savepath)

        json_dump(self.info.data_list_dict, savepath + '/data.json')

    @property
    def fit_with(self):
        """Return the ``Model`` this data is bound to, or raise if unset.

        Raises:
            AttributeError: If no model has been assigned.
        """

        try:
            return self._fit_with
        except AttributeError:
            raise AttributeError('no model fit with') from None

    @fit_with.setter
    def fit_with(self, new_model):
        """Bind a ``Model`` to this data and keep the back-reference in sync.

        Raises:
            TypeError: If ``new_model`` is not a ``Model``; the binding is
                then left unchanged.
        """

        from ..model.model import Model

        if not isinstance(new_model, Model):
            raise TypeError(f'fit_with should be Model, got {type(new_model).__name__}')

        self._fit_with = new_model
        if getattr(new_model, '_fit_to', None) is not self:
            new_model.fit_to = self

    @property
    def flux_bands(self):
        """Per-unit energy windows clipped to each response's photon energy range.

        Each unit uses its ``notc`` windows, or the full channel range when
        ``notc`` is ``None``, intersected with ``[min(phbin), max(phbin)]`` (keV):
        the response carries no information outside its photon axis.

        Raises:
            ValueError: If a window does not overlap the photon energy range.
        """

        flux_bands = []
        for name, notc, rsp in zip(self.names, self.notcs, self.rsps, strict=True):
            ph_lo, ph_hi = float(np.min(rsp.phbin)), float(np.max(rsp.phbin))
            windows = (
                [[float(np.min(rsp.chbin)), float(np.max(rsp.chbin))]] if notc is None else notc
            )
            bands = [[max(lo, ph_lo), min(hi, ph_hi)] for lo, hi in windows]
            if any(lo >= hi for lo, hi in bands):
                raise ValueError(
                    f'flux bands {windows} of unit {name!r} do not all overlap the photon '
                    f'energy range [{ph_lo}, {ph_hi}] keV'
                )
            flux_bands.append(bands)

        return flux_bands

    @memoized_property()
    def ebin(self):

        if not self.data:
            return np.empty((0, 2))

        return np.vstack([unit.ebin for unit in self.data.values()])

    @memoized_property()
    def ewidth(self):

        return self.ebin[:, 1] - self.ebin[:, 0]

    @memoized_property()
    def nebin(self):

        return [unit.nebin for unit in self.data.values()]

    @memoized_property()
    def ebin_start(self):

        return np.cumsum([0, *self.nebin])[:-1]

    @memoized_property()
    def ebin_stop(self):

        return np.cumsum([0, *self.nebin])[1:]

    @property
    def times(self):

        return [unit.time for unit in self.data.values()]

    @memoized_property()
    def negrid(self):

        return [unit.negrid for unit in self.data.values()]

    @memoized_property()
    def ntgrid(self):

        return [unit.ntgrid for unit in self.data.values()]

    @memoized_property()
    def tnodes(self):

        return [unit.tnodes for unit in self.data.values()]

    @memoized_property()
    def tweights(self):

        return [unit.tweights for unit in self.data.values()]

    @memoized_property()
    def egrid(self):

        if not self.data:
            return np.empty(0, dtype=float)

        return np.concatenate([unit.egrid for unit in self.data.values()])

    @memoized_property()
    def tgrid(self):

        if not self.data:
            return np.empty(0, dtype=float)

        return np.concatenate([unit.tgrid for unit in self.data.values()])

    @memoized_property()
    def _integ_grid(self):
        """Integration inputs of all units for ``Model._integ_data``; ``None`` when empty.

        Bundled so the likelihood hot path does a single cache lookup. Returns
        ``(egrid, tgrid, negrid, tweights, times, has_interval, uniform)``:
        ``has_interval`` flags any ``(t1, t2)`` time, and ``uniform`` means every
        unit shares ``negrid`` and time weights, so one ``Model.integ`` call covers all.
        """

        if not self.data:
            return None

        negrid, tweights, times = self.negrid, self.tweights, self.times
        has_interval = any(isinstance(time, tuple) for time in times)
        uniform = all(n == negrid[0] for n in negrid) and all(
            np.array_equal(tw, tweights[0]) for tw in tweights
        )

        return self.egrid, self.tgrid, negrid, tweights, times, has_interval, uniform

    @memoized_property()
    def src_efficiency(self):

        return [unit.src_efficiency for unit in self.data.values()]

    @memoized_property()
    def bkg_efficiency(self):

        return [unit.bkg_efficiency for unit in self.data.values()]

    @memoized_property()
    def alpha(self):

        return [unit.alpha for unit in self.data.values()]

    @memoized_property()
    def src_counts(self):

        return [unit.src_counts for unit in self.data.values()]

    @memoized_property()
    def src_counts_f64(self):

        return [np.asarray(unit.src_counts, dtype=np.float64) for unit in self.data.values()]

    @memoized_property()
    def src_re_counts(self):

        return [unit.src_re_counts for unit in self.data.values()]

    @memoized_property()
    def src_errors(self):

        return [unit.src_errors for unit in self.data.values()]

    @memoized_property()
    def src_errors_f64(self):

        return [np.asarray(unit.src_errors, dtype=np.float64) for unit in self.data.values()]

    @memoized_property()
    def src_re_errors(self):

        return [unit.src_re_errors for unit in self.data.values()]

    @memoized_property()
    def bkg_counts(self):

        return [unit.bkg_counts for unit in self.data.values()]

    @memoized_property()
    def bkg_counts_f64(self):

        return [np.asarray(unit.bkg_counts, dtype=np.float64) for unit in self.data.values()]

    @memoized_property()
    def bkg_re_counts(self):

        return [unit.bkg_re_counts for unit in self.data.values()]

    @memoized_property()
    def bkg_errors(self):

        return [unit.bkg_errors for unit in self.data.values()]

    @memoized_property()
    def bkg_errors_f64(self):

        return [np.asarray(unit.bkg_errors, dtype=np.float64) for unit in self.data.values()]

    @memoized_property()
    def bkg_re_errors(self):

        return [unit.bkg_re_errors for unit in self.data.values()]

    @memoized_property()
    def rsp_chbin(self):

        return [unit.rsp_chbin for unit in self.data.values()]

    @memoized_property()
    def rsp_re_chbin(self):

        return [unit.rsp_re_chbin for unit in self.data.values()]

    @memoized_property()
    def rsp_chbin_mean(self):

        return [unit.rsp_chbin_mean for unit in self.data.values()]

    @memoized_property()
    def rsp_re_chbin_mean(self):

        return [unit.rsp_re_chbin_mean for unit in self.data.values()]

    @memoized_property()
    def rsp_chbin_width(self):

        return [unit.rsp_chbin_width for unit in self.data.values()]

    @memoized_property()
    def rsp_re_chbin_width(self):

        return [unit.rsp_re_chbin_width for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def rsp_drm(self):

        return [unit.rsp_drm for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def rsp_re_drm(self):

        return [unit.rsp_re_drm for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def corr_rsp_drm(self):

        return [unit.corr_rsp_drm for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def corr_rsp_re_drm(self):

        return [unit.corr_rsp_re_drm for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def corr_src_efficiency(self):

        return [unit.corr_src_efficiency for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def corr_src_efficiency_f64(self):

        return [
            np.asarray(unit.corr_src_efficiency, dtype=np.float64) for unit in self.data.values()
        ]

    @memoized_property(lambda self: self.pvalues)
    def corr_bkg_efficiency(self):

        return [unit.corr_bkg_efficiency for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def corr_bkg_efficiency_f64(self):

        return [
            np.asarray(unit.corr_bkg_efficiency, dtype=np.float64) for unit in self.data.values()
        ]

    @memoized_property(lambda self: self.pvalues)
    def corr_alpha(self):

        return [unit.corr_alpha for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def src_ctsrate(self):

        return [unit.src_ctsrate for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def src_re_ctsrate(self):

        return [unit.src_re_ctsrate for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def src_ctsrate_error(self):

        return [unit.src_ctsrate_error for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def src_re_ctsrate_error(self):

        return [unit.src_re_ctsrate_error for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def src_ctsspec(self):

        return [unit.src_ctsspec for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def src_re_ctsspec(self):

        return [unit.src_re_ctsspec for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def src_ctsspec_error(self):

        return [unit.src_ctsspec_error for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def src_re_ctsspec_error(self):

        return [unit.src_re_ctsspec_error for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def bkg_ctsrate(self):

        return [unit.bkg_ctsrate for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def bkg_re_ctsrate(self):

        return [unit.bkg_re_ctsrate for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def bkg_ctsrate_error(self):

        return [unit.bkg_ctsrate_error for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def bkg_re_ctsrate_error(self):

        return [unit.bkg_re_ctsrate_error for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def bkg_ctsspec(self):

        return [unit.bkg_ctsspec for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def bkg_re_ctsspec(self):

        return [unit.bkg_re_ctsspec for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def bkg_ctsspec_error(self):

        return [unit.bkg_ctsspec_error for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def bkg_re_ctsspec_error(self):

        return [unit.bkg_re_ctsspec_error for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def net_ctsrate(self):

        return [unit.net_ctsrate for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def net_re_ctsrate(self):

        return [unit.net_re_ctsrate for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def net_ctsrate_error(self):

        return [unit.net_ctsrate_error for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def net_re_ctsrate_error(self):

        return [unit.net_re_ctsrate_error for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def net_ctsspec(self):

        return [unit.net_ctsspec for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def net_re_ctsspec(self):

        return [unit.net_re_ctsspec for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def net_ctsspec_error(self):

        return [unit.net_ctsspec_error for unit in self.data.values()]

    @memoized_property(lambda self: self.pvalues)
    def net_re_ctsspec_error(self):

        return [unit.net_re_ctsspec_error for unit in self.data.values()]

    @memoized_property()
    def npoints(self):

        return np.array([unit.npoint for unit in self.data.values()])

    def net_counts_upperlimit(self, cl=0.9):
        """Per-unit net-counts upper limit at confidence level ``cl``.

        Args:
            cl: Target confidence level in ``(0, 1)``.

        Returns:
            List of per-unit upper limits.
        """

        return [unit.net_counts_upperlimit(cl) for unit in self.data.values()]

    def net_ctsrate_upperlimit(self, cl=0.9):
        """Per-unit net-count-rate upper limit at confidence level ``cl``."""

        return [unit.net_ctsrate_upperlimit(cl) for unit in self.data.values()]

    def net_counts_significance_limit(self, sig=3):
        """Per-unit net counts required to reach significance ``sig``.

        This is a detection threshold obtained by inverting ``pgsig`` or
        ``ppsig`` according to each unit's statistic. It is distinct from the
        confidence/credible limit returned by :meth:`net_counts_upperlimit`.
        """

        return [unit.net_counts_significance_limit(sig) for unit in self.data.values()]

    def net_ctsrate_significance_limit(self, sig=3):
        """Per-unit net count rates required to reach significance ``sig``.

        See :meth:`net_counts_significance_limit` for the statistical
        definition.
        """

        return [unit.net_ctsrate_significance_limit(sig) for unit in self.data.values()]

    def _deconv_spec(self, ctsspec, kind=None, *, rebin=False, factors=None):
        """Scale net count spectra by counts-to-spectrum factors for ``self``.

        Args:
            ctsspec: Per-unit net count spectra or their errors.
            kind: Target spectrum, ``'pht'``, ``'flx'`` or ``'erg'``; needed only
                when ``factors`` is ``None``.
            rebin: Whether ``ctsspec`` lies on the re-binned channel grid.
            factors: Optional precomputed per-unit conversion factors.

        Returns:
            List of per-unit deconvolved spectra.
        """

        if factors is None:
            model = self.fit_with
            if getattr(model, '_fit_to', None) is self:
                prefix = 're_' if rebin else ''
                factors = getattr(model, f'{prefix}cts_to_{kind}')
            else:
                factors = model._calc_cts_to_spec(self, getattr(model, f'{kind}spec'), rebin=rebin)

        return [factor * cts for (factor, cts) in zip(factors, ctsspec, strict=True)]

    @property
    def deconv_phtspec(self):
        """Deconvolved photon spectrum (net counts times model conversion factor).

        Each deconvolved-spectrum property (``deconv_phtspec``,
        ``deconv_flxspec``, ``deconv_ergspec``, their ``_error`` and
        ``_re_`` variants) evaluates conversion factors directly against
        this ``Data`` container so shared models cannot cross-talk across
        containers.
        """

        return self._deconv_spec(self.net_ctsspec, 'pht')

    @property
    def deconv_re_phtspec(self):

        return self._deconv_spec(self.net_re_ctsspec, 'pht', rebin=True)

    @property
    def deconv_phtspec_error(self):

        return self._deconv_spec(self.net_ctsspec_error, 'pht')

    @property
    def deconv_re_phtspec_error(self):

        return self._deconv_spec(self.net_re_ctsspec_error, 'pht', rebin=True)

    @property
    def deconv_flxspec(self):

        return self._deconv_spec(self.net_ctsspec, 'flx')

    @property
    def deconv_re_flxspec(self):

        return self._deconv_spec(self.net_re_ctsspec, 'flx', rebin=True)

    @property
    def deconv_flxspec_error(self):

        return self._deconv_spec(self.net_ctsspec_error, 'flx')

    @property
    def deconv_re_flxspec_error(self):

        return self._deconv_spec(self.net_re_ctsspec_error, 'flx', rebin=True)

    @property
    def deconv_ergspec(self):

        return self._deconv_spec(self.net_ctsspec, 'erg')

    @property
    def deconv_re_ergspec(self):

        return self._deconv_spec(self.net_re_ctsspec, 'erg', rebin=True)

    @property
    def deconv_ergspec_error(self):

        return self._deconv_spec(self.net_ctsspec_error, 'erg')

    @property
    def deconv_re_ergspec_error(self):

        return self._deconv_spec(self.net_re_ctsspec_error, 'erg', rebin=True)

    @property
    def expr(self):
        """Best-effort identifier for this container inferred from caller scope."""

        return self.get_obj_name()

    def get_obj_name(self):
        """Walk call frames and return the outermost local name bound to ``self``.

        Returns ``None`` if no binding is found.
        """

        return get_obj_name(self)

    def __getitem__(self, key):
        """Return the stored :class:`DataUnit` registered under ``key``."""

        return self._data[key]

    def __setitem__(self, key, value):
        """Register ``value`` under ``key`` and re-run the aggregate update.

        Raises:
            TypeError: If ``value`` is not a :class:`DataUnit`.
            ValueError: If ``value`` lacks a response.
        """

        self._validate_unit(key, value)

        old_unit = self._data.get(key)
        self._data[key] = value
        self._attach_unit(key, value)
        if old_unit is not None:
            self._detach_unit(old_unit)

        self._update()

    def __delitem__(self, key):
        """Remove the entry under ``key`` and re-run the aggregate update."""

        self._detach_unit(self._data.pop(key))
        self._update()

    def __contains__(self, key):
        """Return ``True`` when ``key`` is registered."""

        return key in self._data

    def __str__(self):

        return f'*** Data ***\n{self.info.text_table}\n*** Data Parameters ***\n{self.par_info.text_table}'

    def __repr__(self):

        return self.__str__()

    def _repr_html_(self):

        return (
            f'{self.info.html_style}'
            f'<details open>'
            f'<summary style="margin-bottom: 10px;"><b>Data</b></summary>'
            f'{self.info.html_table}'
            f'<details open style="margin-top: 10px;">'
            f'<summary style="margin-bottom: 10px;"><b>Data Parameters</b></summary>'
            f'{self.par_info.html_table}'
            f'</details>'
            f'</details>'
        )


class DataUnit:
    """One source/background/response triplet with binning and statistic.

    Each of the constructor's ``src``/``bkg``/``rmf``/``arf``/``rsp`` slots
    accepts either an already-constructed domain object (``Source``,
    ``Background``, ``Redistribution``, ``Auxiliary``, ``Response``) or a
    file handle. File handles may be a path string, a ``BytesIO``, or a
    ``(file, index)`` tuple for multi-row PHA2/RSP2/ARF2 archives. The index
    is a 0-based row index for PHA2 (``src``/``bkg``) but the 1-based
    ``EXTVER`` of the matrix or ``SPECRESP`` extension for RSP2/RMF2/ARF2.

    Updates follow a three-layer hierarchy and push changes to bound ``Data``
    containers: replacing raw inputs (``src``/``bkg``/``rmf``/``arf``/``rsp``)
    runs :meth:`_update_inputs`; updating binning or statistic
    (``stat``/``notc``/``grpg``/``rebn``) runs :meth:`_update_binning` without
    reloading FITS or rebuilding ``Par`` objects; updating grid or weight
    metadata (``time``/``negrid``/``ntgrid``/``weight``) runs
    :meth:`_update_meta` and only clears affected grid caches.

    **Group docstring for computed properties.** One-line computed
    properties are either trivial passes to an underlying object or a
    direct numerical shortcut; read the member for the formula. The
    ``_re_`` infix toggles between the grouping-based grid and the
    rebinning-based grid. The family covers:

    - ``ebin``, ``ewidth``, ``nebin``, ``negrid``, ``ntgrid``, ``tnodes``,
      ``tweights``, ``egrid``, ``tgrid`` -- energy/time grids used by the
      model convolution;
    - ``src_efficiency``, ``bkg_efficiency``, ``alpha`` -- exposure and
      backscale combinations;
    - ``src_counts``/``_re_`` and ``src_errors``/``_re_``, matching
      ``bkg_counts``/``bkg_errors`` -- grouping-aggregated counts/errors;
    - ``rsp_chbin``/``_re_``, their ``_mean``/``_width`` -- channel-bin
      views of the response;
    - ``rsp_drm``/``_re_`` plus ``corr_rsp_drm``/``_re_`` -- response
      matrices (``corr_`` applies the ``rsp`` factor);
    - ``corr_src_efficiency``/``corr_bkg_efficiency`` -- efficiencies
      multiplied by the relevant ``Par`` factor, and their ratio ``corr_alpha``;
    - ``src_ctsrate``/``_error`` and ``src_ctsspec``/``_error`` plus
      their ``_re_`` variants; matching ``bkg_*`` and ``net_*`` families.

    Attributes:
        src_ins, bkg_ins, rmf_ins, arf_ins, rsp_ins: Concrete loaded
            spectrum/response objects.
        qualifying/noticing/grouping/rebining: Per-channel flag arrays
            driving ``grouping_slice``/``rebining_slice``.
        config/params: Per-unit config and fit parameters.
    """

    _UNSET = object()
    _ALLOWED_STATS = ('gstat', 'chi2', 'pstat', 'ppstat', 'cstat', 'pgstat')
    _BACKGROUND_STATS = ('cstat', 'ppstat')
    _BINNING_OPTIONS = ('stat', 'notc', 'grpg', 'rebn')
    _INPUT_CLASSES = MappingProxyType(
        {
            'src': Source,
            'bkg': Background,
            'rmf': Redistribution,
            'arf': Auxiliary,
            'rsp': Response,
        }
    )
    _GROUPING_DEFAULTS = MappingProxyType(
        {
            'method': 'threshold',
            'min_evt': None,
            'min_nevt': None,
            'min_sigma': None,
            'max_bin': None,
        }
    )
    _BINNING_STATE = (
        'qualifying',
        'noticing',
        'grouping',
        'grouping_slice',
        'rebining',
        'rebining_slice',
    )

    def __init__(
        self,
        src,
        bkg=None,
        rmf=None,
        arf=None,
        rsp=None,
        stat='pgstat',
        notc=None,
        grpg=None,
        rebn=None,
        time=None,
        weight=1,
        negrid=5,
        ntgrid=5,
    ):
        """Initialise a unit and run the first :meth:`_update` pass.

        Args:
            src: Source spectrum or handle.
            bkg: Optional background; defaults to a zeroed copy of ``src``.
            rmf: Optional redistribution matrix.
            arf: Optional auxiliary response.
            rsp: Optional full response; synthesized from ``rmf * arf`` if
                missing and both are available.
            stat: Statistic name -- ``'pgstat'``, ``'pstat'``, ``'ppstat'``,
                ``'cstat'``, ``'gstat'``, or ``'chi2'``.
            notc: Optional noticing windows in channel energy.
            grpg: Optional grouping rule dict. The default threshold method
                accepts ``min_evt``/``min_nevt``/``min_sigma``/``max_bin``.
                Set ``method='optimal'`` for optimal grouping within valid channels;
                the same thresholds can then make the optimal bins coarser. When
                using ``BalrogResponse`` with ``method='optimal'``, re-assign
                ``unit.grpg = unit.grpg`` after changing frozen ``ra``/``dec`` to
                rebuild the FWHM-dependent optimal bins.
            rebn: Optional rebinning rule dict for plotting, accepting the same
                keys as ``grpg`` (``method`` and thresholds). Defaults to
                following ``grpg`` when ``None``.
            time: Optional scalar time tag or ``(t1, t2)`` interval with
                ``t1 < t2`` for time-averaged model convolution.
            weight: Non-negative finite likelihood weight for this unit.
            negrid: Number of energy sub-grid points per photon bin (default 5).
            ntgrid: Number of Gauss-Legendre time quadrature nodes when
                ``time`` is an interval (default 5). For a power-law decay with
                ``r = (t2 - t0) / (t1 - t0)``, 5 nodes give a relative error
                below 2e-6 for r <= 2, about 1e-4 at r = 3, 0.1-0.4% at r = 5 and
                2-6% at r = 10; intervals spanning a sharp change (e.g. the end of
                injection in ``eatssync``) need more nodes.

        Raises:
            ValueError: If input files/objects, channel counts, binning
                options, statistic, or metadata values are invalid.
        """

        self._containers = WeakRefSet()

        self._src = src
        self._bkg = bkg
        self._rmf = rmf
        self._arf = arf
        self._rsp = rsp
        self._stat = stat
        self._notc = notc
        self._grpg = grpg
        self._rebn = rebn
        self._time = time
        self._weight = weight
        self._negrid = negrid
        self._ntgrid = ntgrid

        self._update()

    @property
    def src(self):

        return self._src

    @src.setter
    def src(self, new_src):

        self._update_inputs(src=new_src)

    @property
    def bkg(self):

        return self._bkg

    @bkg.setter
    def bkg(self, new_bkg):

        self._update_inputs(bkg=new_bkg)

    @property
    def rmf(self):

        return self._rmf

    @rmf.setter
    def rmf(self, new_rmf):

        self._update_inputs(rmf=new_rmf)

    @property
    def arf(self):

        return self._arf

    @arf.setter
    def arf(self, new_arf):

        self._update_inputs(arf=new_arf)

    @property
    def rsp(self):

        return self._rsp

    @rsp.setter
    def rsp(self, new_rsp):

        self._update_inputs(rsp=new_rsp)

    @property
    def completeness(self):
        """``True`` when both source and response are populated."""

        return not (self.src_ins is None or self.rsp_ins is None)

    @staticmethod
    def _build_zero_background(src_ins, factor=None):
        """Return a zeroed ``Background`` with the layout of ``src_ins`` and ``factor``."""

        return Background(
            np.zeros_like(src_ins.counts, dtype=float),
            np.zeros_like(src_ins.errors, dtype=float),
            src_ins.exposure,
            copy.copy(src_ins.quality),
            copy.copy(src_ins.grouping),
            src_ins.backscale,
            factor,
        )

    @staticmethod
    def _load_input(value, input_cls, label):
        """Load one input slot into ``(instance, name, file, index)``.

        Raises:
            TypeError: If an :class:`Auxiliary` (an ARF, with no channel axis)
                is given for any slot but ``arf``.
        """

        if isinstance(value, Auxiliary) and label != 'arf':
            raise TypeError(f'{label} should not be an Auxiliary (ARF); pass it as arf')

        if isinstance(value, input_cls):
            return value, value.name, None, None

        if isinstance(value, tuple):
            file_obj, index = value
        else:
            file_obj, index = value, None

        if isinstance(file_obj, BytesIO):
            name = getattr(file_obj, 'name', None)
        elif isinstance(file_obj, str):
            name = os.path.basename(file_obj)
        else:
            raise ValueError(f'unsupported {label} file type')

        return input_cls.from_plain(file_obj, index), name, file_obj, index

    @staticmethod
    def _validate_inputs(src_ins, bkg_ins, rsp_ins):
        """Verify channel-count alignment across source, background, and response."""

        src_nchan = len(src_ins.counts)
        bkg_nchan = len(bkg_ins.counts)
        if bkg_nchan != src_nchan:
            raise ValueError(
                f'src and bkg channel counts do not match ({src_nchan} vs {bkg_nchan})'
            )

        if rsp_ins is not None:
            rsp_nchan = len(rsp_ins.chbin)
            if rsp_nchan != src_nchan:
                raise ValueError(
                    f'src and rsp channel counts do not match ({src_nchan} vs {rsp_nchan})'
                )

    def _plan_input_reload(self, assigned_inputs):
        """Return slots to reload, raw inputs for all slots, and the zero-bkg factor.

        The slots to reload are the assigned ones plus their derived slots: a zero
        background follows a new ``src`` and an ``rmf * arf`` response follows a
        new ``rmf``/``arf``. The zero-bkg factor is the existing ``bf`` Par, kept
        for a zero background rebuilt without ``bkg`` itself being assigned.

        Raises:
            ValueError: If the plan would leave a bound unit without a response.
        """

        raw_inputs = {
            slot: assigned_inputs.get(slot, getattr(self, f'_{slot}'))
            for slot in self._INPUT_CLASSES
        }
        prev_params = getattr(self, 'params', None) or {}
        zero_bkg_factor = None if 'bkg' in assigned_inputs else prev_params.get('bf')

        reload_slots = set(assigned_inputs)
        if raw_inputs['bkg'] is None and 'src' in assigned_inputs:
            reload_slots.add('bkg')
        if raw_inputs['rsp'] is None and ('rmf' in assigned_inputs or 'arf' in assigned_inputs):
            reload_slots.add('rsp')

        lacks_response = raw_inputs['rsp'] is None and (
            raw_inputs['rmf'] is None or raw_inputs['arf'] is None
        )
        if lacks_response and self._has_bound_containers():
            raise ValueError(
                'cannot make a DataUnit incomplete while it is bound to a Data container'
            )

        return reload_slots, raw_inputs, zero_bkg_factor

    def _load_planned_inputs(self, reload_slots, raw_inputs, zero_bkg_factor):
        """Load and validate the planned slots into a dict, leaving ``self`` untouched.

        Returns:
            dict: ``{slot: (instance, name, file_obj, index)}`` for every reloaded slot.
        """

        loaded_inputs = {}
        candidate_ins = {slot: getattr(self, f'{slot}_ins', None) for slot in self._INPUT_CLASSES}
        for slot, input_cls in self._INPUT_CLASSES.items():
            if slot not in reload_slots:
                continue
            if raw_inputs[slot] is not None or slot == 'src':
                loaded_inputs[slot] = self._load_input(raw_inputs[slot], input_cls, slot)
            elif slot == 'bkg':
                zero_bkg = self._build_zero_background(candidate_ins['src'], zero_bkg_factor)
                loaded_inputs[slot] = (zero_bkg, None, None, None)
            elif (
                slot == 'rsp'
                and candidate_ins['rmf'] is not None
                and candidate_ins['arf'] is not None
            ):
                loaded_inputs[slot] = (
                    candidate_ins['rmf'] * candidate_ins['arf'],
                    None,
                    None,
                    None,
                )
            else:
                loaded_inputs[slot] = (None, None, None, None)
            candidate_ins[slot] = loaded_inputs[slot][0]
        self._validate_inputs(candidate_ins['src'], candidate_ins['bkg'], candidate_ins['rsp'])

        return loaded_inputs

    def _update_params(self, reloaded_slots):
        """Take ``Par`` objects from reloaded slots and keep existing ones otherwise."""

        prev_params = getattr(self, 'params', None)
        first_load = prev_params is None
        params = OrderedDict() if first_load else OrderedDict(prev_params)
        if first_load or 'src' in reloaded_slots:
            params['sf'] = self.src_ins.factor
        if first_load or 'bkg' in reloaded_slots:
            params['bf'] = self.bkg_ins.factor
        if first_load or 'rsp' in reloaded_slots:
            params.update(rf=self.rsp_ins.factor, ra=self.rsp_ins.ra, dec=self.rsp_ins.dec)
        self.params = params

    def _commit_inputs(self, raw_inputs, loaded_inputs):
        """Write the loaded slots to ``self``, then refresh params and binning.

        An incomplete unit is cleared and warned about instead. A binning failure
        restores the state from before the commit and re-raises.
        """

        prev_state = self.__dict__.copy()
        for slot, (instance, name, file_obj, index) in loaded_inputs.items():
            setattr(self, f'_{slot}', raw_inputs[slot])
            setattr(self, f'{slot}_ins', instance)
            setattr(self, f'{slot}_name', name)
            setattr(self, f'{slot}_file', file_obj)
            setattr(self, f'{slot}_ii', index)

        if not self.completeness:
            clear_memoized_property(self)
            self.qualifying = self.noticing = None
            self.grouping = self.grouping_slice = None
            self.rebining = self.rebining_slice = None
            self.config = self.params = None
            warnings.warn(f'response is missing for spectrum {self.src_name}', stacklevel=3)
            return

        self.config = OrderedDict()
        self._update_params(loaded_inputs)
        try:
            self._update_binning()
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(prev_state)
            raise

    def _update_inputs(
        self,
        *,
        src=_UNSET,
        bkg=_UNSET,
        rmf=_UNSET,
        arf=_UNSET,
        rsp=_UNSET,
    ):
        """Load the assigned inputs, validate them, then commit, rebin and notify.

        Only the assigned slots are reloaded, plus the slots derived from them: a
        zero background follows ``src`` and an ``rmf * arf`` response follows
        ``rmf``/``arf``. Untouched slots keep their instances and their entries in
        ``params``. A failure at any stage, binning included, leaves the unit
        unchanged.
        """

        assigned_inputs = {
            slot: value
            for slot, value in zip(self._INPUT_CLASSES, (src, bkg, rmf, arf, rsp), strict=True)
            if value is not self._UNSET
        }
        if self._containers and 'bkg' in assigned_inputs:
            self._check_stat_background(self._stat, assigned_inputs['bkg'] is not None, self.name)
        reload_slots, raw_inputs, zero_bkg_factor = self._plan_input_reload(assigned_inputs)
        loaded_inputs = self._load_planned_inputs(reload_slots, raw_inputs, zero_bkg_factor)
        self._commit_inputs(raw_inputs, loaded_inputs)

    @property
    def stat(self):

        return self._stat

    @stat.setter
    def stat(self, new_stat):

        self._update_binning(stat=new_stat)

    @property
    def notc(self):

        return self._notc

    @notc.setter
    def notc(self, new_notc):

        self._update_binning(notc=new_notc)

    @property
    def grpg(self):

        return self._grpg

    @grpg.setter
    def grpg(self, new_grpg):

        self._update_binning(grpg=new_grpg)

    @property
    def rebn(self):

        return self._rebn

    @rebn.setter
    def rebn(self, new_rebn):

        self._update_binning(rebn=new_rebn)

    @classmethod
    def _parse_stat(cls, value):

        if not isinstance(value, str):
            raise ValueError('<stat> parameter should be str')

        if value not in cls._ALLOWED_STATS:
            raise ValueError(f"unsupported <stat>='{value}'; expected one of {cls._ALLOWED_STATS}")

        return value

    @classmethod
    def _check_stat_background(cls, stat, has_bkg, name):
        """Reject a background statistic that has no background file to model.

        bayspec's ``cstat``/``ppstat`` profile a Poisson background. Without a
        background file they fit a zero-count background that absorbs source
        counts, which gives a wrong statistic. A standalone unit may be built in
        any order; the check runs when the unit joins a :class:`Data` and on
        later changes to a unit that belongs to one.

        Raises:
            ValueError: If ``stat`` is ``cstat`` or ``ppstat`` and ``has_bkg``
                is false.
        """

        if stat in cls._BACKGROUND_STATS and not has_bkg:
            raise ValueError(
                f"DataUnit {name!r} uses stat='{stat}' but has no background; "
                "add the background file or use stat='pstat'"
            )

    @staticmethod
    def _validate_notc_pair(pair):
        """Validate one ``[low, high]`` noticing pair and return it as plain numbers.

        Args:
            pair: Two-element list, tuple or 1D array of finite real bounds.

        Returns:
            ``[low, high]`` with floats kept as ``float`` and integers as ``int``.

        Raises:
            ValueError: If ``pair`` is not a two-element pair, a bound is not a
                finite real number, or ``low >= high``.
        """

        if (
            not isinstance(pair, (list, tuple, np.ndarray))
            or (isinstance(pair, np.ndarray) and pair.ndim != 1)
            or len(pair) != 2
        ):
            raise ValueError('<notc> entries must be [low, high] pairs')

        lo, hi = pair[0], pair[1]
        if (
            isinstance(lo, (bool, np.bool_))
            or isinstance(hi, (bool, np.bool_))
            or not isinstance(lo, Real)
            or not isinstance(hi, Real)
            or not (np.isfinite(lo) and np.isfinite(hi))
            or not (lo < hi)
        ):
            raise ValueError(f'<notc> bounds must be finite numbers with low < high, got {pair!r}')

        lo_val = float(lo) if isinstance(lo, (float, np.floating)) else int(lo)
        hi_val = float(hi) if isinstance(hi, (float, np.floating)) else int(hi)

        return [lo_val, hi_val]

    @staticmethod
    def _merge_intervals(bins):
        """Merge overlapping intervals, returning them sorted and disjoint.

        Args:
            bins: Iterable of ``[low, high]`` intervals; may be ``None``.

        Returns:
            A list of merged ``[low, high]`` intervals.
        """

        if bins is None or len(bins) == 0:
            return []

        sorted_bins = sorted(bins, key=lambda x: x[0])

        res = []
        for current in sorted_bins:
            if not res or current[0] > res[-1][1]:
                res.append(list(current[:2]))
            else:
                res[-1][1] = max(res[-1][1], current[1])

        return res

    @classmethod
    def _parse_notc(cls, value):

        if value is None:
            return None

        if not isinstance(value, (list, tuple, np.ndarray)) or (
            isinstance(value, np.ndarray) and value.ndim == 0
        ):
            raise ValueError('<notc> parameter should be list or array')

        notc = list(value)
        if len(notc) == 0:
            raise ValueError('<notc> parameter should not be empty')

        if isinstance(notc[0], (list, tuple, np.ndarray)):
            pairs = [cls._validate_notc_pair(item) for item in notc]
            return cls._merge_intervals(pairs)

        return [cls._validate_notc_pair(notc)]

    @classmethod
    def _parse_grpg(cls, value, label='grpg'):
        """Copy a ``grpg`` rule dict, rejecting unknown keys and invalid values.

        ``label`` names the option in error messages; :meth:`_parse_rebn` reuses
        this parser with ``label='rebn'``. The values are checked here, before any
        file is read, with the same rules ``build_grouping`` applies.
        """

        if value is None:
            return None

        if not isinstance(value, dict):
            raise ValueError(f'<{label}> parameter should be dict')

        unknown_keys = [key for key in value if key not in cls._GROUPING_DEFAULTS]
        if unknown_keys:
            raise ValueError(
                f'unknown <{label}> keys {unknown_keys}; expected keys from {list(cls._GROUPING_DEFAULTS)}'
            )

        rule = {**cls._GROUPING_DEFAULTS, **value}
        if rule['method'] not in ('threshold', 'optimal'):
            raise ValueError(f'unsupported grouping method: {rule["method"]}')
        check_grouping_thresholds(
            rule['min_sigma'], rule['min_evt'], rule['min_nevt'], rule['max_bin']
        )

        return dict(value)

    @classmethod
    def _parse_rebn(cls, value):
        """Copy a ``rebn`` rule dict; it takes the same keys as ``grpg``."""

        return cls._parse_grpg(value, label='rebn')

    @staticmethod
    def _notice(chbin, notc=None):
        """Return per-channel ``True``/``False`` flags for inclusion in the fit.

        Args:
            chbin: ``(nchan, 2)`` channel energy bin edges.
            notc: Parsed noticing windows, a list of ``[low, high]`` pairs as
                returned by :meth:`_parse_notc`; ``None`` notices everything.

        Returns:
            A list of booleans aligned with ``chbin`` rows.
        """

        windows = [[np.min(chbin), np.max(chbin)]] if notc is None else notc

        flag = np.zeros(len(chbin), dtype=bool)
        for low, upp in windows:
            flag |= (chbin[:, 0] >= low) & (chbin[:, 1] <= upp)

        return flag.tolist()

    def _build_grouping(self, grpg, stat, qualifying, noticing):
        """Build grouping flags from a ``grpg``/``rebn`` rule via ``build_grouping``."""

        rule = {**self._GROUPING_DEFAULTS, **grpg}
        if isinstance(getattr(self, 'params', None), dict):
            self._sync_rsp_sky_pars()

        if (
            rule['method'] == 'optimal'
            and isinstance(self.rsp_ins, BalrogResponse)
            and not (self.rsp_ins.ra.frozen and self.rsp_ins.dec.frozen)
        ):
            raise ValueError(
                "method='optimal' requires a fixed response; freeze both "
                "BalrogResponse ra and dec, or use method='threshold'"
            )

        valid_flags = (np.array(qualifying) & np.array(noticing)).astype(int).tolist()

        return build_grouping(
            self.src_ins.counts,
            self.bkg_ins.counts,
            self.bkg_ins.errors,
            self.src_ins.exposure,
            self.bkg_ins.exposure,
            self.src_ins.backscale,
            self.bkg_ins.backscale,
            method=rule['method'],
            rsp_fwhm=(self.rsp_ins.channel_fwhm if rule['method'] == 'optimal' else None),
            min_evt=rule['min_evt'],
            min_nevt=rule['min_nevt'],
            min_sigma=rule['min_sigma'],
            max_bin=rule['max_bin'],
            stat=stat,
            valid=valid_flags,
            src_err=self.src_ins.errors,
        )

    @staticmethod
    def _get_grouping_slice(qualifying, noticing, grouping):
        """Return the ``[start, stop)`` slices of the groups whose channels are all valid.

        A group starts at a channel flagged ``1`` and runs over the following
        channels flagged ``-1``. It is kept only if every channel in it is both
        qualifying and noticed. It serves both the ``grouping`` and the
        ``rebining`` flags.

        Args:
            qualifying: Per-channel qualifying flags.
            noticing: Per-channel noticing flags.
            grouping: Per-channel grouping flags.

        Returns:
            An integer array of shape ``(ngroup, 2)``.
        """

        valid = np.array(qualifying) & np.array(noticing)
        group_slices = []

        i = 0
        while i < len(grouping):
            if grouping[i] != 1:
                i += 1
                continue

            start = i
            stop = i + 1
            while stop < len(grouping) and grouping[stop] == -1:
                stop += 1

            if np.all(valid[start:stop]):
                group_slices.append([start, stop])

            i = stop

        return np.array(group_slices, dtype=int).reshape(-1, 2)

    def _resolve_grpg(self, grpg, stat, notc, qualifying, noticing):
        """Build candidate fit grouping flags and slices.

        Raises:
            ValueError: If no channel is both quality-good and noticed, or no
                group is left to fit.
        """

        if not np.any(np.array(qualifying) & np.array(noticing)):
            raise ValueError(
                f'no channel is both quality-good and noticed for notc={notc}; '
                "check the <notc> energy range against this unit's response/PHA quality flags"
            )

        grouping = (
            self.src_ins.grouping
            if grpg is None
            else self._build_grouping(grpg, stat, qualifying, noticing)
        )
        grouping_slice = self._get_grouping_slice(qualifying, noticing, grouping)
        if len(grouping_slice) == 0:
            raise ValueError(
                f'no group has all channels quality-good and noticed for notc={notc}; '
                'a group starts at a channel with GROUPING=1, check the grouping flags'
            )

        return grouping, grouping_slice

    def _resolve_rebn(self, rebn, stat, qualifying, noticing, grouping):
        """Build candidate plot rebinning flags and slices."""

        rebining = (
            grouping if rebn is None else self._build_grouping(rebn, stat, qualifying, noticing)
        )
        rebining_slice = self._get_grouping_slice(qualifying, noticing, rebining)

        return rebining, rebining_slice

    def _parse_binning_options(self, assigned_options):
        """Return every binning option parsed, taking the current value where unassigned."""

        parsers = {
            'stat': self._parse_stat,
            'notc': self._parse_notc,
            'grpg': self._parse_grpg,
            'rebn': self._parse_rebn,
        }

        return {
            name: parse(assigned_options.get(name, getattr(self, f'_{name}')))
            for name, parse in parsers.items()
        }

    def _set_binning_options(self, options):
        """Store the parsed binning options on their backing fields."""

        for name in self._BINNING_OPTIONS:
            setattr(self, f'_{name}', options[name])

    def _resolve_binning(self, assigned_names, options):
        """Compute candidate binning state, updating only what the assignment affects.

        With nothing assigned everything is rebuilt. A new ``notc`` redoes the
        noticing and both groupings; a new ``stat`` redoes each grouping that has a
        rule, since thresholds such as ``min_sigma`` depend on it; a new fit grouping
        also redoes a rebining that mirrors it (``rebn=None``).
        """

        rebuild_all = not assigned_names
        need_notc = rebuild_all or 'notc' in assigned_names
        need_grpg = (
            need_notc
            or 'grpg' in assigned_names
            or ('stat' in assigned_names and options['grpg'] is not None)
        )
        need_rebn = (
            need_notc
            or 'rebn' in assigned_names
            or (need_grpg and options['rebn'] is None)
            or ('stat' in assigned_names and options['rebn'] is not None)
        )

        qualifying = list(np.array(self.src_ins.quality) == 0) if rebuild_all else self.qualifying
        noticing = self._notice(self.rsp_ins.chbin, options['notc']) if need_notc else self.noticing
        grouping, grouping_slice = (
            self._resolve_grpg(
                options['grpg'], options['stat'], options['notc'], qualifying, noticing
            )
            if need_grpg
            else (self.grouping, self.grouping_slice)
        )
        rebining, rebining_slice = (
            self._resolve_rebn(options['rebn'], options['stat'], qualifying, noticing, grouping)
            if need_rebn
            else (self.rebining, self.rebining_slice)
        )

        return {
            'qualifying': qualifying,
            'noticing': noticing,
            'grouping': grouping,
            'grouping_slice': grouping_slice,
            'rebining': rebining,
            'rebining_slice': rebining_slice,
        }

    def _validate_grouping(self, stat, grouping_slice):
        """Validate the candidate fit grouping against the fit statistic.

        Reads neither cached properties nor the committed binning state.
        """

        if stat in ('chi2', 'gstat') and len(grouping_slice) > 0:
            src_errors = self._group_errors(self.src_ins.errors, grouping_slice)
            bkg_errors = self._group_errors(self.bkg_ins.errors, grouping_slice)
            zero_sigma = np.where((src_errors == 0) & (bkg_errors == 0))[0]

            if len(zero_sigma) > 0:
                rsp_chbin = self._group_chbin(self.rsp_ins.chbin, grouping_slice)
                raise ValueError(
                    f"stat='{stat}' requires nonzero error in every noticed bin, got zero "
                    f'source and background error in grouped bin(s) {zero_sigma.tolist()} '
                    f'(energy range {rsp_chbin[zero_sigma].tolist()}); exclude them via '
                    '<notc>, merge them via <grpg>, or use a Poisson stat such as pgstat'
                )

    def _commit_binning(self, options, binning_state, rebuild_all):
        """Write the options and state to ``self``, clear the caches if needed, and notify."""

        binning_changed = (
            rebuild_all
            or options['stat'] != self._stat
            or any(
                getattr(self, name) is None
                or not np.array_equal(binning_state[name], getattr(self, name))
                for name in ('grouping_slice', 'rebining_slice')
            )
        )

        self._set_binning_options(options)
        for name in self._BINNING_STATE:
            setattr(self, name, binning_state[name])

        if binning_changed:
            clear_memoized_property(self)

        self._notify_containers()

    def _update_binning(self, *, stat=_UNSET, notc=_UNSET, grpg=_UNSET, rebn=_UNSET):
        """Parse binning options, compute and validate candidate state, then commit.

        Binning here is the channel state set jointly by ``stat``, ``notc``,
        ``grpg`` and ``rebn``: the qualifying and noticing flags, the fit grouping
        and the plot rebining. Only the parts affected by the assigned options are
        recomputed; any change clears every cached property. A failure before the
        commit leaves the unit unchanged.
        """

        assigned_options = {
            name: value
            for name, value in zip(self._BINNING_OPTIONS, (stat, notc, grpg, rebn), strict=True)
            if value is not self._UNSET
        }
        options = self._parse_binning_options(assigned_options)
        if self._containers:
            self._check_stat_background(options['stat'], self._bkg is not None, self.name)
        if not self.completeness:
            self._set_binning_options(options)
            return

        binning_state = self._resolve_binning(set(assigned_options), options)
        if set(assigned_options) != {'rebn'}:
            self._validate_grouping(
                stat=options['stat'], grouping_slice=binning_state['grouping_slice']
            )
        self._commit_binning(options, binning_state, rebuild_all=not assigned_options)

    @property
    def time(self):

        return self._time

    @time.setter
    def time(self, new_time):

        self._update_meta(time=new_time)

    @property
    def negrid(self):

        return self._negrid

    @negrid.setter
    def negrid(self, new_negrid):

        self._update_meta(negrid=new_negrid)

    @property
    def ntgrid(self):

        return self._ntgrid

    @ntgrid.setter
    def ntgrid(self, new_ntgrid):

        self._update_meta(ntgrid=new_ntgrid)

    @property
    def weight(self):

        return self._weight

    @weight.setter
    def weight(self, new_weight):

        self._update_meta(weight=new_weight)

    @staticmethod
    def _parse_weight(value):
        """Validate a non-negative weight; ints stay ``int``, ``-0.0`` becomes ``0.0``."""

        if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            return validate_scalar('weight', value, int, ge=0)

        weight = validate_scalar('weight', value, float, ge=0)

        return 0.0 if weight == 0 else weight

    def _update_meta(self, *, time=_UNSET, negrid=_UNSET, ntgrid=_UNSET, weight=_UNSET):
        """Parse and commit grid/weight metadata, clear affected grid caches, and notify."""

        new_time = self._time if time is self._UNSET else parse_time(time)
        new_negrid = self._negrid if negrid is self._UNSET else parse_negrid(negrid)
        new_ntgrid = self._ntgrid if ntgrid is self._UNSET else parse_ntgrid(ntgrid)
        new_weight = self._weight if weight is self._UNSET else self._parse_weight(weight)

        self._time = new_time
        self._negrid = new_negrid
        self._ntgrid = new_ntgrid
        self._weight = new_weight

        if time is not self._UNSET or ntgrid is not self._UNSET:
            clear_memoized_property(self, 'tnodes', 'tweights', '_energy_time_grid')
        elif negrid is not self._UNSET:
            clear_memoized_property(self, '_energy_time_grid')

        self._notify_containers()

    def _update(self):
        """Run full initialisation across metadata, inputs, and binning."""

        self._stat = self._parse_stat(self._stat)
        self._notc = self._parse_notc(self._notc)
        self._grpg = self._parse_grpg(self._grpg)
        self._rebn = self._parse_rebn(self._rebn)
        self._time = parse_time(self._time)
        self._negrid = parse_negrid(self._negrid)
        self._ntgrid = parse_ntgrid(self._ntgrid)
        self._weight = self._parse_weight(self._weight)
        self._update_inputs(
            src=self._src, bkg=self._bkg, rmf=self._rmf, arf=self._arf, rsp=self._rsp
        )

    def __setstate__(self, state):

        state = dict(state)
        state.setdefault('_negrid', 5)
        state.setdefault('_ntgrid', 5)
        for prefix in ('src', 'bkg', 'rmf', 'arf', 'rsp'):
            state.setdefault(f'{prefix}_file', None)
            state.setdefault(f'{prefix}_ii', None)
        self.__dict__.update(state)
        if not hasattr(self, '_containers'):
            self._containers = WeakRefSet()

    def _has_bound_containers(self):

        return any(
            any(unit is self for unit in container._data.values()) for container in self._containers
        )

    def _register_container(self, container):

        self._containers.add(container)

    def _unregister_container(self, container):

        self._containers.discard(container)

    def _notify_containers(self):

        for container in self._containers:
            container._handle_unit_update(self)

    @memoized_property(lambda self: tuple(id(cg) for cg in self.config.values()))
    def cfg(self):
        """:class:`SuperDict` indexed view of this unit's config parameters."""

        cfg = SuperDict()

        for cid, cg in enumerate(self.config.values(), 1):
            cfg[str(cid)] = cg

        return cfg

    @memoized_property(lambda self: tuple(id(pr) for pr in self.params.values()))
    def par(self):
        """:class:`SuperDict` indexed view of this unit's fit parameters."""

        par = SuperDict()

        for pid, pr in enumerate(self.params.values(), 1):
            par[str(pid)] = pr

        return par

    @property
    def pvalues(self):
        """Tuple of current parameter values, preserving ``par`` order."""

        return tuple([pr.value for pr in self.params.values()])

    @property
    def info(self):
        """Tabular :class:`Info` view of the unit's file names and settings."""

        info_dict = OrderedDict()
        info_dict['src'] = self.src_name
        info_dict['bkg'] = self.bkg_name
        info_dict['rmf'] = self.rmf_name
        info_dict['arf'] = self.arf_name
        info_dict['rsp'] = self.rsp_name
        info_dict['notc'] = self.notc
        info_dict['stat'] = self.stat
        info_dict['grpg'] = self.grpg
        info_dict['time'] = self.time
        info_dict['weight'] = self.weight
        info_dict['negrid'] = self.negrid
        info_dict['ntgrid'] = self.ntgrid

        info_dict = OrderedDict(
            [('Property', list(info_dict.keys())), (self.name, list(info_dict.values()))]
        )

        return Info.from_dict(info_dict)

    def save(self, savepath):
        """Dump the unit's info table to ``<savepath>/dataunit.json``.

        Args:
            savepath: Directory path (``str`` or path-like). Created if missing.
        """

        savepath = os.fspath(savepath)
        if not os.path.exists(savepath):
            os.makedirs(savepath)

        json_dump(self.info.data_list_dict, savepath + '/dataunit.json')

    def write_grouping(self):
        """Write this unit's grouping flags back into its source FITS file.

        Adds or replaces the ``GROUPING`` column with integer FITS format
        ``J``. Only units created from a source file path can write grouping.
        """

        if self.grouping is None:
            raise ValueError('grouping is unavailable for incomplete data unit')

        if not isinstance(self.src_file, str):
            raise ValueError('write_grouping requires DataUnit created from a src file path')

        src_file, src_ii = self.src_file, self.src_ii
        if src_ii is None:
            src_file, src_ii = _split_row_index(src_file)

        src_grpg = np.asarray(self.grouping, dtype=int)

        with fits.open(src_file, mode='update', ignore_missing_simple=True) as src_hdu:
            spec_index = src_hdu.index_of('SPECTRUM')
            spec_ext = src_hdu[spec_index]
            spec_data = spec_ext.data

            if spec_data is None:
                raise ValueError('SPECTRUM extension has no table data')

            if src_ii is not None:
                if any(name.upper() == 'GROUPING' for name in spec_data.names):
                    src_grpg_array = np.asarray(spec_data['GROUPING'], dtype=int)
                else:
                    src_grpg_array = np.ones((len(spec_data), len(src_grpg)), dtype=int)

                if src_grpg_array.ndim != 2 or src_grpg_array.shape[1] != len(src_grpg):
                    raise ValueError('GROUPING column shape does not match self.grouping')

                src_grpg_array = src_grpg_array.copy()
                src_grpg_array[src_ii] = src_grpg
                src_grpg = src_grpg_array
            elif len(spec_data) != len(src_grpg):
                raise ValueError(
                    'ii is required when writing grouping to a multi-row SPECTRUM table'
                )

            src_grpg_form = 'J' if src_grpg.ndim == 1 else f'{src_grpg.shape[1]}J'
            src_grpg_col = fits.Column(
                name='GROUPING',
                array=src_grpg,
                format=src_grpg_form,
            )

            spec_cols = [
                src_grpg_col if col.name.upper() == 'GROUPING' else col for col in spec_ext.columns
            ]
            if not any(col is src_grpg_col for col in spec_cols):
                spec_cols.append(src_grpg_col)

            src_hdu[spec_index] = fits.BinTableHDU.from_columns(
                fits.ColDefs(spec_cols),
                header=spec_ext.header,
                name=spec_ext.name,
            )
            src_hdu.flush()

    @memoized_property()
    def ebin(self):

        return np.array(self.rsp_ins.phbin, dtype=float)

    @memoized_property()
    def ewidth(self):

        return self.ebin[:, 1] - self.ebin[:, 0]

    @memoized_property()
    def nebin(self):

        return self.rsp_ins.phbin.shape[0]

    @memoized_property()
    def tnodes(self):

        return build_time_quadrature(self.time, self.ntgrid)[0]

    @memoized_property()
    def tweights(self):

        return build_time_quadrature(self.time, self.ntgrid)[1]

    @memoized_property()
    def _energy_time_grid(self):

        return build_energy_time_grid(self.ebin, self.negrid, self.tnodes)

    @property
    def egrid(self):

        return self._energy_time_grid[0]

    @property
    def tgrid(self):

        return self._energy_time_grid[1]

    @memoized_property()
    def src_efficiency(self):

        return self.src_ins.exposure

    @memoized_property()
    def bkg_efficiency(self):

        return self.bkg_ins.exposure * self.bkg_ins.backscale / self.src_ins.backscale

    @memoized_property()
    def alpha(self):

        return self.src_efficiency / self.bkg_efficiency

    @staticmethod
    def _sum_slices(values, slices, axis=-1):
        """Sum ``values`` over each ``[start, stop)`` channel slice along ``axis``.

        Each slice is summed on its own, so a NaN, ``inf`` or huge value in a
        channel outside a slice, or in an earlier slice, cannot leak into it as
        it would through the difference of a cumulative sum.
        """

        values = np.asarray(values, dtype=float)
        if len(slices) == 0:
            shape = list(values.shape)
            shape[axis] = 0
            return np.zeros(shape)

        pad_width = [(0, 0)] * values.ndim
        pad_width[axis] = (0, 1)
        sums = np.add.reduceat(np.pad(values, pad_width), slices.ravel(), axis=axis)

        return np.take(sums, np.arange(0, 2 * len(slices), 2), axis=axis)

    @classmethod
    def _group_counts(cls, counts, slices):
        """Sum per-channel counts across grouped channel slices."""

        return cls._sum_slices(counts, slices)

    @classmethod
    def _group_errors(cls, errors, slices):
        """Propagate per-channel errors in quadrature across grouped channel slices."""

        return np.sqrt(cls._sum_slices(np.asarray(errors, dtype=float) ** 2, slices))

    @staticmethod
    def _group_chbin(chbin, slices):
        """Combine channel bin edges across grouped channel slices."""

        ch_left = chbin[slices[:, 0], 0]
        ch_right = chbin[slices[:, 1] - 1, 1]

        return np.column_stack([ch_left, ch_right])

    @classmethod
    def _group_drm(cls, drm, slices):
        """Sum response matrix columns across grouped channel slices."""

        return cls._sum_slices(drm, slices, axis=1)

    @memoized_property()
    def src_counts(self):

        return self._group_counts(self.src_ins.counts, self.grouping_slice)

    @memoized_property()
    def src_re_counts(self):

        return self._group_counts(self.src_ins.counts, self.rebining_slice)

    @memoized_property()
    def src_errors(self):

        return self._group_errors(self.src_ins.errors, self.grouping_slice)

    @memoized_property()
    def src_re_errors(self):

        return self._group_errors(self.src_ins.errors, self.rebining_slice)

    @memoized_property()
    def bkg_counts(self):

        return self._group_counts(self.bkg_ins.counts, self.grouping_slice)

    @memoized_property()
    def bkg_re_counts(self):

        return self._group_counts(self.bkg_ins.counts, self.rebining_slice)

    @memoized_property()
    def bkg_errors(self):

        return self._group_errors(self.bkg_ins.errors, self.grouping_slice)

    @memoized_property()
    def bkg_re_errors(self):

        return self._group_errors(self.bkg_ins.errors, self.rebining_slice)

    @memoized_property()
    def rsp_chbin(self):

        return self._group_chbin(self.rsp_ins.chbin, self.grouping_slice)

    @memoized_property()
    def rsp_re_chbin(self):

        return self._group_chbin(self.rsp_ins.chbin, self.rebining_slice)

    @memoized_property()
    def rsp_chbin_mean(self):

        return np.mean(self.rsp_chbin, axis=1)

    @memoized_property()
    def rsp_re_chbin_mean(self):

        return np.mean(self.rsp_re_chbin, axis=1)

    @memoized_property()
    def rsp_chbin_width(self):

        return np.diff(self.rsp_chbin, axis=1).reshape(1, -1)[0]

    @memoized_property()
    def rsp_re_chbin_width(self):

        return np.diff(self.rsp_re_chbin, axis=1).reshape(1, -1)[0]

    def _sync_rsp_sky_pars(self):
        """Keep ``rsp_ins.ra`` and ``rsp_ins.dec`` aligned with ``self.params``."""

        if self.rsp_ins.ra is not self.params['ra']:
            self.rsp_ins.ra = self.params['ra']
        if self.rsp_ins.dec is not self.params['dec']:
            self.rsp_ins.dec = self.params['dec']

    @memoized_property(lambda self: self.pvalues[-2:])
    def rsp_drm(self):

        self._sync_rsp_sky_pars()

        return self._group_drm(self.rsp_ins.drm, self.grouping_slice)

    @memoized_property(lambda self: self.pvalues[-2:])
    def rsp_re_drm(self):

        self._sync_rsp_sky_pars()

        return self._group_drm(self.rsp_ins.drm, self.rebining_slice)

    @memoized_property(lambda self: self.pvalues[-3:])
    def corr_rsp_drm(self):

        return self.rsp_drm * self.params['rf'].value

    @memoized_property(lambda self: self.pvalues[-3:])
    def corr_rsp_re_drm(self):

        return self.rsp_re_drm * self.params['rf'].value

    @memoized_property(lambda self: self.pvalues[0])
    def corr_src_efficiency(self):

        return self.src_efficiency * self.params['sf'].value

    @memoized_property(lambda self: self.pvalues[1])
    def corr_bkg_efficiency(self):

        return self.bkg_efficiency * self.params['bf'].value

    @memoized_property(lambda self: self.pvalues[:2])
    def corr_alpha(self):
        """Scale background counts to the source region as the likelihood does.

        Equals ``alpha * sf / bf``, so the limits below use the same background
        rate as ``net_ctsrate`` and the fit.
        """

        return self.corr_src_efficiency / self.corr_bkg_efficiency

    @memoized_property(lambda self: self.pvalues[0])
    def src_ctsrate(self):

        return self.src_counts / self.corr_src_efficiency

    @memoized_property(lambda self: self.pvalues[0])
    def src_re_ctsrate(self):

        return self.src_re_counts / self.corr_src_efficiency

    @memoized_property(lambda self: self.pvalues[0])
    def src_ctsrate_error(self):

        return self.src_errors / self.corr_src_efficiency

    @memoized_property(lambda self: self.pvalues[0])
    def src_re_ctsrate_error(self):

        return self.src_re_errors / self.corr_src_efficiency

    @memoized_property(lambda self: self.pvalues[0])
    def src_ctsspec(self):

        return self.src_ctsrate / self.rsp_chbin_width

    @memoized_property(lambda self: self.pvalues[0])
    def src_re_ctsspec(self):

        return self.src_re_ctsrate / self.rsp_re_chbin_width

    @memoized_property(lambda self: self.pvalues[0])
    def src_ctsspec_error(self):

        return self.src_ctsrate_error / self.rsp_chbin_width

    @memoized_property(lambda self: self.pvalues[0])
    def src_re_ctsspec_error(self):

        return self.src_re_ctsrate_error / self.rsp_re_chbin_width

    @memoized_property(lambda self: self.pvalues[1])
    def bkg_ctsrate(self):

        return self.bkg_counts / self.corr_bkg_efficiency

    @memoized_property(lambda self: self.pvalues[1])
    def bkg_re_ctsrate(self):

        return self.bkg_re_counts / self.corr_bkg_efficiency

    @memoized_property(lambda self: self.pvalues[1])
    def bkg_ctsrate_error(self):

        return self.bkg_errors / self.corr_bkg_efficiency

    @memoized_property(lambda self: self.pvalues[1])
    def bkg_re_ctsrate_error(self):

        return self.bkg_re_errors / self.corr_bkg_efficiency

    @memoized_property(lambda self: self.pvalues[1])
    def bkg_ctsspec(self):

        return self.bkg_ctsrate / self.rsp_chbin_width

    @memoized_property(lambda self: self.pvalues[1])
    def bkg_re_ctsspec(self):

        return self.bkg_re_ctsrate / self.rsp_re_chbin_width

    @memoized_property(lambda self: self.pvalues[1])
    def bkg_ctsspec_error(self):

        return self.bkg_ctsrate_error / self.rsp_chbin_width

    @memoized_property(lambda self: self.pvalues[1])
    def bkg_re_ctsspec_error(self):

        return self.bkg_re_ctsrate_error / self.rsp_re_chbin_width

    @memoized_property(lambda self: self.pvalues[:2])
    def net_ctsrate(self):

        return self.src_ctsrate - self.bkg_ctsrate

    @memoized_property(lambda self: self.pvalues[:2])
    def net_re_ctsrate(self):

        return self.src_re_ctsrate - self.bkg_re_ctsrate

    @memoized_property(lambda self: self.pvalues[:2])
    def net_ctsrate_error(self):

        return np.sqrt(self.src_ctsrate_error**2 + self.bkg_ctsrate_error**2)

    @memoized_property(lambda self: self.pvalues[:2])
    def net_re_ctsrate_error(self):

        return np.sqrt(self.src_re_ctsrate_error**2 + self.bkg_re_ctsrate_error**2)

    @memoized_property(lambda self: self.pvalues[:2])
    def net_ctsspec(self):

        return self.src_ctsspec - self.bkg_ctsspec

    @memoized_property(lambda self: self.pvalues[:2])
    def net_re_ctsspec(self):

        return self.src_re_ctsspec - self.bkg_re_ctsspec

    @memoized_property(lambda self: self.pvalues[:2])
    def net_ctsspec_error(self):

        return np.sqrt(self.src_ctsspec_error**2 + self.bkg_ctsspec_error**2)

    @memoized_property(lambda self: self.pvalues[:2])
    def net_re_ctsspec_error(self):

        return np.sqrt(self.src_re_ctsspec_error**2 + self.bkg_re_ctsspec_error**2)

    @memoized_property()
    def npoint(self):

        return self.src_counts.shape[0]

    def net_counts_upperlimit(self, cl=0.9):
        """Return the Bayesian net-counts upper limit at confidence ``cl``.

        Uses the Poisson formulation with the incomplete gamma function
        inverse; ``corr_alpha`` scales the background to the source region,
        including the ``sf``/``bf`` factors. The posterior tail is inverted through the upper regularized
        gamma function, which stays finite when the background exceeds the
        observed counts.

        Args:
            cl: Target confidence level in ``(0, 1)``.

        Returns:
            Upper limit on the net counts.

        Raises:
            ValueError: If ``cl`` is outside ``(0, 1)`` or the unit is incomplete.
        """

        cl = validate_scalar('cl', cl, float, gt=0, lt=1)
        if not self.completeness:
            raise ValueError('upper limit is unavailable for incomplete data unit')

        N = np.sum(self.src_counts)
        B = np.sum(self.bkg_counts) * self.corr_alpha

        return special.gammainccinv(N + 1, (1 - cl) * special.gammaincc(N + 1, B)) - B

    def net_ctsrate_upperlimit(self, cl=0.9):
        """Return the net-count-rate upper limit at confidence ``cl``."""

        return self.net_counts_upperlimit(cl) / self.corr_src_efficiency

    def _calc_pp_net_counts_significance_limit(self, sig):

        background = np.sum(self.bkg_counts)

        return ppsig_inv(sig, background, self.corr_alpha) - self.corr_alpha * background

    def _calc_pg_net_counts_significance_limit(self, sig):

        background = np.sum(self.bkg_counts) * self.corr_alpha
        background_error = np.sqrt(np.sum(self.bkg_errors**2)) * self.corr_alpha

        return pgsig_inv(sig, background, background_error) - background

    def net_counts_significance_limit(self, sig=3):
        """Return the net counts required to reach significance ``sig``.

        The inverse significance gives the total source-region count threshold;
        the expected background in that region is then subtracted. For
        ``pgstat``, the summed Gaussian background and its quadrature error are
        scaled by ``corr_alpha`` before calling :func:`pgsig_inv`. For
        ``ppstat``/``cstat``, the raw off-region background and ``corr_alpha`` are
        passed to :func:`ppsig_inv`. ``pstat`` is not supported because it has
        no background measurement from which to define these significances.

        This quantity is a detection threshold, not a Bayesian upper limit.
        Use :meth:`net_counts_upperlimit` for the existing Poisson credible
        upper limit.

        Args:
            sig: Positive finite target significance. The default is 3 sigma.

        Returns:
            Continuous net-count threshold; no integer rounding is applied.

        Raises:
            ValueError: If ``sig`` is invalid, the unit is incomplete, or it
                does not use a supported Poisson-source statistic.
        """

        sig = validate_scalar('sig', sig, float, gt=0)
        if not self.completeness:
            raise ValueError('significance limit is unavailable for incomplete data unit')

        calculators = {
            'ppstat': self._calc_pp_net_counts_significance_limit,
            'cstat': self._calc_pp_net_counts_significance_limit,
            'pgstat': self._calc_pg_net_counts_significance_limit,
        }
        if self.stat not in calculators:
            raise ValueError(
                'net-count significance limits require a Poisson source statistic '
                "with a background significance model ('ppstat', 'cstat' or 'pgstat')"
            )

        return calculators[self.stat](sig)

    def net_ctsrate_significance_limit(self, sig=3):
        """Return the net count rate required to reach significance ``sig``.

        Divides :meth:`net_counts_significance_limit` by
        :attr:`corr_src_efficiency`.
        """

        return self.net_counts_significance_limit(sig) / self.corr_src_efficiency

    @property
    def name(self):
        """User-assigned name if set, otherwise a best-effort caller-scope name."""

        try:
            return self._name
        except AttributeError:
            return self.get_obj_name()

    @name.setter
    def name(self, new_name):

        self._name = new_name

    def get_obj_name(self):
        """Walk call frames and return the outermost local name bound to ``self``.

        Returns ``None`` if no binding is found.
        """

        return get_obj_name(self)

    def __str__(self):

        return f'*** DataUnit ***\n{self.info.text_table}'

    def __repr__(self):

        return self.__str__()

    def _repr_html_(self):

        return (
            f'{self.info.html_style}'
            f'<details open>'
            f'<summary style="margin-bottom: 10px;"><b>DataUnit</b></summary>'
            f'{self.info.html_table}'
            f'</details>'
        )
