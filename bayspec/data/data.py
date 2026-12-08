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
import inspect
from io import BytesIO
from numbers import Real
import os
from types import MappingProxyType
import warnings

import astropy.io.fits as fits
import numpy as np
from scipy import special

from ..util.group import build_grouping
from ..util.info import Info
from ..util.pgstat_marg import pgstat_marg_saturation
from ..util.significance import pgsig_inv, ppsig_inv
from ..util.tools import (
    SuperDict,
    WeakRefSet,
    cached_property,
    clear_cached_property,
    json_dump,
    parse_time,
    time_quad,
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
      ``corr_src_efficiency``/``_f64``, ``corr_bkg_efficiency``/``_f64``;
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
            ValueError: If ``data`` is not one of the supported types, or
                if any unit fails its completeness check.
        """

        self.data = data

    @property
    def data(self):

        return self._data

    @data.setter
    def data(self, new_data):
        """Replace the contents from ``None``, a list of tuples, or a dict.

        Validates every entry before mutating ``self`` or unit subscriptions.

        Raises:
            ValueError: If ``new_data`` is not ``None``, a list, or a dict, or
                if any entry is not a ``(key, DataUnit)`` pair or fails the
                completeness check.
        """

        if new_data is None:
            entries = []
        elif isinstance(new_data, list):
            entries = [item for item in new_data if isinstance(item, tuple)]
        elif isinstance(new_data, dict):
            entries = list(new_data.items())
        else:
            raise ValueError('unsupported data type')

        candidate = OrderedDict()
        for item in entries:
            if len(item) != 2:
                raise ValueError('data entries should be (key, DataUnit) pairs')
            key, unit = item
            self._validate_entry(unit)
            candidate[key] = unit

        old_units = list(getattr(self, '_data', {}).values())
        self._data = candidate

        for key, unit in self._data.items():
            unit.name = key
            unit._register_container(self)

        new_unit_ids = {id(unit) for unit in self._data.values()}
        for unit in old_units:
            if id(unit) not in new_unit_ids:
                unit._unregister_container(self)

        self._update()

    @staticmethod
    def _validate_entry(unit):

        if not isinstance(unit, DataUnit):
            raise ValueError('value parameter should be DataUnit type')

        if not unit.completeness:
            raise ValueError('failed for completeness check for dataunit')

    def _setitem(self, key, unit):

        self._validate_entry(unit)

        old_unit = self._data.get(key)
        unit.name = key
        self._data[key] = unit
        unit._register_container(self)

        if (
            old_unit is not None
            and old_unit is not unit
            and not any(existing is old_unit for existing in self._data.values())
        ):
            old_unit._unregister_container(self)

    def _on_unit_update(self, updated_unit):

        if any(unit is updated_unit for unit in self._data.values()):
            self._update()

    def __setstate__(self, state):

        state = dict(state)
        state.pop('times', None)
        self.__dict__.update(state)
        for unit in getattr(self, '_data', {}).values():
            unit._register_container(self)

    def _update(self):

        if self.data is None:
            raise ValueError('data is None')

        clear_cached_property(self)

        self.names = [name for name in self.data]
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

    @cached_property(lambda self: tuple(id(cg) for config in self.cdicts.values() for cg in config.values()))
    def cfg(self):
        """Flat :class:`SuperDict` of every config parameter across all units."""

        cid = 0
        cfg = SuperDict()

        for config in self.cdicts.values():
            for cg in config.values():
                cid += 1
                cfg[str(cid)] = cg

        return cfg

    @cached_property(lambda self: tuple(id(pr) for params in self.pdicts.values() for pr in params.values()))
    def par(self):
        """Flat :class:`SuperDict` of every free/fixed parameter across all units."""

        pid = 0
        par = SuperDict()

        for params in self.pdicts.values():
            for pr in params.values():
                pid += 1
                par[str(pid)] = pr

        return par

    @property
    def pvalues(self):
        """Tuple of current parameter values, preserving ``par`` order."""

        return tuple([pr.value for unit in self.data.values() for pr in unit.params.values()])

    @property
    def all_config(self):
        """List of per-config rows with component, label, and value."""

        cid = 0
        all_config = list()

        for expr, config in self.cdicts.items():
            for cl, cg in config.items():
                cid += 1

                all_config.append({'cfg#': str(cid), 'Component': expr, 'Parameter': cl, 'Value': cg.val})

        return all_config

    @property
    def all_params(self):
        """List of per-parameter rows with value, prior, posterior, and frozen flag."""

        pid = 0
        all_params = list()

        for expr, params in self.pdicts.items():
            for pl, pr in params.items():
                pid += 1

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

        all_config = self.all_config.copy()

        return Info.from_list_dict(all_config)

    @property
    def par_info(self):
        """Tabular :class:`Info` view of parameters, posterior column dropped."""

        all_params = self.all_params.copy()

        all_params = Info.list_dict_to_dict(all_params)

        del all_params['Posterior']

        return Info.from_dict(all_params)

    @property
    def info(self):
        """Tabular :class:`Info` view of per-unit noticing, statistic, and time."""

        info = OrderedDict()
        info['Name'] = [key for key in self.data]
        info['Noticing'] = [unit.notc for unit in self.data.values()]
        info['Statistic'] = [unit.stat for unit in self.data.values()]
        info['Grouping'] = [unit.grpg for unit in self.data.values()]
        info['Time'] = [unit.time for unit in self.data.values()]

        return Info.from_dict(info)

    def save(self, savepath):
        """Dump the per-unit info table to ``<savepath>/data.json``.

        Args:
            savepath: Directory path. Created if missing.
        """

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
            ValueError: If ``new_model`` is not a ``Model``.
        """

        from ..model.model import Model

        self._fit_with = new_model

        if not isinstance(self._fit_with, Model):
            raise ValueError('fit_with argument should be Model type!')

        try:
            _ = self._fit_with.fit_to
        except AttributeError:
            self._fit_with.fit_to = self
        else:
            if self._fit_with.fit_to != self:
                self._fit_with.fit_to = self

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
            windows = [[float(rsp.chbin[0, 0]), float(rsp.chbin[-1, 1])]] if notc is None else notc
            bands = [[max(lo, ph_lo), min(hi, ph_hi)] for lo, hi in windows]
            if any(lo >= hi for lo, hi in bands):
                raise ValueError(
                    f'flux bands {windows} of unit {name!r} do not all overlap the photon '
                    f'energy range [{ph_lo}, {ph_hi}] keV'
                )
            flux_bands.append(bands)

        return flux_bands

    @cached_property()
    def ebin(self):

        return np.vstack([unit.ebin for unit in self.data.values()])

    @cached_property()
    def ewidth(self):

        return self.ebin[:, 1] - self.ebin[:, 0]

    @cached_property()
    def nebin(self):

        return [unit.nebin for unit in self.data.values()]

    @cached_property()
    def ebin_start(self):

        return np.cumsum([0, *self.nebin])[:-1]

    @cached_property()
    def ebin_stop(self):

        return np.cumsum([0, *self.nebin])[1:]

    @property
    def times(self):

        return [unit.time for unit in self.data.values()]

    @cached_property()
    def negrid(self):

        return [unit.negrid for unit in self.data.values()]

    @cached_property()
    def ntgrid(self):

        return [unit.ntgrid for unit in self.data.values()]

    @cached_property()
    def tnodes(self):

        return [unit.tnodes for unit in self.data.values()]

    @cached_property()
    def tweights(self):

        return [unit.tweights for unit in self.data.values()]

    @cached_property()
    def egrid(self):

        if not self.data:
            return np.empty(0, dtype=float)

        return np.concatenate([unit.egrid for unit in self.data.values()])

    @cached_property()
    def tgrid(self):

        if not self.data:
            return np.empty(0, dtype=float)

        return np.concatenate([unit.tgrid for unit in self.data.values()])

    @cached_property()
    def _integ_grid(self):

        if not self.data:
            return None

        units = tuple(self.data.values())
        egrid = np.concatenate([unit.egrid for unit in units])
        tgrid = np.concatenate([unit.tgrid for unit in units])
        negrid = [unit.negrid for unit in units]
        tweights = [unit.tweights for unit in units]
        times = [unit.time for unit in units]
        has_interval = any(isinstance(time, tuple) for time in times)
        uniform = all(n == negrid[0] for n in negrid) and all(np.array_equal(tw, tweights[0]) for tw in tweights)

        return egrid, tgrid, negrid, tweights, times, has_interval, uniform

    @cached_property()
    def src_efficiency(self):

        return [unit.src_efficiency for unit in self.data.values()]

    @cached_property()
    def bkg_efficiency(self):

        return [unit.bkg_efficiency for unit in self.data.values()]

    @cached_property()
    def alpha(self):

        return [unit.alpha for unit in self.data.values()]

    @cached_property()
    def src_counts(self):

        return [unit.src_counts for unit in self.data.values()]

    @cached_property()
    def src_counts_f64(self):

        return [np.asarray(unit.src_counts, dtype=np.float64) for unit in self.data.values()]

    @cached_property()
    def src_re_counts(self):

        return [unit.src_re_counts for unit in self.data.values()]

    @cached_property()
    def src_errors(self):

        return [unit.src_errors for unit in self.data.values()]

    @cached_property()
    def src_errors_f64(self):

        return [np.asarray(unit.src_errors, dtype=np.float64) for unit in self.data.values()]

    @cached_property()
    def src_re_errors(self):

        return [unit.src_re_errors for unit in self.data.values()]

    @cached_property()
    def bkg_counts(self):

        return [unit.bkg_counts for unit in self.data.values()]

    @cached_property()
    def bkg_counts_f64(self):

        return [np.asarray(unit.bkg_counts, dtype=np.float64) for unit in self.data.values()]

    @cached_property()
    def bkg_re_counts(self):

        return [unit.bkg_re_counts for unit in self.data.values()]

    @cached_property()
    def bkg_errors(self):

        return [unit.bkg_errors for unit in self.data.values()]

    @cached_property()
    def bkg_errors_f64(self):

        return [np.asarray(unit.bkg_errors, dtype=np.float64) for unit in self.data.values()]

    @cached_property()
    def bkg_re_errors(self):

        return [unit.bkg_re_errors for unit in self.data.values()]

    @cached_property()
    def rsp_chbin(self):

        return [unit.rsp_chbin for unit in self.data.values()]

    @cached_property()
    def rsp_re_chbin(self):

        return [unit.rsp_re_chbin for unit in self.data.values()]

    @cached_property()
    def rsp_chbin_mean(self):

        return [unit.rsp_chbin_mean for unit in self.data.values()]

    @cached_property()
    def rsp_re_chbin_mean(self):

        return [unit.rsp_re_chbin_mean for unit in self.data.values()]

    @cached_property()
    def rsp_chbin_width(self):

        return [unit.rsp_chbin_width for unit in self.data.values()]

    @cached_property()
    def rsp_re_chbin_width(self):

        return [unit.rsp_re_chbin_width for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def rsp_drm(self):

        return [unit.rsp_drm for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def rsp_re_drm(self):

        return [unit.rsp_re_drm for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def corr_rsp_drm(self):

        return [unit.corr_rsp_drm for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def corr_rsp_re_drm(self):

        return [unit.corr_rsp_re_drm for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def corr_src_efficiency(self):

        return [unit.corr_src_efficiency for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def corr_src_efficiency_f64(self):

        return [np.asarray(unit.corr_src_efficiency, dtype=np.float64) for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def corr_bkg_efficiency(self):

        return [unit.corr_bkg_efficiency for unit in self.data.values()]

    @property
    def pgstat_marg_saturation(self):

        return [unit.pgstat_marg_saturation for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def corr_bkg_efficiency_f64(self):

        return [np.asarray(unit.corr_bkg_efficiency, dtype=np.float64) for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def src_ctsrate(self):

        return [unit.src_ctsrate for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def src_re_ctsrate(self):

        return [unit.src_re_ctsrate for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def src_ctsrate_error(self):

        return [unit.src_ctsrate_error for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def src_re_ctsrate_error(self):

        return [unit.src_re_ctsrate_error for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def src_ctsspec(self):

        return [unit.src_ctsspec for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def src_re_ctsspec(self):

        return [unit.src_re_ctsspec for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def src_ctsspec_error(self):

        return [unit.src_ctsspec_error for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def src_re_ctsspec_error(self):

        return [unit.src_re_ctsspec_error for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def bkg_ctsrate(self):

        return [unit.bkg_ctsrate for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def bkg_re_ctsrate(self):

        return [unit.bkg_re_ctsrate for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def bkg_ctsrate_error(self):

        return [unit.bkg_ctsrate_error for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def bkg_re_ctsrate_error(self):

        return [unit.bkg_re_ctsrate_error for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def bkg_ctsspec(self):

        return [unit.bkg_ctsspec for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def bkg_re_ctsspec(self):

        return [unit.bkg_re_ctsspec for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def bkg_ctsspec_error(self):

        return [unit.bkg_ctsspec_error for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def bkg_re_ctsspec_error(self):

        return [unit.bkg_re_ctsspec_error for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def net_ctsrate(self):

        return [unit.net_ctsrate for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def net_re_ctsrate(self):

        return [unit.net_re_ctsrate for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def net_ctsrate_error(self):

        return [unit.net_ctsrate_error for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def net_re_ctsrate_error(self):

        return [unit.net_re_ctsrate_error for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def net_ctsspec(self):

        return [unit.net_ctsspec for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def net_re_ctsspec(self):

        return [unit.net_re_ctsspec for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def net_ctsspec_error(self):

        return [unit.net_ctsspec_error for unit in self.data.values()]

    @cached_property(lambda self: self.pvalues)
    def net_re_ctsspec_error(self):

        return [unit.net_re_ctsspec_error for unit in self.data.values()]

    @cached_property()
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

    def _deconv_spec(self, ctsspec, *, factors=None, spec_func=None, prop_name=None, rebin=False):
        """Scale net count spectra by counts-to-spectrum factors for ``self``."""

        if factors is None:
            model = self.fit_with
            if prop_name is not None and getattr(model, '_fit_to', None) is self:
                factors = getattr(model, prop_name)
            else:
                factors = model._cts_to_spec(self, spec_func, rebin=rebin)

        return [factor * cts for (factor, cts) in zip(factors, ctsspec, strict=True)]

    @property
    def deconv_phtspec(self):
        """Deconvolved photon spectrum: net counts times model conversion factor.

        Each deconvolved-spectrum property (``deconv_phtspec``,
        ``deconv_flxspec``, ``deconv_ergspec``, their ``_error`` and
        ``_re_`` variants) evaluates conversion factors directly against
        this ``Data`` container so shared models cannot cross-talk across
        containers.
        """

        return self._deconv_spec(self.net_ctsspec, spec_func=self.fit_with.phtspec, prop_name='cts_to_pht')

    @property
    def deconv_re_phtspec(self):

        return self._deconv_spec(
            self.net_re_ctsspec,
            spec_func=self.fit_with.phtspec,
            prop_name='re_cts_to_pht',
            rebin=True,
        )

    @property
    def deconv_phtspec_error(self):

        return self._deconv_spec(self.net_ctsspec_error, spec_func=self.fit_with.phtspec, prop_name='cts_to_pht')

    @property
    def deconv_re_phtspec_error(self):

        return self._deconv_spec(
            self.net_re_ctsspec_error,
            spec_func=self.fit_with.phtspec,
            prop_name='re_cts_to_pht',
            rebin=True,
        )

    @property
    def deconv_flxspec(self):

        return self._deconv_spec(self.net_ctsspec, spec_func=self.fit_with.flxspec, prop_name='cts_to_flx')

    @property
    def deconv_re_flxspec(self):

        return self._deconv_spec(
            self.net_re_ctsspec,
            spec_func=self.fit_with.flxspec,
            prop_name='re_cts_to_flx',
            rebin=True,
        )

    @property
    def deconv_flxspec_error(self):

        return self._deconv_spec(self.net_ctsspec_error, spec_func=self.fit_with.flxspec, prop_name='cts_to_flx')

    @property
    def deconv_re_flxspec_error(self):

        return self._deconv_spec(
            self.net_re_ctsspec_error,
            spec_func=self.fit_with.flxspec,
            prop_name='re_cts_to_flx',
            rebin=True,
        )

    @property
    def deconv_ergspec(self):

        return self._deconv_spec(self.net_ctsspec, spec_func=self.fit_with.ergspec, prop_name='cts_to_erg')

    @property
    def deconv_re_ergspec(self):

        return self._deconv_spec(
            self.net_re_ctsspec,
            spec_func=self.fit_with.ergspec,
            prop_name='re_cts_to_erg',
            rebin=True,
        )

    @property
    def deconv_ergspec_error(self):

        return self._deconv_spec(self.net_ctsspec_error, spec_func=self.fit_with.ergspec, prop_name='cts_to_erg')

    @property
    def deconv_re_ergspec_error(self):

        return self._deconv_spec(
            self.net_re_ctsspec_error,
            spec_func=self.fit_with.ergspec,
            prop_name='re_cts_to_erg',
            rebin=True,
        )

    @property
    def expr(self):
        """Best-effort identifier for this container inferred from caller scope."""

        return self.get_obj_name()

    def get_obj_name(self):
        """Walk call frames and return the outermost local name bound to ``self``.

        Returns ``None`` if no binding is found.
        """

        frame = inspect.currentframe()

        possible_var_names = []

        while frame:
            local_vars = frame.f_locals.items()
            var_names = [var_name for var_name, var_val in local_vars if var_val is self]
            if var_names:
                possible_var_names.extend(var_names)
            frame = frame.f_back

        if possible_var_names:
            return possible_var_names[-1]

        return None

    def __getitem__(self, key):
        """Return the stored :class:`DataUnit` registered under ``key``."""

        return self._data[key]

    def __setitem__(self, key, value):
        """Register ``value`` under ``key`` and re-run the aggregate update."""

        self._setitem(key, value)
        self._update()

    def __delitem__(self, key):
        """Remove the entry under ``key`` and re-run the aggregate update."""

        old_unit = self._data.pop(key)
        if not any(unit is old_unit for unit in self._data.values()):
            old_unit._unregister_container(self)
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
    ``(file, index)`` tuple for multi-row PHA2/RSP2/ARF2 archives.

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
      multiplied by the relevant ``Par`` factor;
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
    _ALLOWED_STATS = ('gstat', 'chi2', 'pstat', 'ppstat', 'cstat', 'pgstat', 'pgstat_marg')
    # load order matters: a zero bkg derives from src, an rmf * arf rsp from rmf and arf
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
            stat: Statistic name -- ``'pgstat'``, ``'pgstat_marg'``, ``'pstat'``,
                ``'ppstat'``, ``'cstat'``, ``'gstat'``, or ``'chi2'``.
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
    def _load_input(value, input_cls, label):
        """Load one input slot into ``(instance, name, file, index)``."""

        if isinstance(value, input_cls):
            return value, value.name, None, None

        if isinstance(value, tuple):
            file_obj, index = value
        else:
            file_obj, index = value, None

        if isinstance(file_obj, BytesIO):
            name = file_obj.name
        elif isinstance(file_obj, str):
            name = file_obj.split('/')[-1]
        else:
            raise ValueError(f'unsupported {label} file type')

        return input_cls.from_plain(file_obj, index), name, file_obj, index

    @staticmethod
    def _zero_background(src_ins, factor=None):
        """Return a zeroed ``Background`` with the layout of ``src_ins`` and ``factor``."""

        src_copy = copy.deepcopy(src_ins)
        bkg_ins = Background(
            src_copy.counts,
            src_copy.errors,
            src_copy.exposure,
            src_copy.quality,
            src_copy.grouping,
            src_copy.backscale,
            factor,
        )
        bkg_ins.set_zero()

        return bkg_ins

    @staticmethod
    def _validate_inputs(src_ins, bkg_ins, rsp_ins):
        """Verify channel-count alignment across source, background, and response."""

        src_nchan = len(src_ins.counts)
        bkg_nchan = len(bkg_ins.counts)
        if bkg_nchan != src_nchan:
            raise ValueError(f'src and bkg channel counts do not match ({src_nchan} vs {bkg_nchan})')

        if rsp_ins is not None:
            rsp_nchan = len(rsp_ins.chbin)
            if rsp_nchan != src_nchan:
                raise ValueError(f'src and rsp channel counts do not match ({src_nchan} vs {rsp_nchan})')

    def _update_config(self):

        self.config = OrderedDict()

    def _update_params(self, reloaded):
        """Take the ``Par`` objects of reloaded inputs, keep the existing ones otherwise."""

        prev_params = getattr(self, 'params', None)
        fresh = prev_params is None
        params = OrderedDict() if fresh else OrderedDict(prev_params)
        if fresh or 'src' in reloaded:
            params['sf'] = self.src_ins.factor
        if fresh or 'bkg' in reloaded:
            params['bf'] = self.bkg_ins.factor
        if fresh or 'rsp' in reloaded:
            params.update(rf=self.rsp_ins.factor, ra=self.rsp_ins.ra, dec=self.rsp_ins.dec)
        self.params = params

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

        assigned = {
            key: value
            for key, value in zip(self._INPUT_CLASSES, (src, bkg, rmf, arf, rsp), strict=True)
            if value is not self._UNSET
        }
        raw = {key: assigned.get(key, getattr(self, f'_{key}')) for key in self._INPUT_CLASSES}
        # a zero bkg rebuilt for a new src keeps the bf Par unless bkg itself is assigned
        kept_bf = None if 'bkg' in assigned else (getattr(self, 'params', None) or {}).get('bf')
        if raw['bkg'] is None and 'src' in assigned:
            assigned['bkg'] = None
        if raw['rsp'] is None and ('rmf' in assigned or 'arf' in assigned):
            assigned['rsp'] = None

        if raw['rsp'] is None and (raw['rmf'] is None or raw['arf'] is None) and self._has_bound_containers():
            raise ValueError('cannot make a DataUnit incomplete while it is bound to a Data container')

        # ---- load the assigned slots into locals and validate ----
        loaded = {}
        ins = {key: getattr(self, f'{key}_ins', None) for key in self._INPUT_CLASSES}
        for key, input_cls in self._INPUT_CLASSES.items():
            if key not in assigned:
                continue
            if raw[key] is not None or key == 'src':
                loaded[key] = self._load_input(raw[key], input_cls, key)
            elif key == 'bkg':
                loaded[key] = (self._zero_background(ins['src'], kept_bf), None, None, None)
            elif key == 'rsp' and ins['rmf'] is not None and ins['arf'] is not None:
                loaded[key] = (ins['rmf'] * ins['arf'], None, None, None)
            else:
                loaded[key] = (None, None, None, None)
            ins[key] = loaded[key][0]
        self._validate_inputs(ins['src'], ins['bkg'], ins['rsp'])

        # ---- commit; a binning failure restores the previous state ----
        saved_state = self.__dict__.copy()
        for key, (instance, name, file_obj, index) in loaded.items():
            setattr(self, f'_{key}', raw[key])
            setattr(self, f'{key}_ins', instance)
            setattr(self, f'{key}_name', name)
            setattr(self, f'{key}_file', file_obj)
            setattr(self, f'{key}_ii', index)

        if not self.completeness:
            clear_cached_property(self)
            self.qualifying = self.noticing = None
            self.grouping = self.grouping_slice = None
            self.rebining = self.rebining_slice = None
            self.config = self.params = None
            warnings.warn(f'response is missing for spectrum {self.src_name}', stacklevel=2)
            return

        self._update_config()
        self._update_params(loaded)
        try:
            self._update_binning()
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(saved_state)
            raise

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

    @staticmethod
    def _validate_notc_pair(pair):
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

    @classmethod
    def _parse_notc(cls, value):

        if value is None:
            return None

        if not isinstance(value, (list, tuple, np.ndarray)) or (isinstance(value, np.ndarray) and value.ndim == 0):
            raise ValueError('<notc> parameter should be list or array')

        notc = list(value)
        if len(notc) == 0:
            raise ValueError('<notc> parameter should not be empty')

        if isinstance(notc[0], (list, tuple, np.ndarray)):
            pairs = [cls._validate_notc_pair(item) for item in notc]
            return cls._union(pairs)

        return [cls._validate_notc_pair(notc)]

    @classmethod
    def _parse_grouping_rule(cls, value, label):
        """Copy a ``grpg``/``rebn`` rule dict, rejecting unknown keys."""

        if value is None:
            return None

        if not isinstance(value, dict):
            raise ValueError(f'<{label}> parameter should be dict')

        unknown_keys = [key for key in value if key not in cls._GROUPING_DEFAULTS]
        if unknown_keys:
            raise ValueError(
                f'unknown <{label}> keys {unknown_keys}; expected keys from {list(cls._GROUPING_DEFAULTS)}'
            )

        return dict(value)

    def _resolve_qual(self):
        """Compute per-channel quality flags from the loaded source spectrum."""

        qualifying = list(np.array(self.src_ins.quality) == 0)

        return qualifying

    def _resolve_notc(self, notc):
        """Compute per-channel noticing flags for the normalised ``notc`` windows."""

        noticing = self._notice(self.rsp_ins.chbin, notc)

        return noticing

    def _resolve_grpg(self, grpg, stat, notc, qualifying, noticing):
        """Build candidate fit grouping flags and slices."""

        if not np.any(np.array(qualifying) & np.array(noticing)):
            raise ValueError(
                f'no channel is both quality-good and noticed for notc={notc}; '
                "check the <notc> energy range against this unit's response/PHA quality flags"
            )

        grouping = self.src_ins.grouping if grpg is None else self._build_grouping(grpg, stat, qualifying, noticing)
        grouping_slice = self._get_grouping_slice(qualifying, noticing, grouping)

        return grouping, grouping_slice

    def _resolve_rebn(self, rebn, stat, qualifying, noticing, grouping):
        """Build candidate plot rebinning flags and slices."""

        rebining = grouping if rebn is None else self._build_grouping(rebn, stat, qualifying, noticing)
        rebining_slice = self._get_rebining_slice(qualifying, noticing, rebining)

        return rebining, rebining_slice

    def _build_grouping(self, gr_params, stat, qualifying, noticing):
        """Run ``build_grouping`` for a ``grpg`` or ``rebn`` parameter dict."""

        params = {**self._GROUPING_DEFAULTS, **gr_params}
        if isinstance(getattr(self, 'params', None), dict):
            self._sync_rsp_sky_pars()

        if (
            params['method'] == 'optimal'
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
            method=params['method'],
            rsp_fwhm=(self.rsp_ins.channel_fwhm if params['method'] == 'optimal' else None),
            min_evt=params['min_evt'],
            min_nevt=params['min_nevt'],
            min_sigma=params['min_sigma'],
            max_bin=params['max_bin'],
            stat=stat,
            valid=valid_flags,
        )

    def _validate_binning(self, stat=None, grouping_slice=None):
        """Validate binned data quality against the active fit statistic.

        Checks either the given candidate ``(stat, grouping_slice)`` or the
        committed state without reading or mutating cached properties.
        """

        if stat is None:
            stat = self._stat
        if grouping_slice is None:
            grouping_slice = self.grouping_slice

        if stat in ('chi2', 'gstat') and len(grouping_slice) > 0:
            src_errors = self._group_errors(self.src_ins.errors, grouping_slice)
            bkg_errors = self._group_errors(self.bkg_ins.errors, grouping_slice)
            zero_sigma = np.where((src_errors == 0) & (bkg_errors == 0))[0]

            if len(zero_sigma) > 0:
                rsp_chbin = self._group_chbin(self.rsp_ins.chbin, grouping_slice)
                raise ValueError(
                    f"stat='{stat}' (Gaussian statistic) requires nonzero error "
                    f'in every noticed bin, but bin(s) {zero_sigma.tolist()} have zero '
                    'source and background counts/error after grouping (energy range '
                    f'{rsp_chbin[zero_sigma].tolist()}). Adjust <notc> to exclude '
                    'these empty bins, or supply <grpg> to merge them with a '
                    'neighbouring bin, or use a Poisson-based stat (e.g. pgstat) '
                    'instead.'
                )

    def _clear_rebin_cache(self):

        cache_names = [
            key.removeprefix('_cached_')
            for key in list(vars(self))
            if key.startswith('_cached_') and not key.startswith('_cached_dep_') and '_re_' in key
        ]
        if cache_names:
            clear_cached_property(self, *cache_names)

    def _update_binning(self, *, stat=_UNSET, notc=_UNSET, grpg=_UNSET, rebn=_UNSET):
        """Compute and validate candidate binning, then commit atomically."""

        new_stat = self._parse_stat(self._stat if stat is self._UNSET else stat)
        new_notc = self._parse_notc(self._notc if notc is self._UNSET else notc)
        new_grpg = self._parse_grouping_rule(self._grpg if grpg is self._UNSET else grpg, 'grpg')
        new_rebn = self._parse_grouping_rule(self._rebn if rebn is self._UNSET else rebn, 'rebn')

        if not self.completeness:
            self._stat, self._notc = new_stat, new_notc
            self._grpg, self._rebn = new_grpg, new_rebn
            return

        rebuild_all = stat is self._UNSET and notc is self._UNSET and grpg is self._UNSET and rebn is self._UNSET
        rebin_only = not rebuild_all and stat is self._UNSET and notc is self._UNSET and grpg is self._UNSET

        need_notc = rebuild_all or notc is not self._UNSET
        need_grpg = (
            rebuild_all or need_notc or grpg is not self._UNSET or (stat is not self._UNSET and new_grpg is not None)
        )
        need_rebn = (
            rebuild_all
            or need_notc
            or rebn is not self._UNSET
            or (need_grpg and new_rebn is None)
            or (stat is not self._UNSET and new_rebn is not None)
        )

        qualifying = self._resolve_qual() if rebuild_all else self.qualifying
        noticing = self._resolve_notc(new_notc) if need_notc else self.noticing

        grouping, grouping_slice = (
            self._resolve_grpg(new_grpg, new_stat, new_notc, qualifying, noticing)
            if need_grpg
            else (self.grouping, self.grouping_slice)
        )
        rebining, rebining_slice = (
            self._resolve_rebn(new_rebn, new_stat, qualifying, noticing, grouping)
            if need_rebn
            else (self.rebining, self.rebining_slice)
        )

        if not rebin_only:
            self._validate_binning(stat=new_stat, grouping_slice=grouping_slice)

        fit_changed = (
            rebuild_all
            or new_stat != self._stat
            or self.grouping_slice is None
            or not np.array_equal(grouping_slice, self.grouping_slice)
        )
        rebin_changed = (
            fit_changed or self.rebining_slice is None or not np.array_equal(rebining_slice, self.rebining_slice)
        )

        self._stat, self._notc = new_stat, new_notc
        self._grpg, self._rebn = new_grpg, new_rebn

        self.qualifying = qualifying
        self.noticing = noticing
        self.grouping, self.grouping_slice = grouping, grouping_slice
        self.rebining, self.rebining_slice = rebining, rebining_slice

        if fit_changed:
            clear_cached_property(self)
        elif rebin_changed:
            self._clear_rebin_cache()

        self._notify_containers()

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
    def _parse_negrid(value):

        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) < 2:
            raise ValueError('<negrid> parameter should be an integer >= 2')

        return int(value)

    @staticmethod
    def _parse_ntgrid(value):

        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) < 1:
            raise ValueError('<ntgrid> parameter should be a positive integer')

        return int(value)

    @staticmethod
    def _parse_weight(value):

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or value < 0
        ):
            raise ValueError('<weight> parameter should be non-negative finite int or float')

        if isinstance(value, (int, np.integer)):
            return int(value)

        return 0.0 if value == 0 else float(value)

    def _update_meta(self, *, time=_UNSET, negrid=_UNSET, ntgrid=_UNSET, weight=_UNSET):
        """Parse and commit grid/weight metadata, clear affected grid caches, and notify."""

        new_time = self._time if time is self._UNSET else parse_time(time)
        new_negrid = self._negrid if negrid is self._UNSET else self._parse_negrid(negrid)
        new_ntgrid = self._ntgrid if ntgrid is self._UNSET else self._parse_ntgrid(ntgrid)
        new_weight = self._weight if weight is self._UNSET else self._parse_weight(weight)

        self._time = new_time
        self._negrid = new_negrid
        self._ntgrid = new_ntgrid
        self._weight = new_weight

        if time is not self._UNSET or ntgrid is not self._UNSET:
            clear_cached_property(self, 'tnodes', 'tweights', 'egrid', 'tgrid')
        elif negrid is not self._UNSET:
            clear_cached_property(self, 'egrid', 'tgrid')

        self._notify_containers()

    def _update(self):
        """Run full initialisation across metadata, inputs, and binning."""

        self._stat = self._parse_stat(self._stat)
        self._notc = self._parse_notc(self._notc)
        self._grpg = self._parse_grouping_rule(self._grpg, 'grpg')
        self._rebn = self._parse_grouping_rule(self._rebn, 'rebn')
        self._time = parse_time(self._time)
        self._negrid = self._parse_negrid(self._negrid)
        self._ntgrid = self._parse_ntgrid(self._ntgrid)
        self._weight = self._parse_weight(self._weight)
        self._update_inputs(src=self._src, bkg=self._bkg, rmf=self._rmf, arf=self._arf, rsp=self._rsp)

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

        if not hasattr(self, '_containers'):
            return False
        return any(any(unit is self for unit in container._data.values()) for container in self._containers)

    def _register_container(self, container):

        if not hasattr(self, '_containers'):
            self._containers = WeakRefSet()
        self._containers.add(container)

    def _unregister_container(self, container):

        if hasattr(self, '_containers'):
            self._containers.discard(container)

    def _notify_containers(self):

        if not hasattr(self, '_containers'):
            return
        for container in self._containers:
            container._on_unit_update(self)

    @cached_property(lambda self: tuple(id(cg) for cg in self.config.values()))
    def cfg(self):
        """:class:`SuperDict` indexed view of this unit's config parameters."""

        cfg = SuperDict()

        for cid, cg in enumerate(self.config.values(), 1):
            cfg[str(cid)] = cg

        return cfg

    @cached_property(lambda self: tuple(id(pr) for pr in self.params.values()))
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

        info_dict = OrderedDict([('Property', list(info_dict.keys())), (self.name, list(info_dict.values()))])

        return Info.from_dict(info_dict)

    def save(self, savepath):
        """Dump the unit's info table to ``<savepath>/dataunit.json``.

        Args:
            savepath: Directory path. Created if missing.
        """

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

        if not isinstance(getattr(self, 'src_file', None), str):
            raise ValueError('write_grouping requires DataUnit created from a src file path')

        src_file = self.src_file
        src_ii = self.src_ii
        if ':' in src_file:
            src_file, src_ii = src_file.split(':')
            src_file = src_file.strip()
            src_ii = int(src_ii.strip())

        src_grpg = np.asarray(self.grouping, dtype=int)

        with fits.open(src_file, mode='update', ignore_missing_simple=True) as src_hdu:
            spec_index = src_hdu.index_of('SPECTRUM')
            spec_ext = src_hdu[spec_index]
            spec_data = spec_ext.data

            if spec_data is None:
                raise ValueError('SPECTRUM extension has no table data')

            if len(spec_data) != len(src_grpg):
                row_index = src_ii if src_ii is not None else getattr(self, 'src_ii', None)
                if row_index is None and len(spec_data) == 1:
                    row_index = 0

                if row_index is None:
                    raise ValueError('ii is required when writing grouping to a multi-row SPECTRUM table')

                if 'GROUPING' in spec_data.names:
                    src_grpg_array = np.asarray(spec_data['GROUPING'], dtype=int)
                else:
                    src_grpg_array = np.ones((len(spec_data), len(src_grpg)), dtype=int)

                if src_grpg_array.ndim != 2 or src_grpg_array.shape[1] != len(src_grpg):
                    raise ValueError('GROUPING column shape does not match self.grouping')

                src_grpg_array = src_grpg_array.copy()
                src_grpg_array[row_index] = src_grpg
                src_grpg = src_grpg_array

            src_grpg_form = 'J' if src_grpg.ndim == 1 else f'{src_grpg.shape[1]}J'
            src_grpg_col = fits.Column(
                name='GROUPING',
                array=src_grpg,
                format=src_grpg_form,
            )

            spec_cols = []
            has_grpg_col = False
            for col in spec_ext.columns:
                if col.name.upper() == 'GROUPING':
                    spec_cols.append(src_grpg_col)
                    has_grpg_col = True
                else:
                    spec_cols.append(col)

            if not has_grpg_col:
                spec_cols.append(src_grpg_col)

            src_hdu[spec_index] = fits.BinTableHDU.from_columns(
                fits.ColDefs(spec_cols),
                header=spec_ext.header,
                name=spec_ext.name,
            )
            src_hdu.flush()

    @cached_property()
    def ebin(self):

        return np.array(self.rsp_ins.phbin, dtype=float)

    @cached_property()
    def ewidth(self):

        return self.ebin[:, 1] - self.ebin[:, 0]

    @cached_property()
    def nebin(self):

        return self.rsp_ins.phbin.shape[0]

    @cached_property()
    def tnodes(self):

        return time_quad(self.time, self.ntgrid)[0]

    @cached_property()
    def tweights(self):

        return time_quad(self.time, self.ntgrid)[1]

    @cached_property()
    def egrid(self):

        scale = np.linspace(0.0, 1.0, self.negrid, dtype=float)
        egrid = self.ebin[:, [0]] + (self.ebin[:, [1]] - self.ebin[:, [0]]) * scale
        np.maximum(egrid, 1e-10, out=egrid)

        ntnode = len(self.tnodes)
        if ntnode == 1:
            return egrid.ravel()

        return np.repeat(egrid[:, None, :], ntnode, axis=1).ravel()

    @cached_property()
    def tgrid(self):

        ntnode = len(self.tnodes)
        if ntnode == 1:
            return np.repeat(self.tnodes[0], self.nebin * self.negrid)

        return np.tile(np.repeat(self.tnodes, self.negrid), self.nebin)

    @cached_property()
    def src_efficiency(self):

        return self.src_ins.exposure

    @cached_property()
    def bkg_efficiency(self):

        return self.bkg_ins.exposure * self.bkg_ins.backscale / self.src_ins.backscale

    @cached_property()
    def alpha(self):

        return self.src_efficiency / self.bkg_efficiency

    @cached_property()
    def src_counts(self):

        src_cts_cumsum = np.r_[0, np.cumsum(self.src_ins.counts)]
        gr_starts, gr_stops = self.grouping_slice.T

        return src_cts_cumsum[gr_stops] - src_cts_cumsum[gr_starts]

    @cached_property()
    def src_re_counts(self):

        src_cts_cumsum = np.r_[0, np.cumsum(self.src_ins.counts)]
        rb_starts, rb_stops = self.rebining_slice.T

        return src_cts_cumsum[rb_stops] - src_cts_cumsum[rb_starts]

    @cached_property()
    def src_errors(self):

        return self._group_errors(self.src_ins.errors, self.grouping_slice)

    @cached_property()
    def src_re_errors(self):

        return self._group_errors(self.src_ins.errors, self.rebining_slice)

    @cached_property()
    def bkg_counts(self):

        bkg_cts_cumsum = np.r_[0, np.cumsum(self.bkg_ins.counts)]
        gr_starts, gr_stops = self.grouping_slice.T

        return bkg_cts_cumsum[gr_stops] - bkg_cts_cumsum[gr_starts]

    @cached_property()
    def bkg_re_counts(self):

        bkg_cts_cumsum = np.r_[0, np.cumsum(self.bkg_ins.counts)]
        rb_starts, rb_stops = self.rebining_slice.T

        return bkg_cts_cumsum[rb_stops] - bkg_cts_cumsum[rb_starts]

    @cached_property()
    def bkg_errors(self):

        return self._group_errors(self.bkg_ins.errors, self.grouping_slice)

    @cached_property()
    def bkg_re_errors(self):

        return self._group_errors(self.bkg_ins.errors, self.rebining_slice)

    @cached_property()
    def rsp_chbin(self):

        return self._group_chbin(self.rsp_ins.chbin, self.grouping_slice)

    @cached_property()
    def rsp_re_chbin(self):

        return self._group_chbin(self.rsp_ins.chbin, self.rebining_slice)

    @cached_property()
    def rsp_chbin_mean(self):

        return np.mean(self.rsp_chbin, axis=1)

    @cached_property()
    def rsp_re_chbin_mean(self):

        return np.mean(self.rsp_re_chbin, axis=1)

    @cached_property()
    def rsp_chbin_width(self):

        return np.diff(self.rsp_chbin, axis=1).reshape(1, -1)[0]

    @cached_property()
    def rsp_re_chbin_width(self):

        return np.diff(self.rsp_re_chbin, axis=1).reshape(1, -1)[0]

    def _sync_rsp_sky_pars(self):
        """Keep ``rsp_ins.ra`` and ``rsp_ins.dec`` aligned with ``self.params``."""

        if self.rsp_ins.ra is not self.params['ra']:
            self.rsp_ins.ra = self.params['ra']
        if self.rsp_ins.dec is not self.params['dec']:
            self.rsp_ins.dec = self.params['dec']

    @cached_property(lambda self: self.pvalues[-2:])
    def rsp_drm(self):

        self._sync_rsp_sky_pars()
        rsp_drm_cumsum = np.hstack(
            [
                np.zeros((self.rsp_ins.drm.shape[0], 1), dtype=float),
                np.cumsum(self.rsp_ins.drm, axis=1, dtype=float),
            ]
        )
        gr_starts, gr_stops = self.grouping_slice.T

        return rsp_drm_cumsum[:, gr_stops] - rsp_drm_cumsum[:, gr_starts]

    @cached_property(lambda self: self.pvalues[-2:])
    def rsp_re_drm(self):

        self._sync_rsp_sky_pars()
        rsp_drm_cumsum = np.hstack(
            [
                np.zeros((self.rsp_ins.drm.shape[0], 1), dtype=float),
                np.cumsum(self.rsp_ins.drm, axis=1, dtype=float),
            ]
        )
        rb_starts, rb_stops = self.rebining_slice.T

        return rsp_drm_cumsum[:, rb_stops] - rsp_drm_cumsum[:, rb_starts]

    @cached_property(lambda self: self.pvalues[-3:])
    def corr_rsp_drm(self):

        return self.rsp_drm * self.params['rf'].value

    @cached_property(lambda self: self.pvalues[-3:])
    def corr_rsp_re_drm(self):

        return self.rsp_re_drm * self.params['rf'].value

    @cached_property(lambda self: self.pvalues[0])
    def corr_src_efficiency(self):

        return self.src_efficiency * self.params['sf'].value

    @cached_property(lambda self: self.pvalues[1])
    def corr_bkg_efficiency(self):

        return self.bkg_efficiency * self.params['bf'].value

    @cached_property(
        lambda self: tuple(factor.value if factor.frozen else None for factor in (self.params['sf'], self.params['bf']))
    )
    def pgstat_marg_saturation(self):
        """Saturated offset for ``stat='pgstat_marg'``; ``None`` for other statistics.

        Computed once from the current exposures and kept while sf/bf keep their frozen
        values. A free factor keeps its first value; the statistic then rejects exposures
        that differ from those used here.
        """

        if self.stat != 'pgstat_marg':
            return None

        return pgstat_marg_saturation(
            self.src_counts,
            self.bkg_counts,
            self.corr_src_efficiency,
            self.corr_bkg_efficiency,
            self.bkg_errors,
        )

    @cached_property(lambda self: self.pvalues[0])
    def src_ctsrate(self):

        return self.src_counts / self.corr_src_efficiency

    @cached_property(lambda self: self.pvalues[0])
    def src_re_ctsrate(self):

        return self.src_re_counts / self.corr_src_efficiency

    @cached_property(lambda self: self.pvalues[0])
    def src_ctsrate_error(self):

        return self.src_errors / self.corr_src_efficiency

    @cached_property(lambda self: self.pvalues[0])
    def src_re_ctsrate_error(self):

        return self.src_re_errors / self.corr_src_efficiency

    @cached_property(lambda self: self.pvalues[0])
    def src_ctsspec(self):

        return self.src_ctsrate / self.rsp_chbin_width

    @cached_property(lambda self: self.pvalues[0])
    def src_re_ctsspec(self):

        return self.src_re_ctsrate / self.rsp_re_chbin_width

    @cached_property(lambda self: self.pvalues[0])
    def src_ctsspec_error(self):

        return self.src_ctsrate_error / self.rsp_chbin_width

    @cached_property(lambda self: self.pvalues[0])
    def src_re_ctsspec_error(self):

        return self.src_re_ctsrate_error / self.rsp_re_chbin_width

    @cached_property(lambda self: self.pvalues[1])
    def bkg_ctsrate(self):

        return self.bkg_counts / self.corr_bkg_efficiency

    @cached_property(lambda self: self.pvalues[1])
    def bkg_re_ctsrate(self):

        return self.bkg_re_counts / self.corr_bkg_efficiency

    @cached_property(lambda self: self.pvalues[1])
    def bkg_ctsrate_error(self):

        return self.bkg_errors / self.corr_bkg_efficiency

    @cached_property(lambda self: self.pvalues[1])
    def bkg_re_ctsrate_error(self):

        return self.bkg_re_errors / self.corr_bkg_efficiency

    @cached_property(lambda self: self.pvalues[1])
    def bkg_ctsspec(self):

        return self.bkg_ctsrate / self.rsp_chbin_width

    @cached_property(lambda self: self.pvalues[1])
    def bkg_re_ctsspec(self):

        return self.bkg_re_ctsrate / self.rsp_re_chbin_width

    @cached_property(lambda self: self.pvalues[1])
    def bkg_ctsspec_error(self):

        return self.bkg_ctsrate_error / self.rsp_chbin_width

    @cached_property(lambda self: self.pvalues[1])
    def bkg_re_ctsspec_error(self):

        return self.bkg_re_ctsrate_error / self.rsp_re_chbin_width

    @cached_property(lambda self: self.pvalues[:2])
    def net_ctsrate(self):

        return self.src_ctsrate - self.bkg_ctsrate

    @cached_property(lambda self: self.pvalues[:2])
    def net_re_ctsrate(self):

        return self.src_re_ctsrate - self.bkg_re_ctsrate

    @cached_property(lambda self: self.pvalues[:2])
    def net_ctsrate_error(self):

        return np.sqrt(self.src_ctsrate_error**2 + self.bkg_ctsrate_error**2)

    @cached_property(lambda self: self.pvalues[:2])
    def net_re_ctsrate_error(self):

        return np.sqrt(self.src_re_ctsrate_error**2 + self.bkg_re_ctsrate_error**2)

    @cached_property(lambda self: self.pvalues[:2])
    def net_ctsspec(self):

        return self.src_ctsspec - self.bkg_ctsspec

    @cached_property(lambda self: self.pvalues[:2])
    def net_re_ctsspec(self):

        return self.src_re_ctsspec - self.bkg_re_ctsspec

    @cached_property(lambda self: self.pvalues[:2])
    def net_ctsspec_error(self):

        return np.sqrt(self.src_ctsspec_error**2 + self.bkg_ctsspec_error**2)

    @cached_property(lambda self: self.pvalues[:2])
    def net_re_ctsspec_error(self):

        return np.sqrt(self.src_re_ctsspec_error**2 + self.bkg_re_ctsspec_error**2)

    @cached_property()
    def npoint(self):

        return self.src_counts.shape[0]

    def net_counts_upperlimit(self, cl=0.9):
        """Return the Bayesian net-counts upper limit at confidence ``cl``.

        Uses the Poisson formulation with the incomplete gamma function
        inverse; ``alpha`` accounts for the source/background exposure
        ratio.

        Args:
            cl: Target confidence level in ``(0, 1)``.

        Returns:
            Upper limit on the net counts.
        """

        N = np.sum(self.src_counts)
        B = np.sum(self.bkg_counts) * self.alpha

        return special.gammaincinv(N + 1, cl * special.gammaincc(N + 1, B) + special.gammainc(N + 1, B)) - B

    def net_ctsrate_upperlimit(self, cl=0.9):
        """Return the net-count-rate upper limit at confidence ``cl``."""

        return self.net_counts_upperlimit(cl) / self.corr_src_efficiency

    def _pp_net_counts_significance_limit(self, sig):

        background = np.sum(self.bkg_counts)

        return ppsig_inv(sig, background, self.alpha) - self.alpha * background

    def _pg_net_counts_significance_limit(self, sig):

        background = np.sum(self.bkg_counts) * self.alpha
        background_error = np.sqrt(np.sum(self.bkg_errors**2)) * self.alpha

        return pgsig_inv(sig, background, background_error) - background

    @property
    def _significance_limit_calculators(self):
        return MappingProxyType(
            {
                'ppstat': self._pp_net_counts_significance_limit,
                'cstat': self._pp_net_counts_significance_limit,
                'pgstat': self._pg_net_counts_significance_limit,
                'pgstat_marg': self._pg_net_counts_significance_limit,
            }
        )

    def net_counts_significance_limit(self, sig=3):
        """Return the net counts required to reach significance ``sig``.

        The inverse significance gives the total source-region count threshold;
        the expected background in that region is then subtracted. For
        ``pgstat``, the summed Gaussian background and its quadrature error are
        scaled by ``alpha`` before calling :func:`pgsig_inv`. For
        ``ppstat``/``cstat``, the raw off-region background and ``alpha`` are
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
            ValueError: If ``sig`` is invalid or the unit does not use a
                supported Poisson-source statistic.
        """

        if isinstance(sig, (bool, np.bool_)) or not isinstance(sig, Real) or not np.isfinite(sig) or sig <= 0:
            raise ValueError('sig must be positive and finite')

        try:
            calculator = self._significance_limit_calculators[self.stat]
        except KeyError as exc:
            raise ValueError(
                'net-count significance limits require a Poisson source statistic '
                "with a background significance model ('ppstat', 'cstat', 'pgstat' or "
                "'pgstat_marg')"
            ) from exc

        return calculator(sig)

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

        frame = inspect.currentframe()

        possible_var_names = []

        while frame:
            local_vars = frame.f_locals.items()
            var_names = [var_name for var_name, var_val in local_vars if var_val is self]
            if var_names:
                possible_var_names.extend(var_names)
            frame = frame.f_back

        if possible_var_names:
            return possible_var_names[-1]

        return None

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

    @staticmethod
    def _union(bins):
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

    @staticmethod
    def _notice(chbin, notc=None):
        """Return per-channel ``True``/``False`` flags for inclusion in the fit.

        Args:
            chbin: ``(nchan, 2)`` channel energy bin edges.
            notc: Noticing windows, either a single ``[low, high]`` pair or
                a list of such pairs; ``None`` means notice everything.

        Returns:
            A list of booleans aligned with ``chbin`` rows.
        """

        notc = [[np.min(chbin), np.max(chbin)]] if notc is None else DataUnit._parse_notc(notc)

        flag = [False] * len(chbin)
        for _, (low, upp) in enumerate(notc):
            flag_i = list(map(lambda lo, up: low <= lo and upp >= up, chbin[:, 0], chbin[:, 1]))
            flag = [pre or now for pre, now in zip(flag, flag_i, strict=False)]

        return flag

    @staticmethod
    def _get_grouping_slice(qualifying, noticing, grouping):
        """Get the slice of the grouping array that are qualifying and noticing.

        Args:
            qualifying: Per-channel qualifying flags.
            noticing: Per-channel noticing flags.
            grouping: Per-channel grouping flags.

        Returns:
            A numpy array of ``[start, stop]`` pair of the grouping array that are qualifying and noticing.
        """

        valid = np.array(qualifying) & np.array(noticing)
        slice = []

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
                slice.append([start, stop])

            i = stop

        return np.array(slice, dtype=int).reshape(-1, 2)

    @staticmethod
    def _get_rebining_slice(qualifying, noticing, rebining):
        """Get the slice of the rebining array that are qualifying and noticing.

        Args:
            qualifying: Per-channel qualifying flags.
            noticing: Per-channel noticing flags.
            rebining: Per-channel rebining flags.

        Returns:
            A numpy array of ``[start, stop]`` pair of the rebining array that are qualifying and noticing.
        """

        return DataUnit._get_grouping_slice(qualifying, noticing, rebining)

    @staticmethod
    def _group_errors(errors, slices):
        """Propagate per-channel errors in quadrature across grouped channel slices."""

        err_cumsum = np.r_[0, np.cumsum(errors**2)]
        starts, stops = slices.T

        return np.sqrt(err_cumsum[stops] - err_cumsum[starts])

    @staticmethod
    def _group_chbin(chbin, slices):
        """Combine channel bin edges across grouped channel slices."""

        ch_left = chbin[slices[:, 0], 0]
        ch_right = chbin[slices[:, 1] - 1, 1]

        return np.column_stack([ch_left, ch_right])
