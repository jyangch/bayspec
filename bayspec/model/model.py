"""Spectral model base classes and the composition algebra.

``Model`` defines the functional contract (``func(E, T, O)``), parameter
and config dictionaries, convolution with detector responses, and
posterior-aware evaluators. ``Additive``/``Multiplicative``/
``Mathematic`` are thin base classes that fix the ``type`` tag, and
``CompositeModel`` implements the arithmetic (``+``, ``-``, ``*``, ``/``) plus the
convolution call operator (``conv(add)`` etc.) used to build
multi-component expressions.
"""

from collections import OrderedDict
import os
import warnings

import numpy as np

from ..util.info import Info
from ..util.param import Cfg, Par
from ..util.prior import unif
from ..util.tools import (
    SuperDict,
    cached_property,
    json_dump,
    parse_time,
    time_quad,
    trapz_1d,
    trapz_2d,
)


class Model:
    """Base class for a spectral model component.

    Subclasses override :meth:`func` with the model's analytical form and
    populate ``config`` (``Cfg`` entries -- frozen values like redshift)
    and ``params`` (``Par`` entries -- fittable quantities). The ``type``
    tag -- ``'add'``, ``'mul'``, ``'conv'`` or ``'math'`` -- drives which
    derived spectra (``phtspec``, ``flxspec``, ``ergspec``, ``nouspec``)
    are available and how composition is type-checked.

    Attributes:
        expr: Short expression used in tables and composite names.
        type: One of ``'add'``, ``'mul'``, ``'conv'``, ``'math'``.
        comment: Free-form description.
        config: ``OrderedDict`` of configuration ``Cfg`` entries.
        params: ``OrderedDict`` of fit ``Par`` entries.
    """

    _allowed_types = ('add', 'mul', 'conv', 'math')

    def __init__(self):
        """Initialise the default dummy component.

        Real subclasses override this to set ``expr``/``type``/``comment``
        and populate ``config``/``params`` with their own entries.
        """

        self.expr = 'model'
        self.type = 'add'
        self.comment = 'model base class'

        self.config = OrderedDict()
        self.config['cfg'] = Cfg(0)

        self.params = OrderedDict()
        self.params['par'] = Par(1, unif(0, 2))

    def func(self, E, T=None, O=None):  # noqa: E741
        """Evaluate the model at energies ``E`` and optional time ``T``.

        Additive models return a photon flux density in
        photons/cm²/s/keV; multiplicative and mathematical models return
        a dimensionless factor. ``O`` is a nested model argument used by
        convolution operators.

        Args:
            E: Scalar or array of energies in keV.
            T: Optional time or time array.
            O: Optional nested model passed down by a convolution.

        Returns:
            The model value at the given sampling; subclass-specific.
        """

        pass

    @property
    def mdicts(self):
        """Mapping from ``expr`` to component model; overridden by composites."""

        return OrderedDict([(self.expr, self)])

    @property
    def fdicts(self):
        """Mapping from ``expr`` to each component's ``func`` callable."""

        return OrderedDict([(ex, mo.func) for ex, mo in self.mdicts.items()])

    @property
    def cdicts(self):
        """Mapping from ``expr`` to each component's ``config`` dict."""

        return OrderedDict([(ex, mo.config) for ex, mo in self.mdicts.items()])

    @property
    def pdicts(self):
        """Mapping from ``expr`` to each component's ``params`` dict."""

        return OrderedDict([(ex, mo.params) for ex, mo in self.mdicts.items()])

    @property
    def cfg(self):
        """Flat :class:`SuperDict` of every config parameter across components."""

        cid = 0
        cfg = SuperDict()

        for config in self.cdicts.values():
            for cg in config.values():
                cid += 1
                cfg[str(cid)] = cg

        return cfg

    @property
    def par(self):
        """Flat :class:`SuperDict` of every fit parameter across components."""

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

        return tuple([pr.value for pr in self.par.values()])

    @property
    def all_config(self):
        """List of per-config rows with component, label, and value."""

        cid = 0
        all_config = list()

        for expr, config in self.cdicts.items():
            for cl, cg in config.items():
                cid += 1

                all_config.append(
                    {'cfg#': str(cid), 'Component': expr, 'Parameter': cl, 'Value': cg.val}
                )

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
        """Tabular :class:`Info` view of parameters with frozen ones tagged."""

        all_params = self.all_params.copy()

        for par in all_params:
            if par['Frozen']:
                par['Prior'] = 'frozen'

        all_params = Info.list_dict_to_dict(all_params)

        del all_params['Posterior']
        del all_params['Frozen']

        return Info.from_dict(all_params)

    def save(self, savepath):
        """Dump the config and parameter tables under ``savepath``.

        Args:
            savepath: Directory path. Created if missing.
        """

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        json_dump(self.cfg_info.data_list_dict, savepath + '/model_cfg.json')
        json_dump(self.par_info.data_list_dict, savepath + '/model_par.json')

    @property
    def fit_to(self):
        """Return the ``Data`` this model is bound to, or raise if unset.

        Raises:
            AttributeError: If no data has been assigned.
        """

        try:
            return self._fit_to
        except AttributeError:
            raise AttributeError('no data fit to') from None

    @fit_to.setter
    def fit_to(self, new_data):
        """Bind a ``Data`` to this model and keep the back-reference in sync.

        Raises:
            ValueError: If ``new_data`` is not a ``Data``.
        """

        from ..data.data import Data

        self._fit_to = new_data

        if not isinstance(self._fit_to, Data):
            raise ValueError('fit_to argument should be Data type!')

        try:
            _ = self._fit_to.fit_with
        except AttributeError:
            self._fit_to.fit_with = self
        else:
            if self._fit_to.fit_with != self:
                self._fit_to.fit_with = self

    def _valid_time_interval(self, t1, t2):
        """Return whether the entire time interval ``[t1, t2]`` lies in domain."""

        return True

    def integ(self, egrid, tgrid, negrid, tweights=None):
        """Integrate the model over energy bins and optional time-quadrature nodes.

        Args:
            egrid: Flattened energy grid, shaped ``(nebin * ntnode * negrid,)``.
            tgrid: Matching flattened time grid.
            negrid: Energy sub-grid size per bin.
            tweights: Optional 1D normalized time-averaging weights.

        Returns:
            Integrated (and time-averaged when ``tweights`` has > 1 node)
            photon flux per bin.

        Raises:
            TypeError: If the model type is not ``'add'``.
        """

        if self.type != 'add':
            msg = f'integ is invalid for {self.type} type model'
            raise TypeError(msg)

        fgrid = np.asarray(self.func(egrid, tgrid), dtype=float)
        phtflux = trapz_2d(fgrid.reshape(-1, negrid), egrid.reshape(-1, negrid))
        if tweights is not None and len(tweights) > 1:
            phtflux = np.sum(phtflux.reshape(-1, len(tweights)) * tweights, axis=1)

        return phtflux

    def _integ_units(self, units):

        if type(self).integ is not Model.integ:
            return [
                self.integ(unit.egrid, unit.tgrid, unit.negrid)
                if len(unit.tweights) == 1
                else self.integ(unit.egrid, unit.tgrid, unit.negrid, unit.tweights)
                for unit in units
            ]

        egrid = np.concatenate([unit.egrid for unit in units])
        tgrid = np.concatenate([unit.tgrid for unit in units])
        fgrid = np.asarray(self.func(egrid, tgrid), dtype=float)

        phtflux = []
        start = 0
        for unit in units:
            ntnode = len(unit.tweights)
            stop = start + unit.nebin * ntnode * unit.negrid
            pf = trapz_2d(
                fgrid[start:stop].reshape(-1, unit.negrid),
                egrid[start:stop].reshape(-1, unit.negrid),
            )
            if ntnode > 1:
                pf = np.sum(pf.reshape(unit.nebin, ntnode) * unit.tweights, axis=1)
            phtflux.append(pf)
            start = stop

        return phtflux

    def _integ_data(self, data):
        """Integrate the model over every unit of a ``Data`` container."""

        if self.type != 'add':
            msg = f'integ is invalid for {self.type} type model'
            raise TypeError(msg)

        grid = data._integ_grid
        if grid is None:
            return []

        egrid, tgrid, negrid, tweights, times, has_interval, uniform = grid
        if has_interval:
            invalid = [
                isinstance(time, tuple) and not self._valid_time_interval(*time) for time in times
            ]
            if any(invalid):
                units = tuple(data.data.values())
                phtflux = [np.full(unit.nebin, np.nan, dtype=float) for unit in units]
                valid_idx = [i for i, bad in enumerate(invalid) if not bad]
                if valid_idx:
                    valid_flux = self._integ_units([units[i] for i in valid_idx])
                    for i, pf in zip(valid_idx, valid_flux, strict=True):
                        phtflux[i] = pf
                return phtflux

        if uniform:
            flat_phtflux = (
                self.integ(egrid, tgrid, negrid[0])
                if len(tweights[0]) == 1
                else self.integ(egrid, tgrid, negrid[0], tweights[0])
            )
            return [
                flat_phtflux[i:j] for (i, j) in zip(data.ebin_start, data.ebin_stop, strict=False)
            ]

        return self._integ_units(tuple(data.data.values()))

    def convolve_response(self, response, time=None, negrid=5, ntgrid=5):
        """Convolve the model with a single ``Response`` and return count-rate/spec.

        Args:
            response: A :class:`~bayspec.data.response.Response`.
            time: Optional scalar time or ``(t1, t2)`` interval.
            negrid: Number of energy sub-grid points per photon bin.
            ntgrid: Number of Gauss-Legendre time nodes when ``time`` is an
                interval.

        Returns:
            A ``(ctsrate, ctsspec)`` tuple.
        """

        if self.type != 'add':
            msg = f'integ is invalid for {self.type} type model'
            raise TypeError(msg)

        if not isinstance(negrid, (int, np.integer)) or isinstance(negrid, bool) or int(negrid) < 2:
            raise ValueError('<negrid> parameter should be an integer >= 2')
        negrid = int(negrid)

        parsed_time = parse_time(time)
        tnodes, tweights = time_quad(parsed_time, ntgrid)
        if isinstance(parsed_time, tuple) and not self._valid_time_interval(*parsed_time):
            nan = np.full(response.drm.shape[1], np.nan, dtype=float)
            return nan, nan.copy()

        ntnode = len(tnodes)

        ebin = response.phbin
        nebin = ebin.shape[0]
        scale = np.linspace(0.0, 1.0, negrid, dtype=float)
        egrid = ebin[:, [0]] + (ebin[:, [1]] - ebin[:, [0]]) * scale
        np.maximum(egrid, 1e-10, out=egrid)

        if ntnode == 1:
            egrid = egrid.ravel()
            tgrid = np.repeat(tnodes[0], nebin * negrid)
            phtflux = self.integ(egrid, tgrid, negrid)
        else:
            egrid = np.repeat(egrid[:, None, :], ntnode, axis=1).ravel()
            tgrid = np.tile(np.repeat(tnodes, negrid), nebin)
            phtflux = self.integ(egrid, tgrid, negrid, tweights)

        ctsrate = np.dot(phtflux, response.drm)
        ctsspec = ctsrate / response.chbin_width

        return ctsrate, ctsspec

    def convolve_dataunit(self, dataunit):
        """Convolve the model with a single ``DataUnit``.

        Args:
            dataunit: A :class:`~bayspec.data.data.DataUnit`.

        Returns:
            A ``(ctsrate, ctsspec)`` tuple.
        """

        if self.type != 'add':
            msg = f'integ is invalid for {self.type} type model'
            raise TypeError(msg)

        if isinstance(dataunit.time, tuple) and not self._valid_time_interval(*dataunit.time):
            nan = np.full(dataunit.corr_rsp_drm.shape[1], np.nan, dtype=float)
            return nan, nan.copy()

        phtflux = (
            self.integ(dataunit.egrid, dataunit.tgrid, dataunit.negrid)
            if len(dataunit.tweights) == 1
            else self.integ(dataunit.egrid, dataunit.tgrid, dataunit.negrid, dataunit.tweights)
        )
        ctsrate = np.dot(phtflux, dataunit.corr_rsp_drm)
        ctsspec = ctsrate / dataunit.rsp_chbin_width

        return ctsrate, ctsspec

    def convolve_data(self, data):
        """Convolve the model with every unit of a ``Data`` container.

        Args:
            data: A :class:`~bayspec.data.data.Data`.

        Returns:
            A ``(ctsrate_list, ctsspec_list)`` tuple, one entry per unit.
        """

        phtflux = self._integ_data(data)
        ctsrate = [np.dot(pf, drm) for (pf, drm) in zip(phtflux, data.corr_rsp_drm, strict=False)]
        ctsspec = [cr / chw for (cr, chw) in zip(ctsrate, data.rsp_chbin_width, strict=False)]

        return ctsrate, ctsspec

    def _convolve(self):

        return [
            np.dot(pf, drm)
            for (pf, drm) in zip(
                self._integ_data(self.fit_to), self.fit_to.corr_rsp_drm, strict=False
            )
        ]

    def _convolve_f64(self):

        return [
            np.dot(pf, drm).astype(np.float64)
            for (pf, drm) in zip(
                self._integ_data(self.fit_to), self.fit_to.corr_rsp_drm, strict=False
            )
        ]

    def _re_convolve(self):

        return [
            np.dot(pf, drm)
            for (pf, drm) in zip(
                self._integ_data(self.fit_to), self.fit_to.corr_rsp_re_drm, strict=False
            )
        ]

    @property
    def conv_ctsrate(self):
        """Convolved count rate per unit against the bound ``fit_to`` data."""

        return self._convolve()

    @property
    def conv_ctsrate_f64(self):
        """Same as :attr:`conv_ctsrate` but cast to ``float64`` for statistics."""

        return self._convolve_f64()

    @property
    def conv_re_ctsrate(self):
        """Convolved count rate using the re-binned detector response."""

        return self._re_convolve()

    @property
    def conv_ctsspec(self):
        """Convolved count density: :attr:`conv_ctsrate` divided by bin width."""

        return [
            cr / chw
            for (cr, chw) in zip(self.conv_ctsrate, self.fit_to.rsp_chbin_width, strict=False)
        ]

    @property
    def conv_re_ctsspec(self):
        """Convolved count density on the re-binned response."""

        return [
            cr / chw
            for (cr, chw) in zip(self.conv_re_ctsrate, self.fit_to.rsp_re_chbin_width, strict=False)
        ]

    def _spec_at_rsp(self, spec_func, data, rebin=False):
        """Evaluate ``spec_func`` at channel midpoints, time-averaged per unit."""

        if self.type != 'add':
            spec_func(np.empty(0, dtype=float), np.empty(0, dtype=float))

        chbin_mean = data.rsp_re_chbin_mean if rebin else data.rsp_chbin_mean

        specs = []
        for E, time, tnodes, tweights in zip(
            chbin_mean, data.times, data.tnodes, data.tweights, strict=False
        ):
            E = np.asarray(E, dtype=float)
            nch, ntnode = len(E), len(tnodes)
            if isinstance(time, tuple) and not self._valid_time_interval(*time):
                specs.append(np.full(nch, np.nan, dtype=float))
                continue

            if ntnode == 1:
                spec = np.asarray(spec_func(E, np.repeat(tnodes[0], nch)), dtype=float)
            else:
                egrid = np.repeat(E, ntnode)
                tgrid = np.tile(tnodes, nch)
                flat_spec = np.asarray(spec_func(egrid, tgrid), dtype=float)
                spec = np.sum(flat_spec.reshape(nch, ntnode) * tweights, axis=1)
            specs.append(spec)

        return specs

    @property
    def phtspec_at_rsp(self):
        """Photon spectrum sampled at the response channel midpoints.

        Sibling properties ``re_phtspec_at_rsp``, ``flxspec_at_rsp``,
        ``re_flxspec_at_rsp``, ``ergspec_at_rsp``, ``re_ergspec_at_rsp``
        follow the same pattern, using either the full or re-binned
        channel grid.
        """

        return self._spec_at_rsp(self.phtspec, self.fit_to)

    @property
    def re_phtspec_at_rsp(self):

        return self._spec_at_rsp(self.phtspec, self.fit_to, rebin=True)

    @property
    def flxspec_at_rsp(self):

        return self._spec_at_rsp(self.flxspec, self.fit_to)

    @property
    def re_flxspec_at_rsp(self):

        return self._spec_at_rsp(self.flxspec, self.fit_to, rebin=True)

    @property
    def ergspec_at_rsp(self):

        return self._spec_at_rsp(self.ergspec, self.fit_to)

    @property
    def re_ergspec_at_rsp(self):

        return self._spec_at_rsp(self.ergspec, self.fit_to, rebin=True)

    @staticmethod
    def _x_to_y(y, x):
        """Divide a spectrum by model counts, leaving zero-count bins undefined."""

        y = np.asarray(y, dtype=float)
        x = np.asarray(x, dtype=float)

        return np.divide(
            y,
            x,
            out=np.full_like(y, np.nan),
            where=x != 0,
        )

    @property
    def cts_to_pht(self):
        """Per-bin conversion factor from convolved counts to photon density.

        ``re_cts_to_pht``, ``cts_to_flx``, ``re_cts_to_flx``, ``cts_to_erg``
        and ``re_cts_to_erg`` follow the same pattern for the photon/flux/
        energy spectra on the full or re-binned grids.
        """

        return [
            self._x_to_y(pht, cts)
            for (cts, pht) in zip(self.conv_ctsspec, self.phtspec_at_rsp, strict=False)
        ]

    @property
    def re_cts_to_pht(self):

        return [
            self._x_to_y(pht, cts)
            for (cts, pht) in zip(self.conv_re_ctsspec, self.re_phtspec_at_rsp, strict=False)
        ]

    @property
    def cts_to_flx(self):

        return [
            self._x_to_y(flx, cts)
            for (cts, flx) in zip(self.conv_ctsspec, self.flxspec_at_rsp, strict=False)
        ]

    @property
    def re_cts_to_flx(self):

        return [
            self._x_to_y(flx, cts)
            for (cts, flx) in zip(self.conv_re_ctsspec, self.re_flxspec_at_rsp, strict=False)
        ]

    @property
    def cts_to_erg(self):

        return [
            self._x_to_y(erg, cts)
            for (cts, erg) in zip(self.conv_ctsspec, self.ergspec_at_rsp, strict=False)
        ]

    @property
    def re_cts_to_erg(self):

        return [
            self._x_to_y(erg, cts)
            for (cts, erg) in zip(self.conv_re_ctsspec, self.re_ergspec_at_rsp, strict=False)
        ]

    @property
    def rate_to_flux(self):
        """Per-unit ratio of integrated energy flux to observed net count rate."""

        ctsrate = [np.sum(cr) for cr in self.fit_to.net_ctsrate]
        ergflux = [
            np.sum([self.ergflux(emin, emax, 1000, time, ntgrid) for emin, emax in notc])
            for notc, time, ntgrid in zip(
                self.fit_to.notcs, self.fit_to.times, self.fit_to.ntgrid, strict=False
            )
        ]

        return [flux / rate for (flux, rate) in zip(ergflux, ctsrate, strict=False)]

    @property
    def conv_rate_to_flux(self):
        """Like :attr:`rate_to_flux` but using the convolved-model count rate."""

        ctsrate = [np.sum(cr) for cr in self.conv_ctsrate]
        ergflux = [
            np.sum([self.ergflux(emin, emax, 1000, time, ntgrid) for emin, emax in notc])
            for notc, time, ntgrid in zip(
                self.fit_to.notcs, self.fit_to.times, self.fit_to.ntgrid, strict=False
            )
        ]

        return [flux / rate for (flux, rate) in zip(ergflux, ctsrate, strict=False)]

    def rate_to_fluxdensity(self, E=1, T=None, unit='Fv'):
        """Per-unit conversion from net count rate to flux density at ``(E, T)``.

        Args:
            E: Energy at which the flux density is evaluated.
            T: Optional time.
            unit: ``'NE'`` (photon flux density), ``'Fv'`` (energy flux
                density), or ``'Jy'``.

        Returns:
            A list of per-unit conversion factors.

        Raises:
            ValueError: If ``unit`` is not recognized.
        """

        ctsrate = [np.sum(cr) for cr in self.fit_to.net_ctsrate]
        if unit == 'NE':  # photons cm-2 s-1 keV-1
            fluxdensity = self.phtspec(E, T)
        elif unit == 'Fv':  # erg cm-2 s-1 keV-1
            fluxdensity = self.flxspec(E, T)
        elif unit == 'Jy':  # Jansky
            fluxdensity = self.flxspec(E, T) * 1e6 / 2.416
        else:
            raise ValueError(f'unsupported value of unit: {unit}')

        return [fluxdensity / rate for rate in ctsrate]

    def conv_rate_to_fluxdensity(self, E=1, T=None, unit='Fv'):
        """Like :meth:`rate_to_fluxdensity` but using convolved count rates."""

        ctsrate = [np.sum(cr) for cr in self.conv_ctsrate]
        if unit == 'NE':  # photons cm-2 s-1 keV-1
            fluxdensity = self.phtspec(E, T)
        elif unit == 'Fv':  # erg cm-2 s-1 keV-1
            fluxdensity = self.flxspec(E, T)
        elif unit == 'Jy':  # Jansky
            fluxdensity = self.flxspec(E, T) * 1e6 / 2.416
        else:
            raise ValueError(f'unsupported value of unit: {unit}')

        return [fluxdensity / rate for rate in ctsrate]

    def phtspec(self, E, T=None):
        """Photon flux density :math:`N(E)` in photons/cm²/s/keV.

        Raises:
            TypeError: If the model type is not ``'add'``.
        """

        if self.type not in ['add']:
            msg = f'phtspec is invalid for {self.type} type model'
            raise TypeError(msg)
        else:
            return self.func(E, T)

    def nouspec(self, E, T=None):
        """Dimensionless factor applied by multiplicative/mathematical models.

        Raises:
            TypeError: If the model type is not ``'mul'`` or ``'math'``.
        """

        if self.type not in ['mul', 'math']:
            msg = f'nouspec is invalid for {self.type} type model'
            raise TypeError(msg)
        else:
            return self.func(E, T)

    def flxspec(self, E, T=None):
        r"""Energy flux density :math:`F_\nu = E \, N(E)` in erg/cm²/s/keV.

        Raises:
            TypeError: If the model type is not ``'add'``.
        """

        if self.type not in ['add']:
            msg = f'flxspec is invalid for {self.type} type model'
            raise TypeError(msg)
        else:
            return 1.60218e-9 * E * self.phtspec(E, T)

    def ergspec(self, E, T=None):
        r"""Energy spectrum :math:`\nu F_\nu = E^2 \, N(E)` in erg/cm²/s.

        Raises:
            TypeError: If the model type is not ``'add'``.
        """

        if self.type not in ['add']:
            msg = f'ergspec is invalid for {self.type} type model'
            raise TypeError(msg)
        else:
            return 1.60218e-9 * E * E * self.phtspec(E, T)

    def _flux(self, spec_func, emin, emax, negrid, time=None, ntgrid=5):

        parsed_time = parse_time(time)
        tnodes, tweights = time_quad(parsed_time, ntgrid)
        if isinstance(parsed_time, tuple) and not self._valid_time_interval(*parsed_time):
            return np.nan

        ntnode = len(tnodes)
        egrid = np.logspace(np.log10(emin), np.log10(emax), negrid)

        if ntnode == 1:
            tgrid = np.repeat(tnodes[0], negrid)
            return trapz_1d(spec_func(egrid, tgrid), egrid)

        egrid = np.tile(egrid, ntnode)
        tgrid = np.repeat(tnodes, negrid)
        fgrid = np.asarray(spec_func(egrid, tgrid), dtype=float)
        flux = trapz_2d(fgrid.reshape(-1, negrid), egrid.reshape(-1, negrid))

        return float(np.sum(flux * tweights))

    def phtflux(self, emin, emax, negrid, time=None, ntgrid=5):
        """Integrated photon flux over ``[emin, emax]`` in photons/cm²/s.

        Args:
            emin: Lower energy bound in keV.
            emax: Upper energy bound in keV.
            negrid: Number of log-spaced energy grid points.
            time: Optional scalar time or ``(t1, t2)`` interval.
            ntgrid: Number of Gauss-Legendre time nodes when ``time`` is an
                interval.

        Raises:
            TypeError: If the model type is not ``'add'``.
        """

        if self.type not in ['add']:
            msg = f'phtflux is invalid for {self.type} type model'
            raise TypeError(msg)

        return self._flux(self.phtspec, emin, emax, negrid, time, ntgrid)

    def ergflux(self, emin, emax, negrid, time=None, ntgrid=5):
        """Integrated energy flux over ``[emin, emax]`` in erg/cm²/s.

        Raises:
            TypeError: If the model type is not ``'add'``.
        """

        if self.type not in ['add']:
            msg = f'ergflux is invalid for {self.type} type model'
            raise TypeError(msg)

        return self._flux(self.flxspec, emin, emax, negrid, time, ntgrid)

    def at_par(self, theta):
        """Write every free parameter value from the 1-indexed sequence ``theta``."""

        for i, thi in enumerate(theta):
            self.par[i + 1].val = thi

    @property
    def par_mean(self):
        """Per-parameter posterior mean (or frozen value when applicable)."""

        return [par.val if par.frozen else par.post.mean for par in self.par.values()]

    @property
    def par_median(self):
        """Per-parameter posterior median (or frozen value)."""

        return [par.val if par.frozen else par.post.median for par in self.par.values()]

    @property
    def par_best(self):
        """Per-parameter posterior best-fit sample (or frozen value)."""

        return [par.val if par.frozen else par.post.best for par in self.par.values()]

    @property
    def par_best_ci(self):
        """Per-parameter best-fit confidence bounds (or frozen value)."""

        return [par.val if par.frozen else par.post.best_ci for par in self.par.values()]

    @property
    def par_truth(self):
        """Per-parameter truth value (or frozen value); may contain ``None``."""

        return [par.val if par.frozen else par.post.truth for par in self.par.values()]

    def _eval_at_par(self, theta, func):
        """Evaluate ``func()`` at ``theta`` and restore current ``par`` values."""

        par_now = [par.val for par in self.par.values()]
        try:
            self.at_par(theta)
            return func()
        finally:
            self.at_par(par_now)

    def _eval_at_truth(self, func):
        """Evaluate ``func()`` at :attr:`par_truth` and restore ``par``."""

        theta = self.par_truth
        if None in theta:
            raise ValueError('no truth value for some parameters')

        return self._eval_at_par(theta, func)

    def _phtflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        emin1, emax1 = erange1
        emin2, emax2 = erange2

        return self.phtflux(emin1, emax1, negrid, time, ntgrid) / self.phtflux(
            emin2, emax2, negrid, time, ntgrid
        )

    def _ergflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        emin1, emax1 = erange1
        emin2, emax2 = erange2

        return self.ergflux(emin1, emax1, negrid, time, ntgrid) / self.ergflux(
            emin2, emax2, negrid, time, ntgrid
        )

    def mean_phtspec(self, E, T=None):
        """Photon spectrum evaluated at the posterior mean parameter vector.

        The family ``{mean,median,best,best_ci,truth}_{pht,nou,flx,erg}spec``,
        ``_{pht,erg}flux``, and ``_{pht,erg}flux_ratio`` all follow the
        same pattern: temporarily evaluate at the named posterior summary,
        restore current ``par`` values, and return the spectrum, integrated
        flux, or flux ratio. ``truth_*`` variants raise ``ValueError`` when
        any parameter lacks a truth value.
        """

        return self._eval_at_par(self.par_mean, lambda: self.phtspec(E, T))

    def median_phtspec(self, E, T=None):

        return self._eval_at_par(self.par_median, lambda: self.phtspec(E, T))

    def best_phtspec(self, E, T=None):

        return self._eval_at_par(self.par_best, lambda: self.phtspec(E, T))

    def best_ci_phtspec(self, E, T=None):

        return self._eval_at_par(self.par_best_ci, lambda: self.phtspec(E, T))

    def truth_phtspec(self, E, T=None):

        return self._eval_at_truth(lambda: self.phtspec(E, T))

    def mean_nouspec(self, E, T=None):

        return self._eval_at_par(self.par_mean, lambda: self.nouspec(E, T))

    def median_nouspec(self, E, T=None):

        return self._eval_at_par(self.par_median, lambda: self.nouspec(E, T))

    def best_nouspec(self, E, T=None):

        return self._eval_at_par(self.par_best, lambda: self.nouspec(E, T))

    def best_ci_nouspec(self, E, T=None):

        return self._eval_at_par(self.par_best_ci, lambda: self.nouspec(E, T))

    def truth_nouspec(self, E, T=None):

        return self._eval_at_truth(lambda: self.nouspec(E, T))

    def mean_flxspec(self, E, T=None):

        return self._eval_at_par(self.par_mean, lambda: self.flxspec(E, T))

    def median_flxspec(self, E, T=None):

        return self._eval_at_par(self.par_median, lambda: self.flxspec(E, T))

    def best_flxspec(self, E, T=None):

        return self._eval_at_par(self.par_best, lambda: self.flxspec(E, T))

    def best_ci_flxspec(self, E, T=None):

        return self._eval_at_par(self.par_best_ci, lambda: self.flxspec(E, T))

    def truth_flxspec(self, E, T=None):

        return self._eval_at_truth(lambda: self.flxspec(E, T))

    def mean_ergspec(self, E, T=None):

        return self._eval_at_par(self.par_mean, lambda: self.ergspec(E, T))

    def median_ergspec(self, E, T=None):

        return self._eval_at_par(self.par_median, lambda: self.ergspec(E, T))

    def best_ergspec(self, E, T=None):

        return self._eval_at_par(self.par_best, lambda: self.ergspec(E, T))

    def best_ci_ergspec(self, E, T=None):

        return self._eval_at_par(self.par_best_ci, lambda: self.ergspec(E, T))

    def truth_ergspec(self, E, T=None):

        return self._eval_at_truth(lambda: self.ergspec(E, T))

    def mean_phtflux(self, emin, emax, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_mean, lambda: self.phtflux(emin, emax, negrid, time, ntgrid)
        )

    def median_phtflux(self, emin, emax, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_median, lambda: self.phtflux(emin, emax, negrid, time, ntgrid)
        )

    def best_phtflux(self, emin, emax, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_best, lambda: self.phtflux(emin, emax, negrid, time, ntgrid)
        )

    def best_ci_phtflux(self, emin, emax, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_best_ci, lambda: self.phtflux(emin, emax, negrid, time, ntgrid)
        )

    def truth_phtflux(self, emin, emax, negrid, time=None, ntgrid=5):

        return self._eval_at_truth(lambda: self.phtflux(emin, emax, negrid, time, ntgrid))

    def mean_ergflux(self, emin, emax, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_mean, lambda: self.ergflux(emin, emax, negrid, time, ntgrid)
        )

    def median_ergflux(self, emin, emax, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_median, lambda: self.ergflux(emin, emax, negrid, time, ntgrid)
        )

    def best_ergflux(self, emin, emax, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_best, lambda: self.ergflux(emin, emax, negrid, time, ntgrid)
        )

    def best_ci_ergflux(self, emin, emax, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_best_ci, lambda: self.ergflux(emin, emax, negrid, time, ntgrid)
        )

    def truth_ergflux(self, emin, emax, negrid, time=None, ntgrid=5):

        return self._eval_at_truth(lambda: self.ergflux(emin, emax, negrid, time, ntgrid))

    def mean_phtflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_mean, lambda: self._phtflux_ratio(erange1, erange2, negrid, time, ntgrid)
        )

    def median_phtflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_median, lambda: self._phtflux_ratio(erange1, erange2, negrid, time, ntgrid)
        )

    def best_phtflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_best, lambda: self._phtflux_ratio(erange1, erange2, negrid, time, ntgrid)
        )

    def best_ci_phtflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_best_ci, lambda: self._phtflux_ratio(erange1, erange2, negrid, time, ntgrid)
        )

    def truth_phtflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_truth(
            lambda: self._phtflux_ratio(erange1, erange2, negrid, time, ntgrid)
        )

    def mean_ergflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_mean, lambda: self._ergflux_ratio(erange1, erange2, negrid, time, ntgrid)
        )

    def median_ergflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_median, lambda: self._ergflux_ratio(erange1, erange2, negrid, time, ntgrid)
        )

    def best_ergflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_best, lambda: self._ergflux_ratio(erange1, erange2, negrid, time, ntgrid)
        )

    def best_ci_ergflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_best_ci, lambda: self._ergflux_ratio(erange1, erange2, negrid, time, ntgrid)
        )

    def truth_ergflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_truth(
            lambda: self._ergflux_ratio(erange1, erange2, negrid, time, ntgrid)
        )

    @property
    def posterior_nsample(self):
        """Number of posterior draws; equals ``1`` when every parameter is frozen."""

        nsample = max([1 if par.frozen else par.post.nsample for par in self.par.values()])

        return nsample

    @property
    def posterior_sample(self):
        """``(nsample, npar)`` matrix of posterior draws.

        Frozen parameters are filled with their fixed value so the matrix
        is rectangular.
        """

        sample = np.vstack(
            [
                np.full(self.posterior_nsample, par.val) if par.frozen else par.post.sample.copy()
                for par in self.par.values()
            ]
        ).T

        return sample

    def sample_statistic(self, sample):
        """Summarize a draw matrix with mean, median, and 1/2/3-sigma intervals.

        Args:
            sample: ``(nsample, ...)`` array of draws.

        Returns:
            Dict with keys ``mean``, ``median``, ``Isigma``, ``IIsigma``,
            ``IIIsigma``.
        """

        mean = np.mean(sample, axis=0)
        median = np.median(sample, axis=0)

        q = 68.27 / 100
        Isigma = np.quantile(sample, [0.5 - q / 2, 0.5 + q / 2], axis=0)

        q = 95.45 / 100
        IIsigma = np.quantile(sample, [0.5 - q / 2, 0.5 + q / 2], axis=0)

        q = 99.73 / 100
        IIIsigma = np.quantile(sample, [0.5 - q / 2, 0.5 + q / 2], axis=0)

        q = 90 / 100
        ninety_percent = np.quantile(sample, [0.5 - q / 2, 0.5 + q / 2], axis=0)

        return dict(
            [
                ('mean', mean),
                ('median', median),
                ('Isigma', Isigma),
                ('IIsigma', IIsigma),
                ('IIIsigma', IIIsigma),
                ('90%', ninety_percent),
            ]
        )

    @property
    def par_sample(self):
        """Summary statistics of the posterior parameter matrix."""

        return self.sample_statistic(self.posterior_sample)

    def _eval_posterior_sample(self, func, shape):
        """Evaluate ``func()`` across every posterior sample and restore ``par``."""

        samples = self.posterior_sample
        par_now = [par.val for par in self.par.values()]
        out = np.zeros(shape, dtype=float)
        try:
            for i in range(samples.shape[0]):
                self.at_par(samples[i])
                out[i] = func()
        finally:
            self.at_par(par_now)

        return self.sample_statistic(out)

    def phtspec_sample(self, E, T=None):
        """Return posterior summaries of the photon spectrum at ``(E, T)``.

        Sibling methods ``nouspec_sample``, ``flxspec_sample``,
        ``ergspec_sample``, ``phtflux_sample``, ``ergflux_sample``,
        ``phtflux_ratio_sample``, and ``ergflux_ratio_sample`` follow the
        same pattern on their respective quantities.
        """

        scalar = np.asarray(E).ndim == 0
        shape = self.posterior_nsample if scalar else [self.posterior_nsample, len(E)]

        return self._eval_posterior_sample(lambda: self.phtspec(E, T), shape)

    def nouspec_sample(self, E, T=None):

        scalar = np.asarray(E).ndim == 0
        shape = self.posterior_nsample if scalar else [self.posterior_nsample, len(E)]

        return self._eval_posterior_sample(lambda: self.nouspec(E, T), shape)

    def flxspec_sample(self, E, T=None):

        scalar = np.asarray(E).ndim == 0
        shape = self.posterior_nsample if scalar else [self.posterior_nsample, len(E)]

        return self._eval_posterior_sample(lambda: self.flxspec(E, T), shape)

    def ergspec_sample(self, E, T=None):

        scalar = np.asarray(E).ndim == 0
        shape = self.posterior_nsample if scalar else [self.posterior_nsample, len(E)]

        return self._eval_posterior_sample(lambda: self.ergspec(E, T), shape)

    def phtflux_sample(self, emin, emax, negrid, time=None, ntgrid=5):

        return self._eval_posterior_sample(
            lambda: self.phtflux(emin, emax, negrid, time, ntgrid), self.posterior_nsample
        )

    def ergflux_sample(self, emin, emax, negrid, time=None, ntgrid=5):

        return self._eval_posterior_sample(
            lambda: self.ergflux(emin, emax, negrid, time, ntgrid), self.posterior_nsample
        )

    def phtflux_ratio_sample(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_posterior_sample(
            lambda: self._phtflux_ratio(erange1, erange2, negrid, time, ntgrid),
            self.posterior_nsample,
        )

    def ergflux_ratio_sample(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_posterior_sample(
            lambda: self._ergflux_ratio(erange1, erange2, negrid, time, ntgrid),
            self.posterior_nsample,
        )

    def __add__(self, other):
        """Build a composite that sums this component with ``other``."""

        return CompositeModel(self, '+', other)

    def __radd__(self, other):
        """Right-side variant of :meth:`__add__`."""

        return self.__add__(other)

    def __sub__(self, other):
        """Build a composite that subtracts ``other`` from this component."""

        return CompositeModel(self, '-', other)

    def __rsub__(self, other):
        """Right-side variant of :meth:`__sub__`."""

        return CompositeModel(other, '-', self)

    def __mul__(self, other):
        """Build a composite that multiplies this component by ``other``."""

        return CompositeModel(self, '*', other)

    def __rmul__(self, other):
        """Right-side variant of :meth:`__mul__`."""

        return self.__mul__(other)

    def __truediv__(self, other):
        """Build a composite that divides this component by ``other``."""

        return CompositeModel(self, '/', other)

    def __rtruediv__(self, other):
        """Right-side variant of :meth:`__truediv__`."""

        return CompositeModel(other, '/', self)

    def __call__(self, other=None):
        """Build a convolution composite: ``self(other)`` passes ``other`` as ``O``."""

        return CompositeModel(self, '()', other)

    def __str__(self):

        return (
            f'*** Model ***\n'
            f'{self.expr} [{self.type}]\n'
            f'{self.comment}\n'
            f'*** Model Configurations ***\n'
            f'{self.cfg_info.text_table}\n'
            f'*** Model Parameters ***\n'
            f'{self.par_info.text_table}'
        )

    def __repr__(self):

        return self.__str__()

    def _repr_html_(self):

        return (
            f'{self.cfg_info.html_style}'
            f'<details open>'
            f'<summary style="margin-bottom: 10px;"><b>Model</b></summary>'
            f'<p><b>{self.expr} [{self.type}]</b></p>'
            f'<p style="white-space: pre-wrap;">{self.comment}</p>'
            f'<details open style="margin-top: 10px;">'
            f'<summary style="margin-bottom: 10px;"><b>Model Configurations</b></summary>'
            f'{self.cfg_info.html_table}'
            f'</details>'
            f'<details open style="margin-top: 10px;">'
            f'<summary style="margin-bottom: 10px;"><b>Model Parameters</b></summary>'
            f'{self.par_info.html_table}'
            f'</details>'
            f'</details>'
        )


class Additive(Model):
    """Base for additive photon-flux components; ``type`` is locked to ``'add'``."""

    @property
    def type(self):
        """Model type tag, always ``'add'``."""

        return 'add'

    @type.setter
    def type(self, new_type):
        """No-op; the type tag is fixed by subclassing :class:`Additive`."""

        pass


class Multiplicative(Model):
    """Base for dimensionless multiplicative components; ``type`` is ``'mul'``."""

    @property
    def type(self):
        """Model type tag, always ``'mul'``."""

        return 'mul'

    @type.setter
    def type(self, new_type):
        """No-op; the type tag is fixed by subclassing :class:`Multiplicative`."""

        pass


class Mathematic(Model):
    """Base for dimensionless mathematical components; ``type`` is ``'math'``."""

    @property
    def type(self):
        """Model type tag, always ``'math'``."""

        return 'math'

    @type.setter
    def type(self, new_type):
        """No-op; the type tag is fixed by subclassing :class:`Mathematic`."""

        pass


class FrozenConst(Mathematic):
    """Frozen scalar used to wrap numeric literals in composite expressions."""

    def __init__(self, value):
        """Hold ``value`` as a single frozen parameter.

        Args:
            value: The numeric constant.
        """

        self.expr = 'const'
        self.comment = f'constant model with value {value}'

        self.config = OrderedDict()

        self.params = OrderedDict()
        self.params['$C$'] = Par(value, frozen=True)

    def func(self, E=None, T=None, O=None):  # noqa: E741
        """Return the stored constant regardless of ``E``, ``T``, ``O``."""

        C = self.params['$C$'].value

        return C


class CompositeModel(Model):
    """Binary combination of two models under ``+``/``-``/``*``/``/``/``()``.

    The composite's type is inferred from ``type_operation`` via
    :attr:`tdict`; invalid combinations raise ``ValueError``. Duplicate
    component names are made unique with a numeric suffix.
    """

    def __init__(self, m1, op, m2):
        """Wrap two operands and normalize numeric literals to ``FrozenConst``.

        Args:
            m1: Left operand -- a ``Model`` or numeric literal.
            op: One of ``'+'``, ``'-'``, ``'*'``, ``'/'``, ``'()'``.
            m2: Right operand -- a ``Model`` or numeric literal.

        Raises:
            ValueError: If either operand has an unsupported type.
        """

        self.op = op

        if isinstance(m1, Model):
            self.m1 = m1
        elif isinstance(m1, (int, float)):
            self.m1 = FrozenConst(m1)
        else:
            raise ValueError(f'unsupported model type for {op}')

        if isinstance(m2, Model):
            self.m2 = m2
        elif isinstance(m2, (int, float)):
            self.m2 = FrozenConst(m2)
        else:
            raise ValueError(f'unsupported model type for {op}')

        for ex in set(self.m1.mdicts.keys()) & set(self.m2.mdicts.keys()):
            if id(self.m1.mdicts[ex]) == id(self.m2.mdicts[ex]):
                msg = f'note that the same object ({ex}) is used multiple times!'
                warnings.warn(msg, stacklevel=2)
            else:
                msg = f'note that the objects with same name ({ex}) are used!'
                warnings.warn(msg, stacklevel=2)

                family = set(self.m1.mdicts.keys()) | set(self.m2.mdicts.keys())
                self.m2.mdicts[ex].expr = self._generate_unique_name(ex, family)

    @property
    def expr(self):
        """Parenthesized expression assembled from the two operands."""

        if self.op == '()':
            if self.m2.expr[0] == '(' and self.m2.expr[-1] == ')':
                return f'{self.m1.expr}{self.m2.expr}'
            else:
                return f'{self.m1.expr}({self.m2.expr})'
        else:
            return f'({self.m1.expr}{self.op}{self.m2.expr})'

    @property
    def type(self):
        """Derived composite type looked up in :attr:`tdict`.

        Raises:
            ValueError: If the operand-type pair is not an allowed combination.
            AssertionError: If either operand has an unknown type tag.
        """

        assert self.m1.type in self._allowed_types, f'unsupported model.type: {self.m1.type}'
        assert self.m2.type in self._allowed_types, f'unsupported model.type: {self.m2.type}'

        if self.op == '()':
            type_op = f'{self.m1.type}({self.m2.type})'
        else:
            type_op = f'{self.m1.type}{self.op}{self.m2.type}'

        if not self.tdict[type_op]:
            msg = f'unsupported model.type {(self.m1.type, self.m2.type)} for {self.op}'
            raise ValueError(msg)
        else:
            return self.tdict[type_op]

    @property
    def comment(self):
        """Concatenated per-component comments, one line per component."""

        return '\n'.join([f'{expr}: {mo.comment}' for expr, mo in self.mdicts.items()])

    def func(self, E, T=None, O=None):  # noqa: E741
        """Evaluate the composite by dispatching on :attr:`op`.

        For ``'()'``, ``m1`` is called with ``O=m2`` so convolution-style
        operators receive the nested model.

        Raises:
            ValueError: If ``op`` is not recognized.
        """

        if self.op == '+':
            return self.m1.func(E, T, O) + self.m2.func(E, T, O)
        elif self.op == '-':
            return self.m1.func(E, T, O) - self.m2.func(E, T, O)
        elif self.op == '*':
            return self.m1.func(E, T, O) * self.m2.func(E, T, O)
        elif self.op == '/':
            return self.m1.func(E, T, O) / self.m2.func(E, T, O)
        elif self.op == '()':
            return self.m1.func(E, T, self.m2)
        else:
            raise ValueError(f'Unknown operation: {self.op}')

    def _valid_time_interval(self, t1, t2):

        return self.m1._valid_time_interval(t1, t2) and self.m2._valid_time_interval(t1, t2)

    @property
    def mdicts(self):
        """Merged component mapping from both operands."""

        return OrderedDict({**self.m1.mdicts, **self.m2.mdicts})

    @staticmethod
    def _generate_unique_name(name, family, number=2):
        """Return ``name`` suffixed with the first integer that is not in ``family``."""

        while True:
            new_name = f'{name}_{number}'
            if new_name in family:
                continue
            else:
                break
        return new_name

    def type_operation(self):
        """Return the resulting type for the current ``(m1, op, m2)`` triple.

        Raises:
            ValueError: If the operand-type pair is not a legal combination.
            AssertionError: If either operand has an unknown type tag.
        """

        assert self.m1.type in self._allowed_types, f'unsupported model.type: {self.m1.type}'
        assert self.m2.type in self._allowed_types, f'unsupported model.type: {self.m2.type}'

        types = (self.m1.type, self.m2.type)
        msg = f'unsupported model.type {types} for {self.op}'

        if self.op == '()':
            assert self.m1.type == 'conv', msg
            return self.m2.type
        elif self.op == '+' or self.op == '-':
            if set(types) < set(('add', 'math')):
                if 'add' in types:
                    return 'add'
                else:
                    return 'math'
            elif set(types) <= set(('mul', 'math')):
                if 'mul' in types:
                    return 'mul'
                else:
                    return 'math'
            else:
                raise ValueError(msg)
        elif self.op == '*':
            assert 'mul' in types or 'math' in types, msg
            if 'conv' in types:
                raise ValueError(msg)
            elif 'add' in types:
                return 'add'
            elif 'mul' in types:
                return 'mul'
            else:
                return 'math'
        elif self.op == '/':
            assert self.m2.type in ('mul', 'math'), msg
            if 'conv' in types:
                raise ValueError(msg)
            elif 'add' in types:
                return 'add'
            elif 'mul' in types:
                return 'mul'
            else:
                return 'math'

    @cached_property()
    def tdict(self):
        """Lookup table mapping ``'<t1><op><t2>'`` strings to the composite type.

        A value of ``False`` marks an illegal combination.
        """

        return {
            'add(add)': False,
            'add(mul)': False,
            'add(conv)': False,
            'add(math)': False,
            'mul(add)': False,
            'mul(mul)': False,
            'mul(conv)': False,
            'mul(math)': False,
            'conv(add)': 'add',
            'conv(mul)': 'mul',
            'conv(conv)': 'conv',
            'conv(math)': 'math',
            'math(add)': False,
            'math(mul)': False,
            'math(conv)': False,
            'math(math)': False,
            'add+add': 'add',
            'add+mul': False,
            'add+conv': False,
            'add+math': 'add',
            'mul+add': False,
            'mul+mul': 'mul',
            'mul+conv': False,
            'mul+math': 'mul',
            'conv+add': False,
            'conv+mul': False,
            'conv+conv': False,
            'conv+math': False,
            'math+add': 'add',
            'math+mul': 'mul',
            'math+conv': False,
            'math+math': 'math',
            'add-add': 'add',
            'add-mul': False,
            'add-conv': False,
            'add-math': 'add',
            'mul-add': False,
            'mul-mul': 'mul',
            'mul-conv': False,
            'mul-math': 'mul',
            'conv-add': False,
            'conv-mul': False,
            'conv-conv': False,
            'conv-math': False,
            'math-add': 'add',
            'math-mul': 'mul',
            'math-conv': False,
            'math-math': 'math',
            'add*add': False,
            'add*mul': 'add',
            'add*conv': False,
            'add*math': 'add',
            'mul*add': 'add',
            'mul*mul': 'mul',
            'mul*conv': False,
            'mul*math': 'mul',
            'conv*add': False,
            'conv*mul': False,
            'conv*conv': False,
            'conv*math': False,
            'math*add': 'add',
            'math*mul': 'mul',
            'math*conv': False,
            'math*math': 'math',
            'add/add': False,
            'add/mul': 'add',
            'add/conv': False,
            'add/math': 'add',
            'mul/add': False,
            'mul/mul': 'mul',
            'mul/conv': False,
            'mul/math': 'mul',
            'conv/add': False,
            'conv/mul': False,
            'conv/conv': False,
            'conv/math': False,
            'math/add': False,
            'math/mul': 'mul',
            'math/conv': False,
            'math/math': 'math',
        }
