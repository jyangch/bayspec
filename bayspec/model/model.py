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
import numbers
import os
import warnings

import numpy as np

from ..util.const import KEV_TO_ERG, KEV_TO_HZ
from ..util.info import Info
from ..util.param import Cfg, Par
from ..util.prior import unif
from ..util.tools import (
    SuperDict,
    build_energy_time_grid,
    build_time_quadrature,
    json_dump,
    parse_negrid,
    parse_ntgrid,
    parse_time,
    sample_statistic,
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

    _ALLOWED_TYPES = ('add', 'mul', 'conv', 'math')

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
        photons cm^-2 s^-1 keV^-1; multiplicative and mathematical models return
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

        return Info.from_list_dict(self.all_config)

    @property
    def par_info(self):
        """Tabular :class:`Info` view of parameters with frozen ones tagged."""

        all_params = self.all_params
        for par in all_params:
            if par.pop('Frozen'):
                par['Prior'] = 'frozen'
            del par['Posterior']

        return Info.from_list_dict(all_params)

    def save(self, savepath):
        """Dump the config and parameter tables under ``savepath``.

        Args:
            savepath: Directory path (``str`` or path-like). Created if missing.
        """

        savepath = os.fspath(savepath)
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
            TypeError: If ``new_data`` is not a ``Data``; the binding is then
                left unchanged.
        """

        from ..data.data import Data

        if not isinstance(new_data, Data):
            raise TypeError(f'fit_to should be Data, got {type(new_data).__name__}')

        self._fit_to = new_data
        if getattr(new_data, '_fit_with', None) is not self:
            new_data.fit_with = self

    def _is_in_domain(self, t1, t2):
        """Return whether the time interval ``[t1, t2]`` lies in the model's time domain."""

        return True

    def integ(self, egrid, tgrid, negrid, tweights=None):
        """Integrate the model over energy bins and optional time-quadrature nodes.

        Args:
            egrid: Flattened energy grid, shaped ``(nebin * ntnode * negrid,)``.
            tgrid: Matching flattened time grid.
            negrid: Energy sub-grid size per bin.
            tweights: 1D normalized time-averaging weights, one per time node;
                bayspec always passes them. ``None`` means a single node.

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
        """Integrate the model over each ``DataUnit`` with one batched ``func`` call.

        A subclass that overrides :meth:`integ` is honoured by calling it once
        per unit instead of the batched evaluation.
        """

        if type(self).integ is not Model.integ:
            return [
                self.integ(unit.egrid, unit.tgrid, unit.negrid, unit.tweights) for unit in units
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
            invalid = [isinstance(time, tuple) and not self._is_in_domain(*time) for time in times]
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
            flat_phtflux = self.integ(egrid, tgrid, negrid[0], tweights[0])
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

        Raises:
            TypeError: If the model type is not ``'add'``.
            ValueError: If ``negrid``, ``time`` or ``ntgrid`` is invalid.
        """

        if self.type != 'add':
            msg = f'convolve_response is invalid for {self.type} type model'
            raise TypeError(msg)

        negrid = parse_negrid(negrid)
        ntgrid = parse_ntgrid(ntgrid)

        parsed_time = parse_time(time)
        tnodes, tweights = build_time_quadrature(parsed_time, ntgrid)
        if isinstance(parsed_time, tuple) and not self._is_in_domain(*parsed_time):
            nan = np.full(response.drm.shape[1], np.nan, dtype=float)
            return nan, nan.copy()

        egrid, tgrid = build_energy_time_grid(response.phbin, negrid, tnodes)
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
            msg = f'convolve_dataunit is invalid for {self.type} type model'
            raise TypeError(msg)

        if isinstance(dataunit.time, tuple) and not self._is_in_domain(*dataunit.time):
            nan = np.full(dataunit.corr_rsp_drm.shape[1], np.nan, dtype=float)
            return nan, nan.copy()

        phtflux = self.integ(dataunit.egrid, dataunit.tgrid, dataunit.negrid, dataunit.tweights)
        ctsrate = np.dot(phtflux, dataunit.corr_rsp_drm)
        ctsspec = ctsrate / dataunit.rsp_chbin_width

        return ctsrate, ctsspec

    def _convolve(self, data=None, rebin=False):
        """Return per-unit count rates of the model folded through ``data``'s responses.

        Args:
            data: A :class:`~bayspec.data.data.Data`; defaults to :attr:`fit_to`.
            rebin: Whether to fold through the re-binned responses.

        Returns:
            List of float64 count-rate arrays, one per unit.
        """

        data = self.fit_to if data is None else data
        drms = data.corr_rsp_re_drm if rebin else data.corr_rsp_drm

        return [np.dot(pf, drm) for (pf, drm) in zip(self._integ_data(data), drms, strict=False)]

    @staticmethod
    def _calc_ctsspec(ctsrate, chbin_width):
        """Divide per-unit count rates by their channel widths."""

        return [cr / chw for (cr, chw) in zip(ctsrate, chbin_width, strict=False)]

    def convolve_data(self, data):
        """Convolve the model with every unit of a ``Data`` container.

        Args:
            data: A :class:`~bayspec.data.data.Data`.

        Returns:
            A ``(ctsrate_list, ctsspec_list)`` tuple, one entry per unit.
        """

        ctsrate = self._convolve(data)

        return ctsrate, self._calc_ctsspec(ctsrate, data.rsp_chbin_width)

    @property
    def conv_ctsrate(self):
        """Convolved count rate per unit against the bound ``fit_to`` data."""

        return self._convolve()

    @property
    def conv_ctsrate_f64(self):
        """Return :attr:`conv_ctsrate`; kept for compatibility with bayspec <= 0.4.6."""

        return self._convolve()

    @property
    def conv_re_ctsrate(self):
        """Convolved count rate using the re-binned detector response."""

        return self._convolve(rebin=True)

    @property
    def conv_ctsspec(self):
        """Convolved count density: :attr:`conv_ctsrate` divided by bin width."""

        return self._calc_ctsspec(self.conv_ctsrate, self.fit_to.rsp_chbin_width)

    @property
    def conv_re_ctsspec(self):
        """Convolved count density on the re-binned response."""

        return self._calc_ctsspec(self.conv_re_ctsrate, self.fit_to.rsp_re_chbin_width)

    def _eval_spec_at_rsp(self, spec_func, data, rebin=False):
        """Evaluate ``spec_func`` at channel midpoints, time-averaged per unit."""

        if self.type != 'add':
            raise TypeError(f'{spec_func.__name__} is invalid for {self.type} type model')

        chbin_mean = data.rsp_re_chbin_mean if rebin else data.rsp_chbin_mean

        specs = []
        for E, time, tnodes, tweights in zip(
            chbin_mean, data.times, data.tnodes, data.tweights, strict=False
        ):
            E = np.asarray(E, dtype=float)
            nch, ntnode = len(E), len(tnodes)
            if isinstance(time, tuple) and not self._is_in_domain(*time):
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

        return self._eval_spec_at_rsp(self.phtspec, self.fit_to)

    @property
    def re_phtspec_at_rsp(self):

        return self._eval_spec_at_rsp(self.phtspec, self.fit_to, rebin=True)

    @property
    def flxspec_at_rsp(self):

        return self._eval_spec_at_rsp(self.flxspec, self.fit_to)

    @property
    def re_flxspec_at_rsp(self):

        return self._eval_spec_at_rsp(self.flxspec, self.fit_to, rebin=True)

    @property
    def ergspec_at_rsp(self):

        return self._eval_spec_at_rsp(self.ergspec, self.fit_to)

    @property
    def re_ergspec_at_rsp(self):

        return self._eval_spec_at_rsp(self.ergspec, self.fit_to, rebin=True)

    @staticmethod
    def _divide_nonzero(y, x):
        """Divide a spectrum by model counts, leaving zero-count bins undefined."""

        y = np.asarray(y, dtype=float)
        x = np.asarray(x, dtype=float)

        return np.divide(
            y,
            x,
            out=np.full_like(y, np.nan),
            where=x != 0,
        )

    @staticmethod
    def _calc_spec_ratios(model_spec, conv_spec):
        """Compute per-unit elementwise ratios ``model_spec / conv_spec``."""

        return [
            Model._divide_nonzero(spec, cts)
            for (cts, spec) in zip(conv_spec, model_spec, strict=False)
        ]

    def _calc_cts_to_spec(self, data, spec_func, *, rebin=False):
        """Compute per-bin counts-to-spectrum factors against an explicit ``data``.

        Args:
            data: A :class:`~bayspec.data.data.Data`.
            spec_func: Spectrum callable, e.g. :meth:`phtspec`.
            rebin: Whether to use the re-binned channel grid and responses.

        Returns:
            List of per-unit ratios ``spec_func`` / convolved count density.
        """

        chbin_width = data.rsp_re_chbin_width if rebin else data.rsp_chbin_width
        model_spec = self._eval_spec_at_rsp(spec_func, data, rebin=rebin)
        conv_spec = self._calc_ctsspec(self._convolve(data, rebin), chbin_width)

        return self._calc_spec_ratios(model_spec, conv_spec)

    @property
    def cts_to_pht(self):
        """Per-bin conversion factor from convolved counts to photon density.

        ``re_cts_to_pht``, ``cts_to_flx``, ``re_cts_to_flx``, ``cts_to_erg``
        and ``re_cts_to_erg`` follow the same pattern for the photon/flux/
        energy spectra on the full or re-binned grids.
        """

        return self._calc_spec_ratios(self.phtspec_at_rsp, self.conv_ctsspec)

    @property
    def re_cts_to_pht(self):

        return self._calc_spec_ratios(self.re_phtspec_at_rsp, self.conv_re_ctsspec)

    @property
    def cts_to_flx(self):

        return self._calc_spec_ratios(self.flxspec_at_rsp, self.conv_ctsspec)

    @property
    def re_cts_to_flx(self):

        return self._calc_spec_ratios(self.re_flxspec_at_rsp, self.conv_re_ctsspec)

    @property
    def cts_to_erg(self):

        return self._calc_spec_ratios(self.ergspec_at_rsp, self.conv_ctsspec)

    @property
    def re_cts_to_erg(self):

        return self._calc_spec_ratios(self.re_ergspec_at_rsp, self.conv_re_ctsspec)

    def _calc_band_ergflux(self, data=None):
        """Per-unit energy flux in erg/cm^2/s summed over each unit's flux bands.

        Args:
            data: A :class:`~bayspec.data.data.Data`; defaults to :attr:`fit_to`.
        """

        data = self.fit_to if data is None else data

        return [
            np.sum([self.ergflux(emin, emax, 1000, time, ntgrid) for emin, emax in bands])
            for bands, time, ntgrid in zip(data.flux_bands, data.times, data.ntgrid, strict=False)
        ]

    @property
    def rate_to_flux(self):
        """Per-unit ratio of integrated energy flux to observed net count rate."""

        ctsrate = [np.sum(cr) for cr in self.fit_to.net_ctsrate]

        return [
            flux / rate for (flux, rate) in zip(self._calc_band_ergflux(), ctsrate, strict=False)
        ]

    @property
    def conv_rate_to_flux(self):
        """Like :attr:`rate_to_flux` but using the convolved-model count rate."""

        ctsrate = [np.sum(cr) for cr in self.conv_ctsrate]

        return [
            flux / rate for (flux, rate) in zip(self._calc_band_ergflux(), ctsrate, strict=False)
        ]

    def _calc_fluxdensity(self, E, T, unit):
        """Flux density at ``(E, T)`` in the requested unit.

        Args:
            E: Energy in keV.
            T: Optional time.
            unit: ``'NE'`` (photons cm^-2 s^-1 keV^-1), ``'Fv'`` (erg cm^-2 s^-1 keV^-1),
                or ``'Jy'``.

        Raises:
            ValueError: If ``unit`` is not recognized.
        """

        if unit == 'NE':
            return self.phtspec(E, T)
        elif unit == 'Fv':
            return self.flxspec(E, T)
        elif unit == 'Jy':  # 1 Jy = 1e-23 erg cm-2 s-1 Hz-1
            return self.flxspec(E, T) / KEV_TO_HZ * 1e23
        else:
            raise ValueError(f'unsupported value of unit: {unit}')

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
        fluxdensity = self._calc_fluxdensity(E, T, unit)

        return [fluxdensity / rate for rate in ctsrate]

    def conv_rate_to_fluxdensity(self, E=1, T=None, unit='Fv'):
        """Like :meth:`rate_to_fluxdensity` but using convolved count rates."""

        ctsrate = [np.sum(cr) for cr in self.conv_ctsrate]
        fluxdensity = self._calc_fluxdensity(E, T, unit)

        return [fluxdensity / rate for rate in ctsrate]

    def phtspec(self, E, T=None):
        """Photon flux density :math:`N(E)` in photons cm^-2 s^-1 keV^-1.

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
        r"""Energy flux density :math:`F_\nu = E \, N(E)` in erg cm^-2 s^-1 keV^-1.

        Raises:
            TypeError: If the model type is not ``'add'``.
        """

        if self.type not in ['add']:
            msg = f'flxspec is invalid for {self.type} type model'
            raise TypeError(msg)
        else:
            E = np.asarray(E, dtype=float)
            return KEV_TO_ERG * E * self.phtspec(E, T)

    def ergspec(self, E, T=None):
        r"""Energy spectrum :math:`\nu F_\nu = E^2 \, N(E)` in erg cm^-2 s^-1.

        Raises:
            TypeError: If the model type is not ``'add'``.
        """

        if self.type not in ['add']:
            msg = f'ergspec is invalid for {self.type} type model'
            raise TypeError(msg)
        else:
            E = np.asarray(E, dtype=float)
            return KEV_TO_ERG * E * E * self.phtspec(E, T)

    def _calc_flux(self, spec_func, emin, emax, negrid, time=None, ntgrid=5):
        """Integrate ``spec_func`` over ``[emin, emax]`` keV on a log grid, time-averaged."""

        if not (np.isfinite(emax) and 0 < emin < emax):
            raise ValueError(
                f'energy bounds should satisfy 0 < emin < emax (finite) for the log grid, '
                f'got ({emin}, {emax})'
            )

        negrid = parse_negrid(negrid)
        ntgrid = parse_ntgrid(ntgrid)

        parsed_time = parse_time(time)
        tnodes, tweights = build_time_quadrature(parsed_time, ntgrid)
        if isinstance(parsed_time, tuple) and not self._is_in_domain(*parsed_time):
            return np.nan

        ntnode = len(tnodes)
        egrid = np.logspace(np.log10(emin), np.log10(emax), negrid)

        if ntnode == 1:
            tgrid = np.repeat(tnodes[0], negrid)
            vals = np.asarray(spec_func(egrid, tgrid), dtype=float)
            return float(trapz_1d(vals, egrid))

        egrid_2d = np.tile(egrid, ntnode)
        tgrid = np.repeat(tnodes, negrid)
        fgrid = np.asarray(spec_func(egrid_2d, tgrid), dtype=float).reshape(ntnode, negrid)
        flux = trapz_2d(fgrid, egrid_2d.reshape(ntnode, negrid))

        return float(np.sum(flux * tweights))

    def phtflux(self, emin, emax, negrid, time=None, ntgrid=5):
        """Integrated photon flux over ``[emin, emax]`` in photons cm^-2 s^-1.

        Args:
            emin: Lower energy bound in keV; must be positive because the
                energy grid is log-spaced.
            emax: Upper energy bound in keV, finite and above ``emin``.
            negrid: Number of log-spaced energy grid points (>= 2).
            time: Optional scalar time or ``(t1, t2)`` interval.
            ntgrid: Number of Gauss-Legendre time nodes when ``time`` is an
                interval.

        Raises:
            TypeError: If the model type is not ``'add'``.
            ValueError: If the bounds do not satisfy ``0 < emin < emax``, or
                ``negrid``, ``time`` or ``ntgrid`` is invalid.
        """

        if self.type not in ['add']:
            msg = f'phtflux is invalid for {self.type} type model'
            raise TypeError(msg)

        return self._calc_flux(self.phtspec, emin, emax, negrid, time, ntgrid)

    def ergflux(self, emin, emax, negrid, time=None, ntgrid=5):
        """Integrated energy flux over ``[emin, emax]`` in erg cm^-2 s^-1.

        Arguments are as in :meth:`phtflux`; ``emin`` must be positive.

        Raises:
            TypeError: If the model type is not ``'add'``.
            ValueError: If the bounds do not satisfy ``0 < emin < emax``, or
                ``negrid``, ``time`` or ``ntgrid`` is invalid.
        """

        if self.type not in ['add']:
            msg = f'ergflux is invalid for {self.type} type model'
            raise TypeError(msg)

        return self._calc_flux(self.flxspec, emin, emax, negrid, time, ntgrid)

    def at_par(self, theta):
        """Write every parameter value, frozen ones included, from ``theta``.

        Args:
            theta: Sequence with one value per entry of :attr:`par`, in order.

        Raises:
            ValueError: If ``theta`` does not hold exactly one value per parameter.
        """

        pars = self.par.values()
        if len(theta) != len(pars):
            raise ValueError(
                f'theta should have {len(pars)} values (one per parameter), got {len(theta)}'
            )

        for par, thi in zip(pars, theta, strict=True):
            par.val = thi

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

    @staticmethod
    def _calc_flux_ratio(flux_func, erange1, erange2, negrid, time=None, ntgrid=5):
        """Return ``flux_func`` over ``erange1`` divided by that over ``erange2``."""

        (emin1, emax1), (emin2, emax2) = erange1, erange2

        return flux_func(emin1, emax1, negrid, time, ntgrid) / flux_func(
            emin2, emax2, negrid, time, ntgrid
        )

    def mean_phtflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_mean,
            lambda: self._calc_flux_ratio(self.phtflux, erange1, erange2, negrid, time, ntgrid),
        )

    def median_phtflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_median,
            lambda: self._calc_flux_ratio(self.phtflux, erange1, erange2, negrid, time, ntgrid),
        )

    def best_phtflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_best,
            lambda: self._calc_flux_ratio(self.phtflux, erange1, erange2, negrid, time, ntgrid),
        )

    def best_ci_phtflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_best_ci,
            lambda: self._calc_flux_ratio(self.phtflux, erange1, erange2, negrid, time, ntgrid),
        )

    def truth_phtflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_truth(
            lambda: self._calc_flux_ratio(self.phtflux, erange1, erange2, negrid, time, ntgrid)
        )

    def mean_ergflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_mean,
            lambda: self._calc_flux_ratio(self.ergflux, erange1, erange2, negrid, time, ntgrid),
        )

    def median_ergflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_median,
            lambda: self._calc_flux_ratio(self.ergflux, erange1, erange2, negrid, time, ntgrid),
        )

    def best_ergflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_best,
            lambda: self._calc_flux_ratio(self.ergflux, erange1, erange2, negrid, time, ntgrid),
        )

    def best_ci_ergflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_par(
            self.par_best_ci,
            lambda: self._calc_flux_ratio(self.ergflux, erange1, erange2, negrid, time, ntgrid),
        )

    def truth_ergflux_ratio(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_at_truth(
            lambda: self._calc_flux_ratio(self.ergflux, erange1, erange2, negrid, time, ntgrid)
        )

    @property
    def posterior_nsample(self):
        """Number of posterior draws; ``1`` when every parameter is frozen or there is none."""

        nsample = max(
            (1 if par.frozen else par.post.nsample for par in self.par.values()), default=1
        )

        return nsample

    @property
    def posterior_sample(self):
        """``(nsample, npar)`` matrix of posterior draws.

        Frozen parameters are filled with their fixed value so the matrix
        is rectangular.
        """

        columns = [
            np.full(self.posterior_nsample, par.val) if par.frozen else par.post.sample.copy()
            for par in self.par.values()
        ]
        sample = np.column_stack(columns) if columns else np.empty((self.posterior_nsample, 0))

        return sample

    def sample_statistic(self, sample):
        """Summarize a draw matrix with :func:`~bayspec.util.tools.sample_statistic`."""

        return sample_statistic(sample)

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

    def _eval_spec_sample(self, spec_func, E, T):
        """Summarize ``spec_func(E, T)`` over the posterior; scalar ``E`` gives scalar draws."""

        nsample = self.posterior_nsample
        shape = (nsample, *np.shape(E))

        return self._eval_posterior_sample(lambda: spec_func(E, T), shape)

    def phtspec_sample(self, E, T=None):
        """Return posterior summaries of the photon spectrum at ``(E, T)``.

        Sibling methods ``nouspec_sample``, ``flxspec_sample``,
        ``ergspec_sample``, ``phtflux_sample``, ``ergflux_sample``,
        ``phtflux_ratio_sample``, and ``ergflux_ratio_sample`` follow the
        same pattern on their respective quantities.
        """

        return self._eval_spec_sample(self.phtspec, E, T)

    def nouspec_sample(self, E, T=None):

        return self._eval_spec_sample(self.nouspec, E, T)

    def flxspec_sample(self, E, T=None):

        return self._eval_spec_sample(self.flxspec, E, T)

    def ergspec_sample(self, E, T=None):

        return self._eval_spec_sample(self.ergspec, E, T)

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
            lambda: self._calc_flux_ratio(self.phtflux, erange1, erange2, negrid, time, ntgrid),
            self.posterior_nsample,
        )

    def ergflux_ratio_sample(self, erange1, erange2, negrid, time=None, ntgrid=5):

        return self._eval_posterior_sample(
            lambda: self._calc_flux_ratio(self.ergflux, erange1, erange2, negrid, time, ntgrid),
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


class _ModeParamsMixin:
    """Private mixin for models whose parameter table switches on one config key.

    A subclass sets ``_MODE_KEY`` (the config key), optionally ``_MODE_TYPES``
    (accepted types of its value, bool by default), and implements
    ``_build_mode_params``. Every table is built once and ``params`` returns the
    stored table itself, so value edits, freezing and slot replacements stay
    with their mode. A ``Par`` placed in several tables at build time is
    shared: a later slot replacement of that key in the active table follows
    the next mode switch.
    """

    _MODE_KEY = None
    _MODE_TYPES = (bool, np.bool_)

    def _build_mode_params(self):
        """Return ``{mode: OrderedDict}`` with fresh parameters for every mode."""

        raise NotImplementedError

    def _init_mode_params(self):
        """Build every table and record the keys whose ``Par`` all tables share.

        A pickle from bayspec <= 0.4.6 holds its active table only in the
        ``params`` cache; that table replaces the fresh one of its mode.
        """

        tables = self._build_mode_params()
        first = next(iter(tables.values()))
        self._shared_keys = tuple(
            key for key, par in first.items() if all(t.get(key) is par for t in tables.values())
        )
        self._mode_params = tables

        legacy_mode = self.__dict__.get('_cached_dep_params')
        legacy_table = self.__dict__.get('_cached_params')
        is_legacy = isinstance(legacy_table, dict) and isinstance(legacy_mode, self._MODE_TYPES)
        if is_legacy and legacy_mode in tables:
            tables[legacy_mode] = OrderedDict(legacy_table)
            self._active_mode = legacy_mode

    @property
    def params(self):
        """Return the parameter table chosen by the ``_MODE_KEY`` config value.

        Not memoized: the mode is validated on every access, so a value equal
        to a cached one (``1`` for ``True``) cannot slip past the check.
        """

        if not hasattr(self, '_mode_params'):
            self._init_mode_params()

        mode = self.config[self._MODE_KEY].value
        if not isinstance(mode, self._MODE_TYPES) or mode not in self._mode_params:
            raise ValueError(
                f'invalid value for {self._MODE_KEY} config, expected one of '
                f'{list(self._mode_params)}, got {mode!r}'
            )

        table = self._mode_params[mode]
        previous = self.__dict__.get('_active_mode', mode)
        if previous != mode:
            source = self._mode_params[previous]
            for key in self._shared_keys:
                table[key] = source[key]
        self._active_mode = mode

        return table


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

    The composite's type follows the rules of :meth:`_resolve_type`; invalid
    combinations raise ``ValueError`` at construction. Duplicate
    component names are made unique with a numeric suffix.
    """

    _TYPE_PRIORITY = ('add', 'mul', 'math')

    def __init__(self, m1, op, m2):
        """Wrap two operands and normalize numeric literals to ``FrozenConst``.

        Args:
            m1: Left operand -- a ``Model`` or numeric literal.
            op: One of ``'+'``, ``'-'``, ``'*'``, ``'/'``, ``'()'``.
            m2: Right operand -- a ``Model`` or numeric literal.

        Raises:
            ValueError: If either operand has an unsupported type, or the two
                operand types cannot be combined with ``op``.
            TypeError: If either operand has an unknown type tag.
        """

        self.op = op
        self.m1 = self._operand_to_model(m1, op)
        self.m2 = self._operand_to_model(m2, op)
        self.type  # noqa: B018 -- reject an illegal combination before renaming components

        for ex in set(self.m1.mdicts.keys()) & set(self.m2.mdicts.keys()):
            if self.m1.mdicts[ex] is self.m2.mdicts[ex]:
                msg = f'note that the same object ({ex}) is used multiple times!'
                warnings.warn(msg, stacklevel=2)
            else:
                msg = f'note that the objects with same name ({ex}) are used!'
                warnings.warn(msg, stacklevel=2)

                family = set(self.m1.mdicts.keys()) | set(self.m2.mdicts.keys())
                self.m2.mdicts[ex].expr = self._generate_unique_name(ex, family)

    @staticmethod
    def _operand_to_model(operand, op):
        """Return ``operand`` as a ``Model``, wrapping real numbers in ``FrozenConst``.

        Booleans are rejected like elsewhere in the package, although ``bool`` is a
        ``numbers.Real`` subclass.
        """

        if isinstance(operand, Model):
            return operand
        if isinstance(operand, numbers.Real) and not isinstance(operand, (bool, np.bool_)):
            return FrozenConst(operand.item() if isinstance(operand, np.generic) else operand)

        raise ValueError(f'unsupported model type for {op}')

    @staticmethod
    def _generate_unique_name(name, family, number=2):
        """Return ``name`` suffixed with the first integer that is not in ``family``."""

        while f'{name}_{number}' in family:
            number += 1

        return f'{name}_{number}'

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

    @classmethod
    def _resolve_type(cls, type1, op, type2):
        """Return the type of ``type1 op type2``, or ``None`` for an illegal combination.

        ``()`` needs a ``conv`` on the left and keeps the right-hand type. The
        arithmetic operators reject ``conv``, ``+``/``-`` cannot mix ``add`` with
        ``mul``, ``*`` cannot multiply two ``add``, and ``/`` cannot divide by
        ``add``. A legal arithmetic composite takes the higher of the two types in
        the order ``add`` > ``mul`` > ``math``.
        """

        if op == '()':
            return type2 if type1 == 'conv' else None
        if op not in ('+', '-', '*', '/') or 'conv' in (type1, type2):
            return None
        if op in ('+', '-') and {type1, type2} == {'add', 'mul'}:
            return None
        if op == '*' and type1 == type2 == 'add':
            return None
        if op == '/' and type2 == 'add':
            return None

        return min(type1, type2, key=cls._TYPE_PRIORITY.index)

    @property
    def type(self):
        """Composite type derived by :meth:`_resolve_type`.

        Raises:
            TypeError: If either operand has an unknown type tag.
            ValueError: If the operand-type pair is not an allowed combination.
        """

        type1, type2 = self.m1.type, self.m2.type
        for mtype in (type1, type2):
            if mtype not in self._ALLOWED_TYPES:
                raise TypeError(
                    f'unsupported model.type: {mtype}, expected one of {self._ALLOWED_TYPES}'
                )

        ctype = self._resolve_type(type1, self.op, type2)
        if ctype is None:
            raise ValueError(f'unsupported model.type {(type1, type2)} for {self.op}')

        return ctype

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
            raise ValueError(f'unknown operation: {self.op}')

    def _is_in_domain(self, t1, t2):

        return self.m1._is_in_domain(t1, t2) and self.m2._is_in_domain(t1, t2)

    @property
    def mdicts(self):
        """Merged component mapping from both operands.

        Raises:
            ValueError: If two different component objects share one name. This
                happens when a component used in an earlier composite is renamed
                by a later composite and then collides with another component.
        """

        merged = OrderedDict(self.m1.mdicts)
        for expr, component in self.m2.mdicts.items():
            if merged.get(expr, component) is not component:
                raise ValueError(
                    f'two different components share the name {expr!r}, expected unique expr'
                )
            merged[expr] = component

        return merged
