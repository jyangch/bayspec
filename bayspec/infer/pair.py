"""Binding between a :class:`Data` and a :class:`Model` for fit evaluation.

Holds the bound model-data pair, computes the forward convolution through
the detector response, exposes both observed and convolved count
rates/densities, and aggregates the per-unit likelihood statistic that
the inference layer minimises.
"""

from types import MappingProxyType

import numpy as np

from ..data.data import Data
from ..model.model import Model
from .statistic import Statistic


class Pair:
    """Binds one ``Data`` and one ``Model`` and evaluates their joint statistic.

    The class dispatches on each unit's statistic tag (``pgstat``,
    ``pstat``, ``cstat``, ``chi2``, etc.) via
    :attr:`_ALLOWED_STATS` and publishes convolved spectra, residuals,
    and the total log-likelihood.

    Most list-valued properties (``conv_ctsrate``, ``phtspec_at_rsp``,
    ``cts_to_pht``, ``deconv_*``, ...) mirror the same-named properties on
    :class:`~bayspec.model.model.Model` but are computed from the paired
    ``data`` rather than ``model.fit_to``.

    Attributes:
        data: The bound :class:`~bayspec.data.data.Data`.
        model: The bound :class:`~bayspec.model.model.Model`.
    """

    _ALLOWED_STATS = MappingProxyType(
        {
            'gstat': Statistic.Gstat,
            'chi2': Statistic.Gstat,
            'pstat': Statistic.Pstat,
            'ppstat': Statistic.PPstat,
            'cstat': Statistic.PPstat,
            'pgstat': Statistic.PGstat,
        }
    )

    def __init__(self, data, model):
        """Pair ``data`` with ``model`` and wire up the ``fit_with`` reference.

        Args:
            data: ``Data`` container.
            model: ``Model`` instance.

        Raises:
            ValueError: If either argument is not of the expected type.
        """

        self._bind_pair(data, model)

    def _bind_pair(self, data, model):
        """Validate ``data`` and ``model``, then store them and wire ``fit_with``.

        Both are checked before anything is assigned, so a rejected value
        leaves the existing pair unchanged.
        """

        if not isinstance(data, Data):
            raise ValueError('data argument should be Data type')

        if not isinstance(model, Model):
            raise ValueError('model argument should be Model type')

        self._data, self._model = data, model
        data.fit_with = model

    @property
    def data(self):

        return self._data

    @data.setter
    def data(self, new_data):
        """Replace the bound ``Data`` through :meth:`_bind_pair`."""

        self._bind_pair(new_data, self._model)

    @property
    def model(self):

        return self._model

    @model.setter
    def model(self, new_model):
        """Replace the bound ``Model`` through :meth:`_bind_pair`."""

        self._bind_pair(self._data, new_model)

    def _convolve_f64(self):
        """Fold the model through the paired responses; the statistics hot path.

        :meth:`Model._convolve` already returns ``float64`` arrays.
        """

        return self.model._convolve(self.data)

    @property
    def conv_ctsrate(self):
        """Per-unit convolved count rate for the paired model.

        Every ``conv_*``, ``*_at_rsp``, ``cts_to_*``, ``deconv_*`` family
        on this class mirrors the same-named :class:`Model` property but
        uses the paired ``data`` so the values are consistent with the
        current ``Pair``.
        """

        return self.model._convolve(self.data)

    @property
    def conv_ctsrate_f64(self):
        """Same values as :attr:`conv_ctsrate`, which is already ``float64``.

        Kept for compatibility; the statistics read it through
        :meth:`_convolve_f64`.
        """

        return self._convolve_f64()

    @property
    def conv_re_ctsrate(self):
        """Convolved count rate on the re-binned detector response."""

        return self.model._convolve(self.data, rebin=True)

    @property
    def conv_ctsspec(self):
        """Convolved count density (:attr:`conv_ctsrate` divided by bin width)."""

        return Model._calc_ctsspec(self.conv_ctsrate, self.data.rsp_chbin_width)

    @property
    def conv_re_ctsspec(self):
        """Convolved count density on the re-binned response."""

        return Model._calc_ctsspec(self.conv_re_ctsrate, self.data.rsp_re_chbin_width)

    @property
    def phtspec_at_rsp(self):
        """Photon spectrum sampled at the response channel midpoints."""

        return self.model._eval_spec_at_rsp(self.model.phtspec, self.data)

    @property
    def re_phtspec_at_rsp(self):

        return self.model._eval_spec_at_rsp(self.model.phtspec, self.data, rebin=True)

    @property
    def flxspec_at_rsp(self):

        return self.model._eval_spec_at_rsp(self.model.flxspec, self.data)

    @property
    def re_flxspec_at_rsp(self):

        return self.model._eval_spec_at_rsp(self.model.flxspec, self.data, rebin=True)

    @property
    def ergspec_at_rsp(self):

        return self.model._eval_spec_at_rsp(self.model.ergspec, self.data)

    @property
    def re_ergspec_at_rsp(self):

        return self.model._eval_spec_at_rsp(self.model.ergspec, self.data, rebin=True)

    @property
    def cts_to_pht(self):

        return Model._calc_spec_ratios(self.phtspec_at_rsp, self.conv_ctsspec)

    @property
    def re_cts_to_pht(self):

        return Model._calc_spec_ratios(self.re_phtspec_at_rsp, self.conv_re_ctsspec)

    @property
    def cts_to_flx(self):

        return Model._calc_spec_ratios(self.flxspec_at_rsp, self.conv_ctsspec)

    @property
    def re_cts_to_flx(self):

        return Model._calc_spec_ratios(self.re_flxspec_at_rsp, self.conv_re_ctsspec)

    @property
    def cts_to_erg(self):

        return Model._calc_spec_ratios(self.ergspec_at_rsp, self.conv_ctsspec)

    @property
    def re_cts_to_erg(self):

        return Model._calc_spec_ratios(self.re_ergspec_at_rsp, self.conv_re_ctsspec)

    @property
    def rate_to_flux(self):
        """Per-unit ratio of integrated energy flux to observed net count rate."""

        ctsrate = [np.sum(cr) for cr in self.data.net_ctsrate]

        return [
            flux / rate
            for (flux, rate) in zip(self.model._calc_band_ergflux(self.data), ctsrate, strict=False)
        ]

    @property
    def conv_rate_to_flux(self):
        """Like :attr:`rate_to_flux` but using the convolved-model count rate."""

        ctsrate = [np.sum(cr) for cr in self.conv_ctsrate]

        return [
            flux / rate
            for (flux, rate) in zip(self.model._calc_band_ergflux(self.data), ctsrate, strict=False)
        ]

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

        ctsrate = [np.sum(cr) for cr in self.data.net_ctsrate]
        fluxdensity = self.model._calc_fluxdensity(E, T, unit)

        return [fluxdensity / rate for rate in ctsrate]

    def conv_rate_to_fluxdensity(self, E=1, T=None, unit='Fv'):
        """Like :meth:`rate_to_fluxdensity` but using convolved count rates."""

        ctsrate = [np.sum(cr) for cr in self.conv_ctsrate]
        fluxdensity = self.model._calc_fluxdensity(E, T, unit)

        return [fluxdensity / rate for rate in ctsrate]

    @property
    def deconv_phtspec(self):
        """Deconvolved photon spectrum (net counts times paired-model ``cts_to_pht``).

        Sibling ``deconv_*`` properties (``deconv_re_phtspec``,
        ``deconv_phtspec_error``, ``deconv_flxspec``, ``deconv_ergspec``
        and their ``_re_``/``_error`` variants) follow the same pattern
        for photon, flux, and energy spectra on the full or re-binned
        channel grids.
        """

        return self.data._deconv_spec(self.data.net_ctsspec, factors=self.cts_to_pht)

    @property
    def deconv_re_phtspec(self):

        return self.data._deconv_spec(self.data.net_re_ctsspec, factors=self.re_cts_to_pht)

    @property
    def deconv_phtspec_error(self):

        return self.data._deconv_spec(self.data.net_ctsspec_error, factors=self.cts_to_pht)

    @property
    def deconv_re_phtspec_error(self):

        return self.data._deconv_spec(self.data.net_re_ctsspec_error, factors=self.re_cts_to_pht)

    @property
    def deconv_flxspec(self):

        return self.data._deconv_spec(self.data.net_ctsspec, factors=self.cts_to_flx)

    @property
    def deconv_re_flxspec(self):

        return self.data._deconv_spec(self.data.net_re_ctsspec, factors=self.re_cts_to_flx)

    @property
    def deconv_flxspec_error(self):

        return self.data._deconv_spec(self.data.net_ctsspec_error, factors=self.cts_to_flx)

    @property
    def deconv_re_flxspec_error(self):

        return self.data._deconv_spec(self.data.net_re_ctsspec_error, factors=self.re_cts_to_flx)

    @property
    def deconv_ergspec(self):

        return self.data._deconv_spec(self.data.net_ctsspec, factors=self.cts_to_erg)

    @property
    def deconv_re_ergspec(self):

        return self.data._deconv_spec(self.data.net_re_ctsspec, factors=self.re_cts_to_erg)

    @property
    def deconv_ergspec_error(self):

        return self.data._deconv_spec(self.data.net_ctsspec_error, factors=self.cts_to_erg)

    @property
    def deconv_re_ergspec_error(self):

        return self.data._deconv_spec(self.data.net_re_ctsspec_error, factors=self.re_cts_to_erg)

    @property
    def residual(self):
        """Per-unit sigma residuals ``(observed - model) / error`` on the full grid."""

        return list(
            map(
                lambda oi, mi, si: (oi - mi) / si,
                self.data.net_ctsrate,
                self.conv_ctsrate,
                self.data.net_ctsrate_error,
            )
        )

    @property
    def re_residual(self):
        """Per-unit sigma residuals on the re-binned grid."""

        return list(
            map(
                lambda oi, mi, si: (oi - mi) / si,
                self.data.net_re_ctsrate,
                self.conv_re_ctsrate,
                self.data.net_re_ctsrate_error,
            )
        )

    def statistic_func(self, S, B, m, ts, tb, sigma_S, sigma_B, stat):
        """Evaluate the selected statistic and return a :class:`StatisticResult`."""

        return self._ALLOWED_STATS[stat](
            S=S,
            B=B,
            m=m,
            ts=ts,
            tb=tb,
            sigma_S=sigma_S,
            sigma_B=sigma_B,
        )

    def _calc_statistic(self):
        """Evaluate every data unit through the shared result interface."""

        results = []
        for args in zip(
            self.data.src_counts_f64,
            self.data.bkg_counts_f64,
            self.conv_ctsrate_f64,
            self.data.corr_src_efficiency_f64,
            self.data.corr_bkg_efficiency_f64,
            self.data.src_errors_f64,
            self.data.bkg_errors_f64,
            self.data.stats,
            strict=False,
        ):
            results.append(self.statistic_func(*args))

        return results

    @property
    def statistic_list(self):
        """Per-unit statistic results in data order."""

        return self._calc_statistic()

    @property
    def weight_list(self):
        """Per-unit likelihood weights taken from the paired ``Data``."""

        return self.data.weights

    @property
    def has_nonunit_weights(self):
        """Whether any data unit uses a power-likelihood weight other than one."""

        return not np.allclose(self.weight_list, 1.0)

    @staticmethod
    def _apply_weight(values, weight):
        """Scale ``values`` by ``weight``; a zero weight drops them, ``-inf`` included.

        ``-inf * 0`` would be NaN, so a unit switched off with ``weight=0`` gives
        zeros instead and cannot poison the weighted totals.
        """

        values = np.asarray(values, dtype=float)

        return np.zeros_like(values) if weight == 0 else values * weight

    @property
    def pointwise_loglike_list(self):
        """Unweighted pointwise log-likelihood arrays for each data unit."""

        return [result.pointwise_loglike for result in self.statistic_list]

    @property
    def pointwise_loglike(self):
        """Weighted pointwise log-likelihood concatenated over fitted channels."""

        return np.concatenate(
            [
                self._apply_weight(loglike, weight)
                for loglike, weight in zip(
                    self.pointwise_loglike_list, self.weight_list, strict=False
                )
            ]
        )

    @property
    def loglike_list(self):
        """Per-unit log-likelihood values for likelihood statistics."""

        return np.array([result.loglike for result in self.statistic_list])

    @property
    def loglike(self):
        """Total weighted log-likelihood across all data units."""

        return np.sum(
            [
                self._apply_weight(loglike, weight)
                for loglike, weight in zip(self.loglike_list, self.weight_list, strict=False)
            ]
        )

    @property
    def stat_list(self):
        """Array of per-unit statistic values."""

        return np.array([result.stat for result in self.statistic_list])

    @property
    def stat(self):
        """Total weighted statistic summed across all units."""

        return np.sum(
            [
                self._apply_weight(stat, weight)
                for stat, weight in zip(self.stat_list, self.weight_list, strict=False)
            ]
        )

    @property
    def pseudo_residual_list(self):
        """List of per-unit pseudo-residual arrays."""

        return [result.residual for result in self.statistic_list]

    @property
    def pseudo_residual(self):
        """Weight-scaled pseudo-residual vector concatenated across all units."""

        return np.concatenate(
            [
                self._apply_weight(rd, np.sqrt(wt))
                for rd, wt in zip(self.pseudo_residual_list, self.weight_list, strict=False)
            ]
        )

    @property
    def npoint_list(self):
        """Per-unit number of fitted data points."""

        return self.data.npoints

    @property
    def npoint(self):
        """Total number of fitted data points across all units."""

        return np.sum(self.npoint_list)
