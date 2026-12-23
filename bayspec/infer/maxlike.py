"""Maximum-likelihood and MAP inference drivers with bootstrap sampling."""

import os
import warnings

import numpy as np

from ..util.tools import json_dump, validate_scalar
from .infer import Infer


class MaxLikeFit(Infer):
    """:class:`Infer` extension for maximum-likelihood fits with bootstrap sampling.

    Provides :meth:`lmfit` and :meth:`iminuit` drivers. Both run the
    minimiser, cache the best fit, build a covariance-driven bootstrap
    sample respecting the free-parameter ranges, and return a
    :class:`Bootstrap` for downstream analysis. With ``prior_penalty=True``
    the minimisers add ``-2 ln prior`` of every free parameter to the fit
    statistic, i.e. a maximum a posteriori fit.
    """

    def __init__(self, pairs=None, prior_penalty=False):
        """Initialise like :class:`Infer` and tag the inference type.

        Args:
            pairs: As for :class:`Infer`.
            prior_penalty: If ``True``, minimise ``-2 ln L - 2 ln prior``
                (maximum a posteriori) instead of ``-2 ln L``; uniform
                priors only add a constant.
        """
        super().__init__(pairs=pairs)

        self.prior_penalty = prior_penalty

    @property
    def prior_penalty(self):
        """Whether the minimisers add ``-2 ln prior`` to the fit statistic."""

        return self._prior_penalty

    @prior_penalty.setter
    def prior_penalty(self, new_prior_penalty):

        if not isinstance(new_prior_penalty, bool):
            raise ValueError('prior_penalty is expected to be bool')

        self._prior_penalty = new_prior_penalty

        if new_prior_penalty:
            self.inference_type = 'Maximum A Posteriori Estimation'
        else:
            self.inference_type = 'Maximum Likelihood Estimation'

    def calc_prior_penalty(self, theta):
        """Apply ``theta`` and return ``-2`` times :meth:`calc_logprior`.

        :meth:`calc_logprior` follows :attr:`logprior_func` when it is set, and
        the built-in :attr:`logprior` sums per-parameter log densities, so many
        parameters do not underflow; the penalty is ``inf`` outside a prior's
        support.
        """

        return -2 * self.calc_logprior(theta)

    def _get_fit_ranges(self):
        """Per-parameter ``(low, high)`` bounds for the minimisers and the bootstrap.

        Without :attr:`prior_penalty` these are :attr:`free_pranges` (the full
        support of uniform priors, the central 95% of the others), which turn a
        non-uniform prior into a hard range. With it the prior is already in the
        cost, so each parameter gets its prior's full support (unbounded for a
        normal prior) and the fit is not cut at the 95% edges; a parameter
        without a prior (allowed only with :attr:`logprior_func`) is unbounded.

        Raises:
            ValueError: With :attr:`prior_penalty`, if a free parameter has no
                prior and the built-in log-prior is used.
        """

        if not self.prior_penalty:
            return list(self.free_pranges)

        self._validate_free_priors(need_transform=False)

        return [
            par.range if par.prior is None else tuple(par.prior.interval(1.0))
            for par in self.free_par.values()
        ]

    def _clip_start_values(self, ranges, margin=1e-3):
        """Free-parameter start values, moved inside ``ranges`` with a warning.

        A start on or outside a bound stalls lmfit (its bound transform has a
        zero gradient there), so such values are moved inside by ``margin``
        times the range width (``margin`` itself for a half-open range).
        """

        starts = []
        for pl, pv, (low, high) in zip(
            self.clean_free_plabels, self.free_pvalues, ranges, strict=False
        ):
            width = high - low
            step = margin * width if np.isfinite(width) else margin
            new_pv = min(max(pv, low + step), high - step)
            if new_pv != pv:
                msg = f'start value {pv} of {pl} moved inside its fit range to {new_pv}'
                warnings.warn(msg, UserWarning, stacklevel=3)
            starts.append(new_pv)

        return starts

    def _make_bootstrap_sample(
        self, values, covar=None, errors=None, nsample=1000, random_seed=450001
    ):
        """Draw a covariance-respecting bootstrap parameter sample.

        Falls back to a diagonal covariance built from ``errors`` when
        ``covar`` is missing or non-finite. Draws are rejected if they
        fall outside any free parameter's range.

        Args:
            values: Best-fit free-parameter vector.
            covar: Optional parameter covariance matrix.
            errors: Optional per-parameter uncertainties, used for the
                fallback diagonal covariance.
            nsample: Target number of valid draws.
            random_seed: Seed for reproducibility.
        """

        values = np.asarray(values, dtype=float)
        ndim = values.size

        nsample = max(int(nsample), 1)

        if covar is not None:
            covar = np.asarray(covar, dtype=float)

        if covar is None or covar.shape != (ndim, ndim) or (not np.isfinite(covar).all()):
            msg = (
                'Covariance matrix is not provided or invalid. '
                'Using diagonal covariance with variances from errors or zeros.'
            )
            warnings.warn(msg, stacklevel=2)
            err = np.zeros(ndim, dtype=float) if errors is None else np.asarray(errors, dtype=float)
            err = np.where(np.isfinite(err), np.abs(err), 0.0)
            covar = np.diag(err * err)

        covar = 0.5 * (covar + covar.T)
        eigval, eigvec = np.linalg.eigh(covar)
        scale = np.max(np.abs(eigval)) if eigval.size else 1.0
        floor = np.finfo(float).eps * (scale if scale > 0 else 1.0)
        eigval = np.clip(eigval, floor, None)
        covar = np.einsum('ik,k,jk->ij', eigvec, eigval, eigvec)
        u, s, _ = np.linalg.svd(covar)
        factor = u * np.sqrt(s)

        ranges = self._get_fit_ranges()
        lower = np.array([pr[0] for pr in ranges], dtype=float)
        upper = np.array([pr[1] for pr in ranges], dtype=float)

        rng = np.random.default_rng(random_seed)

        param_sample = [values.copy()]
        tries = 0
        while len(param_sample) < nsample and tries < 10:
            batch_size = max(4 * (nsample - len(param_sample)), 128)
            z = rng.standard_normal((batch_size, ndim))
            draw = np.einsum('ij,kj->ik', z, factor) + values
            draw = np.atleast_2d(draw)

            inside = np.all((draw >= lower) & (draw <= upper), axis=1)
            param_sample.extend(draw[inside][: nsample - len(param_sample)])
            tries += 1

        if len(param_sample) < nsample:
            msg = f'Only {len(param_sample)} valid samples were generated after {tries} attempts.'
            warnings.warn(msg, stacklevel=2)
            param_sample = np.asarray(param_sample, dtype=float)
        else:
            param_sample = np.asarray(param_sample[:nsample], dtype=float)

        self.bootstrap_sample = param_sample

        self.at_par(values)

    def _finish_fit(self, maxlike_res, savepath):
        """Bootstrap the best fit in ``maxlike_res``, save it and wrap it.

        Args:
            maxlike_res: Fit summary with ``values``, ``errors`` and ``covar``
                entries, written to ``1-maxlike_res.json``.
            savepath: Directory (created if missing) for the bootstrap sample
                and summary JSON, or ``None`` to skip disk IO.

        Returns:
            A :class:`~bayspec.infer.analyzer.Bootstrap`.
        """

        from .analyzer import Bootstrap

        self._make_bootstrap_sample(
            maxlike_res['values'], covar=maxlike_res['covar'], errors=maxlike_res['errors']
        )

        if savepath is not None:
            savepath = os.fspath(savepath)
            os.makedirs(savepath, exist_ok=True)
            savepath_prefix = savepath + '/1-'
            np.savetxt(savepath_prefix + 'bootstrap_sample.txt', self.bootstrap_sample)
            json_dump(maxlike_res, savepath_prefix + 'maxlike_res.json')

        return Bootstrap(self)

    def _make_minuit(self, starts, ranges, fixed_name=None):
        """Build a quiet Minuit on :meth:`iminuit_cost` bounded by ``ranges``.

        Args:
            starts: Free-parameter start values.
            ranges: Per-parameter ``(low, high)`` limits.
            fixed_name: Optional parameter name held fixed and left unbounded.

        Returns:
            An ``iminuit.Minuit`` with ``errordef`` set for a ``-2 ln L`` cost.
        """

        import iminuit

        names = self.clean_free_indexed_plabels
        minuit = iminuit.Minuit(self.iminuit_cost, *starts, name=names)
        minuit.errordef = 2 * iminuit.Minuit.LIKELIHOOD
        minuit.print_level = 0
        for name, pr in zip(names, ranges, strict=False):
            if name != fixed_name:
                minuit.limits[name] = pr
        if fixed_name is not None:
            minuit.fixed[fixed_name] = True

        return minuit

    @staticmethod
    def _display_results(*objects):
        """Render each object with IPython when available, otherwise ``print`` it."""

        valid_objects = [obj for obj in objects if obj is not None]

        try:
            from IPython.display import display
        except ImportError:
            for obj in valid_objects:
                print(obj)
            return

        for obj in valid_objects:
            display(obj)

    def lmfit_residual(self, params):
        """lmfit-facing residual callback; delegates to :meth:`calc_pseudo_residual`.

        With :attr:`prior_penalty`, each normal prior adds the residual
        ``(x - loc) / scale``, whose square is ``-2 ln prior`` up to a constant;
        uniform priors add nothing (constant).
        """

        param_items = list(params.values())
        theta = [p.value for p in param_items]
        residual = self.calc_pseudo_residual(theta)

        if self.prior_penalty:
            prior_residual = []
            for p, par in zip(param_items, self.free_par.values(), strict=False):
                if par.prior.expr == 'norm':
                    loc, scale = par.prior.args
                    prior_residual.append((p.value - loc) / scale)
            residual = np.append(residual, prior_residual)

        return residual

    def lmfit(self, verbose=False, savepath=None):
        """Run ``lmfit.minimize`` on the pseudo-residuals and bootstrap the result.

        Args:
            verbose: Display the ``lmfit.MinimizerResult`` summary table (silent
                when ``False``).
            savepath: Optional directory (created if missing) for persisted
                bootstrap samples and summary JSON; pass ``None`` to skip disk IO.

        Returns:
            A :class:`~bayspec.infer.analyzer.Bootstrap`.

        Raises:
            ValueError: If ``verbose`` is not a bool, no parameter is free, or,
                with :attr:`prior_penalty`, if :attr:`logprior_func` is set or a
                free parameter has a prior other than ``unif`` or ``norm``.
        """

        import re

        import lmfit

        if not isinstance(verbose, bool):
            raise ValueError(f'verbose is expected to be bool, got {type(verbose).__name__}')

        self._rebuild_free_caches()
        self._require_free_params()

        if self.prior_penalty and self.logprior_func is not None:
            raise ValueError(
                'lmfit with prior_penalty cannot use logprior_func; fit with iminuit instead'
            )

        ranges = self._get_fit_ranges()

        if self.prior_penalty:
            for pl, par in zip(self.clean_free_plabels, self.free_par.values(), strict=False):
                if par.prior.expr not in ('unif', 'norm'):
                    raise ValueError(
                        f'lmfit with prior_penalty supports only unif and norm priors, got {par.prior.expr} for {pl}'
                    )

        starts = self._clip_start_values(ranges)

        lmfit_params = lmfit.Parameters()
        lmfit_keys = []
        for idx, (pid, pl, pv, pr) in enumerate(
            zip(self.free_par.keys(), self.clean_free_plabels, starts, ranges, strict=False),
            start=1,
        ):
            sanitized = re.sub(r'\W+', '_', pl).strip('_')
            key = f'p{pid}_{sanitized}' if sanitized else f'p{pid}_{idx}'
            lmfit_keys.append(key)
            lmfit_params.add(key, value=pv, min=pr[0], max=pr[1], vary=True)

        lmfit_result = lmfit.minimize(self.lmfit_residual, lmfit_params)

        if verbose:
            self._display_results(lmfit_result)

        values = np.array([lmfit_result.params[key].value for key in lmfit_keys])
        errors = np.array(
            [
                np.nan
                if lmfit_result.params[key].stderr is None
                else lmfit_result.params[key].stderr
                for key in lmfit_keys
            ]
        )
        covar = getattr(lmfit_result, 'covar', None)

        return self._finish_fit({'values': values, 'errors': errors, 'covar': covar}, savepath)

    def iminuit_cost(self, *theta):
        """iminuit-facing cost function; returns ``1e100`` when the stat is non-finite.

        The cost is ``-2 ln L``, plus ``-2 ln prior`` with :attr:`prior_penalty`.
        """

        cost = self.calc_stat(theta)

        if self.prior_penalty:
            cost += self.calc_prior_penalty(theta)

        if np.isfinite(cost):
            return float(cost)
        else:
            return 1e100

    def iminuit(self, ncall=10000, verbose=False, savepath=None):
        """Run iminuit's ``migrad`` + ``hesse`` + ``minos`` and bootstrap the result.

        Args:
            ncall: Approximate function-call budget for Migrad. Pass ``None``
                to use iminuit's automatic budget.
            verbose: Display the iminuit Migrad/Hesse/Minos diagnostic tables
                (silent when ``False``).
            savepath: Optional directory (created if missing) for persisted
                bootstrap samples and summary JSON.

        Returns:
            A :class:`~bayspec.infer.analyzer.Bootstrap`.

        Raises:
            ValueError: If ``ncall`` or ``verbose`` is invalid, or no parameter
                is free.
        """

        ncall = validate_scalar('ncall', ncall, int, allow_none=True, ge=1)
        if not isinstance(verbose, bool):
            raise ValueError(f'verbose is expected to be bool, got {type(verbose).__name__}')

        self._rebuild_free_caches()
        self._require_free_params()

        ranges = self._get_fit_ranges()
        minuit = self._make_minuit(self._clip_start_values(ranges), ranges)

        minuit.migrad(ncall=ncall)
        if not minuit.valid:
            if verbose:
                self._display_results(minuit)
            raise RuntimeError(f'Migrad did not converge: {minuit.fmin!r}')

        minuit.hesse()
        if not minuit.valid:
            if verbose:
                self._display_results(minuit)
            raise RuntimeError(f'Fit is invalid after Hesse: {minuit.fmin!r}')

        minuit.minos()

        if verbose:
            self._display_results(minuit)

        values = np.array([par.value for par in minuit.params])
        errors = np.array([par.error for par in minuit.params])
        minos_errors = np.array([par.merror for par in minuit.params])
        covar = None if minuit.covariance is None else np.asarray(minuit.covariance)
        maxlike_res = {
            'values': values,
            'errors': errors,
            'minos_errors': minos_errors,
            'covar': covar,
        }

        return self._finish_fit(maxlike_res, savepath)

    def profile(self, label, values, ncall=10000):
        """Profile the fit cost along one free parameter.

        The parameter ``label`` is fixed at each entry of ``values`` in turn
        and the other free parameters are re-fitted with iminuit's migrad.
        Each fit starts from the previous one, so the order of ``values`` is
        the scan direction (start where the data are well described, e.g. at
        the best fit). The other parameters are bounded and started as in
        :meth:`iminuit`; the profiled parameter is not bounded, but with
        :attr:`prior_penalty` its own prior is in the cost, so values outside
        that prior's support cost ``1e100``. The free parameters are restored
        to their values before the scan.

        Args:
            label: Free-parameter label, as in :attr:`free_plabels`, or an
                indexed label from :attr:`free_indexed_plabels` (such as
                ``'p2(log$A$)'``), which is required when two free
                parameters share a label.
            values: Values of that parameter, in scan order.
            ncall: Approximate migrad call budget per point.

        Returns:
            Array with the minimum cost at each value (``-2 ln L``, or
            ``-2 ln L - 2 ln prior`` with :attr:`prior_penalty`).

        Raises:
            ValueError: If ``label`` is not a free parameter, or is a plain
                label shared by several free parameters.
        """

        self._rebuild_free_caches()

        indexed_plabels = self.free_indexed_plabels
        if label in indexed_plabels:
            profile_idx = indexed_plabels.index(label)
        elif self.free_plabels.count(label) == 1:
            profile_idx = self.free_plabels.index(label)
        elif label in self.free_plabels:
            matches = [
                indexed
                for plain, indexed in zip(self.free_plabels, indexed_plabels, strict=True)
                if plain == label
            ]
            raise ValueError(f'{label} names several free parameters; pass one of {matches}')
        else:
            raise ValueError(f'{label} is not a free parameter')

        theta_before = list(self.free_pvalues)
        profile_name = self.clean_free_indexed_plabels[profile_idx]

        ranges = self._get_fit_ranges()
        ranges[profile_idx] = (-np.inf, np.inf)
        minuit = self._make_minuit(self._clip_start_values(ranges), ranges, fixed_name=profile_name)

        cost = []
        invalid = []
        try:
            for value in values:
                minuit.values[profile_name] = value
                minuit.migrad(ncall=ncall)
                cost.append(minuit.fval)
                if not minuit.valid:
                    invalid.append(value)
        finally:
            self.at_par(theta_before)

        if invalid:
            msg = f'migrad not valid at {len(invalid)} of {len(cost)} values of {label}'
            warnings.warn(msg, UserWarning, stacklevel=2)

        return np.array(cost)
