"""Post-fit analyzers for posterior samples and bootstrap ensembles.

:class:`SampleAnalyzer` absorbs an :class:`~bayspec.infer.infer.Infer`
instance, reads a 2D parameter-sample matrix, evaluates each draw, attaches
the draws to every free parameter's :class:`~bayspec.util.post.Post`, and
exposes point estimates, credible intervals, and model-selection scores.
Posterior analyzers also eagerly calculate WAIC; PSIS-LOO is explicitly opt-in.

:class:`Posterior` and :class:`Bootstrap` are thin subclasses that pick
which attribute of the underlying ``Infer`` carries the sample matrix.
"""

from collections import OrderedDict
from contextlib import contextmanager
import copy
from functools import wraps
import json
import os
import threading
import types
import warnings
from weakref import WeakKeyDictionary

import numpy as np
from scipy.special import logsumexp

from ..model import capture_xspec_state, xspec_state_context
from ..util.info import Info
from ..util.post import Post
from ..util.tools import clear_memoized, json_dump, memoized, sample_statistic
from .bayes import BayesInfer
from .infer import Infer
from .maxlike import MaxLikeFit


class SampleAnalyzer(Infer):
    """Wrap an :class:`Infer` with posterior-/bootstrap-driven summary views.

    The sample matrix is expected to have shape ``(nsample, nfree)`` and
    contain parameter draws only. Subclasses set :attr:`sample_attribute`
    to the instance attribute (``posterior_sample`` or ``bootstrap_sample``)
    that stores the matrix. Pointwise log-likelihood, total log-likelihood,
    log-prior, and log-probability samples are evaluated eagerly.

    Attributes:
        sample_attribute: Name of the source ``Infer`` attribute; set by
            each subclass.
        analyzer_type: Display label shown in :meth:`__str__`.
        save_prefix: File-name prefix used by :meth:`save`.
    """

    sample_attribute = None
    analyzer_type = 'Sample Analysis Results'
    save_prefix = 'sample'
    _INFER_TYPE = Infer
    _REPLAY_EXTRA_VIEWS = frozenset(
        {
            'residual',
            're_residual',
            'prior_list',
            'prior',
            'logprior',
            'pointwise_loglike',
            'loglike_list',
            'loglike',
            'stat_list',
            'stat',
            'pseudo_residual_list',
            'pseudo_residual',
            'all_stat',
        }
    )
    _IC_SCALES = ('log', 'negative_log', 'deviance')
    _ANALYZER_LOCKS = WeakKeyDictionary()
    _ANALYZER_LOCKS_GUARD = threading.Lock()

    def __init__(self, infer):
        """Absorb ``infer`` and populate the free-parameter posteriors.

        Args:
            infer: An :class:`Infer` instance whose sample matrix is
                stored under :attr:`sample_attribute`.

        Raises:
            TypeError: If ``infer`` is not an instance of the class's
                ``_INFER_TYPE`` (:class:`Infer` here).
            AttributeError/ValueError: If the sample matrix is missing
                or has the wrong shape.
        """

        self.infer = infer

    def _has_source_override(self, *names):
        """Return True if the source class overrides any ``Infer`` member in ``names``."""

        source_cls = type(self._infer)

        return any(getattr(source_cls, name) is not getattr(Infer, name) for name in names)

    def _calc_pointwise_loglike_sample(self):
        """Evaluate fitted-channel log-likelihoods for every parameter draw."""

        return np.vstack(
            [
                np.array(self._infer.calc_pointwise_loglike(theta), dtype=float, copy=True)
                for theta in self.param_sample
            ]
        )

    def _consume_precomputed_eval(self, source):
        """Consume and validate a precomputed ``(pw_loglike, logprior)`` pair."""

        precomputed = self.__dict__.pop('_precomputed_posterior_eval', None)
        source.__dict__.pop('_precomputed_posterior_eval', None)
        if not (isinstance(precomputed, tuple) and len(precomputed) == 3):
            return None

        cached_sample, cached_pw_loglike, cached_logprior = precomputed
        cached_sample = np.asarray(cached_sample, dtype=float)
        cached_pw_loglike = np.asarray(cached_pw_loglike, dtype=float)
        cached_logprior = np.asarray(cached_logprior, dtype=float)

        expected_npoint = (
            int(source.npoint) if self.Pair or self._has_source_override('npoint') else None
        )
        if (
            cached_sample.shape == self.param_sample.shape
            and np.array_equal(cached_sample, self.param_sample, equal_nan=True)
            and cached_pw_loglike.ndim == 2
            and cached_pw_loglike.shape[0] == len(self.param_sample)
            and cached_pw_loglike.shape[1] > 0
            and (expected_npoint is None or cached_pw_loglike.shape[1] == expected_npoint)
            and cached_logprior.shape == (len(self.param_sample),)
        ):
            return cached_pw_loglike.copy(), cached_logprior.copy()

        return None

    def _calc_logprior_sample(self):
        """Evaluate the joint log-prior for every parameter draw."""

        return np.asarray(
            [self._infer.calc_logprior(theta) for theta in self.param_sample], dtype=float
        )

    def _check_sample(self):
        """Load parameter draws and eagerly evaluate their probability terms."""

        clear_memoized(self)

        if self.sample_attribute is None:
            raise AttributeError('sample_attribute is not defined')

        sample = getattr(self, self.sample_attribute, None)
        if sample is None:
            raise AttributeError(f'{self.sample_attribute} is not available')

        sample = np.asarray(sample, dtype=float)
        if sample.ndim != 2:
            raise ValueError(f'{self.sample_attribute} is expected to be a 2D array')

        if sample.shape[1] != self.free_nparams:
            raise ValueError(
                f'{self.sample_attribute} is expected to have {self.free_nparams} columns'
            )

        self.param_sample = sample.copy()

        source = self._infer
        cached = self._consume_precomputed_eval(source)
        if cached is not None:
            self.pointwise_loglike_sample, self.logprior_sample = cached

        custom_ll = self._has_source_override('calc_loglike')
        custom_lp = self._has_source_override('calc_logprob')
        if cached is None or custom_ll or custom_lp:
            par_now = [par.val for par in source.free_par.values()]
            try:
                if cached is None:
                    self.pointwise_loglike_sample = self._calc_pointwise_loglike_sample()
                    self.logprior_sample = self._calc_logprior_sample()
                self.loglike_sample = (
                    np.asarray([source.calc_loglike(th) for th in self.param_sample], dtype=float)
                    if custom_ll
                    else np.sum(self.pointwise_loglike_sample, axis=1)
                )
                self.logprob_sample = (
                    np.asarray([source.calc_logprob(th) for th in self.param_sample], dtype=float)
                    if custom_lp
                    else self.loglike_sample + self.logprior_sample
                )
            finally:
                source.at_par(par_now)
        else:
            self.loglike_sample = np.sum(self.pointwise_loglike_sample, axis=1)
            self.logprob_sample = self.loglike_sample + self.logprior_sample

        self._npoint_snapshot = int(self.pointwise_loglike_sample.shape[1])

    def _install_eval_clone(self, eval_infer, live_infer, *, copy_posts=True):
        """Bind isolated ``eval_infer`` state onto ``self`` and keep ``live_infer``."""

        skip_keys = {'mcmc_chain', 'posterior_sample', 'bootstrap_sample'}
        for key, val in eval_infer.__dict__.items():
            if key not in skip_keys:
                self.__dict__[key] = val
        self._eval_infer = eval_infer
        self._infer = live_infer
        if copy_posts:
            self._posts = [pr.post for pr in self._free_par.values()]
        self._live_data = list(live_infer.Data)
        # deep copy: the rebn getter returns the unit's own dict, which a caller may edit
        self._synced_rebn = {
            (i, key): copy.deepcopy(unit.rebn)
            for i, data in enumerate(self._live_data)
            for key, unit in data.data.items()
        }
        self._xspec_snapshot = capture_xspec_state()

    def _has_custom_likelihood(self):
        """Return True when a likelihood callback or override applies, or no pair exists."""

        return (
            self._loglike_func is not None
            or self._has_source_override('calc_pointwise_loglike', 'calc_loglike')
            or not self.Pair
        )

    def _build_custom_stat_snapshot(self):
        """Build a summary stat table when a custom likelihood callback is active."""

        best_stat = -2.0 * float(self.max_loglike)
        npt = int(self.npoint)
        dof = int(self.dof)

        return OrderedDict(
            [
                ('Data', ['Custom', 'Total']),
                ('Model', ['Custom', 'Total']),
                ('Statistic', ['custom_loglike', 'stat/dof']),
                ('Value', [best_stat, f'{best_stat:.3f}/{dof:d}']),
                ('Bins', [npt, npt]),
            ]
        )

    def _get_lock(self):
        """Return a per-analyzer re-entrant lock stored outside ``__dict__``."""

        with SampleAnalyzer._ANALYZER_LOCKS_GUARD:
            lock = SampleAnalyzer._ANALYZER_LOCKS.get(self)
            if lock is None:
                lock = threading.RLock()
                SampleAnalyzer._ANALYZER_LOCKS[self] = lock

            return lock

    def _sync_live_rebin(self):
        """Copy post-fit display rebinning tweaks from live ``Data`` onto this snapshot."""

        if '_live_data' not in self.__dict__:
            return

        synced = self._synced_rebn
        for i, (live_data, own_data) in enumerate(zip(self._live_data, self.Data, strict=False)):
            for key, live_unit in live_data.data.items():
                own_unit = own_data.data.get(key)
                if own_unit is None:
                    continue
                cur_rebn = live_unit.rebn
                if synced.get((i, key)) != cur_rebn:
                    synced[(i, key)] = cur_rebn
                    if own_unit.rebn != cur_rebn:
                        own_unit.rebn = cur_rebn

    @contextmanager
    def _replay_state(self, theta=None):
        """Evaluate on this analyzer's isolated snapshot and restore its parameter vector."""

        with self._get_lock():
            self._sync_live_rebin()
            with xspec_state_context(getattr(self, '_xspec_snapshot', None)):
                if theta is None:
                    yield
                else:
                    saved = [pr.val for pr in self._free_par.values()]
                    try:
                        self.at_par(theta)
                        yield
                    finally:
                        self.at_par(saved)

    def _capture_stat_snapshot(self):
        """Freeze the fit-statistic table without evaluating custom likelihoods."""

        if self._has_custom_likelihood():
            self._stat_snapshot = self._build_custom_stat_snapshot()
            return

        with self._replay_state(theta=self.par_best):
            self._stat_snapshot = OrderedDict((k, list(v)) for k, v in self.all_stat.items())

    @staticmethod
    def _preserve_external_attr(val, memo):
        """Deepcopy ``val`` when supported, or share external non-bayspec handles as-is."""

        if id(val) in memo or val is None or isinstance(val, (int, float, bool, str, bytes)):
            return
        mod = getattr(type(val), '__module__', '') or ''
        if mod.startswith('bayspec.') or isinstance(val, (dict, list, tuple, set)):
            return
        try:
            memo[id(val)] = copy.deepcopy(val, memo)
        except (TypeError, copy.Error):
            memo[id(val)] = val

    @staticmethod
    def _share_data_arrays(obj, memo):
        """Share every ndarray on ``obj`` (direct or in a list/tuple) via ``memo``."""

        for val in vars(obj).values():
            for item in val if isinstance(val, (list, tuple)) else (val,):
                if isinstance(item, np.ndarray):
                    memo[id(item)] = item

    @classmethod
    def _clone_infer_snapshot(cls, infer):
        """Clone ``infer`` into an isolated snapshot while sharing read-only data arrays.

        The data layer replaces its arrays (inputs and cached properties) wholesale and never
        writes into them, so every array held by a ``Data``, its units, or their components is
        shared.
        """

        memo = {}
        for key, val in infer.__dict__.items():
            if key in ('mcmc_chain', 'posterior_sample', 'bootstrap_sample') or isinstance(
                val, types.ModuleType
            ):
                memo[id(val)] = val
            else:
                cls._preserve_external_attr(val, memo)

        for md in infer.Model:
            for mo in md.mdicts.values():
                for val in vars(mo).values():
                    cls._preserve_external_attr(val, memo)

        for data in infer.Data:
            cls._share_data_arrays(data, memo)
            for unit in data.data.values():
                cls._share_data_arrays(unit, memo)
                for comp in vars(unit).values():
                    if type(comp).__module__.startswith('bayspec.data.'):
                        cls._share_data_arrays(comp, memo)
                        if hasattr(comp, '_balrog_drm'):
                            cls._preserve_external_attr(comp._balrog_drm, memo)

        return copy.deepcopy(infer, memo)

    def _capture_snapshot(self):
        """Detach an isolated evaluation clone from ``self._infer`` and freeze summaries."""

        source_infer = self._infer
        eval_infer = SampleAnalyzer._clone_infer_snapshot(source_infer)
        self._install_eval_clone(eval_infer, source_infer)
        self._capture_stat_snapshot()

    @property
    def _ranking_sample(self):
        """Per-draw score used for ``Post.best`` and best-CI selection."""

        raise NotImplementedError

    def _allot_best_ci(self, q=0.6827):
        """Pick the highest-probability draw that lies within every ``q``-interval.

        Args:
            q: Central credible level (0-1) that the chosen draw must
                satisfy on every dimension simultaneously.
        """

        argsort = np.argsort(self._ranking_sample)[::-1]
        interval = np.asarray(self.par_interval(q), dtype=float)
        param_sample = np.asarray(self.param_sample, dtype=float)
        inside = np.all((param_sample >= interval[:, 0]) & (param_sample <= interval[:, 1]), axis=1)
        candidates = argsort[inside[argsort]]
        if candidates.size == 0:
            return

        for post, value in zip(self._posts, param_sample[candidates[0]], strict=False):
            post.best_ci = value

    def _allot_post(self):
        """Attach a :class:`Post` to every free parameter and seed the best-fit CI."""

        for par in self.par.values():
            par.post = None

        self._posts = []
        for i in range(self.free_nparams):
            post = Post(self.param_sample[:, i], self._ranking_sample)
            self._posts.append(post)
            self.free_par[i + 1].post = post

        self._allot_best_ci(q=0.6827)
        self.at_par(self.par_best)

    @property
    def infer(self):

        return self._infer

    @infer.setter
    def infer(self, new_infer):
        """Absorb ``new_infer``, then load its sample matrix and wire up posteriors.

        Raises:
            TypeError: If ``new_infer`` is not an instance of ``_INFER_TYPE``,
                so a Posterior cannot be rebound to a MaxLikeFit or the reverse.
            AttributeError/ValueError: If the sample matrix is missing or
                has the wrong shape.
        """

        if not isinstance(new_infer, self._INFER_TYPE):
            raise TypeError(f'expected an instance of {self._INFER_TYPE.__name__}')

        new_infer._sync_free()

        old_dict = self.__dict__.copy()
        old_bound = set(old_dict.get('_bound_keys', ()))
        base_keys = set(old_dict) - old_bound
        seen = {}
        stack = list(new_infer.par.values())
        while stack:
            cur = stack.pop()
            if id(cur) in seen:
                continue
            mates = set(cur.mates)
            seen[id(cur)] = (cur, cur.val, mates, cur.post)
            stack.extend(mates)
        old_pars = list(seen.values())

        try:
            for key in old_bound | {
                '_npoint_snapshot',
                '_stat_snapshot',
                '_max_loglike_snapshot',
                '_synced_rebn',
            }:
                self.__dict__.pop(key, None)
            clear_memoized(self)

            self._infer = new_infer
            self.__dict__.update(new_infer.__dict__)

            self._check_sample()
            self._allot_post()
            self._capture_snapshot()
            self._bound_keys = (set(self.__dict__) - base_keys) | {'_bound_keys'}
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(old_dict)
            for pr, _, _, _ in old_pars:
                pr.mates = set()
            for pr, val, _, _ in old_pars:
                pr.val = val
            for pr, _, mset, post in old_pars:
                pr.mates = mset
                pr.post = post
            raise

    def _backfill_legacy_state(self):
        """Migrate v0.4.6 analyzer archives into isolated evaluation snapshots."""

        if (
            '_posts' not in self.__dict__
            and hasattr(self, 'param_sample')
            and hasattr(self, '_free_nparams')
        ):
            self._posts = [
                Post(self.param_sample[:, i], self._ranking_sample)
                for i in range(self._free_nparams)
            ]
            self._allot_best_ci(q=0.6827)
            if hasattr(self, '_allot_truth'):
                self._allot_truth()

        if '_npoint_snapshot' not in self.__dict__ and hasattr(self, 'pointwise_loglike_sample'):
            self._npoint_snapshot = int(self.pointwise_loglike_sample.shape[1])

        if (
            hasattr(self, '_allot_truth')
            and '_max_loglike_snapshot' not in self.__dict__
            and hasattr(self, 'loglike_sample')
            and len(self.loglike_sample) > 0
        ):
            self._max_loglike_snapshot = float(self.loglike_sample[0])

        if (
            '_eval_infer' not in self.__dict__
            and hasattr(self, 'Model')
            and hasattr(self, 'Data')
            and all(getattr(u, '__dict__', None) for d in self.Data for u in d.data.values())
        ):
            live_infer = self._infer
            live_vals = [pr.val for pr in self._free_par.values()]
            snap_theta = self.par_truth if hasattr(self, '_allot_truth') else self.par_best
            try:
                self.at_par(snap_theta)
                eval_infer = SampleAnalyzer._clone_infer_snapshot(live_infer)
            finally:
                self.at_par(live_vals)
            self._install_eval_clone(eval_infer, live_infer, copy_posts=False)
            if '_stat_snapshot' not in self.__dict__:
                self._capture_stat_snapshot()

    def __setstate__(self, state):
        self.__dict__.update(state)
        if '_eval_infer' not in self.__dict__ or '_posts' not in self.__dict__:
            self._backfill_legacy_state()

    @property
    def pairs(self):
        """Read-only copy of the paired ``(Data, Model)`` tuples."""

        return list(self._pairs)

    @pairs.setter
    def pairs(self, new_pairs):
        """Reject in-place pair replacement on a completed analyzer."""

        raise RuntimeError(
            'Cannot replace pairs on a completed SampleAnalyzer; '
            'assign a new Infer via analyzer.infer = new_infer or create a new analyzer.'
        )

    def append(self, *pair):
        """Reject in-place pair appending on a completed analyzer."""

        raise RuntimeError(
            'Cannot append pairs to a completed SampleAnalyzer; modify the source Infer and create a new analyzer.'
        )

    def _sync_free(self):
        """Completed analyzers preserve their snapshot and never rebind on config edits."""

        return

    def _rebuild_free_caches(self):
        """Completed analyzers preserve their snapshot and never rebind free parameters."""

        return

    @property
    def par_statistic(self):
        """Mean, median, and 1/2/3-sigma and 90% intervals of :attr:`param_sample`."""

        return sample_statistic(self.param_sample)

    @property
    def par_mean(self):
        """Per-parameter posterior means drawn from each :class:`Post`."""

        return [post.mean for post in self._posts]

    @property
    def par_median(self):
        """Per-parameter posterior medians."""

        return [post.median for post in self._posts]

    @property
    def par_best(self):
        """Per-parameter draws with the highest analyzer ranking score."""

        return [post.best for post in self._posts]

    @property
    def par_best_ci(self):
        """Per-parameter draw selected via :meth:`_allot_best_ci`."""

        return [post.best_ci for post in self._posts]

    @property
    def par_truth(self):
        """Per-parameter truth value stored in each :class:`Post`, or ``None``."""

        return [post.truth for post in self._posts]

    def par_quantile(self, q):
        """Per-parameter ``q``-quantile of the posterior.

        Args:
            q: Probability or array of probabilities in ``[0, 1]``.
        """

        return [post.quantile(q) for post in self._posts]

    def par_interval(self, q):
        """Per-parameter central ``q``-credible interval."""

        return [post.interval(q) for post in self._posts]

    @property
    def par_Isigma(self):
        """Per-parameter one-sigma credible interval."""

        return [post.Isigma for post in self._posts]

    @property
    def par_IIsigma(self):
        """Per-parameter two-sigma credible interval."""

        return [post.IIsigma for post in self._posts]

    @property
    def par_IIIsigma(self):
        """Per-parameter three-sigma credible interval."""

        return [post.IIIsigma for post in self._posts]

    @property
    def par_ninety_percent(self):
        """Per-parameter 90% credible interval."""

        return [post.ninety_percent for post in self._posts]

    def par_error(self, par, q=0.6827):
        """Per-parameter asymmetric errors of ``par`` against the ``q``-interval.

        Args:
            par: Sequence of per-parameter point estimates.
            q: Central credible level.

        Returns:
            List of ``[lower_error, upper_error]`` pairs aligned with
            ``par``.
        """

        ci = self.par_interval(q)

        return [np.diff([c[0], p, c[1]]).tolist() for p, c in zip(par, ci, strict=False)]

    @property
    def npoint(self):
        """Total number of fitted data points captured when this analyzer was built."""

        snapshot = getattr(self, '_npoint_snapshot', None)
        if snapshot is not None:
            return snapshot

        return super().npoint

    @property
    def max_loglike(self):
        """Maximum log-likelihood among samples."""

        return float(np.max(self.loglike_sample))

    @property
    def aic(self):
        """Akaike information criterion ``AIC = -2 ln L + 2 k``."""

        return -2 * self.max_loglike + 2 * self.free_nparams

    @property
    def aicc(self):
        """Finite-sample corrected AIC; NaN (undefined) when ``npoint <= k + 1``."""

        denominator = self.npoint - self.free_nparams - 1
        if denominator <= 0:
            return np.nan

        return self.aic + 2 * self.free_nparams * (self.free_nparams + 1) / denominator

    @property
    def bic(self):
        """Bayesian information criterion ``BIC = -2 ln L + k ln n``."""

        return -2 * self.max_loglike + self.free_nparams * np.log(self.npoint)

    @property
    def all_IC(self):
        """Ordered dictionary of AIC/AICc/BIC values."""

        all_IC = OrderedDict()
        all_IC['AIC'] = self.aic
        all_IC['AICc'] = self.aicc
        all_IC['BIC'] = self.bic

        return all_IC

    @staticmethod
    def _format_ic(value, error=None, *, as_text=False):
        """Return a JSON-safe scalar, or three-decimal table text with uncertainty."""

        if value is None:
            return None
        if as_text:
            if error is None:
                return f'{value:.3f}'
            return f'{value:.3f} ± {error:.3f}'

        value = float(value)
        if np.isnan(value):
            return None
        if np.isinf(value):
            return 'Infinity' if value > 0 else '-Infinity'
        return value

    @property
    def ic_criteria(self):
        """Machine-readable criteria and basic fit metadata.

        ``criteria`` contains unrounded values and optimization directions.
        Callers must ensure that compared fits use the same data, comparable
        likelihoods, and the same channel ordering for pointwise comparisons.

        Missing or undefined numbers are ``None``; infinities are the strings
        ``'Infinity'`` and ``'-Infinity'`` so the bundle is valid JSON.
        """

        criteria = {
            name: {'value': self._format_ic(getattr(self, name.lower())), 'higher_is_better': False}
            for name in ('AIC', 'AICc', 'BIC')
        }

        return {
            'analyzer': type(self).__name__,
            'n_params': int(self.free_nparams),
            'n_data_points': int(self.npoint),
            'n_samples': int(self.param_sample.shape[0]),
            'sampler_type': getattr(self, 'sampler_type', None),
            'criteria': criteria,
        }

    @staticmethod
    def _reshape_draws(values, sampler_type, nwalkers=None):
        """Arrange flattened samples as ``(chain, draw, ...)`` for ArviZ."""

        values = np.asarray(values)
        if sampler_type != 'mcmc':
            return values[None, ...]

        if nwalkers is None or values.shape[0] % nwalkers != 0:
            raise ValueError('flattened emcee samples are incompatible with mcmc_chain')

        ndraw = values.shape[0] // nwalkers
        shape = (ndraw, nwalkers, *values.shape[1:])

        return values.reshape(shape).swapaxes(0, 1)

    def to_arviz(self):
        """Return posterior draws and pointwise likelihood as ArviZ data."""

        sampler_type = getattr(self, 'sampler_type', 'independent')
        nwalkers = self.mcmc_chain.shape[1] if sampler_type == 'mcmc' else None
        reshaped_param_sample = self._reshape_draws(self.param_sample, sampler_type, nwalkers)
        reshaped_loglike_sample = self._reshape_draws(
            self.pointwise_loglike_sample, sampler_type, nwalkers
        )

        import arviz as az

        return az.from_dict(
            posterior={'theta': reshaped_param_sample},
            log_likelihood={'obs': reshaped_loglike_sample},
            coords={
                'parameter': list(self.clean_free_indexed_plabels),
                'observation': np.arange(reshaped_loglike_sample.shape[-1]),
            },
            dims={'theta': ['parameter'], 'obs': ['observation']},
        )

    def _replay_call(self, name, theta):
        """Call the eval clone's ``name(theta)`` with ``theta`` applied to the snapshot."""

        with self._replay_state(theta=theta):
            return getattr(self._eval_infer, name)(theta)

    def prior_transform(self, cube):
        """Transform unit-cube ``cube`` to parameter space under snapshot replay."""

        with self._replay_state():
            return np.array(self._eval_infer.prior_transform(cube), copy=True)

    def calc_logprior(self, theta):
        """Evaluate the log-prior at ``theta`` under this analyzer's snapshot."""

        return self._replay_call('calc_logprior', theta)

    def calc_pointwise_loglike(self, theta):
        """Evaluate fitted-channel log-likelihoods at ``theta`` under snapshot replay."""

        return self._replay_call('calc_pointwise_loglike', theta)

    def calc_loglike(self, theta):
        """Evaluate the total log-likelihood at ``theta`` under snapshot replay."""

        return self._replay_call('calc_loglike', theta)

    def calc_logprob(self, theta):
        """Evaluate the unnormalised log-posterior at ``theta`` under snapshot replay."""

        return self._replay_call('calc_logprob', theta)

    def calc_stat(self, theta):
        """Evaluate the summed fit statistic at ``theta`` under snapshot replay."""

        return self._replay_call('calc_stat', theta)

    def calc_pseudo_residual(self, theta):
        """Evaluate the pseudo-residual vector at ``theta`` under snapshot replay."""

        return self._replay_call('calc_pseudo_residual', theta)

    @staticmethod
    def _wrap_replay_property(base_prop):
        """Wrap a read-only ``Infer`` view property so accesses replay snapshot state."""

        fget = base_prop.fget

        @wraps(fget)
        def getter(self):
            with self._replay_state():
                return fget(self)

        return property(getter, doc=base_prop.__doc__)

    @classmethod
    def _bind_replay_properties(cls):
        """Bind inherited ``Infer`` evaluation properties to run inside ``_replay_state``."""

        for name, attr in Infer.__dict__.items():
            if not isinstance(attr, property) or attr.fset is not None or name in cls.__dict__:
                continue
            is_spec_view = name.startswith(('data_', 'model_')) and name not in (
                'data_names',
                'model_exprs',
            )
            if is_spec_view or name in cls._REPLAY_EXTRA_VIEWS:
                setattr(cls, name, cls._wrap_replay_property(attr))

    @property
    def free_par_info(self):
        """Tabular :class:`Info` of free parameters with posterior summaries."""

        free_params = self._build_par_columns(self.free_params, 'Prior', 'Value')

        if None not in self.par_truth:
            free_params['Truth'] = self.par_truth

        free_params['Mean'] = self.par_mean
        free_params['Median'] = self.par_median
        free_params['Best'] = self.par_best
        free_params['1sigma Best'] = self.par_best_ci
        free_params['1sigma CI'] = ['[{:.3f}, {:.3f}]'.format(*tuple(ci)) for ci in self.par_Isigma]
        free_params['90% CI'] = [
            '[{:.3f}, {:.3f}]'.format(*tuple(ci)) for ci in self.par_ninety_percent
        ]

        return Info.from_dict(free_params)

    @property
    def stat_info(self):
        """Tabular :class:`Info` of the fit statistic evaluated at the best fit."""

        snapshot = getattr(self, '_stat_snapshot', None)
        if snapshot is not None:
            return Info.from_dict(OrderedDict((k, list(v)) for k, v in snapshot.items()))

        with self._replay_state(theta=self.par_best):
            all_stat = self.all_stat.copy()

        return Info.from_dict(all_stat)

    @property
    def IC_info(self):
        """Tabular :class:`Info` view of :attr:`all_IC`."""

        all_IC = self.all_IC.copy()

        return Info.from_dict(all_IC)

    def save(self, savepath):
        """Dump summary tables and a machine-readable IC bundle.

        Args:
            savepath: Directory path (``str`` or path-like). Created if missing.
        """

        savepath = os.fspath(savepath)
        if not os.path.exists(savepath):
            os.makedirs(savepath)

        json_dump(
            self.free_par_info.data_list_dict, savepath + f'/{self.save_prefix}_free_par.json'
        )
        json_dump(self.stat_info.data_list_dict, savepath + f'/{self.save_prefix}_stat.json')
        json_dump(self.IC_info.data_list_dict, savepath + f'/{self.save_prefix}_IC.json')
        json_dump(self.ic_criteria, savepath + f'/{self.save_prefix}_ic_criteria.json')

    def __str__(self):

        return (
            f'*** {self.analyzer_type} ***\n'
            f'*** Parameters ***\n'
            f'{self.free_par_info.text_table}\n'
            f'*** Statistics ***\n'
            f'{self.stat_info.text_table}\n'
            f'*** Information Criteria ***\n'
            f'{self.IC_info.text_table}'
        )

    def __repr__(self):

        return self.__str__()

    def _repr_html_(self):

        return (
            f'{self.free_par_info.html_style}'
            f'<details open>'
            f'<summary style="margin-bottom: 10px;"><b>{self.analyzer_type}</b></summary>'
            f'<details open style="margin-top: 10px;">'
            f'<summary style="margin-bottom: 10px;"><b>Parameters</b></summary>'
            f'{self.free_par_info.html_table}'
            f'</details>'
            f'<details open style="margin-top: 10px;">'
            f'<summary style="margin-bottom: 10px;"><b>Statistics</b></summary>'
            f'{self.stat_info.html_table}'
            f'</details>'
            f'<details open style="margin-top: 10px;">'
            f'<summary style="margin-bottom: 10px;"><b>Information Criteria</b></summary>'
            f'{self.IC_info.html_table}'
            f'</details>'
            f'</details>'
        )


SampleAnalyzer._bind_replay_properties()


class Posterior(SampleAnalyzer):
    """Analyzer specialised for Bayesian posterior samples."""

    sample_attribute = 'posterior_sample'
    analyzer_type = 'Posterior Results'
    save_prefix = 'post'
    _INFER_TYPE = BayesInfer
    _SAMPLER_TYPES = types.MappingProxyType(
        {
            'multinest': 'nested',
            'nautilus': 'nested',
            'ultranest': 'nested',
            'dynesty': 'nested',
            'emcee': 'mcmc',
        }
    )

    def __init__(self, infer):
        """Absorb a :class:`BayesInfer` and attach its ``posterior_sample``.

        Raises:
            TypeError: If ``infer`` is not a :class:`BayesInfer`.
        """

        super().__init__(infer)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                'ignore',
                message='For one or more samples the posterior variance.*',
                category=UserWarning,
            )
            warnings.filterwarnings(
                'ignore',
                message=r'^overflow encountered in .*',
                category=RuntimeWarning,
            )
            warnings.filterwarnings(
                'ignore',
                message=r'^divide by zero encountered in .*',
                category=RuntimeWarning,
            )

            self.waic()

    @property
    def _ranking_sample(self):
        """Log-posterior values used to rank posterior draws."""

        return self.logprob_sample

    def _warn_power_likelihood(self):
        """Warn when predictive criteria describe a weighted power likelihood."""

        if self.has_nonunit_weights:
            warnings.warn(
                'WAIC/LOO with non-unit data weights describes a power likelihood; '
                'the usual independent-observation interpretation does not apply literally.',
                UserWarning,
                stacklevel=3,
            )

    @classmethod
    def _validate_ic_scale(cls, scale):
        """Return ``scale`` lowercased after checking it is an ArviZ scale.

        Raises:
            ValueError: If ``scale`` is not ``'log'``, ``'negative_log'`` or
                ``'deviance'`` (case-insensitive).
        """

        normalized = scale.lower() if isinstance(scale, str) else scale
        if normalized not in cls._IC_SCALES:
            raise ValueError(f'scale should be one of {", ".join(cls._IC_SCALES)}, got {scale!r}')

        return normalized

    @memoized
    def waic(self, scale='log', pointwise=True):
        """Compute WAIC from fitted-channel log-likelihoods using ArviZ.

        The default full result is calculated during initialization. Results
        are cached separately for each normalized argument combination.

        Args:
            scale: ArviZ output scale: ``'log'``, ``'negative_log'``, or
                ``'deviance'``. Log scale is larger-is-better.
            pointwise: Include the per-channel ``waic_i`` values.

        Raises:
            ValueError: If ``scale`` is not one of the ArviZ scales.
        """

        import arviz as az

        scale = self._validate_ic_scale(scale)
        self._warn_power_likelihood()

        return az.waic(self.to_arviz(), var_name='obs', scale=scale, pointwise=pointwise)

    @memoized
    def loo(self, scale='log', pointwise=True, reff=None):
        """Compute PSIS-LOO and Pareto-k diagnostics using ArviZ.

        Computed only on explicit calls, never by initialization, display, or
        export. Results are cached separately for each normalized argument combination. Channels
        with numerically constant likelihood use raw importance sampling because
        their zero-width weight distribution has no Pareto tail to fit. Failed
        PSIS calculations also fall back to raw importance sampling, but retain
        a warning that their LOO estimates are unreliable.

        Args:
            scale: ArviZ output scale: ``'log'``, ``'negative_log'``, or
                ``'deviance'``. Log scale is larger-is-better.
            pointwise: Include per-channel ``loo_i`` and ``pareto_k`` values.
            reff: Relative MCMC efficiency. Equal-weight samples from any
                nested sampler default to one; emcee samples let ArviZ
                estimate it.

        Raises:
            ValueError: If ``scale`` is not one of the ArviZ scales, or there
                are fewer than 2 posterior samples.
        """

        import arviz as az

        scale = self._validate_ic_scale(scale)
        self._warn_power_likelihood()

        if reff is None and getattr(self, 'sampler_type', None) == 'nested':
            reff = 1.0

        idata = self.to_arviz()
        loglike = np.asarray(self.pointwise_loglike_sample, dtype=float)
        scale_value = {'log': 1, 'negative_log': -1, 'deviance': -2}[scale]

        n_samples, n_data_points = loglike.shape
        if n_samples < 2:
            raise ValueError(f'LOO needs at least 2 posterior samples, got {n_samples}')
        nearly_constant = np.ptp(loglike, axis=0) <= np.sqrt(np.finfo(float).eps)
        psis_failed = np.zeros(n_data_points, dtype=bool)
        loo_i_values = np.empty(n_data_points, dtype=float)
        pareto_k_values = np.full(n_data_points, np.nan, dtype=float)
        psis_channels = np.flatnonzero(~nearly_constant)

        if psis_channels.size:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    'ignore',
                    message=r'^(divide by zero|invalid value) encountered in .*',
                    category=RuntimeWarning,
                    module=r'arviz\.stats\.stats',
                )
                warnings.filterwarnings(
                    'ignore',
                    message='Estimated shape parameter of Pareto distribution.*',
                    category=UserWarning,
                )
                psis_result = az.loo(
                    idata.isel(observation=psis_channels),
                    var_name='obs',
                    scale=scale,
                    pointwise=True,
                    reff=reff,
                )

            psis_loo_i = np.asarray(psis_result.loo_i)
            psis_pareto_k = np.asarray(psis_result.pareto_k)
            undefined_pareto_k = np.isnan(psis_pareto_k) | np.isneginf(psis_pareto_k)
            failed = ~np.isfinite(psis_loo_i) | undefined_pareto_k
            psis_failed[psis_channels[failed]] = True

            accepted = ~failed
            accepted_channels = psis_channels[accepted]
            loo_i_values[accepted_channels] = psis_loo_i[accepted]
            diagnosed = accepted | np.isposinf(psis_pareto_k)
            pareto_k_values[psis_channels[diagnosed]] = psis_pareto_k[diagnosed]

        if nearly_constant.any():
            warnings.warn(
                f'PSIS tail fitting was skipped for {nearly_constant.sum()} channels with nearly '
                'constant log-likelihood; raw importance weights were used and their Pareto-k '
                'values are undefined.',
                UserWarning,
                stacklevel=2,
            )

        if psis_failed.any():
            warnings.warn(
                f'PSIS-LOO failed for {psis_failed.sum()} channels; raw importance weights '
                'were used as a fallback. Their LOO estimates are unreliable.',
                UserWarning,
                stacklevel=2,
            )

        log_n_samples = np.log(n_samples)
        lppd_i = logsumexp(loglike, axis=0) - log_n_samples

        fallback = nearly_constant | psis_failed
        fallback_loglike = loglike[:, fallback]
        raw_loo_i = -(logsumexp(-fallback_loglike, axis=0) - log_n_samples)
        loo_i_values[fallback] = scale_value * raw_loo_i

        elpd_loo = np.sum(loo_i_values)
        loo_se = np.sqrt(n_data_points * np.var(loo_i_values))
        p_loo = np.sum(lppd_i - loo_i_values / scale_value)
        good_k = min(1 - 1 / np.log10(n_samples), 0.7)
        high_k = bool(np.any(pareto_k_values > good_k))
        warn_mg = high_k or bool(psis_failed.any())

        if high_k:
            warnings.warn(
                f'Estimated shape parameter of Pareto distribution is greater than {good_k:.2f} '
                'for one or more samples. Importance sampling may be unreliable for those '
                'observations.',
                UserWarning,
                stacklevel=2,
            )

        entries = [
            ('elpd_loo', elpd_loo),
            ('se', loo_se),
            ('p_loo', p_loo),
            ('n_samples', n_samples),
            ('n_data_points', n_data_points),
            ('warning', warn_mg),
        ]
        if pointwise:
            template = idata.log_likelihood['obs'].isel(chain=0, draw=0, drop=True)
            entries += [
                ('loo_i', template.copy(data=loo_i_values).rename('loo_i')),
                ('pareto_k', template.copy(data=pareto_k_values).rename('pareto_shape')),
            ]
        entries += [('scale', scale), ('good_k', good_k)]
        if pointwise:
            entries += [
                ('nearly_constant', template.copy(data=nearly_constant).rename('nearly_constant')),
                ('psis_failed', template.copy(data=psis_failed).rename('psis_failed')),
            ]
        index, data = zip(*entries, strict=True)

        return az.ELPDData(data=list(data), index=list(index))

    @property
    def lnZ(self):
        """Log-evidence supplied by the nested sampler, or ``None``."""

        return getattr(self, 'logevidence', None)

    @property
    def lnZ_err(self):
        """Nested-sampler uncertainty on :attr:`lnZ`, or ``None``."""

        return getattr(self, 'logevidence_err', None)

    @property
    def all_IC(self):
        """AIC-family scores, WAIC, and evidence; LOOIC is never included."""

        waic = self.waic()

        all_IC = super().all_IC
        all_IC['WAIC'] = self._format_ic(-2.0 * waic.elpd_waic, 2.0 * waic.se, as_text=True)
        all_IC['lnZ'] = self._format_ic(self.lnZ, self.lnZ_err, as_text=True)

        return all_IC

    @property
    def ic_criteria(self):
        """Include WAIC, evidence, and their comparison diagnostics.

        LOOIC is always omitted, even after an explicit :meth:`loo` call.
        WAIC ``value``, ``error``, and ``pointwise`` use deviance scale
        (``-2 * ELPD``); smaller is better. ``lnZ`` is on natural-log scale
        and larger is better. Its ``error`` is the nested-sampling evidence
        uncertainty, not the predictive criteria's data-based standard error.
        ``penalty`` stores the effective parameter count (p_waic);
        its contribution on deviance scale is twice this value.
        """

        bundle = super().ic_criteria
        criteria = bundle['criteria']

        waic = self.waic()
        criteria['WAIC'] = {
            'value': self._format_ic(-2.0 * waic.elpd_waic),
            'error': self._format_ic(2.0 * waic.se),
            'scale': 'deviance',
            'higher_is_better': False,
            'penalty': self._format_ic(waic.p_waic),
            'warning': bool(waic.warning),
            'pointwise': [self._format_ic(value) for value in -2.0 * np.asarray(waic.waic_i)],
        }

        criteria['lnZ'] = {
            'value': self._format_ic(self.lnZ),
            'error': self._format_ic(self.lnZ_err),
            'scale': 'log',
            'higher_is_better': True,
        }

        return bundle

    @staticmethod
    def _read_json(path):

        with open(path) as f:
            return json.load(f)

    @classmethod
    def _read_sampler_outputs(cls, savepath, sampler, ins):
        """Read a finished run's sample and evidence; see :meth:`load` for the files."""

        prefix = os.path.join(os.fspath(savepath), '1-')
        sample_path = prefix + 'posterior_sample.txt'
        if not os.path.exists(sample_path):
            raise FileNotFoundError(f'no {sampler} output: {sample_path} is missing')
        outputs = {'posterior_sample': np.loadtxt(sample_path, ndmin=2)}

        if sampler == 'emcee':
            with np.load(prefix + '.npz') as archive:
                chain = archive['chain']
            discard = cls._read_json(prefix + 'discard.json')
            if chain.ndim != 3:
                raise ValueError(
                    f'emcee chain should be (nstep, nwalkers, ndim), got {chain.shape}'
                )
            if not 0 <= discard < chain.shape[0]:
                raise ValueError(f'discard {discard} outside the chain of {chain.shape[0]} steps')
            outputs['mcmc_chain'] = chain
            return outputs

        if sampler == 'multinest':
            from .samplers.multinest import get_multinest_evidence_from_stats

            stats = cls._read_json(prefix + 'posterior_stats.json')
            logz, logz_err = get_multinest_evidence_from_stats(stats, ins)
        else:
            names = {
                'nautilus': ['nautilus_stats.json'],
                'ultranest': ['ultranest_stats.json'],
                'dynesty': ['dynesty_stats.json', 'dynesty_dynamic_stats.json'],
            }[sampler]
            found = [prefix + name for name in names if os.path.exists(prefix + name)]
            if len(found) != 1:
                raise (FileNotFoundError if not found else ValueError)(
                    f'expected one of {names} under {savepath}, found {len(found)}'
                )
            stats = cls._read_json(found[0])
            logz, logz_err = stats['logevidence'], stats['logevidence_err']
        outputs['logevidence'] = float(logz)
        outputs['logevidence_err'] = float(logz_err)

        return outputs

    @classmethod
    def load(cls, infer, savepath, sampler, ins=True):
        """Rebuild a :class:`Posterior` from a finished run's files on disk.

        ``infer`` must describe the same free parameters, in the same order,
        as the run that wrote ``savepath``. Files read (prefix ``1-``):

        - every sampler: ``posterior_sample.txt``;
        - ``multinest``: ``posterior_stats.json`` (INS evidence when ``ins``);
        - ``nautilus``, ``ultranest``: ``<sampler>_stats.json``;
        - ``dynesty``: ``dynesty_stats.json`` or ``dynesty_dynamic_stats.json``;
        - ``emcee``: ``.npz`` (the chain) and ``discard.json``; no evidence.

        Args:
            infer: A :class:`BayesInfer` rebuilt like the sampled one.
            savepath: The ``savepath`` the sampler wrote to.
            sampler: ``'multinest'``, ``'nautilus'``, ``'ultranest'``,
                ``'dynesty'`` or ``'emcee'``.
            ins: MultiNest only; read the importance nested sampling evidence,
                as ``BayesInfer.multinest(ins=...)`` does.

        Returns:
            A :class:`Posterior` equal to the one the run returned.

        Raises:
            TypeError: If ``infer`` is not a :class:`BayesInfer`.
            ValueError: On an unknown ``sampler``, a sample whose width differs
                from ``infer.free_nparams``, or inconsistent emcee files.
            FileNotFoundError: If an expected output file is missing.
        """

        if not isinstance(infer, cls._INFER_TYPE):
            raise TypeError(
                f'infer should be a {cls._INFER_TYPE.__name__}, got {type(infer).__name__}'
            )
        if sampler not in cls._SAMPLER_TYPES:
            raise ValueError(
                f'sampler should be one of {tuple(cls._SAMPLER_TYPES)}, got {sampler!r}'
            )
        outputs = cls._read_sampler_outputs(savepath, sampler, ins)
        sample = outputs['posterior_sample']
        if sample.shape[1] != infer.free_nparams:
            raise ValueError(
                f'sample has {sample.shape[1]} free parameters, infer has {infer.free_nparams}'
            )
        if 'mcmc_chain' in outputs:
            chain = outputs['mcmc_chain']
            if chain.shape[2] != sample.shape[1]:
                raise ValueError(f'emcee chain width {chain.shape[2]} differs from the sample')

        infer._begin_sampler_run(cls._SAMPLER_TYPES[sampler])
        for key, value in outputs.items():
            setattr(infer, key, value)

        return cls(infer)


class Bootstrap(SampleAnalyzer):
    """Analyzer specialised for maximum-likelihood bootstrap ensembles.

    The first row of ``bootstrap_sample`` is treated as the best-fit
    truth; its value is copied onto each parameter's :class:`Post` so
    downstream consumers can access it as ``par.post.truth``.
    """

    sample_attribute = 'bootstrap_sample'
    analyzer_type = 'Bootstrap Results'
    save_prefix = 'boot'
    _INFER_TYPE = MaxLikeFit

    def _capture_stat_snapshot(self):
        """Freeze the fit-statistic table at the fitted point ``par_truth``."""

        if self._has_custom_likelihood() or self._has_source_override(
            'calc_stat', 'calc_pseudo_residual'
        ):
            self._stat_snapshot = self._build_custom_stat_snapshot()
            return

        with self._replay_state(theta=self.par_truth):
            self._stat_snapshot = OrderedDict((k, list(v)) for k, v in self.all_stat.items())

    @property
    def _ranking_sample(self):
        """Log-likelihood values used to rank bootstrap draws."""

        return self.loglike_sample

    def _allot_truth(self):
        """Store the first bootstrap row (the best fit) as each parameter's truth."""

        for post, value in zip(self._posts, self.param_sample[0].tolist(), strict=False):
            post.truth = value

    def _allot_post(self):
        """Attach a :class:`Post` to every free parameter, plus best-CI and truth."""

        super()._allot_post()
        self._allot_truth()
        self.at_par(self.par_truth)
        if self._has_source_override('calc_stat'):
            self._max_loglike_snapshot = -0.5 * float(self._infer.calc_stat(self.par_truth))
        elif self._has_source_override('calc_pseudo_residual'):
            resid = np.asarray(self._infer.calc_pseudo_residual(self.par_truth), dtype=float)
            self._max_loglike_snapshot = -0.5 * float(np.sum(resid * resid))
        else:
            # row 0 of the bootstrap sample is the truth, already evaluated
            self._max_loglike_snapshot = float(self.loglike_sample[0])

    @property
    def max_loglike(self):
        """Log-likelihood evaluated at the best-fit truth vector."""

        snapshot = getattr(self, '_max_loglike_snapshot', None)
        if snapshot is not None:
            return snapshot

        with self._replay_state(theta=self.par_truth):
            return float(self.loglike)
