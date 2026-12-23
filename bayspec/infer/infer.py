"""Base inference aggregator for pairing data, models, parameters, and statistics.

:class:`Infer` aggregates one or more ``(Data, Model)`` pairs, resolves
shared parameters through the linking machinery, and exposes the joint
prior, log-likelihood, and fit-statistic entry points consumed by
:class:`~bayspec.infer.bayes.BayesInfer` and
:class:`~bayspec.infer.maxlike.MaxLikeFit`.
"""

from collections import OrderedDict
from collections.abc import Callable
from itertools import combinations
import os

import numpy as np

from ..data.data import Data
from ..model.model import Model
from ..util.info import Info
from ..util.tools import SuperDict, json_dump
from .pair import Pair


class Infer:
    """Aggregate of one or more ``(Data, Model)`` pairs with shared parameters.

    Collects per-pair parameters into a single flat index, identifies
    which of them are free (after honouring ``Par.link``/``unlink``
    relations and the frozen flag), and publishes the pooled
    log-likelihood, log-prior, fit statistic, and residuals.

    **Group docstring for aggregator properties.** List-valued
    ``data_*`` properties flatten the same-named ``Data`` property over
    every bound ``Data``; ``model_*`` properties flatten the matching
    ``Model`` property over every bound ``Model``. The family covers the
    following patterns (the ``_re_`` infix uses re-binned channels):

    - ``data_chbin_mean``/``_re_``, ``data_chbin_width``/``_re_``
      (sourced from ``rsp_chbin_*``);
    - ``data_{ctsrate,ctsspec,phtspec,flxspec,ergspec}`` plus their
      ``_error``/``_re_`` variants (net counts and deconvolved spectra);
    - ``model_{ctsrate,ctsspec,phtspec,flxspec,ergspec}`` plus their
      ``_re_`` variants (convolved model spectra sampled at the data
      channels).

    Attributes:
        pairs: The raw list of ``(Data, Model)`` tuples.
        Data/Model/Pair: Per-pair unpacked containers.
        inference_type: Display label shown in :meth:`__str__`.
        loglike_func/logprior_func/prior_transform_func: Optional user
            overrides for the corresponding computations; ``None`` means
            use the built-in implementation.
    """

    _HIDDEN_PAR_COLUMNS = ('Posterior', 'Mates', 'Frozen')

    def __init__(self, pairs=None):
        """Build an inference container with the given ``(Data, Model)`` pairs.

        Args:
            pairs: ``None`` or a list of ``(Data, Model)`` / ``(Model, Data)``
                tuples. The two orderings are both accepted.
        """

        self.pairs = pairs

        self.logprior_func = None
        self.prior_transform_func = None
        self.loglike_func = None

        self.inference_type = 'Inference'

    @staticmethod
    def _resolve_pair(pair):
        """Return ``pair`` as ``(data, model)``, accepting either order.

        Raises:
            TypeError: If ``pair`` is not a two-element tuple or list.
            ValueError: If the two elements are not one ``Data`` and one ``Model``.
        """

        if not (isinstance(pair, (tuple, list)) and len(pair) == 2):
            raise TypeError(f'pairs entries should be (Data, Model) tuples, got {pair!r}')

        p1, p2 = pair

        if isinstance(p1, Data):
            data = p1
            if isinstance(p2, Model):
                model = p2
            else:
                raise ValueError('p1 is Data type, then p2 should be Model type')

        elif isinstance(p1, Model):
            model = p1
            if isinstance(p2, Data):
                data = p2
            else:
                raise ValueError('p1 is Model type, then p2 should be Data type')

        else:
            raise ValueError('unsupported pair type')

        return data, model

    def _get_struct_state(self):
        """Return lightweight signature of bound configs and parameter structure."""

        cfgs = tuple(
            (id(cg), getattr(cg, 'version', 0))
            for md in (self.Model + self.Data)
            for config in md.cdicts.values()
            for cg in config.values()
        )
        pars = tuple(
            (id(pr), getattr(pr, 'struct_version', 0))
            for md in (self.Model + self.Data)
            for params in md.pdicts.values()
            for pr in params.values()
        )

        return (cfgs, pars)

    def _rebuild_free_caches(self):
        """Rebuild the ``free_*`` caches by walking ``all_params`` once.

        A parameter component is frozen if any active slot in its linked
        connected component is ``frozen``, regardless of model ordering.
        Otherwise, the first slot in each unfrozen component claims the
        free-parameter representative.
        """

        all_params = self.all_params
        par_map = self.par

        frozen_pids = set()
        for param in all_params:
            if param['Frozen']:
                frozen_pids.add(param['par#'])
                frozen_pids.update(param['Mates'])

        claimed = set(frozen_pids)
        self._free_par = SuperDict()
        self._free_params = list()

        for param in all_params:
            pid = param['par#']
            if pid not in claimed:
                self._free_par[pid] = par_map[pid]
                self._free_params.append(param)
                claimed.add(pid)
                claimed.update(param['Mates'])

        self._free_plabels = [param['Parameter'] for param in self._free_params]
        self._free_pranges = [par.range for par in self._free_par.values()]
        self._free_nparams = len(self._free_plabels)

        if hasattr(self, 'Model') and hasattr(self, 'Data'):
            self._struct_snapshot = self._get_struct_state()

    def _require_free_params(self):
        """Raise ``ValueError`` before a fit or sampler run that has no free parameter."""

        if self._free_nparams < 1:
            raise ValueError('no free parameters to fit; unfreeze at least one parameter')

    def _extract(self):

        self.Data = [pair[0] for pair in self.pairs]
        self.Model = [pair[1] for pair in self.pairs]
        self.Pair = [Pair(*pair) for pair in self.pairs]

        self.model_exprs = [model.expr for model in self.Model]

        self._rebuild_free_caches()

    @property
    def pairs(self):

        return self._pairs

    @pairs.setter
    def pairs(self, new_pairs):
        """Replace all pairs from ``None`` or a list of tuples, then :meth:`_extract`.

        Every entry is resolved before anything is replaced, so a failed
        assignment leaves the previous pairs and views intact.

        Raises:
            ValueError: If ``new_pairs`` is not ``None`` or a list, or an entry
                is not one ``Data`` and one ``Model``.
            TypeError: If an entry is not a two-element tuple or list.
        """

        if new_pairs is None:
            new_pairs = []
        elif not isinstance(new_pairs, list):
            raise ValueError('unsupported pair type')

        self._pairs = [self._resolve_pair(pair) for pair in new_pairs]
        self._extract()

    def append(self, *pair):
        """Append a ``(Data, Model)`` or ``(Model, Data)`` pair and re-extract.

        Args:
            *pair: Two positional arguments, one ``Data`` and one ``Model``
                in either order.
        """

        self._pairs.append(self._resolve_pair(pair))
        self._extract()

    @property
    def data_names(self):
        """Flattened list of unit names across every paired ``Data`` container."""

        return [key for data in self.Data for key in data.names]

    @property
    def cdicts(self):
        """Mapping from every model and data expression to its ``cdicts`` dictionary."""

        return OrderedDict([(md.expr, md.cdicts) for md in (self.Model + self.Data)])

    @property
    def pdicts(self):
        """Mapping from every model/data expression to its ``pdicts`` dictionary."""

        return OrderedDict([(md.expr, md.pdicts) for md in (self.Model + self.Data)])

    @property
    def cfg(self):
        """Flat :class:`SuperDict` of every model config parameter."""

        cid = 0
        cfg = SuperDict()

        for md in self.Model + self.Data:
            for config in md.cdicts.values():
                for cg in config.values():
                    cid += 1
                    cfg[str(cid)] = cg

        return cfg

    @property
    def par(self):
        """Flat :class:`SuperDict` of every model+data parameter (free or frozen)."""

        pid = 0
        par = SuperDict()

        for md in self.Model + self.Data:
            for params in md.pdicts.values():
                for pr in params.values():
                    pid += 1
                    par[str(pid)] = pr

        return par

    @property
    def pvalues(self):
        """Tuple of current parameter values, preserving ``par`` order."""

        return tuple([pr.value for pr in self.par.values()])

    @property
    def idpid(self):
        """Map each ``id(Par)`` to the set of ``par#`` indices it occupies.

        Used to detect which parameter slots share the same underlying
        :class:`Par` instance (linked parameters).
        """

        pid = 0
        idpid = SuperDict()

        for md in self.Model + self.Data:
            for params in md.pdicts.values():
                for pr in params.values():
                    pid += 1
                    idpid.setdefault(str(id(pr)), set()).add(str(pid))

        return idpid

    @property
    def all_config(self):
        """List of per-config rows tagged with component and class (``model``/``data``)."""

        cid = 0
        all_config = list()

        for i, md in enumerate(self.Model + self.Data):
            cls = 'model' if i < len(self._pairs) else 'data'

            for expr, config in md.cdicts.items():
                for cl, cg in config.items():
                    cid += 1

                    all_config.append(
                        {
                            'cfg#': str(cid),
                            'Class': cls,
                            'Expression': md.expr,
                            'Component': expr,
                            'Parameter': cl,
                            'Value': cg.val,
                        }
                    )

        return all_config

    @property
    def all_params(self):
        """List of per-parameter rows, with linked-parameter mates resolved.

        ``Mates`` lists the ``par#`` of every other slot linked to the row's
        parameter, sorted numerically so tables and JSON output are stable.
        """

        pid = 0
        all_params = list()
        idpid = self.idpid

        for i, md in enumerate(self.Model + self.Data):
            cls = 'model' if i < len(self._pairs) else 'data'

            for expr, params in md.pdicts.items():
                for pl, pr in params.items():
                    pid += 1

                    visited = {id(pr)}
                    stack = list(pr.mates)
                    mates = set(idpid[str(id(pr))])
                    while stack:
                        cur = stack.pop()
                        cur_id = id(cur)
                        if cur_id in visited:
                            continue
                        visited.add(cur_id)
                        key = str(cur_id)
                        if key in idpid:
                            mates.update(idpid[key])
                        stack.extend(cur.mates)
                    mates.remove(str(pid))

                    all_params.append(
                        {
                            'par#': str(pid),
                            'Class': cls,
                            'Expression': md.expr,
                            'Component': expr,
                            'Parameter': pl,
                            'Value': pr.val,
                            'Prior': f'{pr.prior_info}',
                            'Frozen': pr.frozen,
                            'Mates': sorted(mates, key=int),
                            'Posterior': f'{pr.post_info}',
                        }
                    )

        return all_params

    def _sync_free(self):
        """Refresh cached ``free_*`` views if any bound config, freeze, or link changed."""

        if not hasattr(self, '_struct_snapshot'):
            if hasattr(self, 'Model') and hasattr(self, 'Data'):
                self._rebuild_free_caches()
            return

        if self._get_struct_state() != self._struct_snapshot:
            self._rebuild_free_caches()

    def _call_par_pairwise(self, pids, method):
        """Call ``Par.<method>`` on every distinct pair of slots in ``pids``, then rebind."""

        par = self.par
        for ip, jp in combinations(pids, 2):
            if par[ip] is not par[jp]:
                getattr(par[ip], method)(par[jp])

        self._rebuild_free_caches()

    def link(self, pids):
        """Link every :class:`Par` in ``pids`` so they share value/prior/posterior.

        Args:
            pids: Iterable of ``par#`` indices (as strings or ints).
        """

        self._call_par_pairwise(pids, 'link')

    def unlink(self, pids):
        """Undo any linking between every pair drawn from ``pids``.

        Args:
            pids: Iterable of ``par#`` indices.
        """

        self._call_par_pairwise(pids, 'unlink')

    @property
    def free_par(self):
        """:class:`SuperDict` of the free :class:`Par` instances keyed by ``par#``."""

        self._sync_free()

        return self._free_par

    @property
    def free_params(self):
        """Rows from :attr:`all_params` restricted to the free parameters.

        The ``Value`` column holds each parameter's current value; the rows are
        fresh copies, so editing them does not touch the cached structure.
        """

        self._sync_free()

        return [
            dict(row, Value=par.val)
            for row, par in zip(self._free_params, self._free_par.values(), strict=True)
        ]

    @property
    def free_plabels(self):
        """LaTeX-decorated labels of the free parameters, in canonical order."""

        self._sync_free()

        return self._free_plabels

    @property
    def clean_free_plabels(self):
        """:attr:`free_plabels` with LaTeX braces, dollars, and backslashes stripped."""

        return [
            pl.replace('$', '').replace('{', '').replace('}', '').replace('\\', '')
            for pl in self.free_plabels
        ]

    @property
    def free_indexed_plabels(self):
        """Free-parameter labels prefixed with their ``par#`` index."""

        return [
            f'p{key}({label})'
            for label, key in zip(self.free_plabels, self.free_par.keys(), strict=False)
        ]

    @property
    def clean_free_indexed_plabels(self):
        """Indexed labels with LaTeX markup removed."""

        return [
            f'p{key}({label})'
            for label, key in zip(self.clean_free_plabels, self.free_par.keys(), strict=False)
        ]

    @property
    def free_pvalues(self):
        """Current values of every free parameter."""

        return [par.val for par in self.free_par.values()]

    @property
    def free_pranges(self):
        """Per-parameter ``(low, high)`` plausible ranges used by minimisers."""

        self._sync_free()

        return self._free_pranges

    @property
    def free_nparams(self):
        """Number of free parameters."""

        self._sync_free()

        return self._free_nparams

    @property
    def cfg_info(self):
        """Tabular :class:`Info` view of every configuration parameter."""

        all_config = self.all_config.copy()

        return Info.from_list_dict(all_config)

    @classmethod
    def _build_par_columns(cls, rows, *extra_hidden):
        """Turn parameter rows into display columns, dropping internal bookkeeping.

        An empty ``rows`` (no parameters) gives an empty table.
        """

        columns = Info.list_dict_to_dict(rows)
        for key in (*cls._HIDDEN_PAR_COLUMNS, *extra_hidden):
            columns.pop(key, None)

        return columns

    def _display_par_rows(self, hide_frozen_data=False):
        """Return ``all_params`` rows with free slots starred and other priors resolved."""

        self._rebuild_free_caches()

        rows = []
        for par in self.all_params:
            if par['par#'] in self.free_par:
                par['par#'] = par['par#'] + '*'
            elif par['Frozen']:
                if hide_frozen_data and par['Class'] == 'data':
                    continue
                par['Prior'] = 'frozen'
            else:
                par['Prior'] = '=par#{{{}}}'.format(','.join(par['Mates']))
            rows.append(par)

        return rows

    @property
    def par_info(self):
        """Tabular parameter view marking free slots with ``*`` and linked aliases."""

        return Info.from_dict(self._build_par_columns(self._display_par_rows()))

    @property
    def notable_par_info(self):
        """Parameter view like :attr:`par_info` but hides frozen data-level rows."""

        return Info.from_dict(
            self._build_par_columns(self._display_par_rows(hide_frozen_data=True))
        )

    @property
    def free_par_info(self):
        """Tabular :class:`Info` view restricted to the free parameters."""

        self._rebuild_free_caches()

        return Info.from_dict(self._build_par_columns(self.free_params))

    def save(self, savepath):
        """Dump config and parameter tables under ``savepath``.

        Args:
            savepath: Directory path (``str`` or path-like). Created if missing.
        """

        savepath = os.fspath(savepath)
        if not os.path.exists(savepath):
            os.makedirs(savepath)

        json_dump(self.cfg_info.data_list_dict, savepath + '/infer_cfg.json')
        json_dump(self.par_info.data_list_dict, savepath + '/infer_par.json')

    @property
    def data_chbin_mean(self):
        """Concatenated per-channel midpoints from every bound ``Data``.

        Every ``data_*`` and ``model_*`` property on this class flattens
        the same-named list from the underlying ``Data``/``Model`` across
        every pair, so downstream code can treat the whole inference as a
        single long series.
        """

        return [value for data in self.Data for value in data.rsp_chbin_mean]

    @property
    def data_re_chbin_mean(self):

        return [value for data in self.Data for value in data.rsp_re_chbin_mean]

    @property
    def data_chbin_width(self):

        return [value for data in self.Data for value in data.rsp_chbin_width]

    @property
    def data_re_chbin_width(self):

        return [value for data in self.Data for value in data.rsp_re_chbin_width]

    @property
    def data_ctsrate(self):

        return [value for data in self.Data for value in data.net_ctsrate]

    @property
    def data_re_ctsrate(self):

        return [value for data in self.Data for value in data.net_re_ctsrate]

    @property
    def data_ctsrate_error(self):

        return [value for data in self.Data for value in data.net_ctsrate_error]

    @property
    def data_re_ctsrate_error(self):

        return [value for data in self.Data for value in data.net_re_ctsrate_error]

    @property
    def data_ctsspec(self):

        return [value for data in self.Data for value in data.net_ctsspec]

    @property
    def data_re_ctsspec(self):

        return [value for data in self.Data for value in data.net_re_ctsspec]

    @property
    def data_ctsspec_error(self):

        return [value for data in self.Data for value in data.net_ctsspec_error]

    @property
    def data_re_ctsspec_error(self):

        return [value for data in self.Data for value in data.net_re_ctsspec_error]

    @property
    def data_phtspec(self):

        return [value for pair in self.Pair for value in pair.deconv_phtspec]

    @property
    def data_re_phtspec(self):

        return [value for pair in self.Pair for value in pair.deconv_re_phtspec]

    @property
    def data_phtspec_error(self):

        return [value for pair in self.Pair for value in pair.deconv_phtspec_error]

    @property
    def data_re_phtspec_error(self):

        return [value for pair in self.Pair for value in pair.deconv_re_phtspec_error]

    @property
    def data_flxspec(self):

        return [value for pair in self.Pair for value in pair.deconv_flxspec]

    @property
    def data_re_flxspec(self):

        return [value for pair in self.Pair for value in pair.deconv_re_flxspec]

    @property
    def data_flxspec_error(self):

        return [value for pair in self.Pair for value in pair.deconv_flxspec_error]

    @property
    def data_re_flxspec_error(self):

        return [value for pair in self.Pair for value in pair.deconv_re_flxspec_error]

    @property
    def data_ergspec(self):

        return [value for pair in self.Pair for value in pair.deconv_ergspec]

    @property
    def data_re_ergspec(self):

        return [value for pair in self.Pair for value in pair.deconv_re_ergspec]

    @property
    def data_ergspec_error(self):

        return [value for pair in self.Pair for value in pair.deconv_ergspec_error]

    @property
    def data_re_ergspec_error(self):

        return [value for pair in self.Pair for value in pair.deconv_re_ergspec_error]

    @property
    def model_ctsrate(self):

        return [value for pair in self.Pair for value in pair.conv_ctsrate]

    @property
    def model_re_ctsrate(self):

        return [value for pair in self.Pair for value in pair.conv_re_ctsrate]

    @property
    def model_ctsspec(self):

        return [value for pair in self.Pair for value in pair.conv_ctsspec]

    @property
    def model_re_ctsspec(self):

        return [value for pair in self.Pair for value in pair.conv_re_ctsspec]

    @property
    def model_phtspec(self):

        return [value for pair in self.Pair for value in pair.phtspec_at_rsp]

    @property
    def model_re_phtspec(self):

        return [value for pair in self.Pair for value in pair.re_phtspec_at_rsp]

    @property
    def model_flxspec(self):

        return [value for pair in self.Pair for value in pair.flxspec_at_rsp]

    @property
    def model_re_flxspec(self):

        return [value for pair in self.Pair for value in pair.re_flxspec_at_rsp]

    @property
    def model_ergspec(self):

        return [value for pair in self.Pair for value in pair.ergspec_at_rsp]

    @property
    def model_re_ergspec(self):

        return [value for pair in self.Pair for value in pair.re_ergspec_at_rsp]

    @property
    def residual(self):
        """Per-unit sigma residuals aggregated across every pair."""

        return [value for pair in self.Pair for value in pair.residual]

    @property
    def re_residual(self):
        """Per-unit sigma residuals on the re-binned grid."""

        return [value for pair in self.Pair for value in pair.re_residual]

    @property
    def prior_list(self):
        """Per-parameter prior densities evaluated at the current free values."""

        return [par.prior.pdf(par.val) for par in self.free_par.values()]

    @property
    def prior(self):
        """Joint prior density as the product of :attr:`prior_list`."""

        return np.prod(self.prior_list)

    @property
    def logprior(self):
        """Joint log-prior summed over per-parameter ``logpdf``; ``-inf`` off support.

        Summing logs avoids the underflow of :attr:`prior` with many parameters.
        """

        return np.sum([par.prior.logpdf(par.val) for par in self.free_par.values()])

    def _validate_free_priors(self, *, need_transform=True):
        """Ensure every free parameter has a prior when the built-in prior hooks are used.

        Args:
            need_transform: Whether the built-in :meth:`prior_transform` is used
                too; ``False`` checks only what :meth:`calc_logprior` needs.

        Raises:
            ValueError: If a free parameter used by a built-in hook has no prior.
        """

        self._sync_free()
        if not (hasattr(self, '_free_par') and hasattr(self, '_free_params')):
            return

        has_custom_logprior = (
            getattr(self, '_logprior_func', None) is not None
            or type(self).calc_logprior is not Infer.calc_logprior
        )
        has_custom_ppf = (
            getattr(self, '_prior_transform_func', None) is not None
            or type(self).prior_transform is not Infer.prior_transform
        )
        need_logprior = not has_custom_logprior
        need_ppf = need_transform and not has_custom_ppf
        if not (need_logprior or need_ppf):
            return

        missing = [
            f'#{row["par#"]} ({row["Component"]}.{row["Parameter"]})'
            for row, par in zip(self.free_params, self.free_par.values(), strict=True)
            if par.prior is None
        ]
        if missing:
            raise ValueError(
                'a prior is required for every free parameter; '
                f'missing prior on {", ".join(missing)}. '
                'Assign par.prior (or freeze the parameter) first.'
            )

    @staticmethod
    def _stack_per_unit(values, dtype=float):
        """Concatenate per-pair unit arrays; no pairs gives an empty array."""

        return np.hstack(values) if values else np.empty(0, dtype=dtype)

    @property
    def weight_list(self):
        """Concatenated per-unit weights across every pair."""

        return self._stack_per_unit([pair.weight_list for pair in self.Pair])

    @property
    def has_nonunit_weights(self):
        """Whether any paired data unit uses a non-unit likelihood weight."""

        return any(pair.has_nonunit_weights for pair in getattr(self, 'Pair', ()))

    @property
    def pointwise_loglike(self):
        """Weighted log-likelihood contribution from every fitted channel."""

        return np.hstack([pair.pointwise_loglike for pair in self.Pair])

    @property
    def loglike_list(self):
        """Concatenated per-unit log-likelihood across every pair."""

        return np.hstack([pair.loglike_list for pair in self.Pair])

    @property
    def loglike(self):
        """Summed log-likelihood across every pair."""

        return np.sum([pair.loglike for pair in self.Pair])

    @property
    def stat_list(self):
        """Concatenated per-unit statistic across every pair."""

        return self._stack_per_unit([pair.stat_list for pair in self.Pair])

    @property
    def stat(self):
        """Summed fit statistic across every pair."""

        return np.sum([pair.stat for pair in self.Pair])

    @property
    def pseudo_residual_list(self):
        """Concatenated per-unit pseudo-residual arrays across every pair."""

        return [rd for pair in self.Pair for rd in pair.pseudo_residual_list]

    @property
    def pseudo_residual(self):
        """Concatenated weight-scaled pseudo-residual vector across every pair."""

        return np.hstack([pair.pseudo_residual for pair in self.Pair])

    @property
    def npoint_list(self):
        """Concatenated per-unit point counts across every pair."""

        return self._stack_per_unit([pair.npoint_list for pair in self.Pair], dtype=int)

    @property
    def npoint(self):
        """Total number of fitted data points across every pair."""

        return int(np.sum([pair.npoint for pair in self.Pair], dtype=int))

    @property
    def dof(self):
        """Degrees of freedom (:attr:`npoint` minus the free-parameter count)."""

        return self.npoint - self.free_nparams

    @property
    def all_stat(self):
        """Per-unit statistic summary plus a totals row, ready for ``Info.from_dict``.

        Unit rows hold each unit's unweighted statistic; when any unit uses a
        non-unit weight, a ``Weight`` column is added with per-unit weights and
        ``weighted`` on the ``Total`` row, and omitted when every weight is one.
        The model is convolved once: the total is summed from the unit values
        rather than read from :attr:`stat`.
        """

        stat_list = self.stat_list
        weight_list = self.weight_list
        weighted = self.has_nonunit_weights
        total_stat = np.sum(
            [
                Pair._apply_weight(stat, weight)
                for stat, weight in zip(stat_list, weight_list, strict=True)
            ]
        )

        all_stat = OrderedDict()
        all_stat['Data'] = ['Total']
        all_stat['Model'] = ['Total']
        all_stat['Statistic'] = ['stat/dof']
        if weighted:
            all_stat['Weight'] = ['weighted']
        all_stat['Value'] = [f'{total_stat:.3f}/{self.dof:d}']
        all_stat['Bins'] = [self.npoint]

        for dt, mo in zip(self.Data, self.Model, strict=False):
            mex = mo.expr
            for sex, stat in zip(dt.names, dt.stats, strict=False):
                all_stat['Data'].insert(-1, sex)
                all_stat['Model'].insert(-1, mex)
                all_stat['Statistic'].insert(-1, stat)

        if weighted:
            all_stat['Weight'] = [float(weight) for weight in weight_list] + all_stat['Weight']
        all_stat['Value'] = [stat for stat in stat_list] + all_stat['Value']
        all_stat['Bins'] = [point for point in self.npoint_list] + all_stat['Bins']

        return all_stat

    @property
    def stat_info(self):
        """Tabular :class:`Info` view of :attr:`all_stat`."""

        all_stat = self.all_stat.copy()

        return Info.from_dict(all_stat)

    def __str__(self):

        return (
            f'*** {self.inference_type} ***\n'
            f'*** Configurations ***\n'
            f'{self.cfg_info.text_table}\n'
            f'*** Parameters ***\n'
            f'{self.notable_par_info.text_table}'
        )

    def __repr__(self):

        return self.__str__()

    def _repr_html_(self):

        return (
            f'{self.cfg_info.html_style}'
            f'<details open>'
            f'<summary style="margin-bottom: 10px;"><b>{self.inference_type}</b></summary>'
            f'<details open style="margin-top: 10px;">'
            f'<summary style="margin-bottom: 10px;"><b>Configurations</b></summary>'
            f'{self.cfg_info.html_table}'
            f'</details>'
            f'<details open style="margin-top: 10px;">'
            f'<summary style="margin-bottom: 10px;"><b>Parameters</b></summary>'
            f'{self.notable_par_info.html_table}'
            f'</details>'
            f'</details>'
        )

    def at_par(self, theta):
        """Write free-parameter values from ``theta``, in :attr:`free_par` order."""

        free_par = self.free_par
        if len(theta) != len(free_par):
            raise ValueError(f'Expected {len(free_par)} free parameter values, got {len(theta)}.')

        for par, thi in zip(free_par.values(), theta, strict=True):
            par.val = thi

    @property
    def logprior_func(self):
        """Optional user override for the log-prior computation."""

        return self._logprior_func

    @logprior_func.setter
    def logprior_func(self, new_logprior_func):
        """Install a user-provided log-prior callable or clear it with ``None``."""

        if isinstance(new_logprior_func, (Callable, type(None))):
            self._logprior_func = new_logprior_func
        else:
            raise ValueError('logprior_func is expected to be Callable or None')

    @property
    def prior_transform_func(self):
        """Optional user override for the unit-cube to prior transform."""

        return self._prior_transform_func

    @prior_transform_func.setter
    def prior_transform_func(self, new_prior_transform_func):
        """Install a user-provided prior-transform callable or clear it with ``None``.

        Raises:
            ValueError: If the argument is neither callable nor ``None``.
        """

        if isinstance(new_prior_transform_func, (Callable, type(None))):
            self._prior_transform_func = new_prior_transform_func
        else:
            raise ValueError('prior_transform_func is expected to be Callable or None')

    @property
    def loglike_func(self):
        """Optional user function returning pointwise log-likelihood values."""

        return self._loglike_func

    @loglike_func.setter
    def loglike_func(self, new_loglike_func):
        """Install a pointwise log-likelihood callable or clear it with ``None``."""

        if isinstance(new_loglike_func, (Callable, type(None))):
            self._loglike_func = new_loglike_func
        else:
            raise ValueError('loglike_func is expected to be Callable or None')

    def prior_transform(self, cube):
        """Transform a unit cube to parameter space via each prior's inverse CDF.

        Delegates to :attr:`prior_transform_func` when it has been set.

        Args:
            cube: Array-like of length :attr:`free_nparams` in ``[0, 1]``.

        Returns:
            Transformed float parameter vector of the same length.

        Raises:
            ValueError: If ``cube`` is not a 1-D sequence of :attr:`free_nparams` values.
        """

        if self.prior_transform_func is None:
            free_par = self.free_par
            theta = np.array(cube, dtype=float)
            if theta.shape != (len(free_par),):
                raise ValueError(
                    f'Expected a cube of {len(free_par)} free parameter values, got shape {theta.shape}.'
                )

            for i, cui in enumerate(theta):
                theta[i] = free_par[i + 1].prior.ppf(cui)

            return theta

        else:
            return np.array(self.prior_transform_func(self, np.array(cube, copy=True)), copy=True)

    def calc_logprior(self, theta):
        """Apply ``theta`` and return the log-prior (or the user override)."""

        self.at_par(theta)

        if self.logprior_func is None:
            return self.logprior
        else:
            return self.logprior_func(self, theta)

    def calc_pointwise_loglike(self, theta):
        """Apply ``theta`` and return its fitted-channel log-likelihood values."""

        self.at_par(theta)

        if self.loglike_func is None:
            return self.pointwise_loglike

        pointwise = np.array(self.loglike_func(self, theta), dtype=float, copy=True)
        if pointwise.shape != (self.npoint,):
            raise ValueError(f'loglike_func must return {self.npoint} values')
        if np.isnan(pointwise).any():
            raise ValueError('loglike_func must not return NaN')

        return pointwise

    def calc_loglike(self, theta):
        """Apply ``theta`` and sum its pointwise log-likelihood."""

        return np.sum(self.calc_pointwise_loglike(theta))

    def calc_stat(self, theta):
        """Apply ``theta`` and return the summed fit statistic ``-2 ln L``.

        With :attr:`loglike_func` set, the statistic is ``-2`` times
        :meth:`calc_loglike`, so fits and samplers use the same likelihood.
        """

        if self.loglike_func is not None:
            return -2.0 * self.calc_loglike(theta)

        self.at_par(theta)

        return self.stat

    def calc_pseudo_residual(self, theta):
        """Apply ``theta`` and return the concatenated pseudo-residual vector.

        With :attr:`loglike_func` set, the residuals are ``sqrt(-2 ln L_i)`` of
        its pointwise values, whose squares sum to :meth:`calc_stat`.

        Raises:
            ValueError: If :attr:`loglike_func` returns a positive pointwise
                value, which has no real residual; use ``iminuit`` instead.
        """

        if self.loglike_func is None:
            self.at_par(theta)

            return self.pseudo_residual

        pointwise = self.calc_pointwise_loglike(theta)
        if (pointwise > 0).any():
            raise ValueError(
                'loglike_func returned positive pointwise values, which have no '
                'pseudo-residual; fit with iminuit instead of lmfit'
            )

        return np.sqrt(-2.0 * pointwise)

    def calc_logprob(self, theta):
        """Return the unnormalised log-posterior; ``-inf`` outside the prior support."""

        lp = self.calc_logprior(theta)

        if not np.isfinite(lp):
            return -np.inf

        return lp + self.calc_loglike(theta)


__all__ = ['BayesInfer', 'Infer', 'MaxLikeFit']  # noqa: F822


def __getattr__(name):
    """Lazily re-export :class:`BayesInfer` and :class:`MaxLikeFit` for compatibility."""

    if name == 'BayesInfer':
        from .bayes import BayesInfer

        return BayesInfer
    if name == 'MaxLikeFit':
        from .maxlike import MaxLikeFit

        return MaxLikeFit
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__():
    """Include lazily re-exported inference classes in module introspection."""

    return sorted(set(globals()) | set(__all__))
