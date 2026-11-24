"""Inference drivers: base aggregator, Bayesian samplers, and max-likelihood fits.

:class:`Infer` aggregates one or more ``(Data, Model)`` pairs, resolves
shared parameters through the linking machinery, and exposes the joint
prior, log-likelihood, and fit-statistic entry points that the samplers
consume. :class:`BayesInfer` adds driver methods for MultiNest and
emcee; :class:`MaxLikeFit` adds lmfit and iminuit minimisers plus
covariance-driven bootstrap sampling.
"""

from collections import OrderedDict
from collections.abc import Callable
from contextlib import contextmanager
import ctypes
import json
import os
import warnings

import numpy as np

from ..data.data import Data
from ..model.model import Model
from ..util.info import Info
from ..util.tools import JsonEncoder, SuperDict, json_dump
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

    @property
    def pairs(self):

        return self._pairs

    @pairs.setter
    def pairs(self, new_pairs):
        """Replace all pairs from a list of tuples, then :meth:`_extract`.

        Raises:
            ValueError: If ``new_pairs`` is not ``None`` or a list.
        """

        self._pairs = list()

        if new_pairs is None:
            pass

        elif isinstance(new_pairs, list):
            for pair in new_pairs:
                if isinstance(pair, (tuple, list)):
                    self._addpair(*pair)

            self._extract()

        else:
            raise ValueError('unsupported pair type')

    def _addpair(self, *pair):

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

        self._pairs.append((data, model))

    def append(self, *pair):
        """Append a ``(Data, Model)`` or ``(Model, Data)`` pair and re-extract.

        Args:
            *pair: Two positional arguments, one ``Data`` and one ``Model``
                in either order.
        """

        self._addpair(*pair)
        self._extract()

    def _extract(self):

        if self.pairs is None:
            raise ValueError('pairs is None')

        self._EXTRACT = object()

        self.nparis = len(self.pairs)

        self.Data = [pair[0] for pair in self.pairs]
        self.Model = [pair[1] for pair in self.pairs]
        self.Pair = [Pair(*pair) for pair in self.pairs]

        self.data_names = [key for data in self.Data for key in data.names]
        self.model_exprs = [model.expr for model in self.Model]

        self._you_free()

    @property
    def cdicts(self):
        """Mapping from every model expression to its ``cdicts`` dictionary."""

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

    @staticmethod
    def foo(id):
        """Recover the Python object at address ``id`` via ``ctypes`` reflection."""

        return ctypes.cast(id, ctypes.py_object).value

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
                    if str(id(pr)) not in idpid:
                        idpid[str(id(pr))] = {str(pid)}
                    else:
                        idpid[str(id(pr))].add(str(pid))

        return idpid

    @property
    def all_config(self):
        """List of per-config rows tagged with component and class (``model``/``data``)."""

        cid = 0
        all_config = list()

        for i, md in enumerate(self.Model + self.Data):
            cls = 'model' if i < self.nparis else 'data'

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
        """List of per-parameter rows, with linked-parameter mates resolved."""

        pid = 0
        all_params = list()
        idpid = self.idpid

        for i, md in enumerate(self.Model + self.Data):
            cls = 'model' if i < self.nparis else 'data'

            for expr, params in md.pdicts.items():
                for pl, pr in params.items():
                    pid += 1

                    visited = {id(pr)}
                    stack = list(pr.mates)
                    mates = set(idpid[str(id(pr))])
                    while stack:
                        cur = stack.pop()
                        cid = id(cur)
                        if cid in visited:
                            continue
                        visited.add(cid)
                        key = str(cid)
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
                            'Mates': mates,
                            'Posterior': f'{pr.post_info}',
                        }
                    )

        return all_params

    def _struct_state(self):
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

    def _sync_free(self):
        """Refresh cached ``free_*`` views if any bound config, freeze, or link changed."""

        if not hasattr(self, '_struct_snapshot'):
            return

        if self._struct_state() != self._struct_snapshot:
            self._you_free()

    def _you_free(self):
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
        self._free_pvalues = [param['Value'] for param in self._free_params]
        self._free_pranges = [par.range for par in self._free_par.values()]
        self._free_nparams = len(self._free_plabels)

        if hasattr(self, 'Model') and hasattr(self, 'Data'):
            self._struct_snapshot = self._struct_state()

    def link(self, pids):
        """Link every :class:`Par` in ``pids`` so they share value/prior/posterior.

        Args:
            pids: Iterable of ``par#`` indices (as strings or ints).
        """

        for i, ip in enumerate(pids):
            for j, jp in enumerate(pids):
                if j > i and id(self.par[ip]) != id(self.par[jp]):
                    self.par[ip].link(self.par[jp])

        self._you_free()

    def unlink(self, pids):
        """Undo any linking between every pair drawn from ``pids``.

        Args:
            pids: Iterable of ``par#`` indices.
        """

        for i, ip in enumerate(pids):
            for j, jp in enumerate(pids):
                if j > i and id(self.par[ip]) != id(self.par[jp]):
                    self.par[ip].unlink(self.par[jp])

        self._you_free()

    @property
    def free_par(self):
        """:class:`SuperDict` of the free :class:`Par` instances keyed by ``par#``."""

        self._sync_free()

        return self._free_par

    @property
    def free_params(self):
        """Rows from :attr:`all_params` restricted to the free parameters."""

        self._sync_free()

        return self._free_params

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

        self._sync_free()

        return self._free_pvalues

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

    @property
    def par_info(self):
        """Tabular parameter view tagging free slots with ``*`` and resolving linked aliases."""

        self._you_free()

        all_params = self.all_params.copy()

        for par in all_params:
            if par['par#'] in self.free_par:
                par['par#'] = par['par#'] + '*'
            else:
                if par['Frozen']:
                    par['Prior'] = 'frozen'
                else:
                    par['Prior'] = '=par#{{{}}}'.format(','.join(par['Mates']))

        all_params = Info.list_dict_to_dict(all_params)

        del all_params['Posterior']
        del all_params['Mates']
        del all_params['Frozen']

        return Info.from_dict(all_params)

    @property
    def notable_par_info(self):
        """Parameter view like :attr:`par_info` but hides frozen data-level rows."""

        self._you_free()

        all_params = self.all_params.copy()
        notable_params = list()

        for par in all_params:
            if par['par#'] in self.free_par:
                par['par#'] = par['par#'] + '*'
            else:
                if par['Frozen']:
                    par['Prior'] = 'frozen'
                    if par['Class'] == 'data':
                        continue
                else:
                    par['Prior'] = '=par#{{{}}}'.format(','.join(par['Mates']))
            notable_params.append(par)

        notable_params = Info.list_dict_to_dict(notable_params)

        del notable_params['Posterior']
        del notable_params['Mates']
        del notable_params['Frozen']

        return Info.from_dict(notable_params)

    @property
    def free_par_info(self):
        """Tabular :class:`Info` view restricted to the free parameters."""

        self._you_free()

        free_params = self.free_params.copy()

        free_params = Info.list_dict_to_dict(free_params)

        del free_params['Posterior']
        del free_params['Mates']
        del free_params['Frozen']

        return Info.from_dict(free_params)

    def save(self, savepath):
        """Dump config and parameter tables under ``savepath``.

        Args:
            savepath: Directory path. Created if missing.
        """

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
        """Joint log-prior; ``-inf`` when the prior vanishes."""

        prior = self.prior
        if prior == 0:
            return -np.inf
        else:
            return np.log(prior)

    @property
    def weight_list(self):
        """Concatenated per-unit weights across every pair."""

        return np.hstack([pair.weight_list for pair in self.Pair])

    @property
    def has_nonunit_weights(self):
        """Whether any paired data unit uses a non-unit likelihood weight."""

        return any(pair.has_nonunit_weights for pair in self.Pair)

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

        return np.hstack([pair.stat_list for pair in self.Pair])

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

        return np.hstack([pair.npoint_list for pair in self.Pair])

    @property
    def npoint(self):
        """Total number of fitted data points across every pair."""

        return np.sum([pair.npoint for pair in self.Pair])

    @property
    def dof(self):
        """Degrees of freedom: :attr:`npoint` minus the free-parameter count."""

        return self.npoint - self.free_nparams

    @property
    def all_stat(self):
        """Per-pair statistic summary plus a totals row, ready for ``Info.from_dict``."""

        all_stat = OrderedDict()
        all_stat['Data'] = ['Total']
        all_stat['Model'] = ['Total']
        all_stat['Statistic'] = ['stat/dof']
        all_stat['Value'] = [f'{self.stat:.3f}/{self.dof:d}']
        all_stat['Bins'] = [self.npoint]

        for dt, mo in zip(self.Data, self.Model, strict=False):
            mex = mo.expr
            for sex, stat in zip(dt.names, dt.stats, strict=False):
                all_stat['Data'].insert(-1, sex)
                all_stat['Model'].insert(-1, mex)
                all_stat['Statistic'].insert(-1, stat)

        all_stat['Value'] = [stat for stat in self.stat_list] + all_stat['Value']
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
        """Write free-parameter values from the 1-indexed sequence ``theta``."""

        free_par = self.free_par
        if len(theta) != len(free_par):
            raise ValueError(f'Expected {len(free_par)} free parameter values, got {len(theta)}.')

        for i, thi in enumerate(theta):
            free_par[i + 1].val = thi

    @staticmethod
    def _same_val(a, b):
        """Compare scalar or array parameter values safely."""

        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            try:
                return np.array_equal(a, b, equal_nan=True)
            except TypeError:
                return np.array_equal(a, b)

        return a == b or (a != a and b != b)

    @contextmanager
    def _temp_state(self, theta=None, cfg_vals=None, par_vals=None):
        """Temporarily apply configs/parameters and unconditionally restore live state."""

        live_cfgs = [(cg, cg.val) for cg, _ in (cfg_vals or ())]
        live_pars = {}
        for pr, _ in par_vals or ():
            live_pars.setdefault(id(pr), (pr, pr.val))
        for pr in self.free_par.values():
            live_pars.setdefault(id(pr), (pr, pr.val))

        try:
            for cg, val in cfg_vals or ():
                if not self._same_val(cg.val, val):
                    cg.val = val
            for pr, val in par_vals or ():
                if not self._same_val(pr.val, val):
                    pr.val = val
            if theta is not None:
                self.at_par(theta)
            yield
        finally:
            for cg, val in live_cfgs:
                if not self._same_val(cg.val, val):
                    cg.val = val
            for pr, val in live_pars.values():
                if not self._same_val(pr.val, val):
                    pr.val = val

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
            Transformed parameter vector of the same length.
        """

        if self.prior_transform_func is None:
            free_par = self.free_par
            theta = np.array(cube)

            for i, cui in enumerate(cube):
                theta[i] = free_par[i + 1].prior.ppf(cui)

            return theta

        else:
            return self.prior_transform_func(self, cube)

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

        pointwise = np.asarray(self.loglike_func(self, theta), dtype=float)
        if pointwise.shape != (self.npoint,):
            raise ValueError(f'loglike_func must return {self.npoint} values')
        if np.isnan(pointwise).any():
            raise ValueError('loglike_func must not return NaN')

        return pointwise

    def calc_loglike(self, theta):
        """Apply ``theta`` and sum its pointwise log-likelihood."""

        return np.sum(self.calc_pointwise_loglike(theta))

    def calc_stat(self, theta):
        """Apply ``theta`` and return the summed fit statistic."""

        self.at_par(theta)

        return self.stat

    def calc_pseudo_residual(self, theta):
        """Apply ``theta`` and return the concatenated pseudo-residual vector."""

        self.at_par(theta)

        return self.pseudo_residual

    def calc_logprob(self, theta):
        """Return the unnormalised log-posterior; ``-inf`` outside the prior support."""

        lp = self.calc_logprior(theta)

        if not np.isfinite(lp):
            return -np.inf

        return lp + self.calc_loglike(theta)


class BayesInfer(Infer):
    """:class:`Infer` extension that wires up MultiNest and emcee drivers.

    Adds ``multinest`` and ``emcee`` methods that run the samplers,
    persist chains to ``savepath``, and return a :class:`Posterior` for
    downstream analysis.
    """

    def __init__(self, pairs=None):
        """Initialise like :class:`Infer` and tag the inference type."""
        super().__init__(pairs=pairs)

        self.inference_type = 'Bayesian Inference'

    def _clear_sampler_outputs(self):
        """Drop sampler-specific outputs from any previous run on this instance."""

        for attr in (
            'posterior_sample',
            'logevidence',
            'logevidence_err',
            'mcmc_chain',
            'sampler_type',
        ):
            self.__dict__.pop(attr, None)

    def multinest_prior_transform(self, cube):
        """MultiNest-facing wrapper around :meth:`prior_transform`."""

        return self.prior_transform(cube)

    def multinest_calc_loglike(self, theta):
        """MultiNest-facing wrapper around :meth:`calc_loglike`."""

        return self.calc_loglike(theta)

    def multinest_safe_prior_transform(self, cube, ndim, nparams):
        """MultiNest C-callback wrapper that writes ``cube`` in place.

        Records Python exceptions because ctypes cannot propagate them across
        the C callback boundary.
        """

        try:
            cube_arr = np.array([cube[i] for i in range(ndim)])
            theta_arr = self.multinest_prior_transform(cube_arr)
            for i in range(ndim):
                cube[i] = theta_arr[i]
        except Exception as e:
            self._record_multinest_callback_error('prior', e)

    def multinest_safe_calc_loglike(self, cube, ndim, nparams, lnew):
        """MultiNest C-callback log-likelihood; returns ``-2e100`` when non-finite."""

        if getattr(self, '_multinest_callback_error', None) is not None:
            return -2e100

        try:
            cube_arr = np.array([cube[i] for i in range(ndim)])
            ll = float(self.multinest_calc_loglike(cube_arr))
            if not np.isfinite(ll):
                return -2e100
            return ll
        except Exception as e:
            self._record_multinest_callback_error('loglikelihood', e)
            return -2e100

    def _record_multinest_callback_error(self, stage, error):
        """Keep the first callback error for propagation after MultiNest returns."""

        if getattr(self, '_multinest_callback_error', None) is None:
            self._multinest_callback_error = (stage, error)

    @staticmethod
    def _get_multinest_evidence_from_plain(stats_file):
        """Parse plain NS global log-evidence and its error from ``stats.dat``.

        Args:
            stats_file: Path to MultiNest's ``stats.dat``.

        Returns:
            A ``(log-evidence, error)`` tuple, or ``None`` if the line cannot
            be read. Used as a fallback when INS writes an unparseable subnormal
            evidence that breaks ``get_stats``.
        """

        try:
            with open(stats_file) as f:
                line = f.readline()
            value, error = line.split(':', 1)[1].split('+/-', 1)
            return float(value), float(error)
        except (OSError, IndexError, ValueError):
            return None

    @staticmethod
    def _get_multinest_evidence_from_stats(posterior_stats, ins):
        """Return matching log-evidence and error from MultiNest statistics."""

        ins_logevidence = posterior_stats.get('nested importance sampling global log-evidence')
        if ins and ins_logevidence is not None and np.isfinite(ins_logevidence):
            return (
                ins_logevidence,
                posterior_stats['nested importance sampling global log-evidence error'],
            )

        return (
            posterior_stats['nested sampling global log-evidence'],
            posterior_stats['nested sampling global log-evidence error'],
        )

    @staticmethod
    def _get_multinest_ev_niter(savepath_prefix):
        """Return the number of rejected points recorded in ``ev.dat``."""

        ev_path = savepath_prefix + 'ev.dat'
        if not os.path.exists(ev_path):
            return 0
        with open(ev_path) as f:
            return sum(1 for _ in f)

    def multinest(
        self,
        nlive=500,
        resume=True,
        verbose=False,
        max_iter=None,
        ins=True,
        savepath='./',
        random_seed=None,
    ):
        """Run MultiNest and return a :class:`Posterior` wrapping the result.

        Args:
            nlive: Number of live points.
            resume: Resume from any chain already present under ``savepath``.
            verbose: Forward MultiNest's verbose flag.
            max_iter: Hard cap on nested-sampling iterations, a backstop
                against runs that never reach the evidence tolerance (e.g.
                likelihood plateaus). ``None`` (default) caps at
                ``nlive * 50``, well above the ``~nlive * H`` a normal run
                needs, so it never clips genuine convergence. A run that hits
                this cap has not converged; its result is unreliable. When
                ``resume=True`` and ``1-max_iter_warning.txt`` already exists
                under ``savepath``, sampling is skipped and the saved outputs
                are reused. Delete that file or pass ``resume=False`` to
                force a fresh run (optionally with a larger ``max_iter``).
            ins: Enable INS for a more accurate evidence. ``True``
                (default) suits most fits, but INS weights can underflow
                when the posterior rails against a hard prior boundary,
                yielding a NaN/subnormal evidence that corrupts
                ``stats.dat``. Set ``False`` for such boundary-pinned fits
                to fall back to the robust plain nested-sampling evidence.
            savepath: Directory for MultiNest outputs and the parameter-sample export.
            random_seed: Seed forwarded to MultiNest for reproducible runs.
                ``None`` (default) lets MultiNest pick a system-time seed,
                so different runs differ.

        Returns:
            A :class:`~bayspec.infer.analyzer.Posterior`.
        """

        import pymultinest

        from .analyzer import Posterior

        self._clear_sampler_outputs()
        self.sampler_type = 'nested'

        self._you_free()

        max_iter = nlive * 50 if max_iter is None else int(max_iter)

        savepath_prefix = savepath + '/1-'
        max_iter_warning_path = savepath_prefix + 'max_iter_warning.txt'

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        capped = resume and os.path.exists(max_iter_warning_path)

        if capped:
            warnings.warn(
                'Previous MultiNest run hit max_iter without converging; '
                'reusing saved outputs (no further sampling). '
                'Delete 1-max_iter_warning.txt or set resume=False to rerun.',
                stacklevel=2,
            )
        else:
            if os.path.exists(max_iter_warning_path):
                os.remove(max_iter_warning_path)
            self._multinest_callback_error = None
            pymultinest.run(
                LogLikelihood=self.multinest_safe_calc_loglike,
                Prior=self.multinest_safe_prior_transform,
                n_dims=self.free_nparams,
                resume=resume,
                verbose=verbose,
                n_live_points=nlive,
                outputfiles_basename=savepath_prefix,
                sampling_efficiency=0.3,
                importance_nested_sampling=ins,
                multimodal=False,
                max_iter=max_iter,
                seed=-1 if random_seed is None else int(random_seed),
            )
            if self._multinest_callback_error is not None:
                stage, error = self._multinest_callback_error
                raise RuntimeError(f'MultiNest {stage} callback failed: {error}') from error

        niter = self._get_multinest_ev_niter(savepath_prefix)
        if not capped and niter >= max_iter:
            capped = True
            msg = (
                f'MultiNest stopped at the max_iter cap ({max_iter} iterations) '
                'without reaching the evidence tolerance: the posterior and '
                'evidence are unreliable. Check for likelihood plateaus or overly '
                'wide priors, or rerun with a larger max_iter.'
            )
            warnings.warn(msg, stacklevel=2)
            with open(max_iter_warning_path, 'w') as f:
                f.write(msg + '\n')

        multinest_analyzer = pymultinest.Analyzer(
            outputfiles_basename=savepath_prefix, n_params=self.free_nparams
        )

        try:
            posterior_stats = multinest_analyzer.get_stats()
        except ValueError as e:
            # get_stats() chokes when INS writes a subnormal evidence without an
            # exponent marker (e.g. ``0.19...-322``) into stats.dat: a sign the INS
            # evidence is garbage from a posterior pinned to a prior boundary. The
            # plain NS evidence is on a separate, well-formed line, so recover that
            # and carry on rather than failing the whole run.
            posterior_stats = None
            evidence = self._get_multinest_evidence_from_plain(savepath_prefix + 'stats.dat')
            if evidence is None:
                raise RuntimeError(
                    f'pymultinest could not parse the MultiNest stats file ({e}), and '
                    f'the plain nested-sampling evidence was also unreadable. This '
                    f'usually means the run did not converge and the posterior '
                    f'collapsed onto a prior boundary. '
                    + (f'The max_iter cap ({max_iter}) was also hit. ' if capped else '')
                    + 'Inspect the model and priors for this dataset.'
                ) from e
            self.logevidence, self.logevidence_err = evidence
            warnings.warn(
                'INS evidence in stats.dat was unparseable (likely a boundary-pinned, '
                'non-converged posterior); falling back to the plain nested-sampling '
                'log-evidence.',
                stacklevel=2,
            )
        else:
            self.logevidence, self.logevidence_err = self._get_multinest_evidence_from_stats(
                posterior_stats, ins
            )

        equal_weighted_posterior = multinest_analyzer.get_equal_weighted_posterior()
        self.posterior_sample = equal_weighted_posterior[:, : self.free_nparams]
        np.savetxt(savepath_prefix + 'posterior_sample.txt', self.posterior_sample)

        with open(savepath_prefix + 'nlive.json', 'w') as f:
            json.dump(nlive, f, indent=4, cls=JsonEncoder)
        if posterior_stats is not None:
            with open(savepath_prefix + 'posterior_stats.json', 'w') as f:
                json.dump(
                    posterior_stats,
                    f,
                    indent=4,
                    cls=JsonEncoder,
                )

        return Posterior(self)

    def emcee_calc_logprob(self, theta):
        """emcee-facing wrapper around :meth:`calc_logprob`."""

        return self.calc_logprob(theta)

    def emcee(self, nstep=1000, discard=100, resume=True, savepath='./', random_seed=None):
        """Run emcee and return a :class:`Posterior` wrapping the flattened chain.

        Args:
            nstep: Number of MCMC steps per walker.
            discard: Burn-in steps discarded before flattening.
            resume: Reuse an existing chain cached under ``savepath``.
            savepath: Directory for chain outputs.
            random_seed: Seed for reproducible runs. ``None`` (default)
                lets emcee draw fresh entropy, so different runs differ.

        Returns:
            A :class:`~bayspec.infer.analyzer.Posterior`.
        """

        import emcee

        from .analyzer import Posterior

        self._clear_sampler_outputs()
        self.sampler_type = 'mcmc'

        self._you_free()

        savepath_prefix = savepath + '/1-'

        if not os.path.exists(savepath):
            os.makedirs(savepath)

        rng = np.random.default_rng(random_seed)
        ndim = self.free_nparams
        nwalkers = 32 if 2 * ndim < 32 else 2 * ndim
        pos = self.free_pvalues + 1e-4 * rng.standard_normal((nwalkers, ndim))

        if (not resume) or (not os.path.exists(savepath_prefix + '.npz')):
            # emcee proposals draw from numpy's global RNG; seed it only on opt-in.
            if random_seed is not None:
                np.random.seed(int(random_seed))
            emcee_sampler = emcee.EnsembleSampler(nwalkers, ndim, self.emcee_calc_logprob)
            emcee_sampler.run_mcmc(pos, nstep, progress=True)

            mcmc_chain = emcee_sampler.get_chain()
            np.savez(savepath_prefix + '.npz', chain=mcmc_chain)

            try:
                autocorr_time = emcee_sampler.get_autocorr_time()
                with open(savepath_prefix + 'autocorr_time.json', 'w') as f:
                    json.dump(
                        autocorr_time,
                        f,
                        indent=4,
                        cls=JsonEncoder,
                    )
            except Exception:
                pass

        self.mcmc_chain = np.load(savepath_prefix + '.npz')['chain']
        self.posterior_sample = self.mcmc_chain[discard:, :, :].reshape(-1, ndim)

        np.savetxt(savepath_prefix + 'posterior_sample.txt', self.posterior_sample)
        with open(savepath_prefix + 'nstep.json', 'w') as f:
            json.dump(nstep, f, indent=4, cls=JsonEncoder)
        with open(savepath_prefix + 'discard.json', 'w') as f:
            json.dump(discard, f, indent=4, cls=JsonEncoder)

        return Posterior(self)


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
        """Apply ``theta`` and return ``-2 ln prior`` summed over the free parameters.

        The log densities are summed directly (no product of densities), so
        many parameters do not underflow; ``inf`` outside a prior's support.
        """

        self.at_par(theta)

        return -2 * np.sum([par.prior.logpdf(par.val) for par in self.free_par.values()])

    def _get_fit_ranges(self):
        """Per-parameter ``(low, high)`` bounds for the minimisers and the bootstrap.

        Without :attr:`prior_penalty` these are :attr:`free_pranges` (the full
        support of uniform priors, the central 95% of the others), which turn a
        non-uniform prior into a hard range. With it the prior is already in the
        cost, so each parameter gets its prior's full support (unbounded for a
        normal prior) and the fit is not cut at the 95% edges.
        """

        if not self.prior_penalty:
            return list(self.free_pranges)

        return [tuple(par.prior.interval(1.0)) for par in self.free_par.values()]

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

        theta = [params[pl] for pl in self.clean_free_plabels]
        residual = self.calc_pseudo_residual(theta)

        if self.prior_penalty:
            prior_residual = []
            for pl, par in zip(self.clean_free_plabels, self.free_par.values(), strict=False):
                if par.prior.expr == 'norm':
                    loc, scale = par.prior.args
                    prior_residual.append((params[pl].value - loc) / scale)
            residual = np.append(residual, prior_residual)

        return residual

    def lmfit(self, savepath=None):
        """Run ``lmfit.minimize`` on the pseudo-residuals and bootstrap the result.

        Args:
            savepath: Optional directory for persisted bootstrap samples
                and summary JSON; pass ``None`` to skip disk IO.

        Returns:
            A :class:`~bayspec.infer.analyzer.Bootstrap`.

        Raises:
            ValueError: With :attr:`prior_penalty`, if a free parameter has a
                prior other than ``unif`` or ``norm``.
        """

        import lmfit

        from .analyzer import Bootstrap

        self._you_free()

        if self.prior_penalty:
            for pl, par in zip(self.clean_free_plabels, self.free_par.values(), strict=False):
                if par.prior.expr not in ('unif', 'norm'):
                    raise ValueError(
                        f'lmfit with prior_penalty supports only unif and norm priors, '
                        f'got {par.prior.expr} for {pl}'
                    )

        ranges = self._get_fit_ranges()
        starts = self._clip_start_values(ranges)

        lmfit_params = lmfit.Parameters()

        for pl, pv, pr in zip(self.clean_free_plabels, starts, ranges, strict=False):
            lmfit_params.add(pl, value=pv, min=pr[0], max=pr[1], vary=True)

        lmfit_result = lmfit.minimize(self.lmfit_residual, lmfit_params)

        self._display_results(lmfit_result)

        values = np.array([lmfit_result.params[pl].value for pl in self.clean_free_plabels])
        errors = np.array(
            [
                np.nan if lmfit_result.params[pl].stderr is None else lmfit_result.params[pl].stderr
                for pl in self.clean_free_plabels
            ]
        )
        covar = getattr(lmfit_result, 'covar', None)

        self._make_bootstrap_sample(values, covar=covar, errors=errors)

        maxlike_res = {'values': values, 'errors': errors, 'covar': covar}

        if savepath is not None:
            savepath_prefix = savepath + '/1-'

            np.savetxt(savepath_prefix + 'bootstrap_sample.txt', self.bootstrap_sample)
            with open(savepath_prefix + 'maxlike_res.json', 'w') as f:
                json.dump(
                    maxlike_res,
                    f,
                    indent=4,
                    cls=JsonEncoder,
                )

        return Bootstrap(self)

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

    def iminuit(self, savepath=None, ncall=10000):
        """Run iminuit's ``migrad`` + ``hesse`` + ``minos`` and bootstrap the result.

        Args:
            savepath: Optional directory for persisted bootstrap samples
                and summary JSON.
            ncall: Approximate function-call budget for Migrad. Pass ``None``
                to use iminuit's automatic budget.

        Returns:
            A :class:`~bayspec.infer.analyzer.Bootstrap`.
        """

        import iminuit

        from .analyzer import Bootstrap

        self._you_free()

        ranges = self._get_fit_ranges()
        starts = self._clip_start_values(ranges)

        minuit = iminuit.Minuit(self.iminuit_cost, *starts, name=self.clean_free_indexed_plabels)
        minuit.errordef = 2 * iminuit.Minuit.LIKELIHOOD
        minuit.print_level = 0

        for pl, pr in zip(self.clean_free_indexed_plabels, ranges, strict=False):
            minuit.limits[pl] = pr

        minuit.migrad(ncall=ncall)
        if not minuit.valid:
            self._display_results(minuit)
            raise RuntimeError(f'Migrad did not converge: {minuit.fmin!r}')

        minuit.hesse()
        if not minuit.valid:
            self._display_results(minuit)
            raise RuntimeError(f'Fit is invalid after Hesse: {minuit.fmin!r}')

        minuit.minos()

        self._display_results(minuit)

        values = np.array([par.value for par in minuit.params])
        errors = np.array([par.error for par in minuit.params])
        minos_errors = np.array([par.merror for par in minuit.params])
        covar = None if minuit.covariance is None else np.asarray(minuit.covariance)

        self._make_bootstrap_sample(values, covar=covar, errors=errors)

        maxlike_res = {
            'values': values,
            'errors': errors,
            'minos_errors': minos_errors,
            'covar': covar,
        }

        if savepath is not None:
            savepath_prefix = savepath + '/1-'

            np.savetxt(savepath_prefix + 'bootstrap_sample.txt', self.bootstrap_sample)
            with open(savepath_prefix + 'maxlike_res.json', 'w') as f:
                json.dump(
                    maxlike_res,
                    f,
                    indent=4,
                    cls=JsonEncoder,
                )

        return Bootstrap(self)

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
            label: Free-parameter label, as in :attr:`free_plabels`.
            values: Values of that parameter, in scan order.
            ncall: Approximate migrad call budget per point.

        Returns:
            Array with the minimum cost at each value: ``-2 ln L``, or
            ``-2 ln L - 2 ln prior`` with :attr:`prior_penalty`.

        Raises:
            ValueError: If ``label`` is not a free parameter.
        """

        import iminuit

        self._you_free()

        if label not in self.free_plabels:
            raise ValueError(f'{label} is not a free parameter')

        theta_before = list(self.free_pvalues)
        profile_idx = self.free_plabels.index(label)
        names = self.clean_free_indexed_plabels
        profile_name = names[profile_idx]

        ranges = self._get_fit_ranges()
        ranges[profile_idx] = (-np.inf, np.inf)
        starts = self._clip_start_values(ranges)

        minuit = iminuit.Minuit(self.iminuit_cost, *starts, name=names)
        minuit.errordef = 2 * iminuit.Minuit.LIKELIHOOD
        minuit.print_level = 0
        for name, pr in zip(names, ranges, strict=False):
            if name != profile_name:
                minuit.limits[name] = pr
        minuit.fixed[profile_name] = True

        cost = []
        invalid = []
        for value in values:
            minuit.values[profile_name] = value
            minuit.migrad(ncall=ncall)
            cost.append(minuit.fval)
            if not minuit.valid:
                invalid.append(value)

        if invalid:
            msg = f'migrad not valid at {len(invalid)} of {len(cost)} values of {label}'
            warnings.warn(msg, UserWarning, stacklevel=2)

        self.at_par(theta_before)

        return np.array(cost)
