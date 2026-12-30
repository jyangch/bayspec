import ast
import copy
import gc
import inspect
import pickle
import warnings
import weakref

import numpy as np
import pytest

from _test_support import example_path
from bayspec.data.data import Data, DataUnit
from bayspec.data.response import Auxiliary, Redistribution, Response
from bayspec.data.spectrum import Background, Source
from bayspec.infer.analyzer import Posterior
from bayspec.infer.bayes import BayesInfer
from bayspec.infer.pair import Pair
from bayspec.infer.samplers._pool import InferPool
from bayspec.model.local import cpl
from bayspec.util.param import Par
from bayspec.util.prior import unif
from bayspec.util.tools import WeakRefSet

ME_DIR = example_path('quickstart')
ME2_DIR = example_path('intermediate')
PHAII_DIR = example_path('phaii')
LE_DIR = example_path('advanced')


def _make_me_unit(**kwargs):

    defaults = dict(
        src=f'{ME_DIR}/me.src',
        bkg=f'{ME_DIR}/me.bkg',
        rsp=f'{ME_DIR}/me.rsp',
        stat='pgstat',
        notc=[8, 900],
    )
    defaults.update(kwargs)
    return DataUnit(**defaults)


def _make_synthetic_unit(src_counts, bkg_counts, **kwargs):

    nchan = len(src_counts)
    src = Source(
        counts=np.asarray(src_counts, dtype=float),
        errors=np.sqrt(np.asarray(src_counts, dtype=float)),
        exposure=10.0,
        quality=np.zeros(nchan, dtype=int),
        grouping=np.ones(nchan, dtype=int),
        backscale=1.0,
    )
    bkg = Background(
        counts=np.asarray(bkg_counts, dtype=float),
        errors=np.sqrt(np.asarray(bkg_counts, dtype=float)),
        exposure=10.0,
        quality=np.zeros(nchan, dtype=int),
        grouping=np.ones(nchan, dtype=int),
        backscale=1.0,
    )
    edges = np.linspace(1.0, float(nchan + 1), nchan + 1)
    chbin = np.column_stack([edges[:-1], edges[1:]])
    rsp = Response(phbin=chbin.copy(), chbin=chbin.copy(), drm=np.eye(nchan, dtype=float))
    return DataUnit(src=src, bkg=bkg, rsp=rsp, **kwargs)


def test_bound_pair_and_infer_sync_live_weight_notc_and_rebn():
    """Bound Pair/Infer must sync weight, notc, and rebn while preserving rf."""

    unit = _make_me_unit(weight=1, notc=[8, 900])
    data = Data([('me', unit)])
    model = cpl()
    pair = Pair(data, model)
    infer = BayesInfer([(data, model)])

    # warm caches before live edits.
    base_ll = pair.loglike
    base_npoint = pair.npoint
    assert base_npoint == len(unit.grouping_slice) == 119

    # 1. changing weight from 1 to 2 scales Pair and Infer loglike to match a fresh build.
    unit.weight = 2
    ref_w2 = Pair(Data([('me', _make_me_unit(weight=2, notc=[8, 900]))]), cpl())
    assert np.isclose(pair.loglike, ref_w2.loglike, rtol=0.0, atol=1e-12)
    assert np.isclose(pair.loglike, 2.0 * base_ll, rtol=0.0, atol=1e-12)
    assert np.allclose(pair.pointwise_loglike, ref_w2.pointwise_loglike, rtol=0.0, atol=1e-12)
    assert np.isclose(infer.loglike, ref_w2.loglike, rtol=0.0, atol=1e-12)

    # 2. narrowing notc to [30, 100] updates channel count and likelihood on the bound Pair.
    unit.notc = [30, 100]
    ref_narrow = Pair(Data([('me', _make_me_unit(weight=2, notc=[30, 100]))]), cpl())
    assert pair.npoint == ref_narrow.npoint == 27
    assert np.isclose(pair.loglike, ref_narrow.loglike, rtol=0.0, atol=1e-12)
    assert np.allclose(pair.pointwise_loglike, ref_narrow.pointwise_loglike, rtol=0.0, atol=1e-12)

    # 3. unfreezing rf=3 and changing plotting rebn preserves rf identity, value, and fit bins.
    rf = unit.rsp_ins.factor
    rf.frozen = False
    rf.val = 3.0
    infer._sync_free()
    ll_before_rebn = pair.loglike
    pw_before_rebn = pair.pointwise_loglike.copy()
    npoint_before_rebn = pair.npoint
    re_len_before = len(data.src_re_counts[0])

    unit.rebn = {'min_evt': 2000}

    assert unit.rsp_ins.factor is rf
    assert unit.params['rf'] is rf
    assert data.pdicts['me']['rf'] is rf
    assert data.par['3'] is rf
    assert any(par is rf for par in infer.free_par.values())
    assert rf.frozen is False
    assert rf.val == 3.0
    assert pair.npoint == npoint_before_rebn
    assert np.isclose(pair.loglike, ll_before_rebn, rtol=0.0, atol=1e-12)
    assert np.allclose(pair.pointwise_loglike, pw_before_rebn, rtol=0.0, atol=1e-12)

    ref_rebn = _make_me_unit(weight=2, notc=[30, 100], rebn={'min_evt': 2000})
    assert len(data.src_re_counts[0]) == len(ref_rebn.src_re_counts)
    assert len(data.src_re_counts[0]) < re_len_before
    assert np.allclose(data.src_re_counts[0], ref_rebn.src_re_counts)


def test_grpg_and_stat_dependency_table():
    """grpg and stat updates must match fresh units, including min_sigma grouping."""

    unit = _make_me_unit(stat='pgstat', notc=[8, 900], grpg=None, rebn=None)
    data = Data([('me', unit)])
    pair = Pair(data, cpl())
    _ = pair.loglike

    # grpg updates fit bins and mirrors into rebn when rebn is None.
    unit.grpg = {'min_evt': 40}
    ref_grpg = Pair(Data([('me', _make_me_unit(grpg={'min_evt': 40}))]), cpl())
    assert pair.npoint == ref_grpg.npoint
    assert np.allclose(pair.pointwise_loglike, ref_grpg.pointwise_loglike)
    assert np.array_equal(unit.rebining_slice, unit.grouping_slice)
    assert np.allclose(data.src_re_counts[0], ref_grpg.data.src_re_counts[0])

    # explicit rebn must not be overwritten when grpg changes later.
    unit.rebn = {'min_evt': 80}
    explicit_rebn_slice = unit.rebining_slice.copy()
    unit.grpg = {'min_evt': 25}
    assert np.array_equal(unit.rebining_slice, explicit_rebn_slice)

    # stat switch updates the stat-dependent min_sigma grouping and rebinning.
    unit.grpg = {'min_sigma': 3}
    unit.rebn = {'min_sigma': 5}
    _ = pair.loglike
    unit.stat = 'cstat'
    ref_unit = _make_me_unit(stat='cstat', grpg={'min_sigma': 3}, rebn={'min_sigma': 5})
    ref_pair = Pair(Data([('me', ref_unit)]), cpl())
    assert data.stats == ['cstat']
    assert pair.npoint == ref_pair.npoint
    assert np.allclose(pair.pointwise_loglike, ref_pair.pointwise_loglike)
    assert np.array_equal(unit.grouping_slice, ref_unit.grouping_slice)
    assert np.array_equal(unit.rebining_slice, ref_unit.rebining_slice)


def test_failed_setters_preserve_state_caches_and_skip_notify():
    """Rejected edits must leave caches and the parent Data untouched."""

    unit = _make_me_unit(stat='pgstat', notc=[8, 900])
    data = Data([('me', unit)])
    pair = Pair(data, cpl())
    warm_ll = pair.loglike
    counts_before = unit.src_counts
    pdicts_before = data.pdicts

    # rejected notc / grpg / rebn / stat / weight must not touch caches or notify Data.
    with pytest.raises(ValueError, match='no channel is both quality-good and noticed'):
        unit.notc = [1e6, 2e6]
    assert unit.src_counts is counts_before
    assert data.pdicts is pdicts_before

    with pytest.raises(ValueError, match='dict'):
        unit.grpg = 'bad'
    with pytest.raises(ValueError, match='dict'):
        unit.rebn = 'bad'
    with pytest.raises(ValueError, match='str'):
        unit.stat = 123
    with pytest.raises(ValueError, match="'weight' must be a finite real number"):
        unit.weight = float('nan')
    with pytest.raises(ValueError, match="'weight' must be a finite real number"):
        unit.weight = True

    assert unit.src_counts is counts_before
    assert data.pdicts is pdicts_before
    assert np.isclose(pair.loglike, warm_ll)

    # valid rebn and weight updates leave the fit likelihood unchanged apart from the weight.
    unit.rebn = {'min_evt': 30}
    unit.weight = 2
    assert np.isclose(pair.loglike, 2.0 * warm_ll)

    # grouped-error validation: raw zero channel merged into a nonzero bin passes chi2,
    # while ungrouping fails on the candidate slice and preserves the prior state and caches.
    syn = _make_synthetic_unit(
        src_counts=[0.0, 25.0, 30.0, 40.0],
        bkg_counts=[0.0, 5.0, 6.0, 8.0],
        stat='pgstat',
        grpg={'min_evt': 20},
    )
    syn_data = Data([('syn', syn)])
    syn_pair = Pair(syn_data, cpl())
    _ = syn_pair.loglike

    # switching to chi2 succeeds while the zero channel is merged.
    syn.stat = 'chi2'
    assert syn.stat == 'chi2'
    assert len(syn.grouping_slice) == 3

    # dropping grpg exposes the zero-error bin: must fail on candidate slice and keep state.
    syn_counts = syn.src_counts
    syn_pdicts = syn_data.pdicts
    with pytest.raises(ValueError, match='nonzero error'):
        syn.grpg = None
    assert syn.grpg == {'min_evt': 20}
    assert syn.src_counts is syn_counts
    assert syn_data.pdicts is syn_pdicts

    # rejecting pgstat -> chi2 when ungrouped keeps the previous stat and caches.
    syn2 = _make_synthetic_unit(
        src_counts=[0.0, 25.0, 30.0, 40.0],
        bkg_counts=[0.0, 5.0, 6.0, 8.0],
        stat='pgstat',
    )
    syn2_pair = Pair(Data([('syn2', syn2)]), cpl())
    syn2_ll = syn2_pair.loglike
    syn2_counts = syn2.src_counts
    with pytest.raises(ValueError, match='nonzero error'):
        syn2.stat = 'chi2'
    assert syn2.stat == 'pgstat'
    assert syn2.src_counts is syn2_counts
    assert syn2_pair.loglike == syn2_ll


def test_weak_containers_unique_registration_and_gc():
    """Container registration must handle duplicate keys and GC without leaks."""

    u1 = _make_me_unit(weight=1, notc=[8, 900])
    u2 = _make_me_unit(weight=1, notc=[8, 900])

    # same unit registered under two keys in one Data.
    d = Data([('a', u1), ('b', u1)])
    assert np.array_equal(d.weights, np.array([1, 1]))
    del d['a']
    u1.weight = 3
    assert np.array_equal(d.weights, np.array([3]))

    # replace via __setitem__ while still present under another key, then remove last key.
    d['a'] = u1
    d['a'] = u2
    u1.weight = 4
    assert np.array_equal(d.weights, np.array([4, 1]))
    del d['b']
    pdicts_before = d.pdicts
    u1.weight = 9
    assert d.pdicts is pdicts_before
    assert np.array_equal(d.weights, np.array([1]))

    # multiple Data containers + GC drop without leaking references.
    u1.weight = 1
    d1 = Data([('m', u1)])
    d2 = Data([('m', u1)])
    d1_ref = weakref.ref(d1)
    del d1
    gc.collect()
    assert d1_ref() is None
    u1.weight = 5
    assert np.array_equal(d2.weights, np.array([5]))


def test_dataunit_and_pair_pickle_and_deepcopy_restore_live_wiring():
    """pickle and copy.deepcopy must recreate live WeakSets and restore Data wiring."""

    u1 = _make_me_unit(weight=5, notc=[8, 900])
    d_plain = Data([('m', u1)])
    for roundtrip in (
        lambda obj: pickle.loads(pickle.dumps(obj)),
        copy.deepcopy,
    ):
        u_rt = roundtrip(u1)
        assert isinstance(u_rt._containers._refs, weakref.WeakSet)
        u_rt.weight = 7
        assert u_rt.weight == 7
        assert u1.weight == 5

        d_rt = roundtrip(d_plain)
        assert isinstance(d_rt['m']._containers._refs, weakref.WeakSet)
        d_rt['m'].weight = 10
        assert np.array_equal(d_rt.weights, np.array([10]))
        assert np.array_equal(d_plain.weights, np.array([5]))

    pair = Pair(Data([('m', u1)]), cpl())
    ll_orig = pair.loglike
    pair_rt = copy.deepcopy(pair)
    assert isinstance(pair_rt.data['m']._containers._refs, weakref.WeakSet)
    pair_rt.data['m'].weight = 10
    assert np.array_equal(pair_rt.data.weights, np.array([10]))
    assert np.isclose(pair_rt.loglike, 2.0 * ll_orig)
    assert np.array_equal(pair.data.weights, np.array([5]))
    assert np.isclose(pair.loglike, ll_orig)


def test_dataunit_and_pair_dill_and_pool_preserve_live_wiring():
    """dill serialization and InferPool workers must preserve live post-binding updates."""

    dill = pytest.importorskip('dill')

    u1 = _make_me_unit(weight=5, notc=[8, 900])
    d_plain = Data([('m', u1)])

    u_rt = dill.loads(dill.dumps(u1))
    assert isinstance(u_rt._containers._refs, weakref.WeakSet)
    u_rt.weight = 7
    assert u_rt.weight == 7
    assert u1.weight == 5

    d_rt = dill.loads(dill.dumps(d_plain))
    assert isinstance(d_rt['m']._containers._refs, weakref.WeakSet)
    d_rt['m'].weight = 10
    assert np.array_equal(d_rt.weights, np.array([10]))
    assert np.array_equal(d_plain.weights, np.array([5]))

    pair = Pair(Data([('m', u1)]), cpl())
    ll_orig = pair.loglike
    pair_rt = dill.loads(dill.dumps(pair))
    assert isinstance(pair_rt.data['m']._containers._refs, weakref.WeakSet)
    pair_rt.data['m'].weight = 10
    assert np.array_equal(pair_rt.data.weights, np.array([10]))
    assert np.isclose(pair_rt.loglike, 2.0 * ll_orig)
    assert np.array_equal(pair.data.weights, np.array([5]))
    assert np.isclose(pair.loglike, ll_orig)

    u_pool = _make_me_unit(weight=1, notc=[8, 900])
    d_pool = Data([('me', u_pool)])
    m_pool = cpl()
    infer = BayesInfer([(d_pool, m_pool)])
    _ = infer.loglike
    u_pool.weight = 2
    u_pool.notc = [30, 100]
    u_pool.rebn = {'min_evt': 40}
    theta = np.array([par.val for par in infer.free_par.values()], dtype=float)
    with InferPool(infer, n_workers=2) as pool:
        pw_pool, lp_pool = pool.eval_posterior_sample(theta[None, :])
    np.testing.assert_allclose(pw_pool[0], infer.calc_pointwise_loglike(theta))
    np.testing.assert_allclose(lp_pool[0], infer.calc_logprior(theta))


def test_rebn_clears_every_cache_and_no_fits_reload_or_par_rebuild(monkeypatch):
    """rebn evicts every cache, fit values unchanged; 5 setters never reload FITS."""

    unit = _make_me_unit(stat='pgstat', notc=[8, 900])
    sf = unit.src_ins.factor
    sf.frozen = False
    sf.val = 1.0

    # collect every memoized_property on DataUnit whose name contains '_re_'.
    tree = ast.parse(inspect.getsource(DataUnit))
    rebin_props = []
    for node in tree.body[0].body:
        if not isinstance(node, ast.FunctionDef):
            continue
        is_cached = any(
            isinstance(dec, ast.Call)
            and isinstance(dec.func, ast.Name)
            and dec.func.id == 'memoized_property'
            for dec in node.decorator_list
        )
        if is_cached and '_re_' in node.name:
            rebin_props.append(node.name)
    assert len(rebin_props) > 0

    for name in rebin_props:
        _ = getattr(unit, name)
    fit_cts = unit.src_counts.copy()

    unit.rebn = {'min_evt': 40}

    # no cache survives, whatever its name: none relies on a '_re_' naming rule
    assert not any(key.startswith('_cached_') for key in vars(unit))
    assert np.array_equal(unit.src_counts, fit_cts)

    # forbid any FITS reload and verify all 5 setters preserve all 5 Par identities.
    def _forbid(*args, **kwargs):
        raise AssertionError('unexpected FITS reload')

    monkeypatch.setattr(Source, 'from_plain', classmethod(_forbid))
    monkeypatch.setattr(Background, 'from_plain', classmethod(_forbid))
    monkeypatch.setattr(Response, 'from_plain', classmethod(_forbid))

    par_ids = {k: id(v) for k, v in unit.params.items()}
    unit.weight = 1.5
    unit.rebn = {'min_evt': 30}
    unit.grpg = {'min_evt': 20}
    unit.notc = [20, 400]
    unit.stat = 'pgstat'
    assert {k: id(v) for k, v in unit.params.items()} == par_ids


def test_historical_posterior_snapshots_weights_and_waic_warning():
    """Completed Posterior must keep fit-time weights and power-likelihood warnings."""

    unit = _make_me_unit(weight=1, notc=[8, 900])
    data = Data([('me', unit)])
    model = cpl()
    infer = BayesInfer([(data, model)])
    rng = np.random.default_rng(42)
    base = np.array([par.val for par in infer.free_par.values()], dtype=float)
    infer.posterior_sample = base[None, :] + rng.normal(0.0, 1e-2, size=(16, len(base)))

    post_w1 = Posterior(infer)
    assert np.array_equal(post_w1.weight_list, np.array([1]))
    assert post_w1.has_nonunit_weights is False

    # mutate live weight to 2 after Posterior construction.
    unit.weight = 2
    assert np.array_equal(infer.weight_list, np.array([2]))
    assert infer.has_nonunit_weights is True
    assert np.array_equal(post_w1.weight_list, np.array([1]))
    assert post_w1.has_nonunit_weights is False

    # mutating returned array must not corrupt the snapshot.
    w_copy = post_w1.weight_list
    w_copy[0] = 99
    assert np.array_equal(post_w1.weight_list, np.array([1]))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _ = post_w1.waic(scale='deviance')
    assert not any('power likelihood' in str(w.message) for w in caught)

    # reverse direction: fit at weight=2, then mutate live weight back to 1.
    post_w2 = Posterior(infer)
    assert np.array_equal(post_w2.weight_list, np.array([2]))
    assert post_w2.has_nonunit_weights is True
    unit.weight = 1
    assert np.array_equal(post_w2.weight_list, np.array([2]))
    assert post_w2.has_nonunit_weights is True
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter('always')
        _ = post_w2.waic(scale='deviance')
    assert any('power likelihood' in str(w.message) for w in caught2)


def test_incomplete_dataunit_accepts_valid_edits_and_rejects_invalid_types():
    """Incomplete DataUnit accepts valid edits and rejects invalid setter types."""

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        inc = DataUnit(src=f'{ME_DIR}/me.src', rsp=None)
    assert not inc.completeness
    inc.weight = 2.5
    inc.stat = 'cstat'
    inc.notc = [10, 500]
    inc.grpg = {'min_evt': 15}
    inc.rebn = {'min_evt': 30}
    assert (inc.weight, inc.stat, inc.notc, inc.grpg, inc.rebn) == (
        2.5,
        'cstat',
        [[10, 500]],
        {'min_evt': 15},
        {'min_evt': 30},
    )
    with pytest.raises(ValueError, match="'weight' must be a finite real number"):
        inc.weight = np.inf
    with pytest.raises(ValueError, match='str'):
        inc.stat = 0
    with pytest.raises(ValueError, match='list or array'):
        inc.notc = 'bad'
    with pytest.raises(ValueError, match='dict'):
        inc.grpg = []
    with pytest.raises(ValueError, match='dict'):
        inc.rebn = []


def test_rebn_supports_method_and_grid_and_input_push_sync():
    """rebn shares grouping method support; time/grid/raw-input edits push to Data."""

    unit = _make_me_unit(notc=[8, 900])
    data = Data([('me', unit)])

    # rebn supports method='optimal' identically to grpg, without altering fit bins.
    ref_opt = _make_me_unit(notc=[8, 900], grpg={'method': 'optimal', 'min_evt': 500})
    fit_slice_before = unit.grouping_slice.copy()
    unit.rebn = {'method': 'optimal', 'min_evt': 500}
    np.testing.assert_array_equal(unit.grouping_slice, fit_slice_before)
    np.testing.assert_array_equal(unit.rebining, ref_opt.grouping)
    np.testing.assert_array_equal(unit.rebining_slice, ref_opt.grouping_slice)
    np.testing.assert_allclose(data.src_re_counts[0], ref_opt.src_counts)

    # unknown method in rebn fails before mutating state or notifying Data.
    rebin_counts = unit.src_re_counts
    pdicts_before = data.pdicts
    with pytest.raises(ValueError, match='unsupported grouping method'):
        unit.rebn = {'method': 'unknown'}
    assert unit.rebn == {'method': 'optimal', 'min_evt': 500}
    assert unit.src_re_counts is rebin_counts
    assert data.pdicts is pdicts_before

    # grid and time updates push cleanly to Data without _unit_updates polling.
    assert not hasattr(data, '_unit_updates')
    _ = data.egrid, data.tgrid, data._integ_grid
    unit.time = (1.0, 3.0)
    assert data.times == [(1.0, 3.0)]
    assert len(data.tnodes[0]) == 5
    unit.negrid = 7
    unit.ntgrid = 3
    assert data.negrid == [7]
    assert data.ntgrid == [3]
    assert len(data.tnodes[0]) == 3
    assert len(data.egrid) == unit.nebin * 7 * 3
    assert len(data._integ_grid[0]) == unit.nebin * 7 * 3

    # raw input replacement also notifies bound Data.
    src_new = Source(
        counts=unit.src_ins.counts * 2.0,
        errors=unit.src_ins.errors * np.sqrt(2.0),
        exposure=unit.src_ins.exposure,
        quality=unit.src_ins.quality,
        grouping=unit.src_ins.grouping,
        backscale=unit.src_ins.backscale,
    )
    unit.src = src_new
    assert data.srcs[0] is src_new
    np.testing.assert_allclose(data.src_counts[0], unit.src_counts)


def test_weakrefset_unset_and_input_updates():
    """WeakRefSet lives in util.tools, _UNSET on DataUnit, and input edits push to Data."""

    import importlib

    data_mod = importlib.import_module('bayspec.data.data')

    assert not hasattr(data_mod, '_UNSET')
    assert hasattr(DataUnit, '_UNSET')

    unit = _make_me_unit(notc=[8, 900])
    assert isinstance(unit._containers, WeakRefSet)
    data = Data([('me', unit)])

    bkg_new = Background(
        counts=unit.bkg_ins.counts * 0.5,
        errors=unit.bkg_ins.errors * np.sqrt(0.5),
        exposure=unit.bkg_ins.exposure,
        quality=unit.bkg_ins.quality,
        grouping=unit.bkg_ins.grouping,
        backscale=unit.bkg_ins.backscale,
    )
    unit.bkg = bkg_new
    assert unit.bkg_ins is bkg_new
    assert data.bkgs[0] is bkg_new
    np.testing.assert_allclose(data.bkg_counts[0], unit.bkg_counts)

    # replacing arf when rsp is None recomputes rsp = rmf * arf and pushes to Data.
    n = 4
    edges = np.linspace(1.0, 5.0, n + 1)
    chbin = np.column_stack([edges[:-1], edges[1:]])
    src_s = Source(
        counts=np.full(n, 20.0),
        errors=np.sqrt(np.full(n, 20.0)),
        exposure=10.0,
        quality=np.zeros(n, dtype=int),
        grouping=np.ones(n, dtype=int),
        backscale=1.0,
    )
    rmf_s = Redistribution(phbin=chbin.copy(), chbin=chbin.copy(), drm=np.eye(n, dtype=float))
    arf1 = Auxiliary(phbin=chbin.copy(), srp=np.ones(n, dtype=float))
    arf2 = Auxiliary(phbin=chbin.copy(), srp=np.full(n, 2.0, dtype=float))
    u_ra = DataUnit(src=src_s, rmf=rmf_s, arf=arf1)
    d_ra = Data([('ra', u_ra)])
    drm_before = d_ra.rsp_drm[0].copy()

    u_ra.arf = arf2
    np.testing.assert_allclose(d_ra.rsp_drm[0], 2.0 * drm_before)


def test_equivalent_edits_preserve_bins_and_cached_fit_arrays():
    """Equivalent stat, grpg, or notc edits keep bins and cached fit arrays intact."""

    for attr, val in (('stat', 'pgstat'), ('grpg', None), ('notc', [8, 901])):
        unit = _make_me_unit(stat='pgstat', notc=[8, 900])
        data = Data([('me', unit)])
        infer = BayesInfer([(data, cpl())])
        ll_before = infer.loglike
        counts_before = unit.src_counts
        bins_before = unit.grouping_slice.copy()

        setattr(unit, attr, val)
        assert np.array_equal(unit.grouping_slice, bins_before)
        assert unit.src_counts is counts_before
        assert infer.loglike == ll_before
        if attr == 'notc':
            assert data.notcs == [[[8, 901]]]


def test_data_bulk_replace_is_atomic_and_none_clears_aggregates():
    """Failed bulk Data.data assignment is atomic; assigning None clears aggregates."""

    old_u = _make_me_unit(notc=[8, 900])
    new_u = _make_me_unit(time=3.0, negrid=9, notc=[30, 100])
    data = Data([('old', old_u)])
    old_grid = data._integ_grid
    _ = data.egrid, data.negrid

    with pytest.raises(TypeError, match='DataUnit'):
        data.data = {'new': new_u, 'bad': object()}
    assert list(data.data) == ['old']
    assert data.names == ['old']
    assert data._integ_grid is old_grid
    assert data in old_u._containers
    assert data not in new_u._containers

    data.data = None
    assert list(data.data) == []
    assert data.names == []
    assert data.egrid.shape == (0,)
    assert data.negrid == []
    assert data._integ_grid is None
    assert data not in old_u._containers


def test_mismatched_inputs_and_bound_incompleteness_are_rejected():
    """Mismatched channel counts, shifted ARF bounds, and bound-unit incompleteness fail."""

    with pytest.raises(ValueError, match='channel counts do not match'):
        _make_me_unit(bkg=f'{LE_DIR}/le.bkg')

    le_rmf = Redistribution.from_plain(f'{LE_DIR}/le.rmf')
    le_arf = Auxiliary.from_plain(f'{LE_DIR}/le.arf')
    shifted_arf = Auxiliary(phbin=le_arf.phbin * 3.0, srp=le_arf.srp.copy())
    with pytest.raises(ValueError, match='photon energy bins do not match'):
        _ = le_rmf * shifted_arf

    bound_u = _make_me_unit(notc=[8, 900])
    bound_d = Data([('me', bound_u)])
    with pytest.raises(ValueError, match='incomplete while it is bound'):
        bound_u.rsp = None
    assert bound_u.completeness is True
    del bound_d['me']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        bound_u.rsp = None
    assert bound_u.completeness is False


def test_stat_notc_weight_and_grpg_copy_contracts():
    """Unknown stat, empty notc, negative weight fail; zero weight stays finite; dicts copy."""

    unit = _make_me_unit(grpg=None, notc=[8, 900])
    d = Data([('me', unit)])
    pair = Pair(d, cpl())
    with pytest.raises(ValueError, match='unsupported <stat>'):
        unit.stat = 'pgstta'
    assert unit.stat == 'pgstat' and d.stats == ['pgstat']

    with pytest.raises(ValueError, match='should not be empty'):
        unit.notc = []

    with pytest.raises(ValueError, match="'weight' must be >= 0"):
        unit.weight = -1
    assert unit.weight == 1 and d.weights.tolist() == [1]

    unit.weight = 0
    assert pair.loglike == 0.0
    assert not np.isnan(pair.pseudo_residual).any()

    grpg_in = {'min_evt': 30}
    unit.grpg = grpg_in
    grpg_in['min_evt'] = 999
    assert unit.grpg == {'min_evt': 30}


def test_notc_sequence_validation():
    """Cover 1D/2D ndarray and tuple notc handling plus invalid bound rejection."""

    unit = _make_me_unit(notc=[8, 900], negrid=7)

    unit.notc = np.array([[8.0, 30.0], [40.0, 900.0]])
    assert unit.notc == [[8.0, 30.0], [40.0, 900.0]]
    assert len(unit.src_counts) > 0

    unit.notc = [(8.0, 50.0), (40.0, 900.0)]
    assert unit.notc == [[8.0, 900.0]]

    unit.notc = np.array([10.0, 500.0])
    assert unit.notc == [[10.0, 500.0]]

    unit.notc = (12.0, 400.0)
    assert unit.notc == [[12.0, 400.0]]

    prev_notc = unit.notc
    for bad in (
        [400.0, 12.0],
        [100.0, 100.0],
        [np.nan, 100.0],
        [10.0, np.inf],
        [10.0, 20.0, 30.0],
        np.array(10.0),
    ):
        with pytest.raises(ValueError, match='<notc>'):
            unit.notc = bad
        assert unit.notc == prev_notc


def test_rejected_input_assignment_leaves_unit_caches_and_loglike_unchanged():
    """Rejected src/rsp assignments must not leave a hybrid unit behind."""

    unit = _make_me_unit(notc=[8, 900])
    data = Data([('me', unit)])
    infer = BayesInfer([(data, cpl())])
    unit.params['rf'].frozen = False
    infer._sync_free()
    theta = np.array(infer.free_pvalues, dtype=float)
    ll_ref = infer.calc_loglike(theta)

    def snapshot():

        return (
            unit.src,
            unit.src_ins,
            unit.bkg_ins,
            unit.rsp_ins,
            unit.params,
            *unit.params.values(),
            unit.src_counts,
            unit.grouping_slice,
            data.pdicts,
        )

    state_before = snapshot()
    me_rsp = Response.from_plain(f'{ME_DIR}/me.rsp')
    # test mismatched channel counts (470 vs 128), missing file, and out-of-range binning
    rejected = (
        ('src', (f'{PHAII_DIR}/me.src2', 1), ValueError),
        ('src', f'{ME_DIR}/typo.src', FileNotFoundError),
        ('rsp', Response(me_rsp.chbin * 1e4, me_rsp.phbin, me_rsp.drm), ValueError),
    )
    for attr, value, error in rejected:
        with pytest.raises(error):
            setattr(unit, attr, value)
        state_after = snapshot()
        assert all(a is b for a, b in zip(state_after, state_before, strict=True)), attr

    # a later harmless edit must not push a hybrid unit into Data / Infer
    unit.weight = 1
    assert data.pdicts['me']['rf'] is unit.params['rf']
    assert infer.calc_loglike(theta) == ll_ref

    # the unit still accepts a valid assignment afterwards
    unit.bkg = f'{ME2_DIR}/me.bkg'
    assert unit.bkg.endswith('intermediate/me.bkg')
    assert infer.calc_loglike(theta) != ll_ref


def test_input_update_reloads_only_assigned_slots_and_keeps_factor_objects():
    """Assigning one input keeps the other instances and their Par objects in params."""

    unit = _make_me_unit(notc=[8, 900])
    src_ins, rsp_ins = unit.src_ins, unit.rsp_ins
    sf, rf = unit.params['sf'], unit.params['rf']
    sf.frozen = False

    unit.bkg = f'{ME2_DIR}/me.bkg'
    assert unit.src_ins is src_ins and unit.rsp_ins is rsp_ins
    assert unit.params['sf'] is sf and unit.params['rf'] is rf and sf.frozen is False
    assert unit.src_ins.factor is unit.params['sf']
    assert unit.bkg_ins.factor is unit.params['bf']
    assert unit.rsp_ins.factor is unit.params['rf']

    # a Par the user placed in params survives edits of the other inputs
    sf_user = Par(1.2, unif(0.5, 1.5))
    unit.params['sf'] = sf_user
    unit.bkg = f'{ME_DIR}/me.bkg'
    assert unit.params['sf'] is sf_user and unit.params['rf'] is rf

    # a zero background follows the source it was derived from, keeping its bf Par
    no_bkg = DataUnit(src=f'{ME_DIR}/me.src', rsp=f'{ME_DIR}/me.rsp', notc=[8, 900])
    bkg_before, bf_before = no_bkg.bkg_ins, no_bkg.params['bf']
    no_bkg.src = f'{ME2_DIR}/me.src'
    assert no_bkg.bkg_ins is not bkg_before
    assert no_bkg.bkg_ins.exposure == no_bkg.src_ins.exposure
    assert not np.any(no_bkg.bkg_ins.counts)
    assert no_bkg.bkg_ins.factor is no_bkg.params['bf'] is bf_before


def test_unknown_grouping_rule_keys_are_rejected():
    """grpg/rebn dicts with unknown keys must fail loudly and leave the unit unchanged."""

    with pytest.raises(ValueError, match="unknown <grpg> keys \\['min_sigm'\\]"):
        _make_me_unit(grpg={'min_sigm': 3})

    unit = _make_me_unit(notc=[8, 900], grpg={'min_sigma': 3})
    with pytest.raises(ValueError, match="unknown <grpg> keys \\['min_sigm'\\]"):
        unit.grpg = {'min_sigm': 3}
    with pytest.raises(ValueError, match="unknown <rebn> keys \\['maxbin'\\]"):
        unit.rebn = {'min_evt': 30, 'maxbin': 10}
    assert unit.grpg == {'min_sigma': 3}
    assert unit.rebn is None


def test_flux_bands_are_clipped_to_the_photon_axis():
    """Default and notc flux bands never extend beyond the response photon energies."""

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        le_unit = DataUnit(
            src=f'{LE_DIR}/le.src',
            bkg=f'{LE_DIR}/le.bkg',
            rmf=f'{LE_DIR}/le.rmf',
            arf=f'{LE_DIR}/le.arf',
        )
    le_data = Data([('le', le_unit)])
    phbin = le_unit.rsp_ins.phbin
    assert le_unit.rsp_ins.chbin[0, 0] == 0.0
    assert le_data.flux_bands == [[[float(phbin.min()), float(phbin.max())]]]
    assert le_data.flux_bands[0][0][0] == pytest.approx(0.1)

    # notc inside the photon axis (5-50000 keV) is returned unchanged
    me_data = Data([('me', _make_me_unit(notc=[8, 900]))])
    assert me_data.flux_bands == [[[8, 900]]]

    # notc above the photon axis cannot give a flux band
    me_data['me'].notc = [[8, 900], [60000, 70000]]
    with pytest.raises(ValueError, match='photon energy range'):
        _ = me_data.flux_bands
