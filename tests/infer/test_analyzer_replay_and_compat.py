"""Tests for post-fit analyzer replay isolation, subclass delegation, and legacy compatibility."""

from concurrent.futures import ThreadPoolExecutor
import copy
import importlib
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading

import matplotlib.pyplot as plt
import numpy as np
import pytest

from _test_support import REPO_ROOT, example_path
from bayspec import Cfg, Data, DataUnit, Pair, Par, unif
from bayspec.data.response import Response
from bayspec.data.spectrum import Background, Source
from bayspec.infer.analyzer import Bootstrap, Posterior
from bayspec.infer.bayes import BayesInfer
from bayspec.infer.maxlike import MaxLikeFit
from bayspec.model.local import cpl, csb2pl, csbpl, dsbpl, pl, sb2pl, sbpl
from bayspec.model.physics import KEV_TO_ERG
from bayspec.util.plot import Plot
from bayspec.util.post import Post
from bayspec.util.tools import SuperDict


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


def _make_toy_data(counts, name='toy', time=None, stat='pstat', scale=10.0):
    counts = np.asarray(counts, dtype=float)
    n = len(counts)
    bins = np.column_stack((np.arange(1.0, n + 1.0), np.arange(2.0, n + 2.0)))
    rsp = Response(bins, bins, np.eye(n) * scale)
    unit = DataUnit(Source(counts, np.sqrt(np.maximum(counts, 1.0)), 10.0), rsp=rsp, stat=stat)
    if time is not None:
        unit.time = time

    return Data([(name, unit)])


def _make_three_bin_unit(counts):
    bins = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])

    return DataUnit(
        Source(np.full(3, counts), np.full(3, np.sqrt(counts)), 1.0),
        rsp=Response(bins, bins, np.eye(3)),
        stat='pstat',
    )


def test_data_deconv_uses_own_dataset_with_shared_model():
    m_shared = pl()
    m_shared.params[r'$\alpha$'].frozen_at(0.0)
    m_shared.params['log$A$'].val = np.log10(5.0)

    da = _make_toy_data([50.0, 50.0, 50.0, 50.0], name='a', scale=1.0)
    db = _make_toy_data([250.0, 250.0, 250.0, 250.0], name='b', scale=5.0)
    infer_shared = BayesInfer([(da, m_shared), (db, m_shared)])
    assert m_shared.fit_to is db

    for prop in (
        'deconv_phtspec',
        'deconv_re_phtspec',
        'deconv_phtspec_error',
        'deconv_re_phtspec_error',
        'deconv_flxspec',
        'deconv_re_flxspec',
        'deconv_flxspec_error',
        'deconv_re_flxspec_error',
        'deconv_ergspec',
        'deconv_re_ergspec',
        'deconv_ergspec_error',
        'deconv_re_ergspec_error',
    ):
        np.testing.assert_allclose(
            getattr(da, prop)[0], getattr(infer_shared.Pair[0], prop)[0], rtol=1e-12
        )
        np.testing.assert_allclose(
            getattr(db, prop)[0], getattr(infer_shared.Pair[1], prop)[0], rtol=1e-12
        )
    np.testing.assert_allclose(da.deconv_phtspec[0], 5.0, rtol=1e-12)
    np.testing.assert_allclose(db.deconv_phtspec[0], 5.0, rtol=1e-12)


def test_linked_frozen_propagates_and_analyzer_clears_stale_post():
    m1, m2 = pl(), pl()
    m1.params[r'$\alpha$'].frozen_at(0.0)
    m2.params[r'$\alpha$'].frozen_at(0.0)
    m1.params['log$A$'].link(m2.params['log$A$'])
    m1.params['log$A$'].frozen = True
    assert m2.params['log$A$'].frozen is True

    m3, m4 = pl(), pl()
    m3.params[r'$\alpha$'].frozen = True
    m3.params[r'$\alpha$'].link(m4.params[r'$\alpha$'])
    assert m4.params[r'$\alpha$'].frozen is True

    m5, m6 = pl(), pl()
    m5.params[r'$\alpha$'].frozen_at(-1.0)
    m6.params[r'$\alpha$'].frozen = False
    m5.params[r'$\alpha$'].link(m6.params[r'$\alpha$'])
    assert m6.params[r'$\alpha$'].frozen is True
    m6.params[r'$\alpha$'].post = Post(np.array([-9.0, -8.0]))
    m5.params['log$A$'].link(m6.params['log$A$'])
    d5 = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='d5')
    d6 = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='d6')
    inf_lnk = BayesInfer([(d5, m5), (d6, m6)])
    inf_lnk.sampler_type = 'nested'
    inf_lnk.posterior_sample = np.array([[0.0], [0.1], [0.2]])
    _ = Posterior(inf_lnk)

    assert m5.params[r'$\alpha$'].post is None
    assert m6.params[r'$\alpha$'].post is None
    e_probe = np.array([1.0, 10.0])
    np.testing.assert_allclose(m6.best_phtspec(e_probe), m5.best_phtspec(e_probe), rtol=1e-12)
    np.testing.assert_allclose(
        m6.phtspec_sample(e_probe)['mean'], m5.phtspec_sample(e_probe)['mean'], rtol=1e-12
    )


def _make_replay_posterior():
    d_plot = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='dp', time=1.0)
    m_plot = pl()
    m_plot.params[r'$\alpha$'].frozen_at(0.0)
    inf_plot = BayesInfer([(d_plot, m_plot)])
    inf_plot.sampler_type = 'nested'
    inf_plot.posterior_sample = np.array([[0.0], [0.05], [-0.05]])

    return d_plot, Posterior(inf_plot)


def test_posterior_clone_and_live_data_edits_preserve_replay():
    d_plot, post_plot = _make_replay_posterior()
    Plot.infer(post_plot, ploter='matplotlib')
    theta_plot = post_plot.par_best
    ref_loglike = post_plot.calc_loglike(theta_plot)
    ref_ctsrate = post_plot.data_ctsrate[0].copy()

    def assert_replay_unchanged(analyzer):
        assert analyzer.calc_loglike(theta_plot) == ref_loglike
        np.testing.assert_array_equal(analyzer.data_ctsrate[0], ref_ctsrate)
        Plot.infer(analyzer, ploter='matplotlib')

    for clone_fn in (
        lambda obj: pickle.loads(pickle.dumps(obj)),
        copy.deepcopy,
    ):
        post_clone = clone_fn(post_plot)
        assert_replay_unchanged(post_clone)
        post_clone._infer.Data[0]['dp'].notc = [1.0, 3.0]
        assert_replay_unchanged(post_clone)

    d_plot['dp'].rebn = {'min_evt': 200}
    Plot.infer(post_plot, ploter='matplotlib', rebin=True)

    d_plot['dp'].notc = [1.0, 3.0]
    d_plot['dp'].time = 5.0
    assert_replay_unchanged(post_plot)

    d_plot.data = None
    assert_replay_unchanged(post_plot)


def test_posterior_dill_clone_preserves_replay():
    dill = pytest.importorskip('dill')
    _, post_plot = _make_replay_posterior()
    theta_plot = post_plot.par_best
    ref_loglike = post_plot.calc_loglike(theta_plot)
    ref_ctsrate = post_plot.data_ctsrate[0].copy()

    post_clone = dill.loads(dill.dumps(post_plot))
    post_clone._infer.Data[0]['dp'].notc = [1.0, 3.0]

    assert post_clone.calc_loglike(theta_plot) == ref_loglike
    np.testing.assert_array_equal(post_clone.data_ctsrate[0], ref_ctsrate)
    Plot.infer(post_clone, ploter='matplotlib')


def test_warmed_pair_and_bayesinfer_stay_picklable_and_expose_lazy_dir():
    infer_mod = importlib.import_module('bayspec.infer.infer')
    m_shared = pl()
    m_shared.params[r'$\alpha$'].frozen_at(0.0)
    da = _make_toy_data([50.0, 50.0, 50.0, 50.0], name='a', scale=1.0)
    db = _make_toy_data([250.0, 250.0, 250.0, 250.0], name='b', scale=5.0)
    infer_shared = BayesInfer([(da, m_shared), (db, m_shared)])

    pair_pkl = Pair(da, m_shared)
    stat_before = pair_pkl.stat
    ll_before = infer_shared.loglike

    assert pickle.loads(pickle.dumps(pair_pkl)).stat == pytest.approx(stat_before)
    assert pickle.loads(pickle.dumps(infer_shared)).loglike == pytest.approx(ll_before)
    assert 'BayesInfer' in dir(infer_mod)
    assert 'MaxLikeFit' in dir(infer_mod)


def test_vfv_peak_toggle_retains_mode_params_and_replays_cleanly():
    for cls in (cpl, sbpl, csbpl, dsbpl, sb2pl, csb2pl):
        mo = cls()
        orig_pars = dict(mo.params)
        mo.params['log$A$'].frozen_at(2.5)
        mo.config['vfv_peak'].val = False
        alt_pars = dict(mo.params)
        mo.config['vfv_peak'].val = True
        assert dict(mo.params) == orig_pars
        for k, p in orig_pars.items():
            assert mo.params[k] is p
        assert float(mo.params['log$A$'].val) == 2.5
        assert mo.params['log$A$'].frozen is True
        mo.config['vfv_peak'].val = False
        for k, p in alt_pars.items():
            assert mo.params[k] is p

    # historical replay on cpl restores vfv_peak=False fit without wiping live vfv_peak=True state
    d_cpl = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='det', scale=10.0)
    m_cpl = cpl()
    m_cpl.config['vfv_peak'].val = False
    m_cpl.params[r'$\alpha$'].frozen_at(-1.0)
    m_cpl.params['log$E_c$'].frozen_at(2.0)
    inf_cpl = BayesInfer([(d_cpl, m_cpl)])
    inf_cpl.posterior_sample = np.array([[1.0], [0.9], [1.1]])
    post_cpl = Posterior(inf_cpl)
    hist_ch0 = float(Plot.infer(post_cpl, style='CC', rebin=False).fig_data['det']['mo']['y'][0])

    m_cpl.config['vfv_peak'].val = True
    m_cpl.params['log$A$'].frozen_at(2.0)
    live_ll = float(inf_cpl.loglike)

    replay_ch0 = float(Plot.infer(post_cpl, style='CC', rebin=False).fig_data['det']['mo']['y'][0])
    assert replay_ch0 == pytest.approx(hist_ch0, rel=1e-12)
    assert np.asarray(post_cpl.model_ctsrate[0])[0] == pytest.approx(hist_ch0, rel=1e-12)
    assert float(m_cpl.params['log$A$'].val) == 2.0
    assert m_cpl.params['log$A$'].frozen is True
    assert float(inf_cpl.loglike) == pytest.approx(live_ll, rel=1e-12)


def test_post_fit_linking_and_notc_edits_leave_historical_replay_intact():
    d1 = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='first', scale=10.0)
    d2 = _make_toy_data([1000.0, 1000.0, 1000.0, 1000.0], name='second', scale=10.0)
    m1, m2 = pl(), pl()
    m1.params[r'$\alpha$'].frozen_at(0.0)
    m2.params[r'$\alpha$'].frozen_at(0.0)
    fit = MaxLikeFit([(d1, m1), (d2, m2)])
    fit.bootstrap_sample = np.array([[0.0, 1.0], [-0.1, 0.9], [0.1, 1.1]])
    boot = Bootstrap(fit)

    before = [float(c[0]) for c in boot.model_ctsrate]
    assert before == pytest.approx([10.0, 100.0])

    m1.params['log$A$'].link(m2.params['log$A$'])
    m1.params['log$A$'].val = 2.0
    after_view = [float(c[0]) for c in boot.model_ctsrate]
    fig = Plot.infer(boot, style='CC', rebin=False)
    after_plot = [float(fig.fig_data[k]['mo']['y'][0]) for k in ('first', 'second')]
    assert after_view == pytest.approx([10.0, 100.0])
    assert after_plot == pytest.approx([10.0, 100.0])
    assert m2.params['log$A$'] in m1.params['log$A$'].mates
    assert float(m1.params['log$A$'].val) == 2.0
    assert float(m2.params['log$A$'].val) == 2.0

    # live DataUnit fit-setting edits leave direct SampleAnalyzer views unchanged too
    view_names = ('model_ctsrate', 'residual', 'data_phtspec')
    ref_views = {name: [arr.copy() for arr in getattr(boot, name)] for name in view_names}
    ref_stat = (boot.stat, boot.calc_stat([0.0, 1.0]))
    d1['first'].notc = [1.0, 3.0]
    for name in view_names:
        for got, ref in zip(getattr(boot, name), ref_views[name], strict=True):
            np.testing.assert_array_equal(got, ref)
    assert (boot.stat, boot.calc_stat([0.0, 1.0])) == ref_stat


def test_live_infer_tracks_data_names_while_analyzer_freezes_snapshot():
    live_data = Data([('ME', _make_three_bin_unit(10.0))])
    live_mo = pl()
    live_mo.params[r'$\alpha$'].frozen_at(0.0)
    live_inf = BayesInfer([(live_data, live_mo)])
    live_inf.posterior_sample = np.array([[0.0], [0.1], [-0.1]])
    snap_post = Posterior(live_inf)
    assert snap_post.data_names == ['ME']

    live_data.data = [('HE', _make_three_bin_unit(20.0)), ('LE', _make_three_bin_unit(30.0))]
    assert live_inf.data_names == ['HE', 'LE']
    assert snap_post.data_names == ['ME']
    fig_live = Plot.infer(live_inf, style='CC', rebin=False)
    assert list(fig_live.fig_data) == ['HE', 'LE']


def test_pair_rate_to_flux_with_unrestricted_notc():
    u_full = _make_three_bin_unit(10.0)
    assert u_full.notc is None
    m_flx = pl()
    m_flx.params[r'$\alpha$'].val = -1.5
    p_full = Pair(Data([('u', u_full)]), m_flx)

    u_explicit = _make_three_bin_unit(10.0)
    u_explicit.notc = [1.0, 4.0]
    p_explicit = Pair(Data([('u', u_explicit)]), m_flx)
    np.testing.assert_allclose(p_full.rate_to_flux, p_explicit.rate_to_flux, rtol=1e-14)
    np.testing.assert_allclose(p_full.conv_rate_to_flux, p_explicit.conv_rate_to_flux, rtol=1e-14)


def test_legacy_v046_state_dicts_migrate_via_setstate():
    legacy_mo = pl()
    alpha_par = legacy_mo.params[r'$\alpha$']
    alpha_state = dict(alpha_par.__dict__)
    alpha_state.pop('_frozen', None)
    alpha_state.pop('_struct_version', None)
    alpha_state['frozen'] = True
    alpha_par.__setstate__(alpha_state)
    assert alpha_par.frozen is True
    assert alpha_par.struct_version == 0
    assert legacy_mo.all_params[0]['Frozen'] is True

    legacy_unit = _make_three_bin_unit(10.0)
    legacy_unit.time = 2.5
    unit_state = dict(legacy_unit.__dict__)
    for k in (
        '_negrid',
        '_ntgrid',
        'src_file',
        'bkg_file',
        'rsp_file',
        'src_ii',
        'bkg_ii',
        'rsp_ii',
    ):
        unit_state.pop(k, None)
    unit_state['_ngrid'] = 5
    legacy_unit.__setstate__(unit_state)
    legacy_data = Data([('det', legacy_unit)])
    data_state = dict(legacy_data.__dict__)
    data_state['times'] = [999.0]
    legacy_data.__setstate__(data_state)
    assert 'times' not in legacy_data.__dict__
    assert legacy_data.times == [2.5]
    assert len(legacy_data.egrid) == 3 * 5
    assert np.all(np.isfinite(Pair(legacy_data, legacy_mo).conv_ctsrate[0]))


def test_legacy_v046_archive_pickle_unpickles_cleanly():
    if shutil.which('git') is None:
        pytest.skip('git is not available')

    has_commit = (
        subprocess.run(
            ['git', '-C', REPO_ROOT, 'cat-file', '-e', '1ef04ea^{commit}'],
            capture_output=True,
        ).returncode
        == 0
    )
    if not has_commit:
        pytest.skip('historical commit 1ef04ea is unavailable in this checkout')

    with tempfile.TemporaryDirectory() as work:
        archive = subprocess.check_output(['git', '-C', REPO_ROOT, 'archive', '1ef04ea', 'bayspec'])
        subprocess.run(['tar', '-xf', '-', '-C', work], input=archive, check=True)
        producer = (
            'import pickle, numpy as np\n'
            'from bayspec import Data, DataUnit\n'
            'from bayspec.data.spectrum import Source\n'
            'from bayspec.data.response import Response\n'
            'from bayspec.model.local import pl\n'
            'mo = pl(); mo.params[r"$\\alpha$"].frozen_at(-0.8)\n'
            'b = np.array([[1., 2.], [2., 3.]])\n'
            'u = DataUnit(Source(np.ones(2), np.ones(2), 1.), rsp=Response(b, b, np.eye(2)))\n'
            'with open("old.pkl", "wb") as f:\n'
            '    pickle.dump((mo, Data([("det", u)])), f)\n'
        )
        env = {**os.environ, 'PYTHONPATH': work, 'PYTHONDONTWRITEBYTECODE': '1'}
        subprocess.run(
            [sys.executable, '-c', producer],
            cwd=work,
            check=True,
            timeout=120,
            env=env,
        )
        with open(Path(work) / 'old.pkl', 'rb') as f:
            old_mo, old_dt = pickle.load(f)

        assert old_mo.all_params[0]['Frozen'] is True
        assert len(old_dt.egrid) == 10
        assert np.all(np.isfinite(Pair(old_dt, old_mo).conv_ctsrate[0]))


def test_replay_isolates_external_mates_bridge_par_and_nested_replay():
    d1 = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='d1', scale=10.0)
    d2 = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='d2', scale=10.0)

    # external unlinked and re-linked frozen mates stay isolated from historical replay
    m_ext = pl()
    m_ext.params[r'$\alpha$'].frozen_at(0.0)
    amp = m_ext.params['log$A$']
    other = pl().params['log$A$']
    third = pl().params['log$A$']
    amp.link(other)
    fit_ext = MaxLikeFit([(d1, m_ext)])
    fit_ext.bootstrap_sample = np.array([[0.0], [-0.1], [0.1]])
    boot_ext = Bootstrap(fit_ext)
    amp.unlink(other)
    other.link(third)
    other.frozen_at(2.0)
    amp.val = 1.0
    np.testing.assert_allclose(boot_ext.model_ctsrate[0], [10.0, 10.0, 10.0, 10.0])
    assert (float(amp.val), float(other.val), float(third.val)) == (1.0, 2.0, 2.0)
    assert other.frozen is True and third.frozen is True

    # bridge Par unlinked post-fit still preserves historical linked evaluation
    ma, mb = pl(), pl()
    p_ref = Par(0.0, unif(-5.0, 5.0))
    ma.params[r'$\alpha$'].link(p_ref)
    mb.params[r'$\alpha$'].link(p_ref)
    fit_br = MaxLikeFit([(d1, ma), (d2, mb)])
    fit_br.bootstrap_sample = np.array([[0.0, 0.0, 0.0], [-0.5, 0.1, -0.1], [0.5, -0.1, 0.1]])
    boot_br = Bootstrap(fit_br)
    ref_stat = boot_br.calc_stat([-1.2, 0.1, 0.2])
    ma.params[r'$\alpha$'].unlink(p_ref)
    mb.params[r'$\alpha$'].unlink(p_ref)
    p_ref.val = 0.75
    assert boot_br.calc_stat([-1.2, 0.1, 0.2]) == pytest.approx(ref_stat, rel=1e-13)
    assert float(p_ref.val) == pytest.approx(0.75)

    # nested _replay_state restores outer theta after inner calc_stat
    mc, md = pl(), pl()
    mc.params[r'$\alpha$'].link(md.params[r'$\alpha$'])
    fit_ns = MaxLikeFit([(d1, mc), (d2, md)])
    fit_ns.bootstrap_sample = np.array([[-0.3, 0.0, 0.0], [-0.2, 0.1, -0.1], [-0.4, -0.1, 0.1]])
    boot_ns = Bootstrap(fit_ns)
    with boot_ns._replay_state():
        _ = boot_ns.calc_stat([-1.5, 0.0, 0.0])
        assert float(mc.params[r'$\alpha$'].val) == pytest.approx(-0.3)
        assert float(md.params[r'$\alpha$'].val) == pytest.approx(-0.3)


def test_scaled_par_custom_val_is_invariant_across_replays():
    class ScaledPar(Par):
        @property
        def val(self):
            return self._val * 2.0

        @val.setter
        def val(self, new_val):
            Par.val.fset(self, new_val / 2.0)

    d1 = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='d1', scale=10.0)
    m_sc = pl()
    m_sc.params[r'$\alpha$'].frozen_at(0.0)
    sc_par = ScaledPar(0.0, unif(-10.0, 10.0))
    m_sc.params['log$A$'] = sc_par
    fit_sc = MaxLikeFit([(d1, m_sc)])
    fit_sc.bootstrap_sample = np.array([[0.0], [-0.1], [0.1]])
    boot_sc = Bootstrap(fit_sc)
    sc_par.val = 1.0
    for _ in range(3):
        assert float(boot_sc.model_ctsrate[0][0]) == pytest.approx(10.0)
        assert float(sc_par.val) == pytest.approx(1.0)


def test_par_slot_replacement_survives_vfv_peak_toggle_and_replay():
    for cls in (cpl, sbpl, csbpl, dsbpl, sb2pl, csb2pl):
        mo = cls()
        rep = Par(1.0, unif(-2.0, 2.0), frozen=True)
        mo.params['log$A$'] = rep
        mo.config['vfv_peak'].val = False
        _ = mo.func(np.array([10.0]))
        mo.config['vfv_peak'].val = True
        assert mo.params['log$A$'] is rep

    d1 = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='d1', scale=10.0)
    m_rep = pl()
    m_rep.params[r'$\alpha$'].frozen_at(0.0)
    fit_rep = MaxLikeFit([(d1, m_rep)])
    fit_rep.bootstrap_sample = np.array([[-0.1], [0.0], [0.1]])
    boot_rep = Bootstrap(fit_rep)
    cts_before = boot_rep.model_ctsrate[0].copy()
    ll_before = float(boot_rep.calc_loglike([0.0]))
    new_amp = Par(2.0, unif(-10.0, 10.0))
    m_rep.params['log$A$'] = new_amp
    np.testing.assert_allclose(boot_rep.model_ctsrate[0], cts_before, rtol=1e-14)
    assert float(boot_rep.calc_loglike([0.0])) == pytest.approx(ll_before, rel=1e-14)
    assert m_rep.params['log$A$'] is new_amp and float(new_amp.val) == 2.0


def test_prior_snapshot_subclass_overrides_and_thread_safe_replay():
    d1 = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='d1', scale=10.0)
    m_pr = pl()
    m_pr.params[r'$\alpha$'].frozen_at(0.0)
    m_pr.params['log$A$'].prior = unif(-1.0, 1.0)
    fit_pr = MaxLikeFit([(d1, m_pr)])
    fit_pr.bootstrap_sample = np.array([[0.0], [-0.1], [0.1]])
    boot_pr = Bootstrap(fit_pr)
    lp_ref = float(boot_pr.calc_logprior([0.0]))
    prob_ref = float(boot_pr.calc_logprob([0.0]))
    m_pr.params['log$A$'].prior = unif(2.0, 3.0)
    assert float(boot_pr.calc_logprior([0.0])) == pytest.approx(lp_ref, rel=1e-14)
    assert float(boot_pr.calc_logprob([0.0])) == pytest.approx(prob_ref, rel=1e-14)
    assert float(boot_pr.prior_transform([0.5])[0]) == pytest.approx(0.0, abs=1e-14)

    class _GaussPriorInfer(BayesInfer):
        def calc_logprior(self, theta):
            return -0.5 * float(np.sum(np.asarray(theta, dtype=float) ** 2))

        def prior_transform(self, cube):
            return 2.0 * np.asarray(cube, dtype=float) - 1.0

    m_gp = pl()
    m_gp.params[r'$\alpha$'].frozen_at(0.0)
    m_gp.params['log$A$'].prior = None
    inf_gp = _GaussPriorInfer([(d1, m_gp)])
    inf_gp.sampler_type = 'nested'
    inf_gp.posterior_sample = np.array([[0.2], [0.0], [-0.2]])
    post_gp = Posterior(inf_gp)
    assert float(post_gp.calc_logprior([0.4])) == pytest.approx(-0.08, rel=1e-14)
    np.testing.assert_allclose(post_gp.prior_transform([0.75]), [0.5], rtol=1e-14)

    m_pr.params['log$A$'].val = 3.0
    with ThreadPoolExecutor(max_workers=4) as ex:
        thetas = [[0.0], [0.5], [-0.5], [0.2], [-0.2], [0.0]]
        got_lls = list(ex.map(boot_pr.calc_loglike, thetas))
    expected_lls = [boot_pr.calc_loglike(th) for th in thetas]
    np.testing.assert_allclose(got_lls, expected_lls, rtol=1e-14)
    assert float(m_pr.params['log$A$'].val) == 3.0


def test_bad_quality_edge_channels_with_unrestricted_notc_use_full_response_bounds():
    edges = np.array([[10.0, 20.0], [20.0, 30.0], [30.0, 40.0]])
    src_q = Source(np.array([16.0, 12.0, 20.0]), np.ones(3), 1.0, quality=np.array([1, 0, 1]))
    u_none = DataUnit(src_q, rsp=Response(edges, edges, np.eye(3)), notc=None, stat='pstat')
    u_exp = DataUnit(src_q, rsp=Response(edges, edges, np.eye(3)), notc=[10.0, 40.0], stat='pstat')
    m_none, m_exp = pl(), pl()
    p_none = Pair(Data({'det': u_none}), m_none)
    p_exp = Pair(Data({'det': u_exp}), m_exp)

    np.testing.assert_allclose(p_none.rate_to_flux, p_exp.rate_to_flux, rtol=1e-14)
    np.testing.assert_allclose(p_none.conv_rate_to_flux, p_exp.conv_rate_to_flux, rtol=1e-14)
    np.testing.assert_allclose(m_none.rate_to_flux, p_exp.rate_to_flux, rtol=1e-14)
    np.testing.assert_allclose(m_none.conv_rate_to_flux, p_exp.conv_rate_to_flux, rtol=1e-14)


def test_legacy_infer_and_analyzer_without_snapshots_backfill_cleanly():
    d1 = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='d1', scale=10.0)
    inf_leg = BayesInfer([(d1, pl())])
    inf_leg.__dict__.pop('_struct_snapshot', None)
    inf_leg.Model[0].params[r'$\alpha$'].frozen_at(-1.0)
    assert inf_leg.free_nparams == 1
    assert inf_leg.free_plabels == ['log$A$']

    m_lb = pl()
    m_lb.params[r'$\alpha$'].frozen_at(0.0)
    mk_unit = DataUnit(
        Source(np.full(4, 100.0), np.full(4, 10.0), 10.0),
        rsp=Response(
            np.column_stack((np.arange(1.0, 5.0), np.arange(2.0, 6.0))),
            np.column_stack((np.arange(1.0, 5.0), np.arange(2.0, 6.0))),
            np.eye(4) * 10.0,
        ),
        stat='pstat',
    )
    fit_lb = MaxLikeFit([(Data([('det', mk_unit)]), m_lb)])
    fit_lb.bootstrap_sample = np.array([[-0.2], [0.0], [0.1]])
    boot_lb = Bootstrap(fit_lb)
    state_lb = dict(boot_lb.__dict__)
    for key in (
        '_slot_snapshot',
        '_cfg_snapshot',
        '_mates_snapshot',
        '_par_snapshot',
        '_prior_snapshot',
        '_xspec_snapshot',
        '_data_snapshot',
        '_data_names_snapshot',
    ):
        state_lb.pop(key, None)
    boot_lb.__dict__.clear()
    boot_lb.__setstate__(state_lb)

    orig_rate = float(boot_lb.model_ctsrate[0][0])
    m_lb.params['log$A$'].val = 2.0
    assert float(boot_lb.model_ctsrate[0][0]) == pytest.approx(orig_rate, rel=1e-14)
    assert float(
        Plot.infer(boot_lb, style='CC', rebin=False).fig_data['det']['mo']['y'][0]
    ) == pytest.approx(orig_rate, rel=1e-14)
    mk_unit.notc = [1.0, 3.0]
    assert len(boot_lb.model_ctsrate[0]) == 4
    assert float(boot_lb.model_ctsrate[0][0]) == pytest.approx(orig_rate, rel=1e-14)


def test_shared_data_multi_model_pair_deconv_stays_distinct():
    wide_bins = np.array([[1.0, 5.0], [5.0, 20.0]])
    drm_wide = np.array([[8.0, 2.0], [1.0, 9.0]])
    u_shared = DataUnit(
        Source(np.array([100.0, 100.0]), np.array([10.0, 10.0]), 1.0),
        rsp=Response(wide_bins, wide_bins, drm_wide),
        stat='pstat',
    )
    u_hard = DataUnit(
        Source(np.array([100.0, 100.0]), np.array([10.0, 10.0]), 1.0),
        rsp=Response(wide_bins, wide_bins, drm_wide),
        stat='pstat',
    )
    u_soft = DataUnit(
        Source(np.array([100.0, 100.0]), np.array([10.0, 10.0]), 1.0),
        rsp=Response(wide_bins, wide_bins, drm_wide),
        stat='pstat',
    )
    d_shared = Data([('det', u_shared)])
    m_hard, m_soft = pl(), pl()
    m_hard.params[r'$\alpha$'].frozen_at(-0.5)
    m_soft.params[r'$\alpha$'].frozen_at(-2.5)
    p_hard = Pair(d_shared, m_hard)
    p_soft = Pair(d_shared, m_soft)
    ref_hard = Pair(Data([('det', u_hard)]), m_hard)
    ref_soft = Pair(Data([('det', u_soft)]), m_soft)

    assert not np.allclose(p_hard.deconv_phtspec[0], p_soft.deconv_phtspec[0])
    for prop in ('deconv_phtspec', 'deconv_flxspec', 'deconv_ergspec'):
        np.testing.assert_allclose(getattr(p_hard, prop)[0], getattr(ref_hard, prop)[0], rtol=1e-13)
        np.testing.assert_allclose(getattr(p_soft, prop)[0], getattr(ref_soft, prop)[0], rtol=1e-13)


def test_bundled_le_zero_edge_response_clips_flux_band_to_photon_axis():
    u_le = DataUnit(
        src=example_path('advanced', 'le.src'),
        bkg=example_path('advanced', 'le.bkg'),
        rmf=example_path('advanced', 'le.rmf'),
        arf=example_path('advanced', 'le.arf'),
        stat='pgstat',
        notc=None,
    )
    m_le = pl()
    m_le.params[r'$\alpha$'].val = 0.0
    p_le = Pair(Data({'LE': u_le}), m_le)
    emin, emax = p_le.data.flux_bands[0][0]
    assert (emin, emax) == (float(np.min(u_le.rsp_ins.phbin)), float(np.max(u_le.rsp_ins.phbin)))
    assert np.isfinite(p_le.rate_to_flux[0])

    amp = float(m_le.func(np.array([1.0]))[0])
    exp_flux = KEV_TO_ERG * amp * (emax**2 - emin**2) / 2.0
    exp_r2f = exp_flux / float(np.sum(u_le.net_ctsrate))
    exp_cr2f = exp_flux / float(np.sum(p_le.conv_ctsrate[0]))
    assert p_le.rate_to_flux[0] == pytest.approx(exp_r2f, rel=1e-12)
    assert p_le.conv_rate_to_flux[0] == pytest.approx(exp_cr2f, rel=1e-12)
    assert m_le.rate_to_flux[0] == pytest.approx(exp_r2f, rel=1e-12)
    assert m_le.conv_rate_to_flux[0] == pytest.approx(exp_cr2f, rel=1e-12)


def test_post_fit_linking_distinct_priors_preserves_historical_logprior():
    d_lp1 = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='a', scale=10.0)
    d_lp2 = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='b', scale=10.0)
    m_lp1, m_lp2 = pl(), pl()
    m_lp1.params[r'$\alpha$'].frozen_at(0.0)
    m_lp2.params[r'$\alpha$'].frozen_at(0.0)
    pr1 = unif(-2.0, 2.0)
    pr2 = unif(-10.0, 10.0)
    m_lp1.params['log$A$'].prior = pr1
    m_lp2.params['log$A$'].prior = pr2
    inf_lp = BayesInfer([(d_lp1, m_lp1), (d_lp2, m_lp2)])
    inf_lp.posterior_sample = np.array([[0.0, 0.0], [0.1, -0.1], [-0.1, 0.1]])
    post_lp = Posterior(inf_lp)
    ref_lp = float(post_lp.calc_logprior([0.0, 0.0]))

    m_lp1.params['log$A$'].link(m_lp2.params['log$A$'])
    assert float(post_lp.calc_logprior([0.0, 0.0])) == pytest.approx(ref_lp, rel=1e-14)
    assert float(post_lp.calc_logprior([0.0, 5.0])) == pytest.approx(ref_lp, rel=1e-14)
    assert m_lp1.params['log$A$'].prior is pr1
    assert m_lp2.params['log$A$'].prior is pr1


def test_dataunit_calibration_and_cfg_slot_replacement_stay_isolated_from_replay():
    bins4 = np.column_stack((np.arange(1.0, 5.0), np.arange(2.0, 6.0)))
    u_cal = DataUnit(
        Source(np.full(4, 100.0), np.full(4, 10.0), 10.0),
        bkg=Background(np.zeros(4), np.ones(4), 10.0),
        rsp=Response(bins4, bins4, 10.0 * np.eye(4)),
        stat='pstat',
    )
    d_cal = Data([('det', u_cal)])
    m_cal = pl()
    m_cal.params[r'$\alpha$'].frozen_at(-1.0)
    fit_cal = MaxLikeFit([(d_cal, m_cal)])
    fit_cal.bootstrap_sample = np.array([[0.0], [-0.1], [0.1]])
    boot_cal = Bootstrap(fit_cal)
    hist_rate = float(boot_cal.model_ctsrate[0][0])

    u_cal.params['rf'] = Par(2.5, unif(0.1, 5.0))
    assert d_cal.par['3'] is u_cal.params['rf']
    assert float(fit_cal.model_ctsrate[0][0]) == pytest.approx(2.5 * hist_rate, rel=1e-13)
    assert float(boot_cal.model_ctsrate[0][0]) == pytest.approx(hist_rate, rel=1e-13)

    u_cal.rsp.factor = Par(2.0, frozen=True)
    u_cal.rsp = u_cal.rsp
    assert float(fit_cal.model_ctsrate[0][0]) == pytest.approx(2.0 * hist_rate, rel=1e-13)
    assert float(boot_cal.model_ctsrate[0][0]) == pytest.approx(hist_rate, rel=1e-13)

    m_cal.config['pivot_energy'] = Cfg(10.0)
    assert float(boot_cal.model_ctsrate[0][0]) == pytest.approx(hist_rate, rel=1e-13)
    assert float(m_cal.config['pivot_energy'].val) == 10.0


def test_subclass_delegation_after_live_edits_and_concurrent_analyzer_replay():
    class CustomGaussInfer(BayesInfer):
        def prior_transform(self, cube):
            b = np.asarray(self.free_pranges, dtype=float)

            return b[:, 0] + np.asarray(cube, dtype=float) * (b[:, 1] - b[:, 0])

        def calc_logprior(self, theta):
            return -0.5 * (float(np.dot(theta, theta)) + self.free_nparams * np.log(2.0 * np.pi))

        def calc_pointwise_loglike(self, theta):
            return super().calc_pointwise_loglike(theta) - 1.0

    d_sub1 = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='s1', scale=10.0)
    d_sub2 = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='s2', scale=10.0)
    m_sub = pl()
    m_sub.params[r'$\alpha$'].prior = unif(-2.0, 2.0)
    m_sub.params['log$A$'].prior = unif(-10.0, 10.0)
    fit_sub = CustomGaussInfer([(d_sub1, m_sub)])
    fit_sub.posterior_sample = np.array([[-1.0, 0.0], [-0.9, 0.1], [-1.1, -0.1]])
    post_sub = Posterior(fit_sub)
    ref_ppf = post_sub.prior_transform([0.25, 0.75]).tolist()
    ref_lpr = float(post_sub.calc_logprior([-1.0, 0.0]))
    ref_pw = post_sub.calc_pointwise_loglike([0.0, 0.0]).copy()

    m_sub.params[r'$\alpha$'].frozen = True
    fit_sub.append(d_sub2, pl())
    assert fit_sub.npoint == 8
    assert post_sub.npoint == 4
    assert post_sub.prior_transform([0.25, 0.75]).tolist() == pytest.approx(ref_ppf, rel=1e-14)
    assert float(post_sub.calc_logprior([-1.0, 0.0])) == pytest.approx(ref_lpr, rel=1e-14)
    np.testing.assert_allclose(post_sub.calc_pointwise_loglike([0.0, 0.0]), ref_pw, rtol=1e-14)

    # concurrent reads across two analyzers sharing one fit do not interleave or corrupt live val
    d_con = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='con', scale=10.0)
    m_con = pl()
    m_con.params[r'$\alpha$'].frozen_at(0.0)
    fit_con = MaxLikeFit([(d_con, m_con)])
    fit_con.loglike_func = lambda s, th: np.repeat(
        -0.5 * (float(s.free_par[1].val) ** 2) / s.npoint, s.npoint
    )
    fit_con.bootstrap_sample = np.array([[0.0], [0.1], [-0.1]])
    b_con1 = Bootstrap(fit_con)
    fit_con.bootstrap_sample = np.array([[1.0], [1.1], [0.9]])
    b_con2 = Bootstrap(fit_con)
    m_con.params['log$A$'].val = 3.0
    bar = threading.Barrier(2)
    out_con = [None, None]

    def eval_con(idx, ana, x):
        bar.wait()
        out_con[idx] = float(ana.calc_loglike([x]))

    t1 = threading.Thread(target=eval_con, args=(0, b_con1, 1.0))
    t2 = threading.Thread(target=eval_con, args=(1, b_con2, 2.0))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert out_con == pytest.approx([-0.5, -2.0], rel=1e-14)
    assert float(m_con.params['log$A$'].val) == 3.0


def test_legacy_v046_analyzer_backfill_isolates_posts_and_freezes_stats():
    bins4 = np.column_stack((np.arange(1.0, 5.0), np.arange(2.0, 6.0)))
    u_leg = DataUnit(
        Source(np.full(4, 100.0), np.full(4, 10.0), 10.0),
        rsp=Response(bins4, bins4, 10.0 * np.eye(4)),
        stat='pstat',
    )
    m_leg = pl()
    m_leg.params[r'$\alpha$'].frozen_at(0.0)
    fit_leg = MaxLikeFit([(Data([('det', u_leg)]), m_leg)])
    fit_leg.bootstrap_sample = np.array([[-0.2], [0.0], [0.1]])
    boot_leg = Bootstrap(fit_leg)
    ref_leg_rate = float(boot_leg.model_ctsrate[0][0])
    ref_leg_aic = float(boot_leg.aic)

    # simulate a v0.4.6 archive where fit.at_par ran before dumping and snapshots did not exist
    fit_leg.at_par([2.0])
    leg_state = dict(boot_leg.__dict__)
    for k in list(leg_state):
        if k.endswith('_snapshot') or k in ('_posts', '_eval_infer'):
            leg_state.pop(k, None)
    leg_state['Model'] = fit_leg.Model
    leg_state['Data'] = fit_leg.Data
    leg_state['Pair'] = fit_leg.Pair
    leg_state['_free_par'] = fit_leg._free_par
    boot_leg.__dict__.clear()
    boot_leg.__setstate__(leg_state)

    assert boot_leg.par_truth == pytest.approx([-0.2])
    assert float(boot_leg.model_ctsrate[0][0]) == pytest.approx(ref_leg_rate, rel=1e-14)
    assert float(
        Plot.infer(boot_leg, style='CC', rebin=False).fig_data['det']['mo']['y'][0]
    ) == pytest.approx(ref_leg_rate, rel=1e-14)
    assert float(m_leg.params['log$A$'].val) == 2.0

    # reusing fit_leg for a second Bootstrap does not overwrite boot_leg.par_truth or replay
    fit_leg.bootstrap_sample = np.array([[1.0], [0.9], [1.1]])
    boot_leg_new = Bootstrap(fit_leg)
    assert boot_leg.par_truth == pytest.approx([-0.2])
    assert boot_leg_new.par_truth == pytest.approx([1.0])
    assert float(boot_leg.model_ctsrate[0][0]) == pytest.approx(ref_leg_rate, rel=1e-14)

    # editing the live DataUnit.notc leaves summary stats and spectral replay unchanged
    u_leg.notc = [1.0, 3.0]
    assert boot_leg.npoint == 4
    assert boot_leg.dof == 3
    assert float(boot_leg.aic) == pytest.approx(ref_leg_aic, rel=1e-14)
    assert boot_leg.stat_info.data_dict['Bins'] == [4, 4]
    assert len(boot_leg.model_ctsrate[0]) == 4
    assert float(boot_leg.model_ctsrate[0][0]) == pytest.approx(ref_leg_rate, rel=1e-14)


def test_pair_subclass_deconv_zero_emin_flux_and_bkg_reload_preserves_rf():
    class AreaPair(Pair):
        @property
        def conv_ctsspec(self):
            return [2.0 * row for row in super().conv_ctsspec]

    edges2 = np.array([[1.0, 2.0], [2.0, 3.0]])
    u_ap = DataUnit(
        Source(np.full(2, 10.0), np.ones(2), 1.0),
        rsp=Response(edges2, edges2, np.eye(2)),
        stat='pstat',
    )
    d_ap = Data({'det': u_ap})
    ap = AreaPair(d_ap, pl())
    np.testing.assert_allclose(ap.deconv_phtspec[0], ap.cts_to_pht[0] * d_ap.net_ctsspec[0])

    m_soft0 = pl()
    m_soft0.params[r'$\alpha$'].val = -2.0
    with pytest.raises(ValueError, match='emin'):
        m_soft0.ergflux(0.0, 10.24, 2000)
    assert np.isfinite(m_soft0.ergflux(0.1, 10.24, 2000))

    # reloading bkg preserves replaced rf Par on DataUnit
    bins4 = np.column_stack((np.arange(1.0, 5.0), np.arange(2.0, 6.0)))
    u_rel = DataUnit(
        Source(np.full(4, 100.0), np.full(4, 10.0), 10.0),
        bkg=Background(np.zeros(4), np.ones(4), 10.0),
        rsp=Response(bins4, bins4, 10.0 * np.eye(4)),
        stat='pstat',
    )
    rf_keep = Par(2.0, unif(1.0, 4.0))
    u_rel.params['rf'] = rf_keep
    u_rel.bkg = Background(np.full(4, 2.0), np.ones(4), 10.0)
    assert u_rel.params['rf'] is rf_keep


def test_custom_total_scores_external_handle_rebn_and_empty_pair_infer():
    # BayesInfer subclass overriding calc_loglike and calc_logprob preserves overrides in Posterior
    class CustomTotalScores(BayesInfer):
        def calc_loglike(self, theta):
            return super().calc_loglike(theta) - 0.5 * ((float(theta[0]) - 1.0) ** 2)

        def calc_logprob(self, theta):
            return (
                self.calc_loglike(theta)
                + self.calc_logprior(theta)
                - 0.5 * ((float(theta[0]) + 2.0) ** 2)
            )

    m_sc = pl()
    m_sc.params[r'$\alpha$'].frozen_at(0.0)
    fit_sc = CustomTotalScores(
        [(_make_toy_data([100.0, 100.0, 100.0, 100.0], name='sc', scale=10.0), m_sc)]
    )
    fit_sc.posterior_sample = np.array([[0.0], [0.1], [-0.1]])
    post_sc = Posterior(fit_sc)
    assert float(post_sc.calc_loglike([0.0])) == pytest.approx(float(fit_sc.calc_loglike([0.0])))
    assert float(post_sc.calc_logprob([0.0])) == pytest.approx(float(fit_sc.calc_logprob([0.0])))
    assert float(post_sc.logprob_sample[0]) == pytest.approx(float(fit_sc.calc_logprob([0.0])))
    assert post_sc.stat_info.data_dict['Statistic'] == ['custom_loglike', 'stat/dof']

    # non-deepcopyable external handle on custom Infer and analyzer.Data rebn
    with tempfile.TemporaryFile() as handle:
        fit_sc.external_handle = handle
        post_handle = Posterior(fit_sc)
        assert post_handle.external_handle is handle

    post_sc.Data[0]['sc'].rebn = {'min_evt': 200.0, 'max_bin': 2}
    fig_sc = Plot.infer(post_sc, style='CC', rebin=True)
    assert len(fig_sc.fig_data['sc']['mo']['y']) == 2
    assert post_sc.Data[0]['sc'].rebn == {'min_evt': 200.0, 'max_bin': 2}

    # custom MaxLikeFit calc_stat objective aligns Bootstrap max_loglike, AIC, and stat_info
    class CustomMaxLikeObj(MaxLikeFit):
        def calc_pointwise_loglike(self, theta):
            return np.full(self.npoint, -0.5 * ((float(theta[0]) - 0.2) ** 2 + 1.0))

        def calc_stat(self, theta):
            return -2.0 * self.calc_loglike(theta)

    m_obj = pl()
    m_obj.params[r'$\alpha$'].frozen_at(0.0)
    fit_obj = CustomMaxLikeObj(
        [(_make_toy_data([100.0, 100.0, 100.0, 100.0], name='obj', scale=10.0), m_obj)]
    )
    fit_obj.bootstrap_sample = np.array([[0.2], [0.1], [0.3]])
    boot_obj = Bootstrap(fit_obj)
    assert float(boot_obj.max_loglike) == pytest.approx(-2.0)
    assert float(boot_obj.aic) == pytest.approx(6.0)
    assert boot_obj.stat_info.data_dict['Statistic'] == ['custom_loglike', 'stat/dof']

    # empty-pair BayesInfer([]) subclass constructs Posterior and stat_info cleanly
    class EmptyPairInfer(BayesInfer):
        def __init__(self):
            self.theta = Par(0.0, unif(-2.0, 2.0))
            super().__init__([])

        @property
        def par(self):
            return SuperDict([('1', self.theta)])

        @property
        def all_params(self):
            return [
                {
                    'par#': '1',
                    'Parameter': 'theta',
                    'Component': 'custom',
                    'Frozen': False,
                    'Mates': set(),
                    'Value': self.theta.val,
                    'Prior': self.theta.prior.info,
                    'Posterior': self.theta.post_info,
                }
            ]

        @property
        def npoint(self):
            return 2

        def calc_pointwise_loglike(self, theta):
            self.at_par(theta)

            return np.full(2, -0.25 * (float(theta[0]) ** 2))

    fit_empty = EmptyPairInfer()
    fit_empty.posterior_sample = np.array([[0.0], [0.2], [-0.2]])
    post_empty = Posterior(fit_empty)
    assert not post_empty.has_nonunit_weights
    assert float(post_empty.max_loglike) == pytest.approx(0.0)
    assert post_empty.stat_info.data_dict['Bins'] == [2, 2]
