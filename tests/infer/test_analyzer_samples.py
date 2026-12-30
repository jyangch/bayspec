"""Tests for Posterior and Bootstrap sample scoring, snapshots, and read-only replay."""

import json
import sys
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest

from bayspec import Data, DataUnit
from bayspec.data.response import Response
from bayspec.data.spectrum import Source
from bayspec.infer.analyzer import Bootstrap, Posterior
from bayspec.infer.bayes import BayesInfer
from bayspec.infer.maxlike import MaxLikeFit
from bayspec.model.local import eatssync, pl, uzsync
from bayspec.util.param import Cfg, Par
from bayspec.util.plot import Plot
from bayspec.util.post import Post
from bayspec.util.prior import expon, norm, unif

DRAWS = [[0.0], [1.0], [2.0]]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


def quadratic_loglike(infer, theta):
    """Evaluate a two-point toy likelihood ``[-(theta - 1)^2, -0.5]``."""

    return np.array([-((theta[0] - 1.0) ** 2), -0.5])


def _make_toy_data(counts, name='toy', time=None, stat='pstat', scale=10.0):
    counts = np.asarray(counts, dtype=float)
    n = len(counts)
    bins = np.column_stack((np.arange(1.0, n + 1.0), np.arange(2.0, n + 2.0)))
    rsp = Response(bins, bins, np.eye(n) * scale)
    unit = DataUnit(Source(counts, np.sqrt(np.maximum(counts, 1.0)), 10.0), rsp=rsp, stat=stat)
    if time is not None:
        unit.time = time

    return Data([(name, unit)])


def make_infer(infer_cls, sample, loglike_func=None):
    """Build a one-parameter fit storing ``sample`` as its draws.

    ``pl`` has ``alpha`` frozen at zero so ``log A`` is the only free parameter; its
    ``expon(0, 0.5)`` prior has log-density ``ln 2 - 2 log A``. Without ``loglike_func``
    the two Poisson channels peak at ``log A = 1``.
    """

    model = pl()
    model.params[r'$\alpha$'].frozen_at(0.0)
    model.params['log$A$'].prior = expon(0.0, 0.5)
    infer = infer_cls([(_make_toy_data([1000.0, 1000.0]), model)])
    infer.loglike_func = loglike_func
    sample_attribute = (
        'posterior_sample' if issubclass(infer_cls, BayesInfer) else 'bootstrap_sample'
    )
    setattr(infer, sample_attribute, np.asarray(sample, dtype=float))

    return infer


def test_posterior_eagerly_calculates_likelihood_prior_and_probability():
    post = Posterior(make_infer(BayesInfer, DRAWS, quadratic_loglike))

    np.testing.assert_allclose(post.param_sample, DRAWS)
    np.testing.assert_allclose(
        post.pointwise_loglike_sample,
        [[-1.0, -0.5], [0.0, -0.5], [-1.0, -0.5]],
    )
    np.testing.assert_allclose(post.loglike_sample, [-1.5, -0.5, -1.5])
    np.testing.assert_allclose(post.logprior_sample, np.log(2.0) + np.array([0.0, -2.0, -4.0]))
    np.testing.assert_allclose(post.logprob_sample, np.log(2.0) + np.array([-1.5, -2.5, -5.5]))


def test_check_sample_restores_the_source_parameters():
    infer = make_infer(BayesInfer, DRAWS, quadratic_loglike)
    post = Posterior(infer)
    infer.at_par([7.0])

    post._check_sample()

    assert infer.free_par[1].val == 7.0


def test_check_sample_rejects_a_trailing_score_column():
    infer = make_infer(BayesInfer, [[0.0, -1.0], [1.0, -2.0]])

    with pytest.raises(ValueError, match='expected to have 1 columns'):
        Posterior(infer)


def test_posterior_ranks_draws_by_log_probability():
    post = Posterior(make_infer(BayesInfer, DRAWS, quadratic_loglike))

    assert post.free_par[1].post.best == 0.0


def test_bootstrap_ranks_draws_by_log_likelihood():
    boot = Bootstrap(make_infer(MaxLikeFit, DRAWS, quadratic_loglike))

    assert boot.free_par[1].post.best == 1.0


@pytest.mark.parametrize(
    'attribute, expected',
    [('max_loglike', -0.5), ('aic', 3.0), ('bic', 1.0 + np.log(2.0))],
)
def test_posterior_likelihood_criteria_use_highest_likelihood_sample(attribute, expected):
    post = Posterior(make_infer(BayesInfer, DRAWS, quadratic_loglike))

    assert post.par_best == [0.0]
    assert getattr(post, attribute) == pytest.approx(expected)
    assert post.par_best == [0.0]


def test_posterior_max_loglike_does_not_change_current_parameters():
    post = Posterior(make_infer(BayesInfer, DRAWS, quadratic_loglike))
    post.at_par([7.0])

    _ = post.max_loglike

    assert post.free_par[1].val == 7.0


def test_bootstrap_max_loglike_remains_at_truth_not_highest_sample():
    fit = make_infer(MaxLikeFit, DRAWS)
    boot = Bootstrap(fit)

    assert boot.par_truth == [0.0]
    assert boot.par_best == [1.0]
    assert boot.max_loglike == pytest.approx(float(fit.calc_loglike([0.0])), rel=1e-14)
    assert boot.max_loglike < boot.loglike_sample.max()


def test_bootstrap_sample_contains_only_parameter_draws(monkeypatch):
    fit = make_infer(MaxLikeFit, DRAWS)
    monkeypatch.setattr(
        fit, 'calc_loglike', lambda theta: pytest.fail('bootstrap generation must not score draws')
    )

    fit._make_bootstrap_sample([0.0], covar=[[1.0]], nsample=4, random_seed=3)

    assert fit.bootstrap_sample.shape == (4, 1)
    assert fit.bootstrap_sample[0, 0] == 0.0


@pytest.mark.parametrize('method', ['iminuit', 'lmfit'])
def test_bootstrap_fit_max_loglike_and_aic_follow_custom_callback(method, tmp_path):
    bins = np.column_stack((np.arange(1.0, 5.0), np.arange(2.0, 6.0)))
    rsp = Response(bins, bins, np.eye(4) * 10.0)
    counts = np.array([100.0, 104.0, 96.0, 100.0])

    def run_fit(use_callback, subdir):
        data = Data(
            [('toy', DataUnit(Source(counts, np.sqrt(counts), 10.0), rsp=rsp, stat='pstat'))]
        )
        model = pl()
        model.params[r'$\alpha$'].frozen_at(0.0)
        model.params['log$A$'].val = 0.2
        fit = MaxLikeFit([(data, model)])
        if use_callback:
            fit.loglike_func = lambda infer, theta: np.full(
                infer.npoint, -100.0 * (float(theta[0]) + 2.0) ** 2 / infer.npoint
            )
        save_dir = tmp_path / subdir
        save_dir.mkdir()
        boot = getattr(fit, method)(savepath=str(save_dir))

        return fit, model, boot

    _, _, boot_plain = run_fit(False, f'{method}_plain')
    fit_cb, model_cb, boot_cb = run_fit(True, f'{method}_cb')

    # both minimisers optimize the callback likelihood, which peaks at log A = -2 with ln L = 0
    expected_aic = fit_cb.calc_stat([boot_cb.par_truth[0]]) + 2.0 * boot_cb.free_nparams
    assert boot_cb.par_truth[0] == pytest.approx(-2.0, abs=1e-3)
    assert boot_plain.par_truth[0] != pytest.approx(-2.0, abs=0.1)
    assert boot_cb.max_loglike == pytest.approx(
        fit_cb.calc_loglike([boot_cb.par_truth[0]]), rel=1e-12, abs=1e-12
    )
    assert boot_cb.max_loglike == pytest.approx(0.0, abs=1e-3)
    assert boot_cb.aic == pytest.approx(expected_aic, rel=1e-6, abs=0.0)
    assert boot_cb.ic_criteria['criteria']['AIC']['value'] == pytest.approx(
        expected_aic, rel=1e-6, abs=0.0
    )

    # reading historical max_loglike / AIC after mutating the live model stays frozen and read-only
    saved_ll = boot_cb.max_loglike
    saved_aic = boot_cb.aic
    model_cb.params['log$A$'].val = 5.0
    assert boot_cb.max_loglike == pytest.approx(saved_ll, rel=0.0, abs=0.0)
    assert boot_cb.aic == pytest.approx(saved_aic, rel=0.0, abs=0.0)
    assert float(model_cb.params['log$A$'].val) == pytest.approx(5.0, rel=0.0, abs=0.0)


def test_par_frozen_link_and_nan_structural_sync():
    p1 = Par(1.0, unif(-5.0, 5.0))
    p2 = Par(2.0, unif(-5.0, 5.0))
    v0 = p1.struct_version
    p1.frozen = True
    assert p1.frozen is True
    assert p1.struct_version > v0

    v1 = p1.struct_version
    p1.frozen = False
    assert p1.frozen is False
    assert p1.struct_version > v1

    cfg = Cfg('rate')
    assert cfg.frozen is True
    with pytest.raises(ValueError, match='Cfg parameters cannot be unfrozen'):
        cfg.frozen = False

    # linked NaN propagation must not hit RecursionError
    p1.link(p2)
    p1.val = np.nan
    assert np.isnan(p1.val) and np.isnan(p2.val)
    p1.val = 1.5
    assert p2.val == pytest.approx(1.5)
    p1.unlink(p2)

    # post-construction freeze, link, unlink, and slot replacement sync Infer free parameters
    data1 = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='d1')
    data2 = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='d2')
    m1 = pl()
    m2 = pl()
    fit = MaxLikeFit([(data1, m1), (data2, m2)])
    assert fit.free_nparams == 4

    m1.params[r'$\alpha$'].frozen = True
    assert fit.free_nparams == 3

    m1.params['log$A$'].link(m2.params['log$A$'])
    assert fit.free_nparams == 2

    m1.params['log$A$'].unlink(m2.params['log$A$'])
    assert fit.free_nparams == 3

    m2.params[r'$\alpha$'] = Par(0.0, frozen=True)
    assert fit.free_nparams == 2

    assert Par(1.0).range == (float('-inf'), float('inf'))
    m1.params['log$A$'].prior = unif(-3.0, 3.0)
    assert fit.free_pranges[0] == (-3.0, 3.0)

    # multi-hop external link/unlink (m1 -- ext1 and ext2 -- m2, then ext1.link/unlink(ext2))
    ext1 = Par(0.0, unif(-5.0, 5.0))
    ext2 = Par(0.0, unif(-5.0, 5.0))
    m1.params['log$A$'].link(ext1)
    m2.params['log$A$'].link(ext2)
    assert fit.free_nparams == 2
    ext1.link(ext2)
    assert fit.free_nparams == 1
    ext1.unlink(ext2)
    assert fit.free_nparams == 2


def test_linked_frozen_component_is_order_independent():
    def build_and_check(order):
        middle = eatssync()
        left = uzsync()
        right = uzsync()
        for model in (middle, left, right):
            for par in model.params.values():
                par.frozen = True

        middle.params[r'log$R_{inj,0}$'].frozen = False
        left.params[r'log$R_{inj,0}$'].frozen = False
        right.params[r'log$R_{inj,0}$'].frozen = False

        middle.params[r'log$R_{inj,0}$'].link(left.params[r'log$R_{inj,0}$'])
        middle.params[r'log$R_{inj,0}$'].link(right.params[r'log$R_{inj,0}$'])
        right.params[r'log$R_{inj,0}$'].frozen_at(48.0)

        models = {'middle': middle, 'left': left, 'right': right}
        pairs = [
            (_make_toy_data([100.0, 100.0, 100.0, 100.0], name=key, time=1.0), models[key])
            for key in order
        ]
        fit = MaxLikeFit(pairs)

        # entire connected component is frozen because right is frozen at 48.0
        assert fit.free_nparams == 0
        assert list(fit.free_par.values()) == []

        # switching middle to Q0_cm activates middle's log$Q_0$ while left/right stay frozen
        middle.config['norm_mode'].val = 'Q0_cm'
        assert fit.free_nparams == 1
        assert list(fit.free_plabels) == ['log$Q_0$']

        with pytest.raises(ValueError, match='Expected 1 free parameter values, got 2'):
            fit.at_par([50.0, 44.0])

        fit.at_par([50.0])
        assert float(middle.params['log$Q_0$'].val) == pytest.approx(50.0)
        assert float(right.params[r'log$R_{inj,0}$'].val) == pytest.approx(48.0)
        assert float(left.params[r'log$R_{inj,0}$'].val) == pytest.approx(48.0)

    build_and_check(['middle', 'left', 'right'])
    build_and_check(['right', 'left', 'middle'])


def test_custom_loglike_posterior_with_missing_data_time(tmp_path):
    data = _make_toy_data([120.0, 110.0, 100.0, 90.0], name='u', time=None)
    model = uzsync()
    for key, par in model.params.items():
        if key != r'log$R_{inj,0}$':
            par.frozen = True
    model.config['time_dependent'].val = True

    infer = BayesInfer([(data, model)])

    def custom_ll(inf, theta):
        inf.at_par(theta)
        q0 = float(theta[0])
        e_mid = np.array([1.5, 2.5, 3.5, 4.5])
        s1 = model.phtspec(e_mid, np.full_like(e_mid, 1.0))
        s2 = model.phtspec(e_mid, np.full_like(e_mid, 3.0))
        avg = 0.5 * (s1 + s2)
        assert np.all(np.isfinite(avg))

        return np.full(inf.npoint, -0.5 * (q0 - 48.0) ** 2 / inf.npoint)

    infer.loglike_func = custom_ll
    post = infer.emcee(nstep=4, discard=1, resume=False, savepath=str(tmp_path), random_seed=7)

    assert isinstance(post, Posterior)
    assert post.posterior_sample.shape == (96, 1)
    assert post.npoint == 4
    assert post.stat_info.data_dict['Data'] == ['Custom', 'Total']
    assert post.stat_info.data_dict['Statistic'] == ['custom_loglike', 'stat/dof']
    assert 'custom_loglike' in str(post)

    out_dir = tmp_path / 'saved'
    out_dir.mkdir()
    post.save(str(out_dir))
    assert (out_dir / f'{post.save_prefix}_stat.json').exists()


def test_custom_loglike_bootstrap_falls_back_when_builtin_statistic_rejects_data():
    data = _make_toy_data([120.0, 110.0, 100.0, 90.0], name='u', time=None)
    model = uzsync()
    for key, par in model.params.items():
        par.frozen = key != r'log$R_{inj,0}$'
    model.config['time_dependent'].val = True
    fit = MaxLikeFit([(data, model)])
    fit.bootstrap_sample = np.array([[48.0], [47.5], [48.5]])

    # the built-in statistic needs unit times, so only a likelihood callback can score this fit
    with pytest.raises(ValueError, match='time_dependent'):
        Bootstrap(fit)

    fit.loglike_func = lambda inf, theta: np.full(
        inf.npoint, -0.5 * (float(theta[0]) - 48.0) ** 2 / inf.npoint
    )
    boot = Bootstrap(fit)

    assert boot.max_loglike == pytest.approx(0.0, abs=0.0)
    assert boot.stat_info.data_dict['Statistic'] == ['custom_loglike', 'stat/dof']


def test_infer_logprior_sums_logpdf_without_underflow_and_drops_nparis():
    model = pl()
    for par in model.params.values():
        par.prior = norm(0.0, 1.0)
    infer = BayesInfer([(_make_toy_data([100.0, 100.0]), model)])

    # each density is ~1e-196, so their product underflows to zero while the log sum stays finite
    infer.at_par([30.0, 30.0])
    assert infer.prior == 0.0
    assert infer.logprior == pytest.approx(2.0 * norm(0.0, 1.0).logpdf(30.0), rel=1e-15)

    infer.at_par([np.inf, 0.0])
    assert infer.logprior == -np.inf

    assert not hasattr(infer, 'nparis')
    classes = [row['Class'] for row in infer.all_params]
    assert classes[:2] == ['model', 'model']
    assert set(classes[2:]) == {'data'}


def test_analyzer_frozen_npoint_rejects_pairs_and_supports_rebind(tmp_path):
    data = _make_toy_data([100.0, 104.0, 96.0, 100.0], name='d4')
    model = pl()
    model.params[r'$\alpha$'].frozen_at(0.0)
    fit = MaxLikeFit([(data, model)])
    fit1_dir = tmp_path / 'fit1'
    fit1_dir.mkdir()
    boot = fit.iminuit(savepath=str(fit1_dir))

    orig_npoint = boot.npoint
    orig_dof = boot.dof
    orig_aic = boot.aic
    orig_aicc = boot.aicc
    orig_bic = boot.bic
    orig_stat_bins = list(boot.stat_info.data_dict['Bins'])
    orig_loglike = boot.calc_loglike(boot.par_truth)
    orig_ctsrate = [arr.copy() for arr in boot.data_ctsrate]

    assert orig_npoint == 4
    assert orig_dof == 3

    # narrow noticed channels and mutate live model; historical analyzer must stay frozen
    data['d4'].notc = [1.0, 3.0]
    assert data.npoints.tolist() == [2]
    model.params['log$A$'].val = 4.0

    assert boot.npoint == orig_npoint == 4
    assert list(boot.npoint_list) == [4]
    assert boot.dof == orig_dof == 3
    assert boot.aic == pytest.approx(orig_aic, rel=0.0, abs=0.0)
    assert boot.aicc == pytest.approx(orig_aicc, rel=0.0, abs=0.0)
    assert boot.bic == pytest.approx(orig_bic, rel=0.0, abs=0.0)
    assert list(boot.stat_info.data_dict['Bins']) == orig_stat_bins
    assert boot.calc_loglike(boot.par_truth) == orig_loglike
    for got, ref in zip(boot.data_ctsrate, orig_ctsrate, strict=True):
        np.testing.assert_array_equal(got, ref)

    save_dir = tmp_path / 'saved'
    save_dir.mkdir()
    boot.save(str(save_dir))
    stat_json = json.loads((save_dir / f'{boot.save_prefix}_stat.json').read_text())
    ic_json = json.loads((save_dir / f'{boot.save_prefix}_ic_criteria.json').read_text())
    assert [row['Bins'] for row in stat_json] == orig_stat_bins
    assert ic_json['n_data_points'] == 4

    # completed analyzers reject structural mutation via pairs/append
    data2 = _make_toy_data([200.0, 200.0], name='d2')
    model2 = pl()
    model2.params[r'$\alpha$'].frozen_at(0.0)
    with pytest.raises(RuntimeError, match='Cannot replace pairs'):
        boot.pairs = [(data2, model2)]
    with pytest.raises(RuntimeError, match='Cannot append pairs'):
        boot.append((data2, model2))

    # explicit infer rebinding replaces the snapshot cleanly
    fit2 = MaxLikeFit([(data2, model2)])
    fit2_dir = tmp_path / 'fit2'
    fit2_dir.mkdir()
    boot2 = fit2.iminuit(savepath=str(fit2_dir))
    boot.infer = fit2
    assert boot.npoint == 2
    assert boot.aic == pytest.approx(boot2.aic, rel=1e-6, abs=0.0)
    assert boot.par_truth == pytest.approx(boot2.par_truth, rel=1e-6, abs=0.0)


def test_snapshot_shares_read_only_data_arrays_with_live_data():
    data = _make_toy_data([100.0, 104.0, 96.0, 100.0], name='d4')
    model = pl()
    model.params[r'$\alpha$'].frozen_at(0.0)
    infer = BayesInfer([(data, model)])
    infer.posterior_sample = np.array([[0.0], [0.05], [-0.05]])
    theta = [0.05]
    ref_loglike = infer.calc_loglike(theta)
    post = Posterior(infer)

    live_unit, snap_unit = data['d4'], post.Data[0]['d4']
    assert post.Data[0] is not data and snap_unit is not live_unit
    for name in ('rsp_drm', 'corr_rsp_drm', 'ebin', 'egrid'):
        assert np.shares_memory(getattr(snap_unit, name), getattr(live_unit, name)), name
    assert np.shares_memory(post.Data[0].corr_rsp_drm[0], data.corr_rsp_drm[0])
    assert np.shares_memory(snap_unit.rsp_ins.drm, live_unit.rsp_ins.drm)
    assert post.calc_loglike(theta) == ref_loglike


def test_plot_infer_and_model_posterior_methods_are_readonly(tmp_path):
    # shared pl model across two fits: Plot.infer(old) replays old and restores new
    model = pl()
    model.params[r'$\alpha$'].frozen_at(0.0)
    d_old = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='old')
    d_new = _make_toy_data([1000.0, 1000.0, 1000.0, 1000.0], name='new')

    old_dir = tmp_path / 'old'
    new_dir = tmp_path / 'new'
    old_dir.mkdir()
    new_dir.mkdir()
    boot_old = MaxLikeFit([(d_old, model)]).iminuit(savepath=str(old_dir))
    boot_new = MaxLikeFit([(d_new, model)]).iminuit(savepath=str(new_dir))

    live_before = float(model.params['log$A$'].val)
    assert live_before == pytest.approx(boot_new.par_truth[0], rel=1e-6)

    fig = Plot.infer(boot_old, style='CC', ploter='matplotlib', rebin=False)
    plotted_total = float(np.sum(fig.fig_data['old']['mo']['y']))

    assert plotted_total == pytest.approx(40.0, rel=0.15)
    assert float(model.params['log$A$'].val) == pytest.approx(live_before, rel=0.0, abs=0.0)

    with pytest.raises(ValueError, match='unsupported style argument'):
        Plot.infer(boot_old, style='INVALID', ploter='matplotlib', rebin=False)
    assert float(model.params['log$A$'].val) == pytest.approx(live_before, rel=0.0, abs=0.0)

    # model posterior summary and sample methods must not leave model.par mutated
    model.params['log$A$'].val = 3.5
    _ = model.mean_phtspec(np.array([2.0, 3.0]))
    assert float(model.params['log$A$'].val) == pytest.approx(3.5, rel=0.0, abs=0.0)
    _ = model.phtspec_sample(np.array([2.0, 3.0]))
    assert float(model.params['log$A$'].val) == pytest.approx(3.5, rel=0.0, abs=0.0)

    # shared eatssync across norm_mode switch restores both Cfg and Par
    eats = eatssync()
    for key, par in eats.params.items():
        if key != r'log$R_{inj,0}$':
            par.frozen = True
    d_eats = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='eats', time=1.0)
    fit_rate = MaxLikeFit([(d_eats, eats)])
    fit_rate.bootstrap_sample = np.array([[47.9], [48.0], [48.1]])
    boot_rate = Bootstrap(fit_rate)

    eats.config['norm_mode'].val = 'Q0_cm'
    eats.params['log$Q_0$'].val = 51.25

    Plot.infer(boot_rate, style='CC', ploter='matplotlib', rebin=False)

    assert eats.config['norm_mode'].val == 'Q0_cm'
    assert float(eats.params['log$Q_0$'].val) == pytest.approx(51.25, rel=0.0, abs=0.0)


def test_plot_old_preserves_new_fit_loglike_and_joint_fit_uses_local_pairs(tmp_path):
    # shared pl across 12-bin old fit and 8-bin new fit: Plot.infer(old) must not corrupt fit_new
    model = pl()
    model.params[r'$\alpha$'].frozen_at(0.0)
    d12 = _make_toy_data(np.full(12, 100.0), name='d12')
    d8 = _make_toy_data(np.full(8, 1000.0), name='d8')

    dir12 = tmp_path / 'd12'
    dir8 = tmp_path / 'd8'
    dir12.mkdir()
    dir8.mkdir()
    boot_old = MaxLikeFit([(d12, model)]).iminuit(savepath=str(dir12))
    fit_new = MaxLikeFit([(d8, model)])
    _ = fit_new.iminuit(savepath=str(dir8))

    ll_before = float(fit_new.loglike)
    cts_before = [arr.copy() for arr in fit_new.model_ctsrate]

    Plot.infer(boot_old, style='CC', ploter='matplotlib', rebin=False)
    assert len(fit_new.model_ctsrate[0]) == 8
    np.testing.assert_allclose(fit_new.model_ctsrate[0], cts_before[0], rtol=0.0, atol=0.0)
    assert float(fit_new.loglike) == pytest.approx(ll_before, rel=0.0, abs=0.0)

    with pytest.raises(ValueError, match='unsupported style argument'):
        Plot.infer(boot_old, style='INVALID', ploter='matplotlib', rebin=False)
    assert float(fit_new.loglike) == pytest.approx(ll_before, rel=0.0, abs=0.0)

    # joint fit with one shared model paired to two distinct-bin, distinct-scale datasets
    joint_model = pl()
    joint_model.params[r'$\alpha$'].frozen_at(0.0)
    joint_model.params['log$A$'].val = 0.0
    d_a = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='a', scale=2.0)
    d_b = _make_toy_data([100.0, 100.0, 100.0], name='b', scale=9.0)
    joint = MaxLikeFit([(d_a, joint_model), (d_b, joint_model)])

    assert len(joint.model_ctsrate[0]) == 4
    assert len(joint.model_ctsrate[1]) == 3
    np.testing.assert_allclose(joint.model_ctsrate[0], 2.0, rtol=1e-12)
    np.testing.assert_allclose(joint.model_ctsrate[1], 9.0, rtol=1e-12)
    np.testing.assert_allclose(joint.data_phtspec[0], 5.0, rtol=1e-12)
    np.testing.assert_allclose(joint.data_phtspec[1], 10.0 / 9.0, rtol=1e-12)

    for style in ('CC', 'CE', 'NE', 'Fv', 'vFv'):
        Plot.infer(joint, style=style, ploter='matplotlib', rebin=False)

    for style in ('CC', 'CE'):
        fig_p = Plot.pair(joint.Pair[0], style=style, ploter='matplotlib')
        np.testing.assert_allclose(fig_p.fig_data['a']['mo']['y'], 2.0, rtol=1e-12)

    # array-valued Cfg must not trigger ambiguous truth ValueError during Plot.infer
    arr_model = pl()
    arr_model.params[r'$\alpha$'].frozen_at(0.0)
    arr_model.config['grid'] = Cfg(np.array([1.0, 2.0, 3.0]))
    arr_dir = tmp_path / 'arr'
    arr_dir.mkdir()
    boot_arr = MaxLikeFit([(d_a, arr_model)]).iminuit(savepath=str(arr_dir))
    Plot.infer(boot_arr, style='CC', ploter='matplotlib', rebin=False)


def test_scaled_par_subclass_links_without_recursion():
    class ScaledPar(Par):
        @property
        def val(self):
            return self._val * 2.0

        @val.setter
        def val(self, new_val):
            Par.val.fset(self, new_val / 2.0)

    p_ord = Par(1.0, unif(-10.0, 10.0))
    p_scl = ScaledPar(0.5, unif(-10.0, 10.0))
    p_ord.link(p_scl)
    p_ord.val = 6.0
    assert p_scl.val == pytest.approx(6.0)
    assert p_scl._val == pytest.approx(3.0)
    p_ord.val = np.nan
    assert np.isnan(p_ord.val) and np.isnan(p_scl.val)
    p_ord.val = 2.0
    assert p_scl.val == pytest.approx(2.0)


def test_sampler_switch_atomic_rebind_and_pairs_copy(tmp_path):
    d1 = _make_toy_data([100.0, 100.0, 100.0, 100.0], name='s1')
    m1 = pl()
    m1.params[r'$\alpha$'].frozen_at(0.0)
    inf = BayesInfer([(d1, m1)])
    inf.sampler_type = 'nested'
    inf.logevidence = -26.8
    inf.logevidence_err = 0.1
    inf.posterior_sample = np.array([[-0.01], [0.0], [0.01]])
    post_mn = Posterior(inf)
    assert post_mn.lnZ == pytest.approx(-26.8)

    # running emcee on the same BayesInfer clears stale nested-sampler evidence
    post_mc = inf.emcee(
        nstep=4, discard=1, resume=False, savepath=str(tmp_path / 'mc'), random_seed=3
    )
    assert post_mc.lnZ is None
    assert post_mc.lnZ_err is None

    # explicit rebind from nested Posterior to emcee BayesInfer clears stale lnZ
    post_mn.infer = inf
    assert post_mn.lnZ is None
    assert post_mn.lnZ_err is None
    assert post_mn.posterior_sample.shape == (96, 1)

    # rebinding to an unrun or wrong-shape BayesInfer fails atomically without corrupting post_mn
    unrun = BayesInfer([(d1, m1)])
    with pytest.raises(AttributeError, match='posterior_sample is not available'):
        post_mn.infer = unrun
    assert post_mn.posterior_sample.shape == (96, 1)

    bad = BayesInfer([(d1, m1)])
    bad.posterior_sample = np.zeros((5, 2))
    with pytest.raises(ValueError, match='expected to have 1 columns'):
        post_mn.infer = bad
    assert post_mn.posterior_sample.shape == (96, 1)

    # mutating the returned pairs list does not corrupt analyzer or source Infer
    post_mn.pairs.clear()
    assert len(post_mn.pairs) == 1
    assert len(inf.pairs) == 1
    with pytest.raises(RuntimeError, match='Cannot replace pairs'):
        post_mn.pairs += [(d1, m1)]
    assert len(post_mn.pairs) == 1
    assert len(inf.pairs) == 1


def test_shared_model_joint_likelihood_is_order_invariant(tmp_path):
    # shared pl across two distinct responses: truth Pstat == 0 and order-invariant
    m_ab = pl()
    m_ab.params[r'$\alpha$'].frozen_at(0.0)
    m_ba = pl()
    m_ba.params[r'$\alpha$'].frozen_at(0.0)
    d_a = _make_toy_data([20.0, 20.0, 20.0, 20.0], name='a', scale=2.0)
    d_b = _make_toy_data([90.0, 90.0, 90.0, 90.0], name='b', scale=9.0)

    fit_ab = MaxLikeFit([(d_a, m_ab), (d_b, m_ab)])
    fit_ba = MaxLikeFit([(d_b, m_ba), (d_a, m_ba)])

    ll_ab = fit_ab.calc_pointwise_loglike([0.0])
    ll_ba = fit_ba.calc_pointwise_loglike([0.0])
    assert fit_ab.calc_stat([0.0]) == pytest.approx(0.0, abs=1e-12)
    assert fit_ba.calc_stat([0.0]) == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(ll_ab[:4], ll_ba[4:], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(ll_ab[4:], ll_ba[:4], rtol=0.0, atol=1e-12)

    fit_dir = tmp_path / 'joint_fit'
    fit_dir.mkdir()
    boot = fit_ab.iminuit(savepath=str(fit_dir))
    assert boot.par_truth[0] == pytest.approx(0.0, abs=1e-5)

    # shared eatssync across two epochs (1 s and 20 s): order-invariant and matches linked pair
    e_ref = eatssync()
    e_ref.params[r'log$R_{inj,0}$'].val = 48.0
    bins_e = np.array([1.5, 2.5, 3.5, 4.5])
    c1 = np.maximum(e_ref.phtspec(bins_e, np.full(4, 1.0)) * 100.0, 1.0)
    c20 = np.maximum(e_ref.phtspec(bins_e, np.full(4, 20.0)) * 100.0, 1.0)
    d_1 = _make_toy_data(c1, name='t1', time=1.0)
    d_20 = _make_toy_data(c20, name='t20', time=20.0)

    e_shared_1 = eatssync()
    e_shared_2 = eatssync()
    e_sep_1, e_sep_2 = eatssync(), eatssync()
    for em in (e_shared_1, e_shared_2, e_sep_1, e_sep_2):
        for k, par in em.params.items():
            par.frozen = k != r'log$R_{inj,0}$'
    e_sep_1.params[r'log$R_{inj,0}$'].link(e_sep_2.params[r'log$R_{inj,0}$'])

    f_1_20 = MaxLikeFit([(d_1, e_shared_1), (d_20, e_shared_1)])
    f_20_1 = MaxLikeFit([(d_20, e_shared_2), (d_1, e_shared_2)])
    f_sep = MaxLikeFit([(d_1, e_sep_1), (d_20, e_sep_2)])

    pw_1_20 = f_1_20.calc_pointwise_loglike([48.0])
    pw_20_1 = f_20_1.calc_pointwise_loglike([48.0])
    pw_sep = f_sep.calc_pointwise_loglike([48.0])
    np.testing.assert_allclose(pw_1_20, pw_sep, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pw_1_20[:4], pw_20_1[4:], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pw_1_20[4:], pw_20_1[:4], rtol=1e-12, atol=1e-12)
    assert f_1_20.calc_stat([48.0]) == pytest.approx(f_20_1.calc_stat([48.0]), rel=1e-12)


def test_failed_sampler_switch_clears_stale_posterior_sample(tmp_path, monkeypatch):
    d_a = _make_toy_data([20.0, 20.0, 20.0, 20.0], name='a', scale=2.0)
    m_sw = pl()
    m_sw.params[r'$\alpha$'].frozen_at(0.0)
    inf_sw = BayesInfer([(d_a, m_sw)])
    _ = inf_sw.emcee(
        nstep=4, discard=1, resume=False, savepath=str(tmp_path / 'sw_mc'), random_seed=1
    )

    monkeypatch.setitem(
        sys.modules,
        'pymultinest',
        SimpleNamespace(run=lambda **kwargs: None, Analyzer=None),
    )
    bad_path = tmp_path / 'file_not_dir'
    bad_path.write_text('block')
    with pytest.raises(OSError):
        inf_sw.multinest(nlive=10, resume=False, savepath=str(bad_path / 'sub'))
    with pytest.raises(AttributeError, match='posterior_sample is not available'):
        Posterior(inf_sw)


def test_posterior_subclass_attrs_and_late_snapshot_rollback(monkeypatch):
    class TaggedPosterior(Posterior):
        def __init__(self, infer_obj, tag):
            self.tag = tag
            super().__init__(infer_obj)

    d_a = _make_toy_data([20.0, 20.0, 20.0, 20.0], name='a', scale=2.0)
    m_sub = pl()
    m_sub.params[r'$\alpha$'].frozen_at(0.0)
    inf_ok = BayesInfer([(d_a, m_sub)])
    inf_ok.posterior_sample = np.array([[0.1], [0.2], [0.3]])
    tagged = TaggedPosterior(inf_ok, 'keep-me')
    assert tagged.tag == 'keep-me'

    m_sub.params['log$A$'].val = 0.35
    prev_post = m_sub.params['log$A$'].post
    frozen_post = Post(np.array([-0.5, 0.5]))
    m_sub.params[r'$\alpha$'].post = frozen_post
    inf_fail = BayesInfer([(d_a, m_sub)])
    inf_fail.posterior_sample = np.array([[0.4], [0.5], [0.6]])

    def boom():
        raise RuntimeError('snapshot boom')

    monkeypatch.setattr(tagged, '_capture_snapshot', boom)
    with pytest.raises(RuntimeError, match='snapshot boom'):
        tagged.infer = inf_fail

    assert tagged.tag == 'keep-me'
    assert tagged.par_mean[0] == pytest.approx(0.2)
    assert float(m_sub.params['log$A$'].val) == pytest.approx(0.35)
    assert m_sub.params['log$A$'].post is prev_post
    assert m_sub.params[r'$\alpha$'].post is frozen_post


def test_snapshot_helper_name_shadowing_on_source_infer():
    """Verify Infer attributes sharing private helper names cannot shadow snapshot cloning."""

    def make_bayes(name):
        model = pl()
        model.params[r'$\alpha$'].frozen_at(0.0)
        infer = BayesInfer([(_make_toy_data([100.0, 100.0, 100.0, 100.0], name=name), model)])
        infer.posterior_sample = np.array([[0.0], [0.1], [-0.1]])

        return infer

    def make_maxlike(name):
        model = pl()
        model.params[r'$\alpha$'].frozen_at(0.0)
        infer = MaxLikeFit([(_make_toy_data([100.0, 100.0, 100.0, 100.0], name=name), model)])
        infer.bootstrap_sample = np.array([[0.0], [0.1], [-0.1]])

        return infer

    # non-callable shadowing on Posterior and Bootstrap
    bayes_none = make_bayes('sh_none')
    bayes_none._clone_infer_snapshot = None
    bayes_none._preserve_external_attr = None
    bayes_none._share_data_arrays = None
    bayes_none._ANALYZER_LOCKS = None
    bayes_none._ANALYZER_LOCKS_GUARD = None
    post_none = Posterior(bayes_none)
    assert post_none._eval_infer is not bayes_none

    boot_none_infer = make_maxlike('boot_none')
    boot_none_infer._clone_infer_snapshot = None
    boot_none = Bootstrap(boot_none_infer)
    assert boot_none._eval_infer is not boot_none_infer

    # callable shadowing must not silently bypass snapshot isolation
    bayes_call = make_bayes('sh_call')
    bayes_call._clone_infer_snapshot = lambda obj: obj
    post_call = Posterior(bayes_call)
    assert post_call._eval_infer is not bayes_call

    # mutating live source infer must not leak into isolated analyzer snapshot
    bayes_call.at_par([1.5])
    assert float(post_call._eval_infer.par['2'].val) != pytest.approx(1.5)

    # rebind with shadowed attribute must succeed and stay isolated
    bayes_rebind = make_bayes('sh_rebind')
    bayes_rebind._clone_infer_snapshot = None
    post_call.infer = bayes_rebind
    assert post_call._eval_infer is not bayes_rebind

    # legacy backfill with shadowed attribute in pickled state must stay isolated
    legacy_state = dict(post_none.__dict__)
    legacy_state.pop('_eval_infer', None)
    legacy_state.pop('_stat_snapshot', None)
    restored = Posterior.__new__(Posterior)
    restored.__setstate__(legacy_state)
    assert restored._eval_infer is not bayes_none
