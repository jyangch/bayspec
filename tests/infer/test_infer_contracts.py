"""Contract tests for Infer, Pair, and MaxLikeFit state management."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from bayspec import Data, DataUnit
from bayspec.data.response import Response
from bayspec.data.spectrum import Source
from bayspec.infer.analyzer import Bootstrap, Posterior, SampleAnalyzer
from bayspec.infer.bayes import BayesInfer
from bayspec.infer.infer import Infer
from bayspec.infer.maxlike import MaxLikeFit
from bayspec.infer.pair import Pair
from bayspec.model.local import pl
from bayspec.util.prior import unif


def make_unit(counts=(100.0, 104.0, 96.0, 100.0)):

    counts = np.asarray(counts, dtype=float)
    nchan = len(counts)
    bins = np.column_stack((np.arange(1.0, nchan + 1.0), np.arange(2.0, nchan + 2.0)))
    rsp = Response(bins, bins, np.eye(nchan) * 10.0)

    return DataUnit(Source(counts, np.sqrt(counts), 10.0), rsp=rsp, stat='pstat')


def make_model():

    model = pl()
    model.params[r'$\alpha$'].frozen_at(0.0)
    model.params['log$A$'].val = 0.2

    return model


def make_pairs():

    return [(Data([('toy', make_unit())]), make_model())]


def make_fit(prior_penalty=False):

    return MaxLikeFit(make_pairs(), prior_penalty=prior_penalty)


def shifted_loglike(infer, theta):
    """Pointwise callback peaking at ``log A = -2`` with ``ln L = 0``."""

    return np.full(infer.npoint, -100.0 * (float(theta[0]) + 2.0) ** 2 / infer.npoint)


def test_calc_stat_and_residual_follow_loglike_func():
    fit = make_fit()
    fit.loglike_func = shifted_loglike

    for theta in ([-2.0], [-1.5], [0.3]):
        stat = fit.calc_stat(theta)
        assert stat == pytest.approx(-2.0 * fit.calc_loglike(theta), rel=1e-14)
        residual = fit.calc_pseudo_residual(theta)
        assert np.sum(residual**2) == pytest.approx(stat, rel=1e-12)


def test_calc_pseudo_residual_rejects_positive_pointwise_loglike():
    fit = make_fit()
    fit.loglike_func = lambda infer, theta: np.full(infer.npoint, 0.5)

    with pytest.raises(ValueError, match='iminuit'):
        fit.calc_pseudo_residual([0.0])


def test_calc_prior_penalty_follows_logprior_func():
    fit = make_fit(prior_penalty=True)
    fit.logprior_func = lambda infer, theta: -3.0 * float(theta[0]) ** 2

    assert fit.calc_prior_penalty([2.0]) == pytest.approx(24.0)


def test_lmfit_prior_penalty_rejects_logprior_func():
    fit = make_fit(prior_penalty=True)
    fit.logprior_func = lambda infer, theta: 0.0

    with pytest.raises(ValueError, match='logprior_func'):
        fit.lmfit()


def test_prior_penalty_requires_priors_on_free_parameters():
    fit = make_fit(prior_penalty=True)
    fit.free_par[1].prior = None

    with pytest.raises(ValueError, match='missing prior'):
        fit._get_fit_ranges()

    fit.logprior_func = lambda infer, theta: 0.0
    assert fit._get_fit_ranges() == [(-np.inf, np.inf)]


def test_profile_restores_parameters_when_migrad_fails(monkeypatch):
    fit = make_fit()
    label = fit.free_plabels[0]
    fit.at_par([0.7])

    class FailingMinuit:
        def __init__(self):
            self.values = {}

        def migrad(self, ncall=None):
            fit.at_par([5.0])
            raise RuntimeError('migrad failed')

    monkeypatch.setattr(fit, '_make_minuit', lambda *args, **kwargs: FailingMinuit())

    with pytest.raises(RuntimeError, match='migrad failed'):
        fit.profile(label, [0.0])
    assert fit.free_par[1].val == 0.7


def test_pairs_setter_rejects_bad_entries_and_keeps_old_pairs():
    fit = Infer(make_pairs())
    old_pairs, old_data = list(fit.pairs), fit.Data

    with pytest.raises(TypeError, match='tuples'):
        fit.pairs = [fit.pairs[0], 'not a pair']
    with pytest.raises(ValueError, match='p1 is Data type'):
        fit.pairs = [(old_data[0], old_data[0])]

    assert fit.pairs == old_pairs
    assert fit.Data == old_data


def test_pairs_setter_none_clears_extracted_views():
    fit = Infer(make_pairs())

    fit.pairs = None

    assert fit.pairs == []
    assert fit.Data == [] and fit.Model == [] and fit.Pair == []
    assert fit.free_nparams == 0


def test_pair_setters_keep_old_binding_on_invalid_value():
    data, model = Data([('toy', make_unit())]), make_model()
    pair = Pair(data, model)

    with pytest.raises(ValueError, match='Data type'):
        pair.data = 'not data'
    with pytest.raises(ValueError, match='Model type'):
        pair.model = 'not a model'

    assert pair.data is data and pair.model is model


def test_data_setter_rejects_bare_units():
    with pytest.raises(ValueError, match='pairs'):
        Data([make_unit()])


def test_free_values_follow_parameter_changes():
    fit = Infer(make_pairs())

    fit.at_par([0.9])
    assert fit.free_pvalues == [0.9]
    assert fit.free_params[0]['Value'] == 0.9

    fit.free_par[1].val = -0.4
    assert fit.free_pvalues == [-0.4]
    assert fit.free_params[0]['Value'] == -0.4


def test_at_par_assigns_in_free_parameter_order():
    model = pl()
    model.params[r'$\alpha$'].prior = unif(-3.0, 1.0)
    fit = Infer([(Data([('toy', make_unit())]), model)])

    fit.at_par([-1.25, 0.5])

    assert [par.val for par in fit.free_par.values()] == [-1.25, 0.5]


def test_aicc_is_nan_when_correction_is_undefined():
    calc_aicc = SampleAnalyzer.aicc.fget
    assert calc_aicc is not None

    for npoint in (2, 1):
        stub = SimpleNamespace(aic=4.0, free_nparams=1, npoint=npoint)
        assert np.isnan(calc_aicc(stub))

    stub = SimpleNamespace(aic=4.0, free_nparams=1, npoint=3)
    assert calc_aicc(stub) == pytest.approx(8.0)


def test_repr_html_closes_every_details_block():
    fit = make_fit()
    fit.bootstrap_sample = np.array([[0.2], [0.1], [0.3]])

    html = Bootstrap(fit)._repr_html_()

    assert html.count('<details') == html.count('</details>')


def test_bayes_infer_still_uses_shared_prior_validation():
    infer = BayesInfer(make_pairs())
    infer.free_par[1].prior = None

    with pytest.raises(ValueError, match='missing prior'):
        infer._validate_free_priors()


def test_mates_are_sorted_numerically():
    model = pl()
    model.params[r'$\alpha$'].prior = unif(-3.0, 1.0)
    infer = Infer([(Data([('a', make_unit())]), model), (Data([('b', make_unit())]), pl())])
    infer.link(['1', '3'])

    rows = {row['par#']: row for row in infer.all_params}

    assert rows['1']['Mates'] == ['3']
    assert rows['3']['Mates'] == ['1']
    assert all(row['Mates'] == sorted(row['Mates'], key=int) for row in rows.values())


def test_stat_names_agree_between_data_unit_and_pair():
    assert set(DataUnit._ALLOWED_STATS) == set(Pair._ALLOWED_STATS)


def test_waic_and_loo_reject_unknown_scale():
    infer = BayesInfer(make_pairs())
    infer.posterior_sample = np.array([[0.2], [0.1], [0.3]])
    post = Posterior(infer)

    for method in (post.waic, post.loo):
        with pytest.raises(ValueError, match='scale should be one of'):
            method(scale='natural')


def test_best_ci_picks_highest_ranked_draw_inside_every_interval():
    stub = SimpleNamespace(
        _ranking_sample=np.array([5.0, 9.0, 1.0, 7.0]),
        param_sample=np.array([[0.0, 0.0], [10.0, 0.0], [0.1, 0.1], [0.2, -0.1]]),
        par_interval=lambda q: [(-1.0, 1.0), (-1.0, 1.0)],
        _posts=[SimpleNamespace(best_ci=None), SimpleNamespace(best_ci=None)],
    )

    SampleAnalyzer._allot_best_ci(stub)

    assert [post.best_ci for post in stub._posts] == [0.2, -0.1]


@pytest.mark.parametrize('method', ['emcee', 'multinest'])
def test_disk_only_samplers_reject_missing_savepath(method):
    infer = BayesInfer(make_pairs())

    with pytest.raises(ValueError, match='needs a savepath directory'):
        getattr(infer, method)(savepath=None)


def test_all_stat_shows_unit_weights_and_marks_a_weighted_total():

    light, heavy = make_unit(), make_unit(counts=(90.0, 110.0, 95.0, 105.0))
    heavy.weight = 2.0
    fit = Infer([(Data([('light', light), ('heavy', heavy)]), make_model())])
    table = fit.all_stat

    assert table['Weight'] == [1.0, 2.0, 'weighted']
    assert fit.stat == pytest.approx(table['Value'][0] + 2.0 * table['Value'][1])


def test_all_stat_omits_weight_column_for_unit_weights():

    fit = Infer(make_pairs())

    assert 'Weight' not in fit.all_stat
    assert list(fit.all_stat) == ['Data', 'Model', 'Statistic', 'Value', 'Bins']


def test_custom_stat_snapshot_omits_weight_column():

    fit = make_fit()
    fit.loglike_func = lambda infer, theta: np.full(
        infer.npoint, -0.5 * (float(theta[0]) - 0.5) ** 2
    )
    boot = fit.iminuit()

    assert 'Weight' not in boot.stat_info.data_dict
    assert list(boot.stat_info.data_dict) == ['Data', 'Model', 'Statistic', 'Value', 'Bins']


def test_zero_weight_unit_with_impossible_counts_does_not_poison_totals():

    counts = np.array([5.0, 5.0, 5.0, 5.0])
    bins = np.column_stack((np.arange(1.0, 5.0), np.arange(2.0, 6.0)))
    dead = DataUnit(
        Source(counts, np.sqrt(counts), 10.0),
        rsp=Response(bins, bins, np.diag([10.0, 10.0, 10.0, 0.0])),
        stat='pstat',
        weight=0,
    )
    alone = Infer(make_pairs())
    both = Infer([(Data([('toy', make_unit()), ('dead', dead)]), make_model())])
    theta = alone.free_pvalues

    assert both.calc_loglike(theta) == pytest.approx(alone.calc_loglike(theta))
    assert both.stat == pytest.approx(alone.stat)
    assert np.all(np.isfinite(both.pointwise_loglike))
    assert np.all(np.isfinite(both.pseudo_residual))


def test_maxlike_methods_put_verbose_before_savepath_and_reject_old_positional_order():
    lm_sig = inspect.signature(MaxLikeFit.lmfit)
    assert list(lm_sig.parameters)[1:] == ['verbose', 'savepath']
    assert lm_sig.parameters['verbose'].default is False
    assert lm_sig.parameters['savepath'].default is None

    im_sig = inspect.signature(MaxLikeFit.iminuit)
    assert list(im_sig.parameters)[1:] == ['ncall', 'verbose', 'savepath']
    assert im_sig.parameters['ncall'].default == 10000
    assert im_sig.parameters['verbose'].default is False
    assert im_sig.parameters['savepath'].default is None

    fit = make_fit()
    with pytest.raises(ValueError, match='verbose'):
        fit.lmfit('./out')
    with pytest.raises(ValueError, match='ncall'):
        fit.iminuit('./out')
    with pytest.raises(ValueError, match='verbose'):
        fit.iminuit(1000, './out')


def test_maxlike_verbose_controls_result_display(monkeypatch, capsys):
    displayed = []
    monkeypatch.setattr(
        MaxLikeFit, '_display_results', staticmethod(lambda *objs: displayed.extend(objs))
    )

    fit = make_fit()
    fit.lmfit()
    fit.iminuit()
    assert displayed == []
    assert capsys.readouterr().out == ''

    fit.lmfit(verbose=True)
    assert len(displayed) == 1
    fit.iminuit(verbose=True)
    assert len(displayed) == 2

    # non-convergent iminuit also respects verbose
    class InvalidMinuit:
        valid = False
        fmin = 'invalid'

        def migrad(self, ncall=None):
            pass

    displayed.clear()
    monkeypatch.setattr(fit, '_make_minuit', lambda *args, **kwargs: InvalidMinuit())
    with pytest.raises(RuntimeError, match='Migrad did not converge'):
        fit.iminuit()
    assert displayed == []

    with pytest.raises(RuntimeError, match='Migrad did not converge'):
        fit.iminuit(verbose=True)
    assert len(displayed) == 1
