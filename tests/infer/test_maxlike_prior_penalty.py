import json
from pathlib import Path

import numpy as np
import pytest

from bayspec import Data, DataUnit, MaxLikeFit
from bayspec.model.local import cpl
from bayspec.util.prior import cauchy, norm, unif

EXAMPLES = Path(__file__).resolve().parents[2] / 'examples'


def make_fit(prior_penalty=False, alpha_prior=None):
    """cpl fit to the quickstart ME + HE spectra, optionally with a prior on alpha."""

    nai = DataUnit(
        src=str(EXAMPLES / 'data' / 'quickstart' / 'me.src'),
        bkg=str(EXAMPLES / 'data' / 'quickstart' / 'me.bkg'),
        rsp=str(EXAMPLES / 'data' / 'quickstart' / 'me.rsp'),
        notc=[8, 900],
        stat='pgstat',
        rebn={'min_sigma': 2, 'max_bin': 10},
    )
    bgo = DataUnit(
        src=str(EXAMPLES / 'data' / 'quickstart' / 'he.src'),
        bkg=str(EXAMPLES / 'data' / 'quickstart' / 'he.bkg'),
        rsp=str(EXAMPLES / 'data' / 'quickstart' / 'he.rsp'),
        notc=[300, 38000],
        stat='pgstat',
        rebn={'min_sigma': 2, 'max_bin': 10},
    )
    model = cpl()
    if alpha_prior is not None:
        model.par[1].prior = alpha_prior

    return MaxLikeFit([(Data([('nai', nai), ('bgo', bgo)]), model)], prior_penalty=prior_penalty)


def run(fit, method, tmp_path):
    """Run lmfit or iminuit and return the saved best-fit values and errors."""

    tmp_path.mkdir(parents=True, exist_ok=True)
    getattr(fit, method)(savepath=str(tmp_path))
    with open(tmp_path / '1-maxlike_res.json') as f:
        res = json.load(f)

    return np.array(res['values']), np.array(res['errors'])


def test_default_is_maximum_likelihood():
    fit = make_fit()
    theta = fit.free_pvalues

    assert fit.prior_penalty is False
    assert fit.inference_type == 'Maximum Likelihood Estimation'
    assert fit.iminuit_cost(*theta) == pytest.approx(fit.calc_stat(theta))


def test_switching_on_changes_the_inference_type():
    fit = make_fit()
    fit.prior_penalty = True

    assert fit.inference_type == 'Maximum A Posteriori Estimation'


def test_prior_penalty_rejects_non_bool():
    fit = make_fit()

    with pytest.raises(ValueError):
        fit.prior_penalty = 'yes'  # pyright: ignore[reportAttributeAccessIssue]


def test_cost_adds_minus_two_log_prior():
    fit = make_fit(prior_penalty=True, alpha_prior=norm(-1.4, 0.05))
    theta = [-1.45, 2.3, 0.0]
    log_prior = sum(
        par.prior.logpdf(value) for par, value in zip(fit.free_par.values(), theta, strict=True)
    )

    assert fit.calc_prior_penalty(theta) == pytest.approx(-2 * log_prior)
    assert fit.iminuit_cost(*theta) == pytest.approx(fit.calc_stat(theta) - 2 * log_prior)


def test_uniform_priors_shift_the_cost_by_a_constant():
    fit = make_fit(prior_penalty=True)
    theta1, theta2 = [-1.5, 2.3, 0.0], [-1.0, 2.6, -0.5]

    cost_diff = fit.iminuit_cost(*theta1) - fit.iminuit_cost(*theta2)
    stat_diff = fit.calc_stat(theta1) - fit.calc_stat(theta2)

    assert cost_diff == pytest.approx(stat_diff)


def test_outside_a_prior_support_costs_1e100():
    fit = make_fit(prior_penalty=True)

    assert fit.iminuit_cost(-2.5, 2.3, 0.0) == 1e100


def test_iminuit_map_moves_alpha_toward_the_prior(tmp_path):
    # maximum likelihood alpha and its error
    values_ml, errors_ml = run(make_fit(), 'iminuit', tmp_path / 'ml')
    alpha_ml, sigma_ml = values_ml[0], errors_ml[0]

    # a normal prior 3 sigma away with the same width: for a Gaussian likelihood the maximum a posteriori
    # alpha is the precision-weighted mean, halfway between the two
    prior_mean = alpha_ml + 3 * sigma_ml
    fit = make_fit(prior_penalty=True, alpha_prior=norm(prior_mean, sigma_ml))
    values_map, errors_map = run(fit, 'iminuit', tmp_path / 'map')

    assert values_map[0] == pytest.approx(alpha_ml + 1.5 * sigma_ml, abs=0.3 * sigma_ml)
    assert errors_map[0] == pytest.approx(sigma_ml / np.sqrt(2), rel=0.3)


def test_bootstrap_stat_table_is_evaluated_at_the_map_fit(tmp_path):
    # with an informative prior the highest-likelihood bootstrap draw is not the fitted point
    fit = make_fit(prior_penalty=True, alpha_prior=norm(-1.51, 0.01))
    boot = fit.iminuit(savepath=str(tmp_path))
    table_total = sum(boot.stat_info.data_dict['Value'][:-1])

    assert boot.par_best != pytest.approx(boot.par_truth)
    assert table_total == pytest.approx(fit.calc_stat(boot.par_truth), rel=1e-9)
    assert table_total == pytest.approx(-2 * boot.max_loglike, rel=1e-9)


def test_iminuit_without_penalty_ignores_the_normal_prior(tmp_path):
    values_ml, errors_ml = run(make_fit(), 'iminuit', tmp_path / 'ml')
    alpha_ml, sigma_ml = values_ml[0], errors_ml[0]

    # same prior as above but switched off: only the fit range changes, the best fit stays
    fit = make_fit(alpha_prior=norm(alpha_ml + 0.5 * sigma_ml, sigma_ml))
    values, _ = run(fit, 'iminuit', tmp_path / 'off')

    assert values[0] == pytest.approx(alpha_ml, abs=0.05 * sigma_ml)


def test_lmfit_matches_iminuit_with_a_normal_prior(tmp_path):
    values_ml, errors_ml = run(make_fit(), 'iminuit', tmp_path / 'ml')
    prior_mean = values_ml[0] + 3 * errors_ml[0]
    alpha_prior = norm(prior_mean, errors_ml[0])

    # both from the default start (alpha = -1)
    values_iminuit, _ = run(make_fit(True, alpha_prior), 'iminuit', tmp_path / 'iminuit')
    values_lmfit, _ = run(make_fit(True, alpha_prior), 'lmfit', tmp_path / 'lmfit')

    assert values_lmfit == pytest.approx(values_iminuit, abs=0.05 * errors_ml.max())


def test_lmfit_rejects_other_non_uniform_priors():
    fit = make_fit(prior_penalty=True, alpha_prior=cauchy(-1.4, 0.1))

    with pytest.raises(ValueError, match='cauchy'):
        fit.lmfit()


def test_ranges_without_penalty_are_the_free_pranges():
    fit = make_fit(alpha_prior=norm(-1.4, 0.05))

    assert fit._get_fit_ranges() == list(fit.free_pranges)
    assert fit._get_fit_ranges()[0] == pytest.approx(norm(-1.4, 0.05).interval(0.95))


def test_ranges_with_penalty_are_the_prior_supports():
    fit = make_fit(prior_penalty=True, alpha_prior=norm(-1.4, 0.05))
    ranges = fit._get_fit_ranges()

    assert ranges[0] == (-np.inf, np.inf)
    assert ranges[1:] == list(fit.free_pranges)[1:]


def test_start_values_inside_the_ranges_are_unchanged(recwarn):
    fit = make_fit()

    assert fit._clip_start_values(fit._get_fit_ranges()) == list(fit.free_pvalues)
    assert len(recwarn) == 0


def test_start_value_outside_a_range_is_moved_inside_with_a_warning():
    fit = make_fit(alpha_prior=unif(-1.9, -1.5))

    with pytest.warns(UserWarning, match='moved inside'):
        start = fit._clip_start_values(fit._get_fit_ranges())

    assert start[0] == pytest.approx(-1.5 - 1e-3 * 0.4)
    assert start[1:] == list(fit.free_pvalues)[1:]


def test_lmfit_from_a_start_outside_the_range_converges(tmp_path):
    # start alpha (-0.3) outside unif(-1.2, -0.8) while keeping the best fit (~-1.0) inside
    values_ml, errors_ml = run(make_fit(), 'iminuit', tmp_path / 'ml')
    fit = make_fit(alpha_prior=unif(-1.2, -0.8))
    fit.free_par[1].val = -0.3

    with pytest.warns(UserWarning, match='moved inside'):
        values, _ = run(fit, 'lmfit', tmp_path / 'lmfit')

    assert values == pytest.approx(values_ml, abs=0.05 * errors_ml.max())


def test_map_is_not_cut_at_the_prior_95_percent_edge(tmp_path):
    values_ml, errors_ml = run(make_fit(), 'iminuit', tmp_path / 'ml')
    alpha_ml, sigma_ml = values_ml[0], errors_ml[0]

    # a prior 6 sigma away: the maximum a posteriori alpha lies 3 sigma from the prior mean, beyond the
    # 1.96 sigma edge that bounded the fit before
    fit = make_fit(prior_penalty=True, alpha_prior=norm(alpha_ml + 6 * sigma_ml, sigma_ml))
    values_map, _ = run(fit, 'iminuit', tmp_path / 'map')

    assert values_map[0] == pytest.approx(alpha_ml + 3 * sigma_ml, abs=0.3 * sigma_ml)


def test_lmfit_joint_models_keep_duplicate_parameter_labels_distinct():
    from bayspec.data.response import Response
    from bayspec.data.spectrum import Source
    from bayspec.model.local import pl

    bins = np.column_stack((np.arange(1.0, 5.0), np.arange(2.0, 6.0)))
    pairs = []
    for name, amp in (('d1', 1.0), ('d2', 10.0)):
        counts = np.full(4, amp * 100.0)
        unit = DataUnit(
            src=Source(counts, np.sqrt(counts), 10.0),
            rsp=Response(bins, bins, np.eye(4) * 10.0),
            stat='pstat',
        )
        mo = pl()
        mo.params[r'$\alpha$'].frozen_at(0.0)
        pairs.append((Data([(name, unit)]), mo))

    fit = MaxLikeFit(pairs)
    assert fit.clean_free_plabels == ['logA', 'logA']
    boot = fit.lmfit()
    np.testing.assert_allclose(boot.par_truth, [0.0, 1.0], atol=1e-4)

    # also verify distinct normal priors on identically named parameters stay independent
    pairs[0][1].params['log$A$'].prior = norm(-1.0, 0.05)
    pairs[1][1].params['log$A$'].prior = norm(2.0, 0.05)
    fit_map = MaxLikeFit(pairs, prior_penalty=True)
    boot_map = fit_map.lmfit()
    assert boot_map.par_truth[0] < 0.0
    assert boot_map.par_truth[1] > 1.0
