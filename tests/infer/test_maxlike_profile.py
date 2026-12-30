import json
from pathlib import Path

import numpy as np
import pytest

from bayspec import Data, DataUnit, MaxLikeFit
from bayspec.model.local import cpl
from bayspec.util.prior import unif

EXAMPLES = Path(__file__).resolve().parents[2] / 'examples'


def make_fit(prior_penalty=False):
    """cpl fit to the quickstart ME + HE spectra."""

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

    return MaxLikeFit([(Data([('nai', nai), ('bgo', bgo)]), cpl())], prior_penalty=prior_penalty)


@pytest.fixture(scope='module')
def best_fit(tmp_path_factory):
    """Maximum likelihood values, errors and minimum cost of the quickstart cpl fit."""

    savepath = tmp_path_factory.mktemp('best')
    fit = make_fit()
    fit.iminuit(savepath=str(savepath))
    with open(savepath / '1-maxlike_res.json') as f:
        res = json.load(f)
    values = np.array(res['values'])

    return values, np.array(res['errors']), fit.calc_stat(values)


def test_profile_minimum_is_the_best_fit(best_fit):
    values, errors, stat_best = best_fit
    alpha_grid = values[0] + errors[0] * np.linspace(-0.5, 0.5, 11)

    cost = make_fit().profile(r'$\alpha$', alpha_grid)

    assert np.argmin(cost) == 5
    assert cost.min() == pytest.approx(stat_best, abs=1e-3)


def test_profile_rises_by_one_at_one_sigma(best_fit):
    values, errors, stat_best = best_fit
    alpha_grid = values[0] + errors[0] * np.array([0.0, 1.0, -1.0])

    cost = make_fit().profile(r'$\alpha$', alpha_grid)

    assert cost[1:] - stat_best == pytest.approx([1.0, 1.0], abs=0.2)


def test_scan_direction_does_not_change_a_well_behaved_profile(best_fit):
    values, errors, _ = best_fit
    alpha_grid = values[0] + errors[0] * np.linspace(-2, 2, 9)

    forward = make_fit().profile(r'$\alpha$', alpha_grid)
    backward = make_fit().profile(r'$\alpha$', alpha_grid[::-1])[::-1]

    assert forward == pytest.approx(backward, abs=1e-3)


def test_profiled_parameter_is_not_bounded_by_its_range():
    # log Ep prior is unif(0, 4); without the penalty a value above it is allowed
    cost = make_fit().profile('log$E_p$', [2.3, 4.5])

    assert np.all(np.isfinite(cost))
    assert cost[1] < 1e100


def test_with_prior_penalty_outside_the_prior_costs_1e100():
    fit = make_fit(prior_penalty=True)
    cost = fit.profile('log$E_p$', [2.3, 4.5])

    assert cost[0] < 1e100
    assert cost[1] == 1e100


def test_widened_prior_allows_the_scan_with_penalty():
    fit = make_fit(prior_penalty=True)
    fit.free_par[2].prior = unif(0.0, 6.0)

    cost = fit.profile('log$E_p$', [2.3, 4.5])

    assert np.all(cost < 1e100)


def test_parameters_are_restored_after_the_scan(best_fit):
    values, errors, _ = best_fit
    fit = make_fit()
    fit.at_par(values)

    fit.profile(r'$\alpha$', values[0] + errors[0] * np.linspace(-2, 2, 5))

    assert list(fit.free_pvalues) == pytest.approx(list(values))


def test_unknown_label_raises():
    with pytest.raises(ValueError, match='not a free parameter'):
        make_fit().profile('log$E_c$', [1.0])


def test_fit_creates_missing_savepath(tmp_path):
    savepath = tmp_path / 'new' / 'fit'

    make_fit().lmfit(savepath=str(savepath))

    assert (savepath / '1-bootstrap_sample.txt').exists()
    assert set(json.loads((savepath / '1-maxlike_res.json').read_text())) == {
        'values',
        'errors',
        'covar',
    }
