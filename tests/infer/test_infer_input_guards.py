"""Input validation and contract guards for bayspec.infer."""

from pathlib import Path

import numpy as np
import pytest

from bayspec import Data, DataUnit
from bayspec.data.response import Response
from bayspec.data.spectrum import Source
from bayspec.infer.analyzer import Posterior
from bayspec.infer.bayes import BayesInfer
from bayspec.infer.infer import Infer
from bayspec.infer.maxlike import MaxLikeFit
from bayspec.model.local import pl


def make_unit(counts=(100.0, 104.0, 96.0, 100.0)):

    counts = np.asarray(counts, dtype=float)
    nchan = len(counts)
    bins = np.column_stack((np.arange(1.0, nchan + 1.0), np.arange(2.0, nchan + 2.0)))
    rsp = Response(bins, bins, np.eye(nchan) * 10.0)

    return DataUnit(Source(counts, np.sqrt(counts), 10.0), rsp=rsp, stat='pstat')


def make_pairs(n_pairs=1):

    return [(Data([(f'u{i}', make_unit())]), pl()) for i in range(n_pairs)]


def test_empty_infer_displays_and_tabulates():
    infer = Infer()

    assert 'Parameters' in str(infer)
    assert 'Parameters' in str(BayesInfer())
    assert infer.all_stat['Value'] == ['0.000/0']


def test_all_stat_total_matches_the_weighted_statistic():
    infer = BayesInfer(make_pairs(2))

    assert infer.all_stat['Value'][-1] == f'{infer.stat:.3f}/{infer.dof:d}'


def test_runs_without_free_parameters_fail_before_sampling():
    pairs = make_pairs()
    for par in pairs[0][1].params.values():
        par.frozen = True

    with pytest.raises(ValueError, match='no free parameters'):
        BayesInfer(pairs)._begin_sampler_run('nested')
    with pytest.raises(ValueError, match='no free parameters'):
        MaxLikeFit(pairs).iminuit()


@pytest.mark.parametrize('cube', [[0.5], [0.5, 0.5, 0.5], [[0.5, 0.5]]])
def test_prior_transform_rejects_a_cube_of_the_wrong_shape(cube):
    with pytest.raises(ValueError, match='Expected a cube of 2'):
        BayesInfer(make_pairs()).prior_transform(cube)


def test_prior_transform_returns_floats_for_integer_cubes():
    theta = BayesInfer(make_pairs()).prior_transform([0, 1])

    assert theta.dtype == float
    assert theta[1] > theta[0]


def test_posterior_rejects_rebinding_to_a_maxlike_fit():
    infer = BayesInfer(make_pairs())
    infer.posterior_sample = np.array([[0.0, 0.0], [0.1, 0.1]])
    post = Posterior(infer)

    with pytest.raises(TypeError, match='expected an instance of BayesInfer'):
        post.infer = MaxLikeFit(make_pairs())


def test_save_accepts_path_like_savepath(tmp_path):
    BayesInfer(make_pairs()).save(Path(tmp_path) / 'out')

    assert (tmp_path / 'out' / 'infer_par.json').exists()


def test_profile_takes_indexed_labels_when_plain_labels_repeat():
    fit = MaxLikeFit(make_pairs(2))
    indexed = fit.free_indexed_plabels

    with pytest.raises(ValueError, match='names several free parameters'):
        fit.profile(fit.free_plabels[0], [0.0])
    cost = fit.profile(indexed[2], [fit.free_pvalues[2]])

    assert cost.shape == (1,)
