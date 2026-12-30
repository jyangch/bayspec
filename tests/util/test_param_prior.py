import json
import pickle

import numpy as np
import pytest

from bayspec.util.param import Cfg, Par
from bayspec.util.post import Post
from bayspec.util.prior import Prior, all_priors, logunif, norm, unif
from bayspec.util.tools import json_dump


@pytest.mark.parametrize('method', ['link', 'unlink'])
def test_par_link_and_unlink_reject_non_par_with_type_error(method):
    par = Par(1.0, unif(0.0, 2.0))

    with pytest.raises(TypeError, match='other should be Par, got float'):
        getattr(par, method)(1.0)
    assert par.mates == set()


def test_par_link_rejects_itself_and_links_by_identity():
    par, mate = Par(1.0, unif(0.0, 2.0)), Par(1.0, unif(0.0, 2.0))
    with pytest.raises(ValueError, match='cannot link itself'):
        par.link(par)

    par.link(mate)
    par.val = 1.5
    assert mate.val == 1.5 and par.mates == {mate}


def test_par_value_applies_scale_then_unit():
    assert Par(2.0).value == 2.0
    assert Par(2.0, unit=3.0).value == 6.0
    assert Par(0.5, scale='log').value == 10**0.5
    assert Par(0.5, scale='log', unit=3.0).value == 10**0.5 * 3.0

    with pytest.raises(ValueError, match="invalid parameter scale 'ln'"):
        _ = Par(1.0, scale='ln').value


def test_cfg_ignores_prior_post_and_frozen_arguments():
    cfg = Cfg(0.3, prior=unif(0.0, 1.0), frozen=False, comment='redshift')

    assert cfg.prior is None and cfg.post is None and cfg.frozen
    assert cfg.val == 0.3 and cfg.comment == 'redshift'
    with pytest.raises(ValueError, match='cannot be unfrozen'):
        cfg.frozen = False


def test_prior_expr_is_a_class_tag_and_info_is_unchanged():
    assert Prior.expr == 'stat'
    for name, cls in all_priors.items():
        assert cls.expr == name

    prior = unif(1.0, 3.0)
    assert 'expr' not in vars(prior)
    assert prior.info == 'unif(1.0, 3.0)' and prior.args == (1.0, 3.0)
    assert prior.interval(1.0) == (1.0, 3.0)
    assert norm(0.0, 2.0).info == 'norm(0.0, 2.0)' and norm(0.0, 2.0).std == 2.0
    assert logunif(1.0, 10.0).info == 'logunif(1.0, 10.0, 0, 1)'

    restored = pickle.loads(pickle.dumps(prior))
    assert restored.info == prior.info and np.isclose(restored.mean, 2.0)


@pytest.mark.parametrize('bounds', [(1, 0), (0, 0), (0, np.inf), (np.nan, 1)])
def test_unif_rejects_empty_or_unbounded_support(bounds):

    with pytest.raises(ValueError, match='min < max'):
        unif(*bounds)


def test_logunif_rejects_non_positive_lower_bound():

    with pytest.raises(ValueError, match='positive'):
        logunif(0, 1)


def test_post_init_validates_sample_and_logprob_like_its_setters():
    post = Post(np.array([1.0, 2.0, 3.0]))
    assert post.logprob is None and post.best is None

    with pytest.raises(ValueError, match='sample should be 1D, got ndim=2'):
        Post(np.ones((3, 2)))
    with pytest.raises(ValueError, match='logprob should be None or 1D, got ndim=2'):
        Post(np.ones(3), np.ones((3, 1)))


def test_cfg_rejects_a_prior_directly_and_through_a_link():
    cfg, par = Cfg(0.3), Par(0.5)
    cfg.link(par)

    with pytest.raises(ValueError, match='cannot take a prior'):
        cfg.prior = unif(0.0, 1.0)
    with pytest.raises(ValueError, match='cannot take a prior'):
        par.prior = unif(0.0, 1.0)
    assert cfg.prior is None and par.prior is None


def test_link_with_prior_to_cfg_is_rejected_without_changes():
    cfg = Cfg(0.3)
    par = Par(0.5, prior=unif(0.0, 1.0))

    with pytest.raises(ValueError, match='clear the prior first'):
        par.link(cfg)
    assert par.mates == set() and cfg.mates == set()
    assert par.val == 0.5 and cfg.val == 0.3
    assert not par.frozen and par.prior is not None


def test_unfreezing_a_group_with_cfg_is_rejected_without_changes():
    cfg, par = Cfg(0.3), Par(0.5)
    par.link(cfg)

    with pytest.raises(ValueError, match='cannot be unfrozen'):
        par.frozen = False
    assert par.frozen and cfg.frozen


@pytest.mark.parametrize('cfg_first', [True, False])
def test_linking_cfg_freezes_the_whole_group_from_either_side(cfg_first):
    cfg, par = Cfg(0.3), Par(0.5)

    if cfg_first:
        cfg.link(par)
    else:
        par.link(cfg)

    assert cfg.frozen and par.frozen


@pytest.mark.parametrize('prior', [unif(-2.0, 3.0), unif(1e-3, 1e-3 + 1e-9), norm(0.3, 1.2)])
def test_closed_form_logpdf_matches_scipy_bit_for_bit(prior):
    rng = np.random.default_rng(42)
    lo, hi = prior.stat.support() if isinstance(prior, unif) else (-50.0, 50.0)
    xs = list(rng.uniform(lo - 1.0, hi + 1.0, 200))
    if isinstance(prior, unif):
        xs += [lo, hi, np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf)]
    xs += [np.nan, np.inf, -np.inf, 0, 2, 0.5]

    for x in xs:
        closed, reference = prior.logpdf(x), prior.stat.logpdf(x)
        assert type(closed) is type(reference)
        if np.isnan(reference):
            assert np.isnan(closed)
        elif np.isinf(reference):
            assert closed == reference
        else:
            assert closed == pytest.approx(reference, rel=1e-14, abs=1e-15)


def test_closed_form_logpdf_survives_legacy_pickle_and_arrays():
    prior = unif(-2.0, 2.0)
    for key in ('_loc', '_scale', '_log_scale'):
        prior.__dict__.pop(key)

    restored = pickle.loads(pickle.dumps(prior))

    assert restored.logpdf(0.1) == restored.stat.logpdf(0.1)
    np.testing.assert_array_equal(
        restored.logpdf(np.array([0.1, 5.0])), restored.stat.logpdf(np.array([0.1, 5.0]))
    )


@pytest.mark.parametrize('scale', [0.0, -1.0, np.inf, np.nan])
def test_norm_prior_rejects_nonpositive_or_nonfinite_scale(scale):
    with pytest.raises(ValueError, match='normal prior'):
        norm(0.0, scale)


def test_post_converts_lists_and_rejects_length_mismatch_in_best():
    post = Post([1.0, 2.0, 3.0], [0.1, 0.5, 0.2])

    assert post.nsample == 3
    assert post.best == 2.0

    post.logprob = [0.1, 0.5]
    with pytest.raises(ValueError, match='does not match sample length'):
        _ = post.best


def test_json_dump_writes_a_par_with_a_posterior(tmp_path):
    par = Par(1.0, unif(0, 2), post=Post(np.linspace(0.5, 1.5, 11)))

    json_dump(par.todict(), str(tmp_path / 'par.json'))

    assert json.loads((tmp_path / 'par.json').read_text())['post']['median'] == 1.0


@pytest.mark.parametrize(('kwargs', 'name'), [({'prior': 5}, 'prior'), ({'post': [1.0]}, 'post')])
def test_par_constructor_rejects_wrong_prior_or_post_types(kwargs, name):
    with pytest.raises(ValueError, match=f'{name} should be'):
        Par(1.0, **kwargs)
