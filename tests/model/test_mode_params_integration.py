"""Mode-switching parameter identity, link closure, and analyzer snapshot tests."""

import os

import numpy as np
import pytest

from _test_support import example_path
from bayspec import BayesInfer, Bootstrap, Data, DataUnit, MaxLikeFit, Posterior, unif
from bayspec.model.local import cpl, eatssync, uzsync

QUICKSTART_DIR = example_path('quickstart')


def test_mode_switching_preserves_pars_links_and_infer():
    """Verify switching time_dependent / norm_mode keeps Par identity, links, and Infer sync."""

    ex_root = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'examples')
    du_me = DataUnit(
        src=os.path.join(ex_root, 'data', 'quickstart', 'me.src'),
        bkg=os.path.join(ex_root, 'data', 'quickstart', 'me.bkg'),
        rsp=os.path.join(ex_root, 'data', 'quickstart', 'me.rsp'),
        notc=[10, 35],
        stat='pgstat',
        time=1.0,
    )
    du_he = DataUnit(
        src=os.path.join(ex_root, 'data', 'quickstart', 'he.src'),
        bkg=os.path.join(ex_root, 'data', 'quickstart', 'he.bkg'),
        rsp=os.path.join(ex_root, 'data', 'quickstart', 'he.rsp'),
        notc=[30, 250],
        stat='pgstat',
        time=2.0,
    )

    # 1. cross-model link survives mode switch without KeyError in existing or new MaxLikeFit
    m_uz = uzsync()
    m_eats = eatssync()
    p_uz_before = m_uz.params[r'$p$']
    p_eats_before = m_eats.params[r'$p$']
    p_uz_before.val = 3.4
    p_uz_before.link(p_eats_before)
    assert p_eats_before.val == pytest.approx(3.4)

    fit_joint = MaxLikeFit([(Data([('me', du_me)]), m_uz), (Data([('he', du_he)]), m_eats)])
    m_eats.config['norm_mode'].val = 'Q0_cm'
    assert m_eats.params[r'$p$'] is p_eats_before
    assert m_uz.params[r'$p$'] is p_uz_before
    # both existing fitter and freshly constructed fitter resolve all_params cleanly
    n_model_rows = sum(r['Class'] == 'model' for r in fit_joint.all_params)
    assert n_model_rows == len(m_uz.params) + len(m_eats.params)
    assert r'log$Q_0$' in fit_joint.free_plabels
    fit_fresh = MaxLikeFit([(Data([('me', du_me)]), m_uz), (Data([('he', du_he)]), m_eats)])
    assert sum(r['Class'] == 'model' for r in fit_fresh.all_params) == len(m_uz.params) + len(
        m_eats.params
    )

    # retired linked mate (e.g. linked logR_inj,0 before switching one model to Q0_cm) never raises
    m_e1 = eatssync()
    m_e2 = eatssync()
    m_e1.params[r'log$R_{inj,0}$'].link(m_e2.params[r'log$R_{inj,0}$'])
    m_e1.config['norm_mode'].val = 'Q0_cm'
    fit_retired = MaxLikeFit([(Data([('me', du_me)]), m_e1), (Data([('he', du_he)]), m_e2)])
    assert sum(r['Class'] == 'model' for r in fit_retired.all_params) == len(m_e1.params) + len(
        m_e2.params
    )

    # 2. existing single-model MaxLikeFit syncs free_par and rejects stale arity after mode switch
    m_s = uzsync()
    for key, par in m_s.params.items():
        par.frozen = key != r'$p$'
    fit_s = MaxLikeFit([(Data([('me', du_me)]), m_s)])
    assert fit_s.free_nparams == 1
    c1 = fit_s.iminuit_cost(2.4)
    c2 = fit_s.iminuit_cost(4.4)
    assert c1 != c2

    m_s.config['time_dependent'].val = False
    assert fit_s.free_nparams == 2
    with pytest.raises(ValueError, match='Expected 2 free parameter values'):
        fit_s.iminuit_cost(2.4)
    c3 = fit_s.iminuit_cost(2.4, 1.0)
    c4 = fit_s.iminuit_cost(4.4, 1.0)
    assert c3 != c4
    assert m_s.params[r'$p$'].val == pytest.approx(4.4)

    # 3. eatssync norm_mode switch keeps 1 free param synced to live Par
    m_es = eatssync()
    for key, par in m_es.params.items():
        par.frozen = key != r'$p$'
    fit_es = MaxLikeFit([(Data([('me', du_me)]), m_es)])
    m_es.config['norm_mode'].val = 'Q0_cm'
    assert m_es.params[r'$p$'].frozen is False
    # new log$Q_0$ Par starts unfrozen, so free_nparams updates from 1 to 2
    assert fit_es.free_nparams == 2
    ce1 = fit_es.iminuit_cost(2.4, 50.0)
    ce2 = fit_es.iminuit_cost(4.4, 50.0)
    assert ce1 != ce2


def test_analyzer_snapshots_isolated_after_mode_switch_and_refit():
    """Verify completed Posterior and Bootstrap snapshots never mutate on config edits or refits."""

    ex_root = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'examples')
    du_me = DataUnit(
        src=os.path.join(ex_root, 'data', 'quickstart', 'me.src'),
        bkg=os.path.join(ex_root, 'data', 'quickstart', 'me.bkg'),
        rsp=os.path.join(ex_root, 'data', 'quickstart', 'me.rsp'),
        notc=[30, 200],
        stat='pgstat',
        time=2.0,
    )
    data = Data([('me', du_me)])

    # Posterior snapshot on eatssync survives norm_mode switch and subsequent refit
    mo = eatssync()
    for key, par in mo.params.items():
        par.frozen = key != r'log$R_{inj,0}$'
    infer1 = BayesInfer([(data, mo)])
    infer1.sampler_type = 'nested'
    infer1.posterior_sample = np.array([[47.9], [48.0], [48.1]])
    post1 = Posterior(infer1)
    assert post1.free_plabels == [r'log$R_{inj,0}$']
    assert post1.par_mean == pytest.approx([48.0], rel=1e-12, abs=0.0)

    mo.config['norm_mode'].val = 'Q0_cm'
    assert post1.free_plabels == [r'log$R_{inj,0}$']
    assert post1.par_mean == pytest.approx([48.0], rel=1e-12, abs=0.0)
    assert post1.free_par_info.data_list_dict[0]['Parameter'] == r'log$R_{inj,0}$'

    infer2 = BayesInfer([(data, mo)])
    infer2.sampler_type = 'nested'
    infer2.posterior_sample = np.array([[50.9], [51.0], [51.1]])
    post2 = Posterior(infer2)
    assert post2.par_mean == pytest.approx([51.0], rel=1e-12, abs=0.0)
    assert post1.par_mean == pytest.approx([48.0], rel=1e-12, abs=0.0)

    # Bootstrap snapshot on both eatssync and standard cpl stays isolated across mode switch
    for model_type, cfg_key, new_mode, old_key, new_key, init_v, next_v in [
        (eatssync, 'norm_mode', 'Q0_cm', r'log$R_{inj,0}$', r'log$Q_0$', 48.0, 51.0),
        (cpl, 'vfv_peak', False, r'log$E_p$', r'log$E_c$', 2.0, 3.0),
    ]:
        m = model_type()
        for key, par in m.params.items():
            par.frozen = key != old_key
        fit1 = MaxLikeFit([(data, m)])
        fit1.bootstrap_sample = np.array([[init_v - 0.1], [init_v], [init_v + 0.1]])
        boot1 = Bootstrap(fit1)

        m.config[cfg_key].val = new_mode
        assert boot1.free_plabels == [old_key]
        assert boot1.par_mean == pytest.approx([init_v], rel=1e-12, abs=0.0)

        for key, par in m.params.items():
            par.frozen = key != new_key
        fit2 = MaxLikeFit([(data, m)])
        fit2.bootstrap_sample = np.array([[next_v - 0.1], [next_v], [next_v + 0.1]])
        boot2 = Bootstrap(fit2)
        assert boot2.par_mean == pytest.approx([next_v], rel=1e-12, abs=0.0)
        assert boot1.par_mean == pytest.approx([init_v], rel=1e-12, abs=0.0)


def test_indirect_link_closure_and_par_replacement():
    """Verify transitive Par links through retired Par keep exact DoF and Par replacement sticks."""

    ex_root = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'examples')
    du_me = DataUnit(
        src=os.path.join(ex_root, 'data', 'quickstart', 'me.src'),
        bkg=os.path.join(ex_root, 'data', 'quickstart', 'me.bkg'),
        rsp=os.path.join(ex_root, 'data', 'quickstart', 'me.rsp'),
        notc=[30, 200],
        stat='pgstat',
        time=1.0,
    )
    du_me3 = DataUnit(
        src=os.path.join(ex_root, 'data', 'quickstart', 'me.src'),
        bkg=os.path.join(ex_root, 'data', 'quickstart', 'me.bkg'),
        rsp=os.path.join(ex_root, 'data', 'quickstart', 'me.rsp'),
        notc=[30, 200],
        stat='pgstat',
        time=3.0,
    )
    du_he = DataUnit(
        src=os.path.join(ex_root, 'data', 'quickstart', 'he.src'),
        bkg=os.path.join(ex_root, 'data', 'quickstart', 'he.bkg'),
        rsp=os.path.join(ex_root, 'data', 'quickstart', 'he.rsp'),
        notc=[30, 200],
        stat='pgstat',
        time=4.0,
    )

    middle, left, right = eatssync(), uzsync(), uzsync()
    key = r'log$R_{inj,0}$'
    for mo in (middle, left, right):
        for label, par in mo.params.items():
            par.frozen = label != key
    left.params[key].link(middle.params[key])
    right.params[key].link(middle.params[key])

    fit = MaxLikeFit(
        [
            (Data([('me1', du_me)]), middle),
            (Data([('me3', du_me3)]), left),
            (Data([('he4', du_he)]), right),
        ]
    )
    assert fit.free_nparams == 1

    # retiring middle's logR_inj,0 leaves left and right coupled via middle -> 2 DoF total
    middle.config['norm_mode'].val = 'Q0_cm'
    assert fit.free_nparams == 2
    assert fit.free_plabels == [r'log$Q_0$', key]
    with pytest.raises(ValueError, match='Expected 2 free parameter values'):
        fit.iminuit_cost(50.0, 44.0, 48.0)

    c1 = fit.iminuit_cost(50.0, 44.0)
    assert left.params[key].val == pytest.approx(44.0)
    assert right.params[key].val == pytest.approx(44.0)
    c2 = fit.iminuit_cost(50.0, 53.0)
    assert left.params[key].val == pytest.approx(53.0)
    assert right.params[key].val == pytest.approx(53.0)
    assert c1 != c2

    # in-place Par edits (val/prior/frozen) survive mode switches on both eatssync and uzsync
    for mo, cfg_key, new_mode in [
        (eatssync(), 'norm_mode', 'Q0_s'),
        (uzsync(), 'time_dependent', False),
    ]:
        p_par = mo.params[r'$p$']
        p_par.val = 4.25
        p_par.prior = unif(4.0, 4.5)
        p_par.frozen = True
        mo.config[cfg_key].val = new_mode
        assert mo.params[r'$p$'] is p_par
        assert mo.params[r'$p$'].value == pytest.approx(4.25)
        assert mo.params[r'$p$'].frozen is True


def test_analyzer_readonly_par_info_stat_info_and_save_isolation(tmp_path):
    """Verify reading par_info, notable_par_info, stat_info, or saving old analyzers is read-only."""

    import json

    ex_root = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'examples')
    du_me = DataUnit(
        src=os.path.join(ex_root, 'data', 'quickstart', 'me.src'),
        bkg=os.path.join(ex_root, 'data', 'quickstart', 'me.bkg'),
        rsp=os.path.join(ex_root, 'data', 'quickstart', 'me.rsp'),
        notc=[30, 200],
        stat='pgstat',
        time=2.0,
    )
    data = Data([('me', du_me)])

    for kind in ('post', 'boot'):
        mo = eatssync()
        for key, par in mo.params.items():
            par.frozen = key != r'log$R_{inj,0}$'

        if kind == 'post':
            inf1 = BayesInfer([(data, mo)])
            inf1.sampler_type = 'nested'
            inf1.posterior_sample = np.array([[47.9], [48.0], [48.1]])
            old = Posterior(inf1)
        else:
            inf1 = MaxLikeFit([(data, mo)])
            inf1.bootstrap_sample = np.array([[48.0], [48.1], [47.9]])
            old = Bootstrap(inf1)

        dir_before = tmp_path / f'{kind}_before'
        old.save(dir_before)
        stat_before = old.stat_info.data_list_dict
        ll_before = old.max_loglike
        aic_before = old.aic

        # reconfigure the shared model and construct a new analyzer
        mo.config['norm_mode'].val = 'Q0_cm'
        for key, par in mo.params.items():
            par.frozen = key != r'log$Q_0$'

        if kind == 'post':
            inf2 = BayesInfer([(data, mo)])
            inf2.sampler_type = 'nested'
            inf2.posterior_sample = np.array([[50.9], [51.0], [51.1]])
            new = Posterior(inf2)
        else:
            inf2 = MaxLikeFit([(data, mo)])
            inf2.bootstrap_sample = np.array([[51.0], [51.1], [50.9]])
            new = Bootstrap(inf2)

        q0_before = float(mo.params[r'log$Q_0$'].val)
        flux_before = float(mo.func(100.0, 2.0))

        # trigger every read-only inspection & export path on the historical analyzer
        _ = old.par_info
        _ = old.notable_par_info
        _ = old.cfg_info
        _ = old.free_par_info
        stat_after = old.stat_info.data_list_dict
        dir_after = tmp_path / f'{kind}_after'
        old.save(dir_after)

        # live model and new analyzer must be completely untouched
        assert float(mo.params[r'log$Q_0$'].val) == pytest.approx(q0_before, rel=0.0, abs=0.0)
        assert float(mo.func(100.0, 2.0)) == pytest.approx(flux_before, rel=0.0, abs=0.0)
        assert new.par_mean == pytest.approx([51.0], rel=1e-12, abs=0.0)

        # historical analyzer metadata, stats, IC, and exported JSON must stay identical
        assert old.free_plabels == [r'log$R_{inj,0}$']
        assert old.par_mean == pytest.approx([48.0], rel=1e-12, abs=0.0)
        assert stat_after == stat_before
        assert old.max_loglike == pytest.approx(ll_before, rel=0.0, abs=0.0)
        assert old.aic == pytest.approx(aic_before, rel=0.0, abs=0.0)
        for suffix in ('free_par', 'stat', 'IC', 'ic_criteria'):
            p0 = dir_before / f'{old.save_prefix}_{suffix}.json'
            p1 = dir_after / f'{old.save_prefix}_{suffix}.json'
            assert json.loads(p0.read_text()) == json.loads(p1.read_text())


def test_synchrotron_models_preserve_direct_param_slot_replacements():
    import copy
    import pickle

    from bayspec import Par, unif

    for mo, cfg_key, alt_val in (
        (eatssync(), 'norm_mode', 'Q0_s'),
        (uzsync(), 'time_dependent', False),
    ):
        rep = Par(4.2, unif(4.0, 4.5), frozen=True)
        mo.params['$p$'] = rep
        mo.config[cfg_key].val = alt_val
        assert mo.params['$p$'] is rep
        assert float(mo.params['$p$'].val) == 4.2
        assert mo.params['$p$'].frozen is True

    # pickle and deepcopy round trips keep a replaced slot across a later mode switch
    for mo, cfg_key, alt_val in (
        (eatssync(), 'norm_mode', 'Q0_s'),
        (uzsync(), 'time_dependent', False),
    ):
        rep = Par(4.2, unif(4.0, 4.5), frozen=True)
        mo.params['$p$'] = rep
        for mo_rt in (pickle.loads(pickle.dumps(mo)), copy.deepcopy(mo)):
            assert float(mo_rt.params['$p$'].val) == 4.2
            mo_rt.config[cfg_key].val = alt_val
            assert float(mo_rt.params['$p$'].val) == 4.2
            assert mo_rt.params['$p$'].frozen is True
            assert mo_rt.params['$p$'] is not rep


def test_shared_slot_replacement_survives_mode_chain_and_invalid_mode():
    """A replaced shared slot follows every switch, also past a rejected mode."""

    from bayspec import Par

    model = eatssync()
    rep = Par(4.2, unif(4.0, 4.5), frozen=True)
    model.params['$p$'] = rep
    for mode in ('Q0_cm', 'bogus', 'Q0_s', 'rate'):
        model.config['norm_mode'].val = mode
        if mode == 'bogus':
            with pytest.raises(ValueError, match='invalid value for norm_mode config'):
                _ = model.params
            continue
        assert model.params['$p$'] is rep
        assert model.params['$t_0$'] is model._mode_params['rate']['$t_0$']

    q0_cm = model._mode_params['Q0_cm']['log$Q_0$']
    q0_s = model._mode_params['Q0_s']['log$Q_0$']
    assert q0_cm is not q0_s


def test_shared_slot_replacement_survives_cleared_cache():
    """Mode switching never depends on the ``params`` cache attributes."""

    from bayspec import Par
    from bayspec.util.tools import clear_memoized_property

    for model, key, alt_mode in (
        (eatssync(), 'norm_mode', 'Q0_s'),
        (uzsync(), 'time_dependent', False),
    ):
        rep = Par(4.2, unif(4.0, 4.5), frozen=True)
        model.params['$p$'] = rep
        clear_memoized_property(model)
        model.config[key].val = alt_mode
        assert model.params['$p$'] is rep
        assert float(model.params['$p$'].val) == 4.2
