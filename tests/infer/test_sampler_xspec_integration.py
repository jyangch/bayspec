"""XSPEC integration tests for worker-pool state synchronization and concurrent replay."""

import threading

import numpy as np
import pytest

from _test_support import example_path, require_xspec
from bayspec import BayesInfer, Data, DataUnit
from bayspec.infer import analyzer as analyzer_module
from bayspec.infer.samplers import _pool
from bayspec.model.local import pl

pytestmark = pytest.mark.xspec


def _make_le_unit():
    return DataUnit(
        src=example_path('advanced', 'le.src'),
        bkg=example_path('advanced', 'le.bkg'),
        rmf=example_path('advanced', 'le.rmf'),
        arf=example_path('advanced', 'le.arf'),
        stat='pgstat',
        notc=[2, 9],
        negrid=3,
    )


def test_xspec_models_serialize_and_run_in_infer_pool():
    xsp_mod = require_xspec()
    me = DataUnit(
        src=example_path('quickstart', 'me.src'),
        bkg=example_path('quickstart', 'me.bkg'),
        rsp=example_path('quickstart', 'me.rsp'),
        notc=[8, 900],
        stat='pgstat',
        grpg={'min_evt': 20},
    )

    orig_abund = xsp_mod.abund()
    orig_xsect = xsp_mod.xsect()
    orig_cosmo = xsp_mod.cosmo()
    try:
        xsp_mod.abund('wilm')
        xsp_mod.xsect('vern')
        xsp_mod.cosmo({'h0': 67.4, 'q0': 0.0, 'lambda0': 0.685})
        assert xsp_mod.cosmo()['h0'] == pytest.approx(67.4)

        xs_mo = xsp_mod.XS_TBabs() * pl()
        assert 'xsmodel' not in xsp_mod.XS_TBabs().__dict__
        inf_xs = BayesInfer([(Data([('me', me)]), xs_mo)])
        theta_xs = np.array([[0.8, -1.1, 0.1], [2.5, -1.4, -0.1]])
        serial_xs = np.array([inf_xs.calc_loglike(row) for row in theta_xs])
        with _pool.InferPool(inf_xs, n_workers=2) as pool:
            pool_xs = pool.eval_loglike_batch(theta_xs)
        np.testing.assert_allclose(pool_xs, serial_xs, rtol=1e-12)
    finally:
        xsp_mod.abund(orig_abund)
        xsp_mod.xsect(orig_xsect)
        xsp_mod.cosmo(orig_cosmo)


def test_xspec_posterior_replays_fit_time_abundance():
    xsp_mod = require_xspec()
    orig_abund = xsp_mod.abund()
    try:
        le = _make_le_unit()
        xs_abs, cont = xsp_mod.XS_phabs(), pl()
        xs_abs.params['nH'].frozen_at(5.0)
        cont.params[r'$\alpha$'].frozen_at(-1.5)
        xsp_mod.abund('angr')
        fit_xs = BayesInfer([(Data([('LE', le)]), xs_abs * cont)])
        fit_xs.sampler_type = 'nested'
        fit_xs.posterior_sample = np.array([[-2.1], [-2.0], [-1.9]])
        post_xs = analyzer_module.Posterior(fit_xs)
        ref_rate = float(post_xs.model_ctsrate[0][0])
        ref_ll = float(post_xs.calc_loglike([-2.0]))

        xsp_mod.abund('wilm')
        assert float(post_xs.model_ctsrate[0][0]) == pytest.approx(ref_rate, rel=1e-13)
        assert float(post_xs.calc_loglike([-2.0])) == pytest.approx(ref_ll, rel=1e-13)
        assert xsp_mod.abund() == 'wilm'
    finally:
        xsp_mod.abund(orig_abund)


def test_xspec_subclass_concurrent_replay_preserves_abundance():
    xsp_mod = require_xspec()

    class CustomPhabs(xsp_mod.XS_phabs):
        """User wrapper subclass inheriting native XSPEC evaluation."""

    orig_abund = xsp_mod.abund()
    try:
        a1, c1 = CustomPhabs(), pl()
        a1.params['nH'].frozen_at(5.0)
        c1.params[r'$\alpha$'].frozen_at(-1.5)
        xsp_mod.abund('angr')
        f_angr = BayesInfer([(Data([('LE', _make_le_unit())]), a1 * c1)])
        f_angr.sampler_type = 'nested'
        f_angr.posterior_sample = np.array([[-2.1], [-2.0], [-1.9]])
        p_angr = analyzer_module.Posterior(f_angr)
        ll_angr = float(p_angr.calc_loglike([-2.0]))

        a2, c2 = CustomPhabs(), pl()
        a2.params['nH'].frozen_at(5.0)
        c2.params[r'$\alpha$'].frozen_at(-1.5)
        xsp_mod.abund('wilm')
        f_wilm = BayesInfer([(Data([('LE', _make_le_unit())]), a2 * c2)])
        f_wilm.sampler_type = 'nested'
        f_wilm.posterior_sample = np.array([[-2.1], [-2.0], [-1.9]])
        p_wilm = analyzer_module.Posterior(f_wilm)
        ll_wilm = float(p_wilm.calc_loglike([-2.0]))
        assert ll_angr != pytest.approx(ll_wilm, rel=1e-4)

        xsp_mod.abund('aspl')
        assert float(p_angr.calc_loglike([-2.0])) == pytest.approx(ll_angr, rel=1e-13)

        bar = threading.Barrier(2)
        res = [None, None]

        def eval_xs(i, post_obj):
            bar.wait()
            res[i] = float(post_obj.calc_loglike([-2.0]))

        t1 = threading.Thread(target=eval_xs, args=(0, p_angr))
        t2 = threading.Thread(target=eval_xs, args=(1, p_wilm))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert res == pytest.approx([ll_angr, ll_wilm], rel=1e-13)
        assert xsp_mod.abund() == 'aspl'
    finally:
        xsp_mod.abund(orig_abund)
