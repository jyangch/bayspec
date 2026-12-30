from collections import OrderedDict

import matplotlib.pyplot as plt
import numpy as np
import pytest

from _test_support import example_path
from bayspec import Data, DataUnit, MaxLikeFit
from bayspec.data.response import Response
from bayspec.data.spectrum import Source
from bayspec.infer.pair import Pair
from bayspec.model.local import eatssync, hleband, hlecpl, pl, tbabs, uzsync
from bayspec.model.model import Additive, Multiplicative
from bayspec.model.physics import KEV_TO_ERG
from bayspec.util.param import Par
from bayspec.util.plot import Plot
from bayspec.util.post import Post
from bayspec.util.prior import unif
from bayspec.util.tools import build_time_quadrature, parse_ntgrid, parse_time

QUICKSTART_DIR = example_path('quickstart')


def _make_unit(
    counts, time=None, negrid=5, ntgrid=5, scale=10.0, stat='pstat', exposure=10.0, notc=None
):
    counts = np.asarray(counts, dtype=float)
    n = len(counts)
    bins = np.column_stack((np.arange(1.0, n + 1.0), np.arange(2.0, n + 2.0)))
    rsp = Response(bins, bins, np.eye(n) * scale)
    src = Source(counts, np.sqrt(np.maximum(counts, 1.0)), exposure)
    return DataUnit(src, rsp=rsp, stat=stat, notc=notc, time=time, negrid=negrid, ntgrid=ntgrid)


class PolyTimeAdd(Additive):
    """Exact polynomial in time: f(E, t) = c0 + c1*t + c2*t^2 + c3*t^3."""

    def __init__(self):
        self.expr = 'polyadd'
        self.config = OrderedDict()
        self.params = OrderedDict([('A', Par(1.0, unif(0.0, 10.0)))])

    def func(self, E, T=None, O=None):  # noqa: E741
        E_arr = np.asarray(E, dtype=float)
        T_arr = np.asarray(T, dtype=float)
        amp = self.params['A'].value
        return amp * (1.0 + 2.0 * T_arr + 3.0 * T_arr**2 + 4.0 * T_arr**3) * np.ones_like(E_arr)


class LinearTimeMul(Multiplicative):
    """Exact linear factor in time: g(E, t) = 1 + 0.5*t."""

    def __init__(self):
        self.expr = 'linmul'
        self.config = OrderedDict()
        self.params = OrderedDict()

    def func(self, E, T=None, O=None):  # noqa: E741
        E_arr = np.asarray(E, dtype=float)
        T_arr = np.asarray(T, dtype=float)
        return (1.0 + 0.5 * T_arr) * np.ones_like(E_arr)


def test_parse_time_and_build_time_quadrature_validation():
    assert parse_time(None) is None
    assert parse_time(2) == 2
    assert parse_time(1.5) == 1.5
    assert parse_time(np.float64(3.25)) == 3.25
    assert parse_time((0, 2)) == (0.0, 2.0)
    assert parse_time([-1.0, 3.5]) == (-1.0, 3.5)
    assert parse_time(np.array([1.0, 4.0])) == (1.0, 4.0)

    for bad in (
        True,
        False,
        np.nan,
        np.inf,
        '1.0',
        (1.0, 1.0),
        (2.0, 1.0),
        (1.0,),
        (1.0, 2.0, 3.0),
        (0.0, np.inf),
        (False, 1.0),
        np.zeros((2, 2)),
    ):
        with pytest.raises(ValueError):
            parse_time(bad)

    for bad_nt in (0, -3, 2.5, True, False, '5'):
        with pytest.raises(ValueError):
            parse_ntgrid(bad_nt)

    tn_none, tw_none = build_time_quadrature(None)
    assert len(tn_none) == 1 and tn_none[0] is None
    np.testing.assert_allclose(tw_none, [1.0])

    tn_sc, tw_sc = build_time_quadrature(2.5, ntgrid=7)
    np.testing.assert_allclose(tn_sc, [2.5])
    np.testing.assert_allclose(tw_sc, [1.0])

    tn, tw = build_time_quadrature((0.0, 4.0), ntgrid=5)
    assert len(tn) == 5
    assert np.all((tn > 0.0) & (tn < 4.0))
    assert np.sum(tw) == pytest.approx(1.0, rel=1e-14)
    # 5-point GL integrates degree <= 9 polynomials exactly
    exact = (4.0**10 / 10.0) / 4.0
    assert float(np.dot(tn**9, tw)) == pytest.approx(exact, rel=1e-13)


def test_dataunit_and_data_grids_and_live_invalidation(tmp_path):
    u = _make_unit([100.0, 100.0, 100.0, 100.0], time=1.0)
    assert u.negrid == 5
    assert u.ntgrid == 5
    assert not hasattr(u, 'tarr')
    assert not hasattr(u, 'rsp_chbin_tarr')
    assert u.egrid.shape == (4 * 5,)
    assert u.tgrid.shape == (4 * 5,)

    data = Data([('u', u)])
    assert not hasattr(data, 'tarr')
    assert not hasattr(data, 'rsp_chbin_tarr')
    assert data.negrid == [5]
    assert data.ntgrid == [5]
    assert data.times == [1.0]

    # mutating unit.time / negrid / ntgrid invalidates Data caches immediately
    u.time = (0.0, 2.0)
    assert data.times == [(0.0, 2.0)]
    assert u.egrid.shape == (4 * 5 * 5,)
    assert data.egrid.shape == (4 * 5 * 5,)
    assert data.tgrid.shape == (4 * 5 * 5,)

    u.ntgrid = 7
    u.negrid = 9
    assert data.ntgrid == [7]
    assert data.negrid == [9]
    assert data.egrid.shape == (4 * 7 * 9,)
    assert data.tgrid.shape == (4 * 7 * 9,)

    # Info tables and JSON export handle interval tuples cleanly
    assert '(0.0, 2.0)' in str(u.info)
    assert '(0.0, 2.0)' in str(data.info)
    u.save(str(tmp_path / 'u_save'))
    data.save(str(tmp_path / 'd_save'))

    with pytest.raises(ValueError):
        u.negrid = 1
    with pytest.raises(ValueError):
        u.negrid = True
    with pytest.raises(ValueError):
        u.ntgrid = 0


def test_analytic_exactness_for_polynomial_and_composite_models():
    t1, t2 = 1.0, 3.0
    # exact average of f(t) = 1 + 2t + 3t^2 + 4t^3 on [1, 3]
    avg_add = ((t2 + t2**2 + t2**3 + t2**4) - (t1 + t1**2 + t1**3 + t1**4)) / (t2 - t1)

    # exact average of (1 + 0.5t)*(1 + 2t + 3t^2 + 4t^3) = 1 + 2.5t + 4t^2 + 5.5t^3 + 2t^4
    def antideriv_prod(t):
        return t + 1.25 * t**2 + (4.0 / 3.0) * t**3 + 1.375 * t**4 + 0.4 * t**5

    avg_comp = (antideriv_prod(t2) - antideriv_prod(t1)) / (t2 - t1)
    avg_mul = 1.0 + 0.25 * (t1 + t2)
    assert avg_comp != pytest.approx(avg_mul * avg_add, rel=1e-3)

    add_mo = PolyTimeAdd()
    comp_mo = LinearTimeMul() * PolyTimeAdd()

    u = _make_unit([100.0, 100.0, 100.0, 100.0], time=(t1, t2), scale=10.0, notc=[[1.0, 5.0]])
    data = Data([('u', u)])

    # additive model: response scale=10, bin width=1 -> ctsrate = 10 * avg_add
    cts_rsp, _ = add_mo.convolve_response(u.rsp_ins, time=(t1, t2))
    cts_u, _ = add_mo.convolve_dataunit(u)
    cts_d, _ = add_mo.convolve_data(data)
    pair_add = Pair(data, add_mo)
    for arr in (cts_rsp, cts_u, cts_d[0], pair_add.conv_ctsrate[0], pair_add.conv_ctsrate_f64[0]):
        np.testing.assert_allclose(arr, 10.0 * avg_add, rtol=1e-13)

    np.testing.assert_allclose(pair_add.phtspec_at_rsp[0], avg_add, rtol=1e-13)
    np.testing.assert_allclose(add_mo.phtspec_at_rsp[0], avg_add, rtol=1e-13)

    # photon and energy flux over [1, 5] keV
    assert add_mo.phtflux(1.0, 5.0, 200, time=(t1, t2)) == pytest.approx(4.0 * avg_add, rel=1e-12)
    expected_erg = KEV_TO_ERG * 0.5 * (25.0 - 1.0) * avg_add
    assert add_mo.ergflux(1.0, 5.0, 400, time=(t1, t2)) == pytest.approx(expected_erg, rel=1e-4)

    # composite model averages product M1*M2, NOT avg(M1)*avg(M2)
    pair_comp = Pair(data, comp_mo)
    np.testing.assert_allclose(pair_comp.conv_ctsrate[0], 10.0 * avg_comp, rtol=1e-13)
    np.testing.assert_allclose(pair_comp.phtspec_at_rsp[0], avg_comp, rtol=1e-13)
    assert comp_mo.phtflux(1.0, 5.0, 200, time=(t1, t2)) == pytest.approx(4.0 * avg_comp, rel=1e-12)
    assert len(pair_comp.conv_rate_to_flux) == 1
    assert np.isfinite(pair_comp.conv_rate_to_flux[0])


def test_single_batched_func_call_for_uniform_and_heterogeneous_data():
    u_scalar = _make_unit([100.0, 100.0, 100.0], time=2.0, negrid=5, ntgrid=5, scale=4.0)
    u_int1 = _make_unit(
        [100.0, 100.0, 100.0, 100.0], time=(1.0, 3.0), negrid=5, ntgrid=5, scale=7.0
    )
    u_int2 = _make_unit([100.0, 100.0], time=(2.0, 5.0), negrid=9, ntgrid=7, scale=3.0)

    class SpyPoly(PolyTimeAdd):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def func(self, E, T=None, O=None):  # noqa: E741
            self.calls += 1
            return super().func(E, T, O)

    # uniform interval Data: 1 func call
    u_a = _make_unit([100.0, 100.0, 100.0], time=(1.0, 2.0), negrid=5, ntgrid=5, scale=2.0)
    u_b = _make_unit([100.0, 100.0, 100.0, 100.0], time=(3.0, 6.0), negrid=5, ntgrid=5, scale=5.0)
    mo_uni = SpyPoly()
    pair_uni = Pair(Data([('a', u_a), ('b', u_b)]), mo_uni)
    cts_uni = pair_uni.conv_ctsrate
    assert mo_uni.calls == 1
    np.testing.assert_allclose(cts_uni[0], mo_uni.convolve_dataunit(u_a)[0], rtol=1e-14)
    np.testing.assert_allclose(cts_uni[1], mo_uni.convolve_dataunit(u_b)[0], rtol=1e-14)

    # heterogeneous Data (scalar + interval + different negrid/ntgrid): STILL 1 func call
    mo_het = SpyPoly()
    pair_het = Pair(Data([('s', u_scalar), ('i1', u_int1), ('i2', u_int2)]), mo_het)
    cts_het = pair_het.conv_ctsrate
    assert mo_het.calls == 1
    for i, unit in enumerate((u_scalar, u_int1, u_int2)):
        np.testing.assert_allclose(cts_het[i], mo_het.convolve_dataunit(unit)[0], rtol=1e-14)

    # *_at_rsp evaluates once per unit (preserving unit isolation for models like hlecpl)
    mo_het.calls = 0
    specs = pair_het.phtspec_at_rsp
    assert mo_het.calls == 3
    assert [len(s) for s in specs] == [3, 4, 2]


def test_sync_and_hle_open_boundary_and_quadrature_convergence():
    # open GL nodes avoid t = t0 = 0.0 singularity on eatssync & uzsync
    eats = eatssync()
    uz = uzsync()
    uz.config['time_dependent'].val = True

    u_zero = _make_unit([100.0, 100.0, 100.0, 100.0], time=(0.0, 1.0), ntgrid=5)
    for mo in (eats, uz):
        cts, _ = mo.convolve_dataunit(u_zero)
        assert np.all(np.isfinite(cts)) and np.all(cts > 0.0)

    # straddling t0 propagates NaN -> -inf loglike (no silent NaN-to-0 rewrite)
    eats_nan = eatssync()
    eats_nan.params[r'$t_0$'].val = 0.5
    pair_nan = Pair(Data([('z', u_zero)]), eats_nan)
    assert np.all(np.isnan(pair_nan.conv_ctsrate[0]))
    assert np.isneginf(pair_nan.loglike)

    # convergence of eatssync & hlecpl interval average against 32-point GL reference
    u_ref = _make_unit([100.0, 100.0, 100.0, 100.0], time=(1.0, 3.0), ntgrid=32)
    u_5 = _make_unit([100.0, 100.0, 100.0, 100.0], time=(1.0, 3.0), ntgrid=5)
    ref_eats, _ = eats.convolve_dataunit(u_ref)
    gl5_eats, _ = eats.convolve_dataunit(u_5)
    np.testing.assert_allclose(gl5_eats, ref_eats, rtol=1e-3)

    hle = hlecpl()
    hle.params[r'$t_0$'].val = 0.0
    hle.params[r'$t_c$'].val = 0.5
    ref_hle, _ = hle.convolve_dataunit(u_ref)
    gl5_hle, _ = hle.convolve_dataunit(u_5)
    np.testing.assert_allclose(gl5_hle, ref_hle, rtol=1e-4)


def test_shared_eatssync_order_invariance_and_uzsync_interval_fit_and_plot(tmp_path):
    # shared eatssync across two time intervals gives order-invariant pointwise likelihood
    e_true = eatssync()
    e_true.params[r'log$R_{inj,0}$'].val = 48.0
    u_s1_tpl = _make_unit([100.0] * 4, time=(1.0, 3.0), ntgrid=5)
    u_s2_tpl = _make_unit([100.0] * 4, time=(5.0, 10.0), ntgrid=5)
    cts1, _ = e_true.convolve_dataunit(u_s1_tpl)
    cts2, _ = e_true.convolve_dataunit(u_s2_tpl)

    d_s1 = Data([('s1', _make_unit(cts1 * 10.0, time=(1.0, 3.0), ntgrid=5))])
    d_s2 = Data([('s2', _make_unit(cts2 * 10.0, time=(5.0, 10.0), ntgrid=5))])

    e_fit1 = eatssync()
    e_fit2 = eatssync()
    for em in (e_fit1, e_fit2):
        for k, par in em.params.items():
            par.frozen = k != r'log$R_{inj,0}$'

    f_12 = MaxLikeFit([(d_s1, e_fit1), (d_s2, e_fit1)])
    f_21 = MaxLikeFit([(d_s2, e_fit2), (d_s1, e_fit2)])

    pw_12 = f_12.calc_pointwise_loglike([48.0])
    pw_21 = f_21.calc_pointwise_loglike([48.0])
    assert f_12.calc_stat([48.0]) == pytest.approx(0.0, abs=1e-10)
    assert f_21.calc_stat([48.0]) == pytest.approx(0.0, abs=1e-10)
    np.testing.assert_allclose(pw_12[:4], pw_21[4:], rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(pw_12[4:], pw_21[:4], rtol=0.0, atol=1e-10)

    # exact iminuit fit on time-interval uzsync + Plot.infer/pair
    uz_true = uzsync()
    uz_true.config['time_dependent'].val = True
    uz_true.params[r'log$R_{inj,0}$'].val = 48.0
    uz_cts1, _ = uz_true.convolve_dataunit(u_s1_tpl)
    uz_cts2, _ = uz_true.convolve_dataunit(u_s2_tpl)
    d_uz1 = Data([('s1', _make_unit(uz_cts1 * 10.0, time=(1.0, 3.0), ntgrid=5))])
    d_uz2 = Data([('s2', _make_unit(uz_cts2 * 10.0, time=(5.0, 10.0), ntgrid=5))])
    uz_fit = uzsync()
    uz_fit.config['time_dependent'].val = True
    for k, par in uz_fit.params.items():
        par.frozen = k != r'log$R_{inj,0}$'
    uz_fit.params[r'log$R_{inj,0}$'].val = 47.5
    f_uz = MaxLikeFit([(d_uz1, uz_fit), (d_uz2, uz_fit)])
    fit_dir = tmp_path / 'uz_interval_fit'
    fit_dir.mkdir()
    boot = f_uz.iminuit(savepath=str(fit_dir))
    assert boot.par_truth[0] == pytest.approx(48.0, abs=1e-4)

    try:
        for style in ('CC', 'CE', 'NE', 'Fv', 'vFv'):
            for rebin in (False, True):
                fig = Plot.infer(boot, style=style, ploter='matplotlib', rebin=rebin)
                assert fig.fig is not None and len(fig.fig.axes) >= 2
                plt.close(fig.fig)
        fig_p = Plot.pair(f_12.Pair[0], style='NE', ploter='matplotlib')
        assert fig_p.fig is not None and len(fig_p.fig.axes) >= 2
        plt.close(fig_p.fig)
    finally:
        plt.close('all')

    ef_best = uz_fit.best_ergflux(1.0, 5.0, 200, time=(1.0, 3.0), ntgrid=5)
    assert np.isfinite(ef_best) and ef_best > 0.0


def test_interval_posterior_flux_sampling_and_static_model_equivalence():
    fast_mo = PolyTimeAdd()
    fast_mo.params['A'].post = Post(np.array([1.0, 2.0, 3.0]), np.array([-1.0, 0.0, -1.0]))
    ef_samp = fast_mo.ergflux_sample(1.0, 5.0, 200, time=(1.0, 3.0), ntgrid=5)
    assert ef_samp['median'] == pytest.approx(
        fast_mo.median_ergflux(1.0, 5.0, 200, time=(1.0, 3.0), ntgrid=5), rel=1e-12
    )

    m_pl = pl()
    m_pl.params[r'$\alpha$'].frozen_at(0.0)
    m_pl.params['log$A$'].val = 0.0
    cts_pl_sc, _ = m_pl.convolve_dataunit(_make_unit([100.0] * 4, time=1.0))
    cts_pl_iv, _ = m_pl.convolve_dataunit(_make_unit([100.0] * 4, time=(1.0, 3.0)))
    np.testing.assert_allclose(cts_pl_iv, cts_pl_sc, rtol=1e-14)


def test_interval_domain_validation_independent_of_ntgrid():
    # t1 < t0 < first GL node must be rejected regardless of ntgrid (1, 5, 12),
    # while t1 == t0 remains valid and finite.
    eats = eatssync()
    eats.params[r'$t_0$'].val = 0.01
    uz = uzsync()
    uz.config['time_dependent'].val = True
    uz.params[r'$t_0$'].val = 0.01
    comp = tbabs() * eats

    for mo in (eats, uz, comp):
        for nt in (1, 5, 12):
            u_bad = _make_unit([100.0] * 4, time=(0.0, 1.0), ntgrid=nt)
            cts_r, spec_r = mo.convolve_response(u_bad.rsp_ins, time=(0.0, 1.0), ntgrid=nt)
            cts_u, spec_u = mo.convolve_dataunit(u_bad)
            pair = Pair(Data([('bad', u_bad)]), mo)
            assert np.all(np.isnan(cts_r)) and np.all(np.isnan(spec_r))
            assert np.all(np.isnan(cts_u)) and np.all(np.isnan(spec_u))
            assert np.all(np.isnan(pair.conv_ctsrate[0]))
            assert np.all(np.isnan(pair.phtspec_at_rsp[0]))
            assert np.isneginf(pair.loglike)
            assert np.isnan(mo.phtflux(1.0, 5.0, 20, time=(0.0, 1.0), ntgrid=nt))
            assert np.isnan(mo.ergflux(1.0, 5.0, 20, time=(0.0, 1.0), ntgrid=nt))

    # mixed invalid + valid unit: invalid unit masked to NaN, valid unit stays finite
    u_bad = _make_unit([100.0] * 4, time=(0.0, 1.0), ntgrid=5)
    u_ok = _make_unit([100.0] * 4, time=(1.0, 2.0), ntgrid=5)
    pair_mix = Pair(Data([('bad', u_bad), ('ok', u_ok)]), eats)
    cts_mix = pair_mix.conv_ctsrate
    assert np.all(np.isnan(cts_mix[0]))
    assert np.all(np.isfinite(cts_mix[1])) and np.all(cts_mix[1] > 0.0)
    assert np.isneginf(pair_mix.loglike)

    # hlecpl / hleband: t1 < tc rejected even when interior nodes > tc; t1 == tc allowed
    for cls in (hlecpl, hleband):
        mo = cls()
        mo.params[r'$t_0$'].val = 0.0
        mo.params[r'$t_c$'].val = 10.0
        u_straddle = _make_unit([100.0] * 4, time=(9.99, 12.0), ntgrid=5)
        u_edge = _make_unit([100.0] * 4, time=(10.0, 12.0), ntgrid=5)
        assert np.all(np.isnan(mo.convolve_dataunit(u_straddle)[0]))
        cts_edge, _ = mo.convolve_dataunit(u_edge)
        assert np.all(np.isfinite(cts_edge)) and np.all(cts_edge > 0.0)


def test_atomic_grid_setters_ogip_rf_preservation_and_info_persistence(tmp_path):
    # 1. invalid assignments must NOT mutate existing state or corrupt predictions
    u = _make_unit([100.0] * 4, time=(1.0, 2.0), negrid=5, ntgrid=5)
    mo = PolyTimeAdd()
    before_cts, _ = mo.convolve_dataunit(u)

    for attr, bad in (('negrid', 1), ('negrid', True), ('ntgrid', 0), ('time', (3.0, 1.0))):
        with pytest.raises(ValueError):
            setattr(u, attr, bad)
    assert u.negrid == 5 and u.ntgrid == 5 and u.time == (1.0, 2.0)
    np.testing.assert_allclose(mo.convolve_dataunit(u)[0], before_cts, rtol=0.0, atol=0.0)

    # 2. real OGIP DataUnit: releasing rf then changing negrid/ntgrid/time keeps rf bound to Infer
    u_me = DataUnit(
        src=f'{QUICKSTART_DIR}/me.src',
        bkg=f'{QUICKSTART_DIR}/me.bkg',
        rsp=f'{QUICKSTART_DIR}/me.rsp',
        notc=[8, 900],
        stat='pgstat',
        time=1.0,
    )
    rf_par = u_me.params['rf']
    rf_par.frozen = False
    data = Data([('me', u_me)])
    m_pl = pl()
    m_pl.params[r'$\alpha$'].frozen_at(-1.5)
    m_pl.params['log$A$'].frozen_at(0.0)
    fit = MaxLikeFit([(data, m_pl)])

    u_me.negrid = 7
    u_me.ntgrid = 6
    u_me.time = (1.0, 2.0)
    assert u_me.params['rf'] is rf_par
    assert rf_par.frozen is False

    base_rate = float(np.sum(fit.Pair[0].conv_ctsrate[0]))
    rf_par.val = 3.0
    scaled_rate = float(np.sum(fit.Pair[0].conv_ctsrate[0]))
    assert scaled_rate == pytest.approx(3.0 * base_rate, rel=1e-12)

    # 3. DataUnit.info & save() persist negrid/ntgrid; Data.info stays compact
    import json

    u_dir = tmp_path / 'me_unit'
    u_me.save(str(u_dir))
    saved_rows = {
        row['Property']: row['me'] for row in json.loads((u_dir / 'dataunit.json').read_text())
    }
    assert saved_rows['negrid'] == 7
    assert saved_rows['ntgrid'] == 6
    assert 'negrid' not in data.info.data_dict and 'ntgrid' not in data.info.data_dict


def test_custom_integ_override_and_hle_at_rsp_isolation():
    # 1. subclass overriding integ(egrid, tgrid, negrid, tweights) works on scalar batches,
    #    always receives tweights, and is NOT bypassed on heterogeneous batches.
    class Custom4ArgInteg(Additive):
        def __init__(self):
            self.expr = 'custom4'
            self.config = OrderedDict()
            self.params = OrderedDict()
            self.integ_calls = 0

        def func(self, E, T=None, O=None):  # noqa: E741
            return np.ones_like(np.asarray(E, dtype=float))

        def integ(self, egrid, tgrid, negrid, tweights=None):
            self.integ_calls += 1
            assert tweights is not None
            return np.full(len(egrid) // (negrid * len(tweights)), 9.0, dtype=float)

    u_s1 = _make_unit([100.0, 100.0], time=1.0, scale=1.0)
    u_s2 = _make_unit([100.0, 100.0, 100.0], time=2.0, scale=1.0)
    u_iv = _make_unit([100.0, 100.0], time=(1.0, 3.0), scale=1.0)

    m3 = Custom4ArgInteg()
    cts_u = m3.convolve_dataunit(u_s1)[0]
    cts_r = m3.convolve_response(u_s1.rsp_ins, time=1.0)[0]
    cts_d = Pair(Data([('a', u_s1), ('b', u_s2)]), m3).conv_ctsrate
    np.testing.assert_allclose(cts_u, 9.0)
    np.testing.assert_allclose(cts_r, 9.0)
    np.testing.assert_allclose(cts_d[0], 9.0)
    np.testing.assert_allclose(cts_d[1], 9.0)
    assert m3.integ_calls == 3

    m4 = Custom4ArgInteg()
    cts_het = Pair(Data([('s', u_s1), ('iv', u_iv)]), m4).conv_ctsrate
    assert m4.integ_calls == 2
    np.testing.assert_allclose(cts_het[0], 9.0)
    np.testing.assert_allclose(cts_het[1], 9.0)

    # 2. invalid HLE unit does NOT contaminate a valid HLE unit in *_at_rsp (either order)
    hle = hlecpl()
    hle.params[r'$t_0$'].val = 0.0
    hle.params[r'$t_c$'].val = 10.0
    u_valid = _make_unit([100.0] * 4, time=15.0)
    u_invalid = _make_unit([100.0] * 4, time=5.0)

    for order, valid_idx in (
        ([('v', u_valid), ('i', u_invalid)], 0),
        ([('i', u_invalid), ('v', u_valid)], 1),
    ):
        pair = Pair(Data(order), hle)
        for attr in (
            'phtspec_at_rsp',
            're_phtspec_at_rsp',
            'flxspec_at_rsp',
            're_flxspec_at_rsp',
            'ergspec_at_rsp',
            're_ergspec_at_rsp',
        ):
            vals = getattr(pair, attr)
            assert np.all(np.isfinite(vals[valid_idx]))
            assert np.all(np.isnan(vals[1 - valid_idx]))


def test_partial_invalid_interval_batch_isolates_valid_hle_unit():
    # real ME response: valid [1, 2] + out-of-domain [0.5, 1.6] with t0=0, tc=1
    base = DataUnit(
        src=f'{QUICKSTART_DIR}/me.src',
        bkg=f'{QUICKSTART_DIR}/me.bkg',
        rsp=f'{QUICKSTART_DIR}/me.rsp',
        notc=[8, 900],
        stat='pgstat',
        time=(1.0, 2.0),
        ntgrid=5,
    )
    u_ok = DataUnit(
        src=base.src_ins,
        bkg=base.bkg_ins,
        rsp=base.rsp_ins,
        notc=[8, 900],
        stat='pgstat',
        time=(1.0, 2.0),
        negrid=5,
        ntgrid=5,
    )
    u_bad_uni = DataUnit(
        src=base.src_ins,
        bkg=base.bkg_ins,
        rsp=base.rsp_ins,
        notc=[8, 900],
        stat='pgstat',
        time=(0.5, 1.6),
        negrid=5,
        ntgrid=5,
    )
    u_bad_het = DataUnit(
        src=base.src_ins,
        bkg=base.bkg_ins,
        rsp=base.rsp_ins,
        notc=[8, 900],
        stat='pgstat',
        time=(0.5, 1.6),
        negrid=7,
        ntgrid=7,
    )

    for cls in (hlecpl, hleband):
        mo = cls()
        mo.params[r'$t_0$'].val = 0.0
        mo.params[r'$t_c$'].val = 1.0

        solo = Pair(Data([('ok', u_ok)]), mo)
        solo_cts = solo.conv_ctsrate_f64[0]
        solo_pw = solo.pointwise_loglike_list[0]
        solo_ll = solo.loglike_list[0]
        assert np.all(np.isfinite(solo_cts)) and np.all(np.isfinite(solo_pw))

        for u_bad in (u_bad_uni, u_bad_het):
            for order, valid_idx in (
                ([('ok', u_ok), ('bad', u_bad)], 0),
                ([('bad', u_bad), ('ok', u_ok)], 1),
            ):
                joint = Pair(Data(order), mo)
                joint_cts = joint.conv_ctsrate_f64
                joint_pw = joint.pointwise_loglike_list
                np.testing.assert_array_equal(joint_cts[valid_idx], solo_cts)
                np.testing.assert_array_equal(joint_pw[valid_idx], solo_pw)
                assert joint.loglike_list[valid_idx] == solo_ll
                assert np.all(np.isnan(joint_cts[1 - valid_idx]))
                assert np.isneginf(joint.loglike_list[1 - valid_idx])
                assert np.isneginf(joint.loglike)


def test_custom_integ_is_skipped_for_out_of_domain_interval_units():
    # custom 4-arg integ that raises on out-of-domain nodes must NOT be called for invalid units
    class StrictCustomInteg(Additive):
        def __init__(self):
            self.expr = 'strict4'
            self.config = OrderedDict()
            self.params = OrderedDict()
            self.integ_calls = 0

        def _is_in_domain(self, t1, t2):
            return t1 >= 1.0

        def func(self, E, T=None, O=None):  # noqa: E741
            return np.ones_like(np.asarray(E, dtype=float))

        def integ(self, egrid, tgrid, negrid, tweights=None):
            self.integ_calls += 1
            if np.any(np.asarray(tgrid, dtype=float) < 1.0):
                raise ValueError('out-of-domain time reached custom integ')
            nt = 1 if tweights is None else len(tweights)
            return np.full(len(egrid) // (negrid * nt), 9.0, dtype=float)

    u_s_ok = _make_unit([100.0, 100.0], time=(1.0, 2.0), scale=1.0)
    u_s_bad = _make_unit([100.0, 100.0], time=(0.5, 1.6), scale=1.0)
    for order, valid_idx in (
        ([('ok', u_s_ok), ('bad', u_s_bad)], 0),
        ([('bad', u_s_bad), ('ok', u_s_ok)], 1),
    ):
        strict_mo = StrictCustomInteg()
        cts = Pair(Data(order), strict_mo).conv_ctsrate
        assert strict_mo.integ_calls == 1
        np.testing.assert_allclose(cts[valid_idx], 9.0)
        assert np.all(np.isnan(cts[1 - valid_idx]))


def test_hle_scalar_mixed_epoch_elementwise_domain_mask():
    u_early = _make_unit([100.0] * 4, time=5.0, scale=1.0)
    u_late = _make_unit([100.0] * 4, time=15.0, scale=1.0)
    e_vec = np.array([20.0, 50.0, 150.0, 400.0])
    t_mix = np.array([5.0, 15.0, 5.0, 15.0])

    for cls in (hlecpl, hleband):
        mo = cls()
        mo.params[r'$t_0$'].val = 0.0
        mo.params[r'$t_c$'].val = 10.0

        spec_mix = mo.phtspec(e_vec, t_mix)
        spec_late = mo.phtspec(e_vec[[1, 3]], np.array([15.0, 15.0]))
        assert np.all(np.isnan(spec_mix[[0, 2]]))
        np.testing.assert_allclose(spec_mix[[1, 3]], spec_late, rtol=1e-14, atol=0.0)

        solo_cts = Pair(Data([('late', u_late)]), mo).conv_ctsrate[0]
        joint_cts = Pair(Data([('early', u_early), ('late', u_late)]), mo).conv_ctsrate
        assert np.all(np.isnan(joint_cts[0]))
        np.testing.assert_allclose(joint_cts[1], solo_cts, rtol=1e-14, atol=0.0)
