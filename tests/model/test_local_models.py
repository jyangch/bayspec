from collections import OrderedDict
import os
import pickle

import numpy as np
import pytest
from scipy.integrate import quad

from _test_support import make_minimal_katu_docs, require_xspec
import bayspec.model.local as local
from bayspec.model.local import band, hecut, katu, local_models, uzsync, zxhsync
from bayspec.model.local.additive import physical

VFV_PEAK_MODELS = ('cpl', 'sbpl', 'csbpl', 'dsbpl', 'sb2pl', 'csb2pl')
PRIVATE_BASES = (
    '_LogCoshMath',
    '_ConvexJoinMath',
    '_ModeParamsMixin',
    '_PeakSwitchAdditive',
    '_SynchrotronAdditive',
    '_TabulatedAbsorber',
)


def test_private_bases_and_stray_names_stay_out_of_local_namespace():

    names = set(dir(local))
    for name in PRIVATE_BASES:
        assert name not in names
        assert name not in local.list_local_models()
    for name in (
        'np',
        'Cfg',
        'Par',
        'unif',
        'memoized',
        'docs_path',
        'OrderedDict',
        'ClassVar',
        'abspath',
    ):
        assert name not in names, name
    for name in ('Additive', 'Multiplicative', 'Mathematic'):
        assert name not in names, name
    assert set(local.__all__) == {*local_models, 'list_local_models', 'local_models'}
    assert all(not name.startswith('_') for name in local_models)


def test_every_local_model_survives_a_pickle_round_trip(tmp_path, monkeypatch):

    monkeypatch.setattr(physical, 'docs_path', make_minimal_katu_docs(tmp_path))
    for name, cls in local_models.items():
        mo = cls()
        mo_rt = pickle.loads(pickle.dumps(mo))
        assert type(mo_rt) is cls, name
        assert mo_rt.expr == mo.expr, name
        assert list(mo_rt.params) == list(mo.params), name
        assert repr(mo_rt) == repr(mo), name


@pytest.mark.parametrize('name', VFV_PEAK_MODELS)
def test_vfv_peak_models_restore_the_active_table_of_legacy_pickles(name):

    mo = local_models[name]()
    first_key = next(iter(mo.params))
    mo.params[first_key].val = 0.25

    # pickles saved before _mode_params existed only carry the cached active table
    legacy_state = mo.__dict__.copy()
    del legacy_state['_mode_params']
    legacy_state['_cached_params'] = OrderedDict(mo.params)
    legacy_state['_cached_dep_params'] = mo.config['vfv_peak'].value
    legacy = pickle.loads(pickle.dumps(mo))
    legacy.__dict__.clear()
    legacy.__dict__.update(legacy_state)
    legacy = pickle.loads(pickle.dumps(legacy))

    fresh = local_models[name]()
    fresh.config['vfv_peak'].val = False
    legacy.config['vfv_peak'].val = False
    assert list(legacy.params) == list(fresh.params)
    legacy.config['vfv_peak'].val = True
    assert float(legacy.params[first_key].value) == 0.25


def test_band_and_hecut_send_nan_energies_to_the_upper_branch():

    # the upper branch is the exact complement of the lower one, so NaN energies give NaN rather than 0
    E = np.array([1.0, 1.0e4, np.nan])

    band_spec = band().func(E)
    assert np.all(band_spec[:2] > 0) and np.isnan(band_spec[2])

    cut = hecut()
    cut.config['threshold_energy'].val = 100.0
    nouspec = cut.func(E)
    assert nouspec[0] == 1.0 and 0.0 < nouspec[1] < 1.0 and np.isnan(nouspec[2])


def test_uzsync_rejects_invalid_time_dependent_through_the_params_getter():

    mo = uzsync()
    mo.config['time_dependent'].val = 'yes'
    with pytest.raises(ValueError, match='invalid value for time_dependent config'):
        mo.func(100.0, 1.0)
    with pytest.raises(ValueError, match='invalid value for time_dependent config'):
        mo.elecspec(t_obs=1.0)


def test_zxhsync_luminosity_distance_matches_the_synchrotron_models():

    mo, ref = zxhsync(), uzsync()
    for redshift in (0.5, 2.0):
        mo.config['redshift'].val = redshift
        ref.config['redshift'].val = redshift
        assert mo.luminosity_distance == ref.luminosity_distance
    mo.config['redshift'].val = 0.0
    assert np.isnan(mo.luminosity_distance)


def test_katu_restores_working_directory_when_the_external_program_fails(tmp_path, monkeypatch):

    start_dir = tmp_path / 'start'
    run_dir = tmp_path / 'run'
    start_dir.mkdir()
    run_dir.mkdir()
    monkeypatch.setattr(physical, 'docs_path', make_minimal_katu_docs(tmp_path / 'docs'))
    monkeypatch.chdir(start_dir)

    mo = katu()
    mo.mo_prefix = str(run_dir)
    mo.cfg_dir = str(run_dir / 'prompt.toml')

    def failing_popen(*args, **kwargs):
        raise OSError('katu binary missing')

    monkeypatch.setattr(physical.sp, 'Popen', failing_popen)

    with pytest.raises(OSError, match='katu binary missing'):
        mo.func(np.array([10.0, 100.0]), np.array([1.0, 1.0]))
    assert os.path.realpath(os.getcwd()) == os.path.realpath(start_dir)


def test_katu_runs_binary_in_its_folder_without_changing_process_cwd(tmp_path, monkeypatch):

    build_dir, call_dir, run_dir = (tmp_path / name for name in ('build', 'call', 'run'))
    for folder in (build_dir, call_dir, run_dir):
        folder.mkdir()
    monkeypatch.setattr(physical, 'docs_path', make_minimal_katu_docs(tmp_path / 'docs'))
    monkeypatch.chdir(build_dir)
    mo = katu()
    mo.mo_prefix = str(run_dir)
    mo.cfg_dir = str(run_dir / 'prompt.toml')
    monkeypatch.chdir(call_dir)

    calls = []

    class FakeProcess:
        def communicate(self):
            return '0 0 0 1.0 0 0 0 2.0', ''

    def fake_popen(cmd, **kwargs):
        calls.append(kwargs)
        return FakeProcess()

    monkeypatch.setattr(physical.sp, 'Popen', fake_popen)
    mo.func(np.array([10.0, 100.0]), np.array([1.0, 1.0]))

    assert calls[0]['cwd'] == str(run_dir)
    assert os.path.realpath(os.getcwd()) == os.path.realpath(call_dir)


def test_katu_set_cfg_rejects_unknown_key_with_key_error(tmp_path, monkeypatch):

    monkeypatch.setattr(physical, 'docs_path', make_minimal_katu_docs(tmp_path / 'docs'))
    with pytest.raises(KeyError, match='no key'):
        katu().set_cfg('Prompt.not_a_key', 1.0)


def _set_values(model, values):

    for label, value in values.items():
        model.params[label].val = value

    return model


@pytest.mark.parametrize(
    ('build', 'values'),
    [
        (band, {r'$\alpha$': -2.5}),
        (band, {r'$\alpha$': -3.0, r'$\beta$': -2.5}),
        (
            local.dband,
            {
                r'$\alpha_1$': 1.0,
                r'$\alpha_2$': 0.0,
                r'$\beta$': -3.0,
                r'log$E_b$': 2.0,
                r'log$E_p$': 1.5,
            },
        ),
        (local.dband, {r'$\alpha_2$': -2.5}),
    ],
)
def test_band_family_returns_nan_outside_its_domain(build, values):

    model = _set_values(build(), values)

    assert np.isnan(model.func(np.array([1.0, 50.0, 3000.0]))).all()
    assert np.isnan(model.func(50.0))


def test_hleband_returns_nan_instead_of_dividing_by_zero_at_alpha_minus_two():

    model = _set_values(local.hleband(), {r'$\alpha$': -2.0})

    assert np.isnan(model.func(np.array([10.0, 100.0]), np.array([20.0, 20.0]))).all()


def test_dband_is_continuous_at_both_breaks():

    model = local.dband()
    alpha2, beta = model.params[r'$\alpha_2$'].value, model.params[r'$\beta$'].value
    Ep = 10 ** model.params[r'log$E_p$'].value
    Eb1 = 10 ** model.params[r'log$E_b$'].value
    Eb2 = Ep * (alpha2 - beta) / (2 + alpha2)
    assert Eb2 > Eb1

    for Eb in (Eb1, Eb2):
        below, above = model.func(np.array([Eb * (1 - 1e-9), Eb * (1 + 1e-9)]))
        assert above == pytest.approx(below, rel=1e-6)


def test_cband_with_infinite_low_cutoff_is_a_pure_power_law():

    model = _set_values(
        local.cband(),
        {r'$\alpha_1$': -2.0, r'$\alpha_2$': 1.0, r'log$E_b$': 1.0, r'log$E_p$': 1.0},
    )

    spec = model.func(np.array([1.0, 2.0]))

    np.testing.assert_allclose(spec, [1.0, 2.0**-2.0])
    assert np.isnan(local.cband().func(np.nan))


@pytest.mark.parametrize(
    ('build', 'sigma_20ev'),
    [(local.tbabs, 2.538e4), (local.phabs, 2.221e4), (local.wabs, 4.2e4)],
)
def test_absorbers_follow_the_extreme_ultraviolet_cross_section(build, sigma_20ev):

    model = build()
    model.params[r'$N_H$'].val = 1e-4

    depth = -np.log(model.func(np.array([0.0005, 0.02, 0.1])))

    assert depth[0] == 0.0
    assert depth[1] / 1e-4 == pytest.approx(sigma_20ev, rel=2e-3)
    assert depth[1] > 10 * depth[2]


@pytest.mark.xspec
def test_absorber_tables_match_xspec_below_0p1_kev():
    xs_mod = require_xspec()
    import xspec_models_cxc as xsp

    energy = np.geomspace(0.003, 0.099, 97)
    edges = (energy[:, None] * [1 - 1e-5, 1, 1 + 1e-5]).ravel()
    previous = xs_mod.capture_state()
    try:
        xsp.cross_section('vern')
        for build, model, abund in (
            (local.tbabs, 'TBabs', 'wilm'),
            (local.phabs, 'phabs', 'aspl'),
            (local.wabs, 'wabs', 'angr'),
        ):
            xsp.abundance(abund)
            reference = np.asarray(getattr(xsp, model)(pars=[1e-4], energies=edges), dtype=float)
            absorber = build()
            absorber.params[r'$N_H$'].val = 1e-4
            np.testing.assert_allclose(
                absorber.func(energy), 0.5 * (reference[0::3] + reference[1::3]), atol=1e-4
            )
    finally:
        xs_mod.apply_state(previous)


@pytest.mark.parametrize('name', ('hlecpl', 'hleband', 'tinvabs'))
def test_time_dependent_models_reject_a_missing_T(name):

    mo = local_models[name]()
    for energy in (100.0, np.array([10.0, 100.0])):
        with pytest.raises(ValueError, match=f'T is required for {name}'):
            mo.func(energy, None)


def test_zxhsync_electron_radii_follow_the_configured_redshift(monkeypatch):

    class FakeProcess:
        def __init__(self, *args, **kwargs):
            pass

        def communicate(self):
            return '1.0 2.0', ''

    monkeypatch.setattr(physical.sp, 'Popen', FakeProcess)
    mo = zxhsync()
    mo.config['redshift'].val = 1.0
    Gamma = 10 ** mo.params[r'log$\Gamma$'].value
    R0 = 10 ** mo.params[r'log$R_0$'].value
    beta = np.sqrt(Gamma**2 - 1) / Gamma
    tobs0 = R0 * (1 - beta) * 2.0 / beta / 3e10
    elapsed = mo.config['max_time'].value + tobs0 + mo.config['zero_offset'].value
    Rmax = 3e10 * beta * elapsed / 2.0 / (1 - beta)

    assert mo.elecspec([400])[0]['Rn'] == pytest.approx(Rmax, rel=1e-12)


def test_mode_and_physical_configs_validate_equal_non_bool_values_after_caching():

    mo = local_models['cpl']()
    assert mo.params
    mo.config['vfv_peak'].val = 1
    with pytest.raises(ValueError, match='invalid value for vfv_peak'):
        _ = mo.params

    sync = uzsync()
    assert sync._validated_cfgs
    sync.config['adiabatic'].val = 1
    with pytest.raises(ValueError, match="'adiabatic' must be bool"):
        _ = sync._validated_cfgs


def test_mbb_m_minus_one_limit_and_wide_temperature_quadrature():
    from bayspec.model.local import mbb

    e_grid = np.array([1.0, 10.0, 100.0, 1000.0, 3000.0])

    def exact_mbb(energies, kt_min, kt_max, m_val, log_a=0.0):
        log_ratio = np.log(kt_max / kt_min)
        mp1 = m_val + 1.0
        norm_c = (
            log_ratio
            if abs(mp1 * log_ratio) < 1e-12
            else (kt_min**mp1) * np.expm1(mp1 * log_ratio) / mp1
        )
        pref = 8.0525 * (10.0**log_a) / norm_c
        out = []
        for e_val in energies:
            integ, _ = quad(
                lambda kt, ev=e_val: (
                    (kt ** (m_val - 4.0)) * (ev**2) / np.expm1(min(ev / kt, 700.0))
                ),
                kt_min,
                kt_max,
                epsrel=1e-13,
                epsabs=0.0,
                limit=200,
            )
            out.append(pref * integ)
        return np.asarray(out, dtype=float)

    for kt_min, kt_max, m_val in (
        (10.0, 100.0, -1.0),
        (10.0, 100.0, -1.0 + 1e-9),
        (10.0, 100.0, -1.0 - 1e-9),
        (0.2, 300.0, 0.0),
        (0.2, 300.0, -1.0),
    ):
        mo = mbb()
        mo.params[r'log$kT_{min}$'].val = np.log10(kt_min)
        mo.params[r'log$kT_{max}$'].val = np.log10(kt_max)
        mo.params['$m$'].val = m_val
        mo.params['log$A$'].val = 0.0
        got = mo.phtspec(e_grid)
        ref = exact_mbb(e_grid, kt_min, kt_max, m_val)
        assert np.all(np.isfinite(got))
        np.testing.assert_allclose(got, ref, rtol=1e-10, atol=0.0)

    # degenerate narrow temperature interval logkTmax - logkTmin = 1e-12..1e-15 converges to bb
    from bayspec.model.local import bb

    mo_bb = bb()
    mo_bb.config['redshift'].val = 0.7
    mo_bb.params[r'log$kT$'].val = 1.3
    mo_bb.params['log$A$'].val = -0.4
    e_narrow = np.geomspace(0.1, 200.0, 20)
    ref_bb = mo_bb.func(e_narrow)
    for delta in (1e-12, 1e-14, 1e-15):
        mo_n = mbb()
        mo_n.config['redshift'].val = 0.7
        mo_n.params[r'log$kT_{min}$'].val = 1.3
        mo_n.params[r'log$kT_{max}$'].val = 1.3 + delta
        mo_n.params['$m$'].val = -1.0
        mo_n.params['log$A$'].val = -0.4
        np.testing.assert_allclose(mo_n.func(e_narrow), ref_bb, rtol=1e-10, atol=0.0)


def test_peak_mode_tables_share_no_parameters():
    """Peak-mode and break-mode tables keep independent ``Par`` objects."""

    from bayspec.model.local import csbpl

    model = csbpl()
    peak_table = dict(model.params)
    model.config['vfv_peak'].val = False
    for key, par in model.params.items():
        if key in peak_table:
            assert par is not peak_table[key]
    assert model._shared_keys == ()


def test_cpl_rejects_string_vfv_peak_config():

    bad_cpl = local_models['cpl']()
    bad_cpl.config['vfv_peak'].val = 'false'
    with pytest.raises(ValueError, match='vfv_peak'):
        _ = bad_cpl.params
