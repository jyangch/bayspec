"""Wrapper tests for optional XSPEC and astromodels spectral components."""

import numpy as np
import pytest

from _test_support import require_astromodels, require_xspec


@pytest.mark.xspec
def test_every_xspec_model_constructs_and_switches_become_config():
    xs_module = require_xspec()

    for cls in xs_module.xspec_models.values():
        cls()

    model = xs_module.XS_bcempow()
    assert 'switch' in model.config and 'switch' not in model.params
    assert np.isfinite(model.func(np.array([1.0, 10.0]))).all()


@pytest.mark.xspec
def test_xspec_lowercase_cosmological_redshift_is_config_and_applied_once():
    xs_module = require_xspec()

    model = xs_module.XS_TBgas()
    assert 'redshift' not in model.params
    absorbed = model.func(1.0)
    model.config['redshift'].val = 1.0
    assert model.func(1.0) != absorbed

    model.config['redshift'].val = 0.0
    model.params['nH'].val = 1.0
    at_rest = model.func(2.0)
    model.config['redshift'].val = 1.0
    assert model.func(1.0) == pytest.approx(at_rest, rel=1e-3)

    gravitational = xs_module.XS_nsmax()
    assert 'redshift' in gravitational.params and 'redshift' in gravitational.config


@pytest.mark.astromodels
def test_astro_default_priors_contain_default_values():
    astro_module = require_astromodels()

    for cls in astro_module.astro_models.values():
        for par in cls().params.values():
            low, upp = par.prior.args
            assert low < upp and low <= par.value <= upp


def _import_ebl_attenuation():
    """Return ``AS_EBLattenuation``, skipping when astromodels or ebltable is missing."""

    astro_module = require_astromodels()
    if not hasattr(astro_module, 'AS_EBLattenuation'):
        pytest.skip('AS_EBLattenuation needs astromodels with ebltable')

    return astro_module.AS_EBLattenuation


@pytest.mark.astromodels
def test_astro_scalar_energy_returns_a_scalar():
    AS_EBLattenuation = _import_ebl_attenuation()

    assert AS_EBLattenuation().func(10.0) == pytest.approx(1.0)


@pytest.mark.xspec
@pytest.mark.parametrize('name', ['grbcomp', 'jet', 'kerrdisk', 'zkerrbb'])
def test_xspec_source_z_is_config_redshift(name):
    xs_module = require_xspec()

    model = getattr(xs_module, f'XS_{name}')()

    assert 'z' not in model.params and 'z' not in model.config
    assert model.xsmodel_zlabel == 'z'
    if name == 'jet':
        assert 'zdiss' in model.params


@pytest.mark.xspec
def test_xspec_source_z_is_passed_to_xspec_once():
    xs_module = require_xspec()

    model = xs_module.XS_kerrdisk()
    model.config['redshift'].val = 1.0
    pars = [
        1.0 if pl == 'z' else (model.params[pl] if pl in model.params else model.config[pl]).value
        for pl in model.xsmodel_plabels
    ]
    energy = np.array([3.0, 3.2])
    edges = energy.reshape(-1, 1) * [1 - 1e-5, 1, 1 + 1e-5]
    native = [np.mean(xs_module.get_xsmodel(model)(pars=pars, energies=grid)) for grid in edges]

    np.testing.assert_allclose(model.func(energy), np.array(native) / (energy / 1e5))


@pytest.mark.xspec
@pytest.mark.parametrize('name', ['heilin', 'lyman', 'zbabs'])
def test_xspec_absorber_z_stays_free_without_config_redshift(name):
    xs_module = require_xspec()

    model = getattr(xs_module, f'XS_{name}')()

    assert 'z' in model.params and 'redshift' not in model.config
    assert np.isfinite(model.func(np.array([0.5, 1.0]))).all()


def _fine_grid_density(xs_module, model, energy):

    pars = [
        model.config['redshift'].value
        if pl == model.xsmodel_zlabel
        else (model.params[pl] if pl in model.params else model.config[pl]).value
        for pl in model.xsmodel_plabels
    ]
    grid = np.geomspace(0.05, 50.0, 40001)
    out = np.asarray(xs_module.get_xsmodel(model)(pars=pars, energies=grid), dtype=float)
    centre = np.sqrt(grid[1:] * grid[:-1])
    values = out / np.diff(grid) if model.type == 'add' else out
    norm = 10 ** model.params['logNorm'].value if model.type == 'add' else 1.0

    return norm * np.interp(energy, centre, values)


@pytest.mark.xspec
@pytest.mark.parametrize('name', ['kerrdisk', 'laor', 'kyrline', 'ismabs'])
def test_xspec_grid_dependent_models_match_a_fine_grid(name):
    xs_module = require_xspec()

    model = getattr(xs_module, f'XS_{name}')()
    energy = np.geomspace(0.3, 10.0, 60)
    reference = _fine_grid_density(xs_module, model, energy)

    np.testing.assert_allclose(model.func(energy), reference, atol=0.07 * np.max(reference))


@pytest.mark.xspec
def test_xspec_diskline_evaluates_near_its_line_without_crashing():
    xs_module = require_xspec()

    model = xs_module.XS_diskline()
    energy = np.geomspace(0.3, 10.0, 60)

    assert np.all(np.isfinite(model.func(energy)))
    assert np.max(model.func(energy)) < 10.0


@pytest.mark.xspec
def test_xspec_func_keeps_shape_and_handles_repeated_or_close_energies():
    xs_module = require_xspec()

    model = xs_module.XS_powerlaw()
    grid = np.array([[1.0, 2.0], [2.0, 4.0]])
    close = np.array([1.0, 1.0 + 1e-6, 3.0])

    np.testing.assert_allclose(model.func(grid), grid ** -model.params['PhoIndex'].value, rtol=1e-4)
    np.testing.assert_allclose(
        model.func(close), close ** -model.params['PhoIndex'].value, rtol=1e-4
    )
    assert np.ndim(model.func(2.0)) == 0
    assert model.func(np.array([])).shape == (0,)
