import importlib
import os
import subprocess
import sys
import types

from _test_support import subprocess_env
import bayspec


def test_subpackages_are_not_shadowed_by_submodules():

    import bayspec.data.spectrum
    import bayspec.infer.pair
    import bayspec.model.local as local

    assert local.__name__ == 'bayspec.model.local'
    assert bayspec.data.spectrum.__name__ == 'bayspec.data.spectrum'
    assert bayspec.infer.pair.__name__ == 'bayspec.infer.pair'
    for name in ('util', 'data', 'model', 'infer'):
        sub = getattr(bayspec, name)
        assert isinstance(sub, types.ModuleType) and hasattr(sub, '__path__'), name
        assert sub is importlib.import_module(f'bayspec.{name}')


def test_public_api_is_importable_from_top_level():

    from bayspec import (  # noqa: F401
        BayesInfer,
        Bootstrap,
        Data,
        DataUnit,
        Info,
        MaxLikeFit,
        Pair,
        Par,
        Plot,
        Posterior,
        all_priors,
        list_priors,
        norm,
        unif,
    )

    for sub in (bayspec.util, bayspec.data, bayspec.infer):
        for name in sub.__all__:
            assert getattr(bayspec, name) is getattr(sub, name), name
    assert bayspec.model.__all__ == []


def test_import_bayspec_does_not_load_the_physics_kernels():

    code = (
        'import sys, bayspec; '
        "print(sorted(m for m in sys.modules if m.startswith('bayspec.model.physics')))"
    )
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)

    assert out.stdout.strip() == '[]'


def test_shared_constants_have_one_source():

    from bayspec.model import physics
    from bayspec.model.local import multiplicative
    from bayspec.model.local.additive import physical
    from bayspec.util import const

    for name in ('C_LIGHT', 'H_PLANCK', 'KEV_TO_ERG', 'KEV_TO_HZ', 'ERG_S_CM2_HZ_TO_MJY'):
        assert getattr(physics, name) is getattr(const, name)
    assert physical.KEV_TO_ERG is const.KEV_TO_ERG
    assert multiplicative.HC_KEV_ANGSTROM == 12.398419843320026
    for cls in (multiplicative.redden, multiplicative.zdust):
        assert not hasattr(cls, '_HC_KEV_ANGSTROM')


def test_import_does_not_load_optional_heavy_packages():

    code = (
        'import sys, bayspec; '
        "print(sorted(m for m in ('arviz', 'corner', 'getdist', 'pandas', 'xarray') "
        'if m in sys.modules))'
    )
    result = subprocess.run(
        [sys.executable, '-c', code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == '[]'


def test_subprocess_env_imports_same_bayspec_as_parent(tmp_path):
    code = 'import os, bayspec; print(os.path.realpath(bayspec.__file__))'
    out = subprocess.run(
        [sys.executable, '-c', code],
        cwd=tmp_path,
        env=subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )

    assert out.stdout.strip() == os.path.realpath(bayspec.__file__)
