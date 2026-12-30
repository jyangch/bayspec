"""Packaging tests verifying wheel and sdist contents and boundaries."""

import os
import shutil
import subprocess
import sys
import tarfile
import zipfile

import pytest

from _test_support import REPO_ROOT
from bayspec.session.skill import list_skill_topics

pytestmark = pytest.mark.slow

_FORBIDDEN_PREFIXES = (
    'tests/',
    '.github/',
    'examples/',
    'docs/',
    '.superpowers/',
    'bayspec/docs/katu/',
    'bayspec/docs/zxhsync/',
)


def _copy_clean_source(dst):
    """Copy repository source tree into ``dst`` without VCS or local private directories."""

    def _ignore(directory, names):
        rel = os.path.relpath(directory, REPO_ROOT)
        ignored = {
            name
            for name in names
            if name
            in {'.git', 'build', 'dist', '__pycache__', '.pytest_cache', '.ruff_cache', '.DS_Store'}
            or name.endswith('.egg-info')
        }
        if rel == '.':
            ignored |= {'.superpowers'}
        elif rel == os.path.join('bayspec', 'docs'):
            ignored |= {'katu', 'zxhsync'}
        elif rel == 'tests':
            ignored |= {'.pytest_cache_runtime'}

        return ignored

    shutil.copytree(REPO_ROOT, dst, ignore=_ignore)


def _build(kind, tmp_path):
    """Build a wheel or sdist in an isolated copy of the repository."""

    pytest.importorskip('build')
    src = tmp_path / f'src_{kind}'
    outdir = tmp_path / f'out_{kind}'
    _copy_clean_source(src)
    subprocess.run(
        [sys.executable, '-m', 'build', f'--{kind}', '--no-isolation', '--outdir', str(outdir)],
        cwd=src,
        check=True,
        capture_output=True,
        timeout=600,
    )

    return outdir


def _assert_package_assets_and_boundaries(names):
    assert 'bayspec/session/skill/SKILL.md' in names
    for topic in list_skill_topics():
        assert f'bayspec/session/skill/references/{topic}.md' in names

    xsect_files = [
        name
        for name in names
        if name.startswith('bayspec/docs/xsect/') and name.endswith(('.fits', '.npz'))
    ]
    assert len(xsect_files) == 12
    assert not any(name.startswith(_FORBIDDEN_PREFIXES) for name in names)


def test_wheel_contains_skill_assets_and_entry_point(tmp_path):
    outdir = _build('wheel', tmp_path)
    (wheel,) = outdir.glob('bayspec-*.whl')
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        dist_info = next(n.split('/')[0] for n in names if n.endswith('.dist-info/METADATA'))
        entry_points = archive.read(f'{dist_info}/entry_points.txt').decode()
        metadata = archive.read(f'{dist_info}/METADATA').decode()

    _assert_package_assets_and_boundaries(names)
    assert 'bayspec-mcp = bayspec.mcp.cli:main' in entry_points
    assert 'Provides-Extra: mcp' in metadata
    assert 'Requires-Dist: mcp<2,>=1.27; extra == "mcp"' in metadata


def test_sdist_contains_skill_assets_and_excludes_dev_files(tmp_path):
    outdir = _build('sdist', tmp_path)
    (sdist,) = outdir.glob('bayspec-*.tar.gz')
    with tarfile.open(sdist) as archive:
        names = {n.split('/', 1)[1] for n in archive.getnames() if '/' in n}

    _assert_package_assets_and_boundaries(names)
