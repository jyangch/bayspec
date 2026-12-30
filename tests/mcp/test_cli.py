"""Tests for the ``bayspec-mcp`` command line."""

import os
import shutil
import subprocess
import sys

import pytest

from _test_support import has_mcp, subprocess_env
import bayspec
from bayspec.session.skill import export_skill, list_skill_topics, read_skill


def _read(path):
    with open(path) as f:
        return f.read()


def _run(command, cwd):
    return subprocess.run(
        command,
        cwd=cwd,
        env=subprocess_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )


def _run_cli(args, cwd):
    return _run([sys.executable, '-m', 'bayspec.mcp', *args], cwd)


def _run_python(code, cwd):
    return _run([sys.executable, '-c', code], cwd)


def test_export_skill_copies_skill_folder(tmp_path):
    path = export_skill(str(tmp_path))
    assert path == str(tmp_path / 'bayspec')
    assert os.path.isfile(os.path.join(path, 'SKILL.md'))
    stems = sorted(f[:-3] for f in os.listdir(os.path.join(path, 'references')))
    assert stems == list_skill_topics()
    for topic in stems:
        assert _read(os.path.join(path, 'references', f'{topic}.md')) == read_skill(topic)
    assert not any(name.startswith(('.', '__')) for name in os.listdir(path))


def test_export_skill_refuses_existing(tmp_path):
    path = export_skill(str(tmp_path))
    edited = os.path.join(path, 'SKILL.md')
    with open(edited, 'a') as f:
        f.write('\nlocal edit\n')
    with pytest.raises(FileExistsError, match='force'):
        export_skill(str(tmp_path))
    assert _read(edited).endswith('local edit\n')
    export_skill(str(tmp_path), force=True)
    assert 'local edit' not in _read(edited)


def test_cli_export_skill(tmp_path):
    first = _run_cli(['export-skill', str(tmp_path / 'skills')], tmp_path)
    assert first.returncode == 0, first.stderr
    assert first.stdout.strip() == str(tmp_path / 'skills' / 'bayspec')
    again = _run_cli(['export-skill', str(tmp_path / 'skills')], tmp_path)
    assert again.returncode == 1
    assert '--force' in again.stderr and 'Traceback' not in again.stderr


def test_cli_version(tmp_path):
    result = _run_cli(['--version'], tmp_path)
    assert result.returncode == 0 and bayspec.__version__ in result.stdout


def test_missing_mcp_gives_install_hint(tmp_path):
    # None in sys.modules makes every 'import mcp...' raise ModuleNotFoundError(name='mcp')
    result = _run_python(
        "import sys; sys.modules['mcp'] = None\n"
        "from bayspec.mcp.cli import main; main(['--root-dir', '.'])",
        tmp_path,
    )
    assert result.returncode == 1
    assert 'bayspec[mcp]' in result.stderr and 'Traceback' not in result.stderr


def test_export_skill_works_without_mcp(tmp_path):
    result = _run_python(
        "import sys; sys.modules['mcp'] = None\n"
        f"from bayspec.mcp.cli import main; main(['export-skill', {str(tmp_path)!r}])",
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert os.path.isdir(tmp_path / 'bayspec')


async def _maxlike_over_stdio(tmp_path, me_files, extra_args):
    """Run a maxlike fit through the stdio server and return its stderr text."""

    anyio = pytest.importorskip('anyio')
    pytest.importorskip('mcp.server.fastmcp')
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    data = tmp_path / 'data'
    data.mkdir()
    files = {}
    for key, path in me_files.items():
        shutil.copy(path, data)
        files[key] = str(data / os.path.basename(path))
    params = StdioServerParameters(
        command=sys.executable,
        args=['-m', 'bayspec.mcp', '--root-dir', str(tmp_path), *extra_args],
        env=subprocess_env(),
    )
    calls = [
        ('bayspec_open_session', {'workdir': str(tmp_path / 'fit')}),
        ('bayspec_add_data_unit', {'name': 'me', **files, 'notc': [8, 900]}),
        ('bayspec_build_data', {'name': 'd', 'units': ['me']}),
        ('bayspec_build_model', {'name': 'm', 'expr': 'cpl'}),
        ('bayspec_setup_infer', {'name': 'f', 'pairs': [['d', 'm']]}),
        ('bayspec_run_maxlike', {'infer': 'f'}),
    ]
    err_path = tmp_path / 'stderr.log'
    with open(err_path, 'w') as errlog, anyio.fail_after(120):
        async with (
            stdio_client(params, errlog=errlog) as (read, write),
            ClientSession(read, write) as client,
        ):
            await client.initialize()
            for name, args in calls:
                result = await client.call_tool(name, args)
                assert not result.isError, (name, result.content[0].text)

    return _read(err_path)


@pytest.mark.mcp
@pytest.mark.anyio
@pytest.mark.skipif(not has_mcp(), reason='bayspec[mcp] is not installed')
async def test_server_stderr_is_quiet(tmp_path, me_files):
    err = await _maxlike_over_stdio(tmp_path, me_files, extra_args=[])
    assert 'fontTools' not in err and 'Processing request' not in err


@pytest.mark.mcp
@pytest.mark.anyio
@pytest.mark.skipif(not has_mcp(), reason='bayspec[mcp] is not installed')
async def test_log_level_option_is_honoured(tmp_path, me_files):
    err = await _maxlike_over_stdio(tmp_path, me_files, extra_args=['--log-level', 'INFO'])
    assert 'Processing request' in err


def test_missing_mcp_and_anyio_gives_install_hint(tmp_path):
    # a plain 'pip install bayspec' has neither mcp nor its dependency anyio
    result = _run_python(
        "import sys; sys.modules['mcp'] = None; sys.modules['anyio'] = None\n"
        "from bayspec.mcp.cli import main; main(['--root-dir', '.'])",
        tmp_path,
    )
    assert result.returncode == 1
    assert 'bayspec[mcp]' in result.stderr and 'Traceback' not in result.stderr


@pytest.mark.mcp
@pytest.mark.skipif(not has_mcp(), reason='bayspec[mcp] is not installed')
def test_serve_draws_with_agg_backend(tmp_path):
    # clients start the server without MPLBACKEND; bayspec imports pyplot before serve()
    code = (
        'import sys\n'
        'import bayspec.mcp.stdio as stdio\n'
        'async def report_backend(server, saved_fd):\n'
        '    import matplotlib\n'
        "    sys.stderr.write('BACKEND=' + matplotlib.get_backend())\n"
        'stdio.run_stdio = report_backend\n'
        "from bayspec.mcp.cli import main; main(['--root-dir', '.'])"
    )
    result = subprocess.run(
        [sys.executable, '-c', code],
        cwd=tmp_path,
        env=subprocess_env(remove=('MPLBACKEND',)),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert 'backend=agg' in result.stderr.lower()


def test_export_skill_force_replaces_symlink_to_folder(tmp_path):
    shared = export_skill(str(tmp_path / 'shared'))
    os.makedirs(tmp_path / 'skills')
    os.symlink(shared, tmp_path / 'skills' / 'bayspec')
    path = export_skill(str(tmp_path / 'skills'), force=True)
    assert not os.path.islink(path) and os.path.isfile(os.path.join(path, 'SKILL.md'))
    assert os.path.isfile(os.path.join(shared, 'SKILL.md'))


def test_export_skill_dangling_symlink_needs_force(tmp_path):
    os.symlink(str(tmp_path / 'gone'), tmp_path / 'bayspec')
    with pytest.raises(FileExistsError):
        export_skill(str(tmp_path))
    path = export_skill(str(tmp_path), force=True)
    assert os.path.isfile(os.path.join(path, 'SKILL.md'))


def test_cli_export_skill_reports_os_error_without_traceback(tmp_path):
    if hasattr(os, 'geteuid') and os.geteuid() == 0:
        pytest.skip('root bypasses directory write permissions')
    locked = tmp_path / 'locked'
    os.makedirs(locked)
    os.chmod(locked, 0o500)
    try:
        result = _run_cli(['export-skill', str(locked)], tmp_path)
    finally:
        os.chmod(locked, 0o700)
    assert result.returncode == 1
    assert 'Traceback' not in result.stderr and 'cannot export the skill' in result.stderr
