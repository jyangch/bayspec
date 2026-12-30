"""Regression tests ensuring C-level stdout writes do not corrupt the MCP stdio channel."""

import subprocess
import sys

import pytest

from _test_support import has_mcp, subprocess_env

SERVER_SCRIPT = """
import os
import sys

{setup}

import anyio
from mcp.server.fastmcp import FastMCP

server = FastMCP('noisy')


@server.tool()
def ping() -> str:
    os.write(1, b'noise from C ')
    print('noise from python ', end='', flush=True)
    return 'pong'


{run}
"""

ISOLATED = {
    'setup': 'from bayspec.mcp.stdio import isolate_stdout, run_stdio\n'
    'saved_fd = isolate_stdout()\nos.write(1, b"startup noise\\n")',
    'run': 'anyio.run(run_stdio, server, saved_fd)',
}
PLAIN = {'setup': '', 'run': "server.run('stdio')"}


async def _call_ping(script, timeout=30):
    """Start the server script and return the text of one ``ping`` call."""

    anyio = pytest.importorskip('anyio')
    pytest.importorskip('mcp.server.fastmcp')
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=[str(script)],
        env=subprocess_env(),
    )
    with anyio.fail_after(timeout):
        async with (
            stdio_client(params) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            result = await session.call_tool('ping', {})

    return result.content[0].text


@pytest.mark.mcp
@pytest.mark.anyio
@pytest.mark.skipif(not has_mcp(), reason='bayspec[mcp] is not installed')
async def test_isolated_stdio_survives_fd1_writes(tmp_path):
    script = tmp_path / 'server.py'
    script.write_text(SERVER_SCRIPT.format(**ISOLATED))
    assert await _call_ping(script) == 'pong'


def _flatten_exceptions(exc):
    """Recursively collect leaf exceptions from ``exc`` (unwrapping exception groups)."""

    sub_exceptions = getattr(exc, 'exceptions', None)
    if sub_exceptions is None:
        return [exc]
    leaves = []
    for sub in sub_exceptions:
        leaves.extend(_flatten_exceptions(sub))

    return leaves


@pytest.mark.mcp
@pytest.mark.anyio
@pytest.mark.skipif(not has_mcp(), reason='bayspec[mcp] is not installed')
async def test_plain_stdio_breaks_on_fd1_writes(tmp_path):
    import anyio
    from mcp.shared.exceptions import McpError

    expected = (
        TimeoutError,
        McpError,
        anyio.BrokenResourceError,
        anyio.ClosedResourceError,
        anyio.EndOfStream,
    )
    script = tmp_path / 'server.py'
    script.write_text(SERVER_SCRIPT.format(**PLAIN))
    try:
        await _call_ping(script, timeout=8)
    except BaseException as exc:
        leaves = _flatten_exceptions(exc)
        if not leaves or not all(isinstance(leaf, expected) for leaf in leaves):
            raise
    else:
        pytest.fail('plain stdio unexpectedly survived C-level writes to fd 1')


def test_import_bayspec_writes_nothing_to_stdout(tmp_path):
    code = "import os; os.environ['MPLBACKEND'] = 'Agg'; import bayspec, bayspec.session"
    out = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        env=subprocess_env(),
        cwd=tmp_path,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout == b''
