"""Keep the MCP stdio channel clean of output from libraries.

The stdio transport carries JSON-RPC messages on stdout, one per line.
MultiNest, XSPEC and other C or Fortran libraries write to file
descriptor 1 directly, which ``contextlib.redirect_stdout`` cannot catch,
and a single stray byte corrupts a message. :func:`isolate_stdout` moves
the real stdout to a private descriptor and points fd 1 at stderr before
the server is built or any sampler or XSPEC code runs (bayspec, matplotlib
and ``mcp`` are already imported by then); :func:`run_stdio` serves MCP on
the private descriptor.
"""

import io
import os
import sys

import anyio
from mcp.server.stdio import stdio_server


def isolate_stdout():
    """Reserve the process stdout for MCP and send everything else to stderr.

    Call this before importing the MCP server or any library that may print
    to fd 1.

    Returns:
        A new descriptor for the original stdout. It is not inherited by
        child processes (PEP 446).
    """

    sys.stdout.flush()
    saved_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    return saved_fd


async def run_stdio(server, saved_fd):
    """Serve a FastMCP server over stdin and the reserved stdout descriptor.

    Args:
        server: A ``FastMCP`` instance.
        saved_fd: The descriptor returned by :func:`isolate_stdout`.
    """

    # write_through: a piped client must not wait on a block buffer
    text = io.TextIOWrapper(os.fdopen(saved_fd, 'wb'), encoding='utf-8', write_through=True)
    lowlevel = server._mcp_server
    async with stdio_server(stdout=anyio.wrap_file(text)) as (read_stream, write_stream):
        await lowlevel.run(read_stream, write_stream, lowlevel.create_initialization_options())
