"""Run the bayspec MCP server over stdio: ``python -m bayspec.mcp_server``.

Options:
    --workdir DIR    open this session directory at startup
    --root-dir DIR   allowed root for all paths (default: the home directory;
                     data on an external volume such as /Volumes/... needs a
                     wider value)
"""

import os

from .stdio import isolate_stdout

os.environ.setdefault('MPLBACKEND', 'Agg')
saved_fd = isolate_stdout()

import argparse  # noqa: E402

import anyio  # noqa: E402

from .server import build_server  # noqa: E402
from .stdio import run_stdio  # noqa: E402


def main():
    """Parse the command line and serve until the client disconnects."""

    parser = argparse.ArgumentParser(prog='bayspec-mcp', description='bayspec MCP server (stdio)')
    parser.add_argument('--workdir', default=None, help='session directory to open at startup')
    parser.add_argument('--root-dir', default='~', help='allowed root for all paths')
    args = parser.parse_args()

    server = build_server(workdir=args.workdir, root_dir=args.root_dir)
    anyio.run(run_stdio, server, saved_fd)


if __name__ == '__main__':
    main()
