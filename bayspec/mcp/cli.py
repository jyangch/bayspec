"""Command line of the bayspec MCP server: ``bayspec-mcp``.

Usage::

    bayspec-mcp [--workdir DIR] [--root-dir DIR] [--log-level LEVEL]
        serve MCP over stdio
    bayspec-mcp export-skill DIR [--force]
        copy the skill to DIR/bayspec
    bayspec-mcp --version

This module imports only the standard library at load time, so
``export-skill``, ``--version`` and the install hint work without the
optional ``mcp`` package. Serving isolates stdout before the server module
is imported (see :mod:`bayspec.mcp.stdio`); bayspec itself is
already loaded by then and prints nothing on import.
"""

import argparse
import os
import sys

INSTALL_HINT = "bayspec-mcp needs the MCP SDK: pip install 'bayspec[mcp]'"


def read_version():
    """Return the installed bayspec version."""

    from bayspec.__info__ import __version__

    return __version__


def build_parser():
    """Return the parser for serving (default) and ``export-skill``."""

    parser = argparse.ArgumentParser(
        prog='bayspec-mcp', description='bayspec MCP server (stdio) and skill export'
    )
    parser.add_argument('--version', action='store_true', help='print the version and exit')
    parser.add_argument('--workdir', default=None, help='session directory to open at startup')
    parser.add_argument(
        '--root-dir',
        default='~',
        help='allowed root for all paths (default: the home folder; data on an '
        'external volume such as /Volumes/... needs a wider value)',
    )
    parser.add_argument(
        '--log-level',
        default='WARNING',
        choices=('DEBUG', 'INFO', 'WARNING', 'ERROR'),
        help='server log level on stderr (default: WARNING)',
    )
    commands = parser.add_subparsers(dest='command')
    export = commands.add_parser('export-skill', help='copy the bayspec skill to DIR/bayspec')
    export.add_argument('dir', help='folder that receives the skill folder')
    export.add_argument('--force', action='store_true', help='replace an existing copy')

    return parser


def run_export_skill(dest_dir, force):
    """Copy the skill to ``dest_dir`` and print its path.

    Exits with status 1 if the target already exists without ``force`` or
    cannot be written.
    """

    from bayspec.session.skill import export_skill

    try:
        path = export_skill(dest_dir, force=force)
    except FileExistsError as exc:
        sys.exit(f'{exc.filename} already exists; run again with --force to replace it')
    except OSError as exc:
        sys.exit(f'cannot export the skill: {exc}')
    print(path)


def serve(args):
    """Serve MCP over stdio until the client disconnects.

    Raises:
        SystemExit: If the optional ``mcp`` package is not installed.
    """

    # bayspec already imported pyplot (via bayspec.__init__), so the variable
    # alone is too late for this process; it still reaches sampling jobs
    os.environ.setdefault('MPLBACKEND', 'Agg')
    import matplotlib

    matplotlib.use('Agg')
    try:
        import mcp.server.fastmcp  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name == 'mcp' or (exc.name or '').startswith('mcp.'):
            sys.exit(INSTALL_HINT)
        raise
    from .stdio import isolate_stdout, run_stdio

    saved_fd = isolate_stdout()

    import anyio

    from .server import build_server

    server = build_server(workdir=args.workdir, root_dir=args.root_dir, log_level=args.log_level)
    anyio.run(run_stdio, server, saved_fd)


def main(argv=None):
    """Run ``bayspec-mcp`` with ``argv`` (default: the process arguments)."""

    args = build_parser().parse_args(argv)
    if args.version:
        print(f'bayspec-mcp {read_version()}')
    elif args.command == 'export-skill':
        run_export_skill(args.dir, args.force)
    else:
        serve(args)
