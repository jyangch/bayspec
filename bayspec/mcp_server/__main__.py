"""Run the bayspec MCP server: ``python -m bayspec.mcp_server`` (same as ``bayspec-mcp``).

Options:
    --workdir DIR    open this session directory at startup
    --root-dir DIR   allowed root for all paths (default: the home directory;
                     data on an external volume such as /Volumes/... needs a
                     wider value)
    --log-level LVL  DEBUG, INFO, WARNING (default) or ERROR
    --version        print the version and exit

Subcommand:
    export-skill DIR [--force]   copy the bayspec skill folder to DIR/bayspec
"""

from .cli import main

if __name__ == '__main__':
    main()
