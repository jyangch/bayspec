"""Turn exceptions into short messages an astronomer can act on.

The MCP layer shows these to the user instead of a Python traceback.
``ValueError`` and ``TypeError`` raised by bayspec and by the session layer
already carry a readable message and pass through unchanged.
"""


def explain_error(exc):
    """Return ``{'error', 'hint'}`` for an exception, without any traceback.

    Args:
        exc: The exception raised by a session operation.

    Returns:
        Dict with ``error`` (one-line message) and ``hint`` (a suggested
        next step, or ``None``).
    """

    if isinstance(exc, FileNotFoundError):
        target = exc.filename or (exc.args[0] if exc.args else '')
        return {
            'error': f'file not found: {target}',
            'hint': 'check the path, or call bayspec_inspect_files on its folder',
        }
    if isinstance(exc, KeyError):
        name = exc.args[0] if exc.args else ''
        return {
            'error': f'unknown name {name!r}',
            'hint': 'call bayspec_get_session to list the objects in this session',
        }
    if isinstance(exc, (ValueError, TypeError)):
        return {'error': str(exc), 'hint': None}

    return {'error': f'{type(exc).__name__}: {exc}', 'hint': None}
