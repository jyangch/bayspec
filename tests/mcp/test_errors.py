"""Tests for ``bayspec.mcp.server.explain_error``."""

import pytest

pytest.importorskip('mcp.server.fastmcp')

from bayspec.mcp.server import explain_error

pytestmark = pytest.mark.mcp


def test_file_not_found_hint():
    out = explain_error(FileNotFoundError(2, 'No such file', '/x/a.pha'))
    assert '/x/a.pha' in out['error'] and 'inspect_files' in out['hint']


def test_file_not_found_without_filename():
    out = explain_error(FileNotFoundError('missing thing'))
    assert 'missing thing' in out['error']


def test_value_error_passthrough():
    out = explain_error(ValueError('notc outside response'))
    assert out == {'error': 'notc outside response', 'hint': None}


def test_key_error_is_readable():
    out = explain_error(KeyError('fit9'))
    assert out['error'] == "unknown name 'fit9'" and 'get_session' in out['hint']


def test_unknown_exception_has_no_traceback():
    out = explain_error(RuntimeError('boom'))
    assert out['error'] == 'RuntimeError: boom' and 'Traceback' not in out['error']
