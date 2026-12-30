"""Shared fixtures for MCP test modules."""

import pytest


@pytest.fixture
def anyio_backend():
    return 'asyncio'
