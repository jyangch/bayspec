"""Capture and restore the process-global XSPEC settings.

XSPEC keeps its abundance table, photoelectric cross-section table, and
cosmology in process-global state. These helpers snapshot that state so
worker processes and replayed posterior evaluations run under the settings
of the original fit. The module is light on purpose: it never imports
``xspec_models_cxc`` itself, reading the state only when
:mod:`bayspec.model.xspec` is already loaded, so callers that do not use
XSPEC models do not need XSPEC installed.
"""

from contextlib import contextmanager
import sys


def capture_xspec_state():
    """Snapshot loaded XSPEC abundance, cross-section, and cosmology settings.

    Returns:
        ``(abund, xsect, cosmo)`` when :mod:`bayspec.model.xspec` has been
        imported and its settings can be read, otherwise ``None``.
    """

    xsp_mod = sys.modules.get('bayspec.model.xspec')
    if xsp_mod is None:
        return None
    try:
        return (xsp_mod.abund(), xsp_mod.xsect(), dict(xsp_mod.cosmo()))
    except (
        Exception
    ):  # NOTE: an unreadable XSPEC state must not block pickling or posterior snapshots
        return None


def apply_xspec_state(xspec_state):
    """Restore XSPEC global settings when ``xspec_state`` is provided.

    Args:
        xspec_state: A snapshot from :func:`capture_xspec_state`, or ``None``
            to leave XSPEC untouched (and unimported).
    """

    if xspec_state is None:
        return
    from . import xspec as xsp_mod

    with xsp_mod._XSPEC_LOCK:
        ab, xs, co = xspec_state
        if xsp_mod.abund() != ab:
            xsp_mod.abund(ab)
        if xsp_mod.xsect() != xs:
            xsp_mod.xsect(xs)
        if xsp_mod.cosmo() != co:
            xsp_mod.cosmo(co)


@contextmanager
def xspec_state_context(xspec_state):
    """Temporarily apply ``xspec_state`` while holding the process XSPEC lock.

    Args:
        xspec_state: A snapshot from :func:`capture_xspec_state`, or ``None``
            for a no-op context.
    """

    if xspec_state is None:
        yield
        return

    from . import xspec as xsp_mod

    with xsp_mod._XSPEC_LOCK:
        prev = capture_xspec_state()
        apply_xspec_state(xspec_state)
        try:
            yield
        finally:
            apply_xspec_state(prev)
