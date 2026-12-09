"""Model subpackages: local components, astromodels bridges, and xspec wrappers.

Top-level re-exports are kept disabled so that importing ``bayspec.model``
does not pull in xspec/astromodels at import time. Import the relevant
submodule explicitly when needed.

The three ``*xspec_state*`` functions forward to :mod:`bayspec.model.xspec` only
when XSPEC is involved, so the inference layer can snapshot and restore XSPEC
global settings without importing XSPEC itself.
"""

from contextlib import nullcontext
import sys

# from .local import *
# from .astro import *
# from .xspec import *

# keep ``from bayspec.model import *`` empty so submodules never shadow this package in ``bayspec``
__all__ = []


def capture_xspec_state():
    """Snapshot XSPEC global settings, or ``None`` when XSPEC models were never loaded."""

    xspec = sys.modules.get(f'{__name__}.xspec')

    return None if xspec is None else xspec.capture_state()


def apply_xspec_state(xspec_state):
    """Restore a :func:`capture_xspec_state` snapshot; ``None`` leaves XSPEC untouched."""

    if xspec_state is None:
        return

    from . import xspec

    xspec.apply_state(xspec_state)


def xspec_state_context(xspec_state):
    """Temporarily apply a :func:`capture_xspec_state` snapshot; ``None`` is a no-op."""

    if xspec_state is None:
        return nullcontext()

    from . import xspec

    return xspec.state_context(xspec_state)
