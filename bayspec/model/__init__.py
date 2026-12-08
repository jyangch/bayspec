"""Model subpackages: local components, astromodels bridges, and xspec wrappers.

Top-level re-exports are kept disabled so that importing ``bayspec.model``
does not pull in xspec/astromodels at import time. Import the relevant
submodule explicitly when needed.
"""

# from .local import *
# from .astro import *
# from .xspec import *

# keep ``from bayspec.model import *`` empty so submodules never shadow this package in ``bayspec``
__all__ = []
