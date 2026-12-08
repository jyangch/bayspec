"""Local spectral components shipped with bayspec.

Re-exports every additive, multiplicative, and mathematical component
defined in the submodules and tracks them in ``local_models`` for
discoverability.
"""

from .additive import *  # noqa: F403
from .mathematic import *  # noqa: F403
from .multiplicative import *  # noqa: F403
from ..model import Model


# submodules export only their models via __all__; skip the Model base imported here
local_models = {
    name: cls
    for name, cls in globals().items()
    if isinstance(cls, type) and issubclass(cls, Model) and cls is not Model
}


def list_local_models():
    """Return the names of every registered local model class."""

    return list(local_models.keys())


__all__ = [*list(local_models.keys()), 'list_local_models', 'local_models']
