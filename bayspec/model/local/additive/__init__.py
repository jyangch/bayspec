"""Additive photon-spectrum components shipped with bayspec.

Re-exports all empirical and physical additive spectral models so both
``from bayspec.model.local import *`` and
``from bayspec.model.local.additive import ...`` remain fully supported.
"""

from .empirical import (
    band,
    cband,
    cpl,
    csb2pl,
    csbpl,
    dband,
    dsbpl,
    hleband,
    hlecpl,
    pl,
    sb2pl,
    sb3pl,
    sb4pl,
    sbpl,
    tsbpl,
)
from .physical import bb, eatssync, katu, mbb, uzsync, zxhsync

__all__ = [
    'band',
    'bb',
    'cband',
    'cpl',
    'csb2pl',
    'csbpl',
    'dband',
    'dsbpl',
    'eatssync',
    'hleband',
    'hlecpl',
    'katu',
    'mbb',
    'pl',
    'sb2pl',
    'sb3pl',
    'sb4pl',
    'sbpl',
    'tsbpl',
    'uzsync',
    'zxhsync',
]
