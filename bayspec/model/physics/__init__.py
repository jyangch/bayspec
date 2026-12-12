"""Pure-physics numerical kernels decoupled from bayspec model wrappers.

Organized bottom-up into three composable layers:
    - :mod:`.radiation`: CGS constants, single-electron synchrotron ``F(x)``
      lookup table, and comoving synchrotron power convolution.
    - :mod:`.electrons`: Exact analytic-split comoving electron continuity
      solver under radiative and adiabatic cooling.
    - :mod:`.synchrotron`: One-zone (``uzsync``) and spherical-shell EATS
      (``eatssync``) observer-frame spectrum calculators.
"""

from .electrons import (
    convert_injection_norm,
    convert_tobs_to_radius,
    solve_electron_distribution,
)
from .radiation import (
    C_LIGHT,
    ERG_S_CM2_HZ_TO_MJY,
    H_PLANCK,
    KEV_TO_ERG,
    KEV_TO_HZ,
    M_ELECTRON,
    MIN_N_EATS,
    MIN_N_ENERGY,
    MIN_N_GAMMA,
    MIN_N_QUAD,
    MIN_N_RADIUS,
    Q_ELECTRON,
    SIGMA_T,
    SYNCHROTRON_COOL_CONST,
    SYNCHROTRON_NU_C_CONST,
    SYNCHROTRON_POWER_CONST,
    build_synchrotron_F_table,
    compute_comoving_power,
    eval_synchrotron_F,
    get_gauss_legendre_unit,
    get_synchrotron_F_table,
    phtspec_to_flux_density,
)
from .synchrotron import (
    calc_eatssync_electrons,
    calc_eatssync_flux_density,
    calc_eatssync_phtspec,
    calc_uzsync_electrons,
    calc_uzsync_flux_density,
    calc_uzsync_phtspec,
)

__all__ = [
    'C_LIGHT',
    'ERG_S_CM2_HZ_TO_MJY',
    'H_PLANCK',
    'KEV_TO_ERG',
    'KEV_TO_HZ',
    'MIN_N_EATS',
    'MIN_N_ENERGY',
    'MIN_N_GAMMA',
    'MIN_N_QUAD',
    'MIN_N_RADIUS',
    'M_ELECTRON',
    'Q_ELECTRON',
    'SIGMA_T',
    'SYNCHROTRON_COOL_CONST',
    'SYNCHROTRON_NU_C_CONST',
    'SYNCHROTRON_POWER_CONST',
    'build_synchrotron_F_table',
    'calc_eatssync_electrons',
    'calc_eatssync_flux_density',
    'calc_eatssync_phtspec',
    'calc_uzsync_electrons',
    'calc_uzsync_flux_density',
    'calc_uzsync_phtspec',
    'compute_comoving_power',
    'convert_injection_norm',
    'convert_tobs_to_radius',
    'eval_synchrotron_F',
    'get_gauss_legendre_unit',
    'get_synchrotron_F_table',
    'phtspec_to_flux_density',
    'solve_electron_distribution',
]
