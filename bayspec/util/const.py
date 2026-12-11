"""CODATA 2018 physical constants and unit conversions in CGS.

The single source for constants shared across layers: the model base class,
the local models and the physics kernels all read them from here. The module
imports nothing, so reading a constant never loads heavier code.
"""

#: Speed of light in vacuum, cm s^-1.
C_LIGHT = 2.99792458e10
#: Electron mass, g.
M_ELECTRON = 9.1093837015e-28
#: Elementary charge, esu.
Q_ELECTRON = 4.803204712570263e-10
#: Thomson cross section, cm^2.
SIGMA_T = 6.6524587321e-25
#: Planck constant, erg s.
H_PLANCK = 6.62607015e-27

#: Photon energy conversion, erg per keV.
KEV_TO_ERG = 1.602176634e-9
#: Photon frequency per unit energy, Hz per keV.
KEV_TO_HZ = KEV_TO_ERG / H_PLANCK
#: Photon wavelength times energy, keV Angstrom.
HC_KEV_ANGSTROM = H_PLANCK * C_LIGHT / KEV_TO_ERG * 1.0e8
#: Flux density conversion, mJy per erg s^-1 cm^-2 Hz^-1.
ERG_S_CM2_HZ_TO_MJY = 1.0e26
