r"""Build the packaged photoelectric cross-section tables (``xsect_*.npz``).

Above 0.1 keV each table is the astromodels FITS table (see README.md) as is.
The astromodels tables stop at 0.1 keV, so the grid is extended down to 1 eV
with the same logarithmic step, using cross sections derived from the XSPEC
models (HEASoft 6.34 through ``xspec_models_cxc``) with the matching abundance
table and the ``vern`` cross sections, which reproduce the astromodels tables
to about 1e-6 (median) above 0.1 keV.

Each cross section is :math:`\sigma(E) = -\ln T / N_H` in units of
``1e-22 cm^2`` per H atom, where ``T`` is the XSPEC transmission averaged over
two bins of relative width ``1e-5`` around ``E`` and ``N_H`` (in ``1e22 cm^-2``)
is picked per energy to keep ``T`` near ``1/e``. Energies where XSPEC transmits
everything get ``sigma = 0``.

Run from this directory with HEASoft initialised: ``python fits_to_npz.py``.
"""

from astropy.io import fits
import numpy as np
import xspec_models_cxc as xsp

LOWEST_ENERGY = 0.001  # keV
JOIN_TOLERANCE = 1e-3
NH_GRID = np.logspace(-8, 3, 89)  # 1e22 cm^-2
BIN_HALF_WIDTH = 1e-5

TABLES = (
    ('phabs', 'angr', 'phabs'),
    ('phabs', 'aspl', 'phabs'),
    ('tbabs', 'angr', 'TBabs'),
    ('tbabs', 'aspl', 'TBabs'),
    ('tbabs', 'wilm', 'TBabs'),
    ('wabs', 'angr', 'wabs'),
)


def read_fits_table(path):
    """Read the ``ENERGY`` and ``SIGMA`` columns from an astromodels FITS table."""

    with fits.open(path) as fxs:
        dxs = fxs[1].data
        energy = np.array(dxs['ENERGY'], dtype=np.float64)
        sigma = np.array(dxs['SIGMA'], dtype=np.float64)

    return energy, sigma


def build_low_energy_grid(energy):
    """Extend the log-spaced ``energy`` grid down to ``LOWEST_ENERGY``."""

    step = np.log(energy[-1] / energy[0]) / (len(energy) - 1)
    nstep = int(np.floor(np.log(energy[0] / LOWEST_ENERGY) / step))

    return energy[0] * np.exp(-step * np.arange(nstep, 0, -1))


def calc_xspec_sigma(model, energy):
    """Return the XSPEC cross section at ``energy`` in ``1e-22 cm^2`` per H atom."""

    edges = (energy[:, None] * [1 - BIN_HALF_WIDTH, 1, 1 + BIN_HALF_WIDTH]).ravel()
    model_fn = getattr(xsp, model)

    trans = np.array(
        [np.asarray(model_fn(pars=[nh], energies=edges), dtype=np.float64) for nh in NH_GRID]
    )
    trans = 0.5 * (trans[:, 0::3] + trans[:, 1::3])

    with np.errstate(divide='ignore'):
        depth = -np.log(trans)
    best = np.argmin(np.abs(depth - 1), axis=0)
    sigma = depth[best, np.arange(len(energy))] / NH_GRID[best]

    return np.where(trans[-1] >= 1.0, 0.0, sigma)


def build_table(name, abund, model):
    """Build and save one extended ``xsect_<name>_<abund>.npz`` table."""

    energy, sigma = read_fits_table(f'./xsect_{name}_{abund}.fits')

    xsp.abundance(abund)
    xsp.cross_section('vern')
    low_energy = build_low_energy_grid(energy)
    low_sigma = calc_xspec_sigma(model, np.r_[low_energy, energy[0]])

    join_error = abs(low_sigma[-1] / sigma[0] - 1)
    if join_error > JOIN_TOLERANCE:
        raise ValueError(
            f'{name}_{abund}: XSPEC and astromodels differ by {join_error:.2e} at 0.1 keV'
        )

    np.savez_compressed(
        f'./xsect_{name}_{abund}.npz',
        energy=np.r_[low_energy, energy],
        sigma=np.r_[low_sigma[:-1], sigma],
    )
    print(
        f'xsect_{name}_{abund}.npz: {len(low_energy)} points below 0.1 keV, join {join_error:.1e}'
    )


if __name__ == '__main__':
    xsp.chatter(0)
    for table in TABLES:
        build_table(*table)
