"""Physical and radiation additive photon-spectrum models shipped with bayspec.

Includes single- and multi-temperature blackbody models (``bb``, ``mbb``),
pure-Python/Numba time-evolving synchrotron models (``uzsync``, ``eatssync``),
and external radiation-kernel wrappers (``zxhsync``, ``katu``).
"""

from collections import OrderedDict
import os
from os.path import abspath, dirname
import subprocess as sp

from astropy.cosmology import Planck18
import astropy.units as u
import numba as nb
import numpy as np
import toml

from ....util.param import Cfg, Par
from ....util.prior import unif
from ....util.tools import cached_property, parse_time, validate_scalar
from ...model import Additive
from ...physics.radiation import expm1_over_x, phtspec_to_flux_density
from ...physics.synchrotron import (
    MIN_N_EATS,
    MIN_N_ENERGY,
    MIN_N_GAMMA,
    MIN_N_QUAD,
    MIN_N_RADIUS,
    calc_eatssync_electrons,
    calc_eatssync_phtspec,
    calc_uzsync_electrons,
    calc_uzsync_phtspec,
)

docs_path = dirname(dirname(dirname(dirname(abspath(__file__))))) + '/docs'


class bb(Additive):
    """Single-temperature blackbody photon spectrum."""

    def __init__(self):
        """Initialise single-temperature blackbody with log-kT and log-A."""

        self.expr = 'bb'
        self.comment = 'black-body model'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)

        self.params = OrderedDict()
        self.params[r'log$kT$'] = Par(1, unif(-2, 4))
        self.params[r'log$A$'] = Par(0, unif(-10, 10))

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the single-temperature blackbody photon flux density."""

        redshift = self.config['redshift'].value

        logKT = self.params[r'log$kT$'].value
        logA = self.params[r'log$A$'].value

        kT = 10**logKT
        Amp = 10**logA

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        zi = 1 + redshift
        E = E * zi

        # Use the identity 1/(exp(x) - 1) = exp(-x)/(1 - exp(-x)) so the
        # exponential only ever sees a non-positive argument: exp(-x) safely
        # underflows to 0 for large x instead of overflowing, while -expm1(-x)
        # keeps the small-x limit numerically stable.
        x = E / kT
        phtspec = Amp * 8.0525 * E**2 / kT**4 * np.exp(-x) / (-np.expm1(-x))

        return phtspec[0] if scalar else phtspec


class mbb(Additive):
    """Multi-color blackbody (10.3847/1538-4357/aadc07)."""

    _MBB_GAUSS_NODES, _MBB_GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(64)
    _MBB_GAUSS_NODES = _MBB_GAUSS_NODES.astype(np.float64)
    _MBB_GAUSS_WEIGHTS = _MBB_GAUSS_WEIGHTS.astype(np.float64)

    def __init__(self):
        """Initialise multi-colour blackbody: kT-range, slope ``m``, log-A."""

        self.expr = 'mbb'
        self.comment = 'multi-color black-body model'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)

        self.params = OrderedDict()
        self.params[r'log$kT_{min}$'] = Par(0, unif(-1, 3))
        self.params[r'log$kT_{max}$'] = Par(2, unif(0, 4))
        self.params[r'$m$'] = Par(0, unif(-2, 2))
        self.params[r'log$A$'] = Par(0, unif(-10, 10))

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the multi-colour blackbody via Gauss-Legendre quadrature."""

        redshift = self.config['redshift'].value

        logkTmin = self.params[r'log$kT_{min}$'].value
        logkTmax = self.params[r'log$kT_{max}$'].value
        m = self.params[r'$m$'].value
        logA = self.params[r'log$A$'].value

        Amp = 10**logA

        E = np.asarray(E, dtype=np.float64)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        phtspec = self._func_nb(
            E, redshift, logkTmin, logkTmax, m, Amp, self._MBB_GAUSS_NODES, self._MBB_GAUSS_WEIGHTS
        )

        return phtspec[0] if scalar else phtspec

    @staticmethod
    @nb.njit(cache=True)
    def _func_nb(E, redshift, logkTmin, logkTmax, m, amp, nodes, weights):

        n = E.shape[0]
        phtspec = np.empty(n, dtype=np.float64)

        if not (logkTmax > logkTmin):
            for i in range(n):
                phtspec[i] = np.nan
            return phtspec

        kTmin = 10.0**logkTmin
        kTmax = 10.0**logkTmax
        if not (kTmin > 0.0 and np.isfinite(kTmax)):
            for i in range(n):
                phtspec[i] = np.nan
            return phtspec

        zi = 1.0 + redshift
        log_ratio_T = (logkTmax - logkTmin) * np.log(10.0)
        # Smoothly evaluates (m + 1) * ln(r) / (r^(m + 1) - 1) across m = -1 (-> 1).
        inv_expm1 = 1.0 / expm1_over_x((m + 1.0) * log_ratio_T)
        base_pref = 8.0525 * amp * inv_expm1 * (kTmin ** (-2.0))

        for i in range(n):
            Ei = E[i] * zi
            if Ei <= 0.0:
                phtspec[i] = 0.0
                continue

            x_lo = Ei / kTmax
            x_max = Ei / kTmin
            if x_lo >= 700.0:
                phtspec[i] = 0.0
                continue

            if x_max <= 700.0:
                # Exact cancellation of du / log_ratio_T == 1 down to machine epsilon.
                half_u = 0.5 * log_ratio_T
                acc = 0.0
                for j in range(nodes.shape[0]):
                    t_rel = np.exp((1.0 - nodes[j]) * half_u)
                    x = x_max / t_rel
                    y = (t_rel ** (m - 1.0)) * (x * x) * np.exp(-x) / (-np.expm1(-x))
                    acc += weights[j] * y
                phtspec[i] = 0.5 * base_pref * acc
            else:
                du = log_ratio_T - np.log1p((x_max - 700.0) / 700.0)
                if du <= 0.0:
                    phtspec[i] = 0.0
                    continue
                half_u = 0.5 * du
                mid_u = np.log(700.0) - half_u
                acc = 0.0
                for j in range(nodes.shape[0]):
                    x = np.exp(half_u * nodes[j] + mid_u)
                    y = ((x_max / x) ** (m - 1.0)) * (x * x) * np.exp(-x) / (-np.expm1(-x))
                    acc += weights[j] * y
                phtspec[i] = base_pref * (half_u / log_ratio_T) * acc

        return phtspec


class uzsync(Additive):
    """Fast-cooling synchrotron emission in a decaying magnetic field.

    Implements the single-zone model of Uhm & Zhang (2014, Nature Physics,
    10, 351) and Zhang et al. (2016, ApJ, 816, 72) backed by the pure-Python
    Numba solver in :mod:`bayspec.model.physics.synchrotron`.

    With ``time_dependent=True`` (default), ``func(E, T)`` evaluates the
    spectrum at observer cooling age ``t_hat = T - t_0`` (with ``t_0`` frozen
    at ``0.0`` by default). Set ``time_dependent=False`` for single-epoch
    fitting with a free cooling age parameter ``t_hat``.

    Conventions needed to compare with the papers (see
    :func:`~bayspec.model.physics.synchrotron.calc_uzsync_phtspec`):

    - Observed flux density ``F_nu = (1+z) Gamma P'(nu') / (4 pi D_L^2)``
      with ``nu' = (1+z) nu / Gamma``, ``P'`` the comoving power per unit
      frequency of the whole shell and ``D_L`` from Planck18.
    - Radius ``R = r_start + beta (1+beta) Gamma^2 c t_hat / (1+z)``, field
      ``B = B_0 (R/r_0)^(-b)`` and injection rate ``R_inj0 (R/r_0)^q`` (s^-1).

    With ``time_dependent=True``, observer times ``T <= t_0`` and any interval
    ``time=(t1, t2)`` with ``t1 < t_0`` return NaN, so the likelihood is
    ``-inf`` there and a free ``t_0`` truncates the posterior at
    ``t_0 <= min(t1)``.
    """

    def __init__(self):
        """Initialise uzsync configs and persistent parameters."""

        self.expr = 'uzsync'
        self.comment = 'Uhm & Zhang (2014) decaying-B synchrotron model'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(1.0)
        self.config['r_0'] = Cfg(1.0e15)
        self.config['r_start'] = Cfg(1.0e14)
        self.config['log_gamma_max'] = Cfg(8.0)
        self.config['adiabatic'] = Cfg(True)
        self.config['time_dependent'] = Cfg(True)
        self.config['n_gamma'] = Cfg(200)
        self.config['n_quad'] = Cfg(16)
        self.config['n_energy'] = Cfg(120)

        self._base_pars = OrderedDict()
        self._base_pars[r'log$B_0$'] = Par(1.5, unif(0, 3))
        self._base_pars[r'$b$'] = Par(1.0, unif(0, 2.5))
        self._base_pars[r'log$\gamma_m$'] = Par(5.0, unif(2, 7))
        self._base_pars[r'log$\Gamma$'] = Par(2.5, unif(1, 3.5))
        self._base_pars[r'$p$'] = Par(2.8, unif(1.5, 6.0))
        self._base_pars[r'$q$'] = Par(0.0, unif(-2, 5))
        self._base_pars[r'log$R_{inj,0}$'] = Par(47.0, unif(40, 54))

        self._time_pars = {
            True: (r'$t_0$', Par(0.0, unif(-20, 20), frozen=True)),
            False: (r'$\hat{t}$', Par(1.0, unif(0.01, 20.0))),
        }

    def _sync_active_params(self):
        """Persist direct ``params`` slot replacements before switching time mode."""

        prev = self.__dict__.get('_cached_params')
        if not isinstance(prev, dict):
            return
        for k in self._base_pars:
            if k in prev:
                self._base_pars[k] = prev[k]
        prev_mode = self.__dict__.get('_cached_dep_params')
        if isinstance(prev_mode, (bool, np.bool_)):
            t_key, _ = self._time_pars[bool(prev_mode)]
            if t_key in prev:
                self._time_pars[bool(prev_mode)] = (t_key, prev[t_key])

    @cached_property(lambda self: self.config['time_dependent'].value)
    def params(self):
        """Return the parameter dict chosen by the ``time_dependent`` config flag."""

        mode = self.config['time_dependent'].value
        if not isinstance(mode, (bool, np.bool_)):
            raise ValueError('Invalid value for time_dependent config.')

        self._sync_active_params()
        key, par = self._time_pars[bool(mode)]
        return OrderedDict([*self._base_pars.items(), (key, par)])

    @cached_property(lambda self: self.config['redshift'].value)
    def luminosity_distance(self):
        """Luminosity distance in cm at the configured redshift (Planck18 cosmology)."""

        redshift = self.config['redshift'].value
        if redshift <= 0:
            return np.nan

        return Planck18.luminosity_distance(redshift).to(u.cm).value

    def _resolve_t_hat(self, E_arr, T):
        """Resolve observer cooling age ``t_hat`` for the configured time mode."""

        time_dependent = self.config['time_dependent'].value
        if not isinstance(time_dependent, (bool, np.bool_)):
            raise ValueError('Invalid value for time_dependent config.')

        if bool(time_dependent):
            if T is None:
                raise ValueError(
                    'T is required when time_dependent is True; '
                    'set time_dependent=False to use the t_hat parameter'
                )

            T_arr = np.asarray(T)
            if T_arr.dtype == object:
                if any(ti is None for ti in T_arr.ravel()):
                    raise ValueError(
                        'T contains None while time_dependent is True; '
                        'set time_dependent=False to use the t_hat parameter'
                    )
                T_arr = T_arr.astype(float)
            else:
                T_arr = np.asarray(T, dtype=float)

            t0 = self.params[r'$t_0$'].value
            if E_arr.ndim == 0:
                if T_arr.ndim != 0:
                    raise ValueError('E and T must have the same shape')
                return float(T_arr) - t0

            if T_arr.ndim == 0:
                return np.full_like(E_arr, float(T_arr) - t0, dtype=float)

            if E_arr.shape != T_arr.shape:
                raise ValueError('E and T must have the same shape')

            return T_arr - t0

        return float(self.params[r'$\hat{t}$'].value)

    def _valid_time_interval(self, t1, t2):

        if bool(self.config['time_dependent'].value):
            return bool(t1 >= self.params[r'$t_0$'].value)

        return True

    @cached_property(lambda self: tuple(cg.value for cg in self.config.values()))
    def _validated_cfg(self):
        """Validated static numerical and cosmology configuration dictionary."""

        log_gmax = validate_scalar('log_gamma_max', self.config['log_gamma_max'].value, float)
        return {
            'redshift': validate_scalar('redshift', self.config['redshift'].value, float, gt=0.0),
            'r_0': validate_scalar('r_0', self.config['r_0'].value, float, gt=0.0),
            'r_start': validate_scalar('r_start', self.config['r_start'].value, float, gt=0.0),
            'gamma_max': 10.0**log_gmax,
            'adiabatic': validate_scalar('adiabatic', self.config['adiabatic'].value, bool),
            'n_gamma': validate_scalar(
                'n_gamma', self.config['n_gamma'].value, int, ge=MIN_N_GAMMA
            ),
            'n_quad': validate_scalar('n_quad', self.config['n_quad'].value, int, ge=MIN_N_QUAD),
            'n_energy': validate_scalar(
                'n_energy', self.config['n_energy'].value, int, ge=MIN_N_ENERGY
            ),
        }

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the uzsync photon flux density at energies ``E`` and time ``T``."""

        E_arr = np.asarray(E, dtype=float)
        t_hat = self._resolve_t_hat(E_arr, T)
        cfg = self._validated_cfg

        B0 = 10.0 ** self.params[r'log$B_0$'].value
        b = self.params[r'$b$'].value
        gamma_m = 10.0 ** self.params[r'log$\gamma_m$'].value
        Gamma = 10.0 ** self.params[r'log$\Gamma$'].value
        p = self.params[r'$p$'].value
        q = self.params[r'$q$'].value
        R_inj0 = 10.0 ** self.params[r'log$R_{inj,0}$'].value

        return calc_uzsync_phtspec(
            E_arr,
            t_hat,
            B0,
            b,
            gamma_m,
            Gamma,
            p,
            q,
            R_inj0,
            cfg['redshift'],
            self.luminosity_distance,
            r_0=cfg['r_0'],
            r_start=cfg['r_start'],
            gamma_max=cfg['gamma_max'],
            adiabatic=cfg['adiabatic'],
            n_gamma=cfg['n_gamma'],
            n_quad=cfg['n_quad'],
            n_energy=cfg['n_energy'],
        )

    def elecspec(self, t_obs=None, gamma_min=1.0):
        r"""Return comoving electron spectra :math:`\mathrm{d}N'_e/\mathrm{d}\gamma'_e`.

        Args:
            t_obs: Observer-frame time(s) in seconds since injection start (or
                since ``t_0`` when ``time_dependent=True``). If ``None`` and
                ``time_dependent=False``, defaults to the ``t_hat`` parameter.
            gamma_min: Lower bound of the electron Lorentz-factor grid.

        Returns:
            Dict with keys ``'gamma'``, ``'Ne'``, ``'R'``, ``'B'``, ``'t_hat'``,
            and ``'N_below'`` (electrons cooled below the lowest grid edge).
        """

        cfg = self._validated_cfg
        time_dep = validate_scalar('time_dependent', self.config['time_dependent'].value, bool)

        if t_obs is None:
            if not time_dep:
                t_hat = float(self.params[r'$\hat{t}$'].value)
            else:
                raise ValueError('t_obs is required when time_dependent is True')
        else:
            t_arr = np.asarray(t_obs, dtype=float)
            t_hat = t_arr - self.params[r'$t_0$'].value if time_dep else t_arr
            if t_hat.ndim == 0:
                t_hat = float(t_hat)

        gamma_grid, Ne_grid, R_val, B_val, N_below = calc_uzsync_electrons(
            t_hat,
            10.0 ** self.params[r'log$B_0$'].value,
            self.params[r'$b$'].value,
            10.0 ** self.params[r'log$\gamma_m$'].value,
            10.0 ** self.params[r'log$\Gamma$'].value,
            self.params[r'$p$'].value,
            self.params[r'$q$'].value,
            10.0 ** self.params[r'log$R_{inj,0}$'].value,
            redshift=cfg['redshift'],
            r_0=cfg['r_0'],
            r_start=cfg['r_start'],
            gamma_max=cfg['gamma_max'],
            adiabatic=cfg['adiabatic'],
            gamma_min=gamma_min,
            n_gamma=cfg['n_gamma'],
            n_quad=cfg['n_quad'],
            return_below=True,
        )

        return {
            'gamma': gamma_grid,
            'Ne': Ne_grid,
            'R': R_val,
            'B': B_val,
            't_hat': t_hat,
            'N_below': N_below,
        }

    def flux_density(self, E, T=None, unit='mJy'):
        r"""Return synchrotron flux density :math:`F_\nu` in ``'mJy'`` or ``'cgs'``."""

        if unit not in ('mJy', 'cgs'):
            raise ValueError("unit must be 'mJy' or 'cgs'.")

        return phtspec_to_flux_density(E, self.func(E, T), unit=unit)


class eatssync(Additive):
    r"""Time-evolving spherical-shell synchrotron model with EATS integration.

    Implements the expanding-shell fast/moderately-fast-cooling synchrotron
    model with equal-arrival-time-surface (EATS) integration of Yang et al.
    (2023, ApJL, 947, L11) and Yan et al. (2024, ApJ, 962, 85), backed by
    the pure-Python Numba solver in :mod:`bayspec.model.physics.synchrotron`.

    The ``norm_mode`` config selects the electron injection normalization
    parameter: ``'rate'`` (default, decorrelated total comoving rate
    ``log$R_{inj,0}$`` in s\ :sup:`-1`), ``'Q0_cm'`` (``log$Q_0$`` in
    cm\ :sup:`-1`, matching Yan et al. 2024 Table 2 and empirically
    recovering the flux scale of Yang et al. 2023 Fig. 2b, although Yang et
    al. 2023 Table B1 labels ``Q_0`` in s\ :sup:`-1`), or ``'Q0_s'``
    (``log$Q_0$`` in s\ :sup:`-1`).

    Electrons are injected at rate ``R_inj(R) = R_inj0 (R/R_0)^q`` between
    ``R_0`` and ``R_0 + beta (1+beta) Gamma^2 c t_inj / (1+z)``, a radius ratio
    as in the original Fortran code; this differs from the reading
    ``((R - R_0)/R_0)^q`` of the Yang et al. (2023) notation whenever
    ``q != 0``. See
    :func:`~bayspec.model.physics.synchrotron.calc_eatssync_phtspec`.

    Observer times ``T <= t_0`` and any interval ``time=(t1, t2)`` with
    ``t1 < t_0`` return NaN, so the likelihood is ``-inf`` there and a free
    ``t_0`` truncates the posterior at ``t_0 <= min(t1)``. Intervals spanning
    the end of injection ``t_0 + t_inj`` need more time nodes than the default
    ``ntgrid=5``: with the default parameters (``t_inj = 3`` s), the 10-1000 keV
    photon flux over ``time=(0, 10)`` and ``(0, 30)`` s is off by 1.35% and
    3.3%, and by 0.03% and 0.3% with ``ntgrid=17``.
    """

    def __init__(self):
        """Initialise eatssync configs and persistent parameters."""

        self.expr = 'eatssync'
        self.comment = 'Yang+23 / Yan+24 EATS time-evolving synchrotron model'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(1.0)
        self.config['log_gamma_max'] = Cfg(8.0)
        self.config['theta_j'] = Cfg(None)
        self.config['adiabatic'] = Cfg(True)
        self.config['norm_mode'] = Cfg('rate')
        self.config['n_gamma'] = Cfg(180)
        self.config['n_quad'] = Cfg(12)
        self.config['n_radius'] = Cfg(120)
        self.config['n_eats'] = Cfg(48)
        self.config['n_energy'] = Cfg(120)

        self._base_pars = OrderedDict()
        self._base_pars[r'log$B_0$'] = Par(1.5, unif(-1, 4))
        self._base_pars[r'$\alpha_B$'] = Par(1.5, unif(0, 3))
        self._base_pars[r'log$\gamma_m$'] = Par(5.0, unif(2, 7))
        self._base_pars[r'log$\Gamma$'] = Par(2.2, unif(1, 3.5))
        self._base_pars[r'$p$'] = Par(3.0, unif(1.5, 6.0))
        self._base_pars[r'$t_{inj}$'] = Par(3.0, unif(0.01, 50.0))
        self._base_pars[r'$q$'] = Par(0.0, unif(-2, 10), frozen=True)
        self._base_pars[r'log$R_0$'] = Par(15.0, unif(12, 17))

        self._norm_pars = {
            'rate': (r'log$R_{inj,0}$', Par(48.0, unif(40, 56))),
            'Q0_cm': (r'log$Q_0$', Par(50.0, unif(30, 65))),
            'Q0_s': (r'log$Q_0$', Par(60.0, unif(40, 75))),
        }
        self._t0_par = Par(0.0, unif(-20, 20), frozen=True)

    def _sync_active_params(self):
        """Persist direct ``params`` slot replacements before switching norm mode."""

        prev = self.__dict__.get('_cached_params')
        if not isinstance(prev, dict):
            return
        for k in self._base_pars:
            if k in prev:
                self._base_pars[k] = prev[k]
        if r'$t_0$' in prev:
            self._t0_par = prev[r'$t_0$']
        prev_mode = self.__dict__.get('_cached_dep_params')
        if isinstance(prev_mode, str) and prev_mode in self._norm_pars:
            n_key, _ = self._norm_pars[prev_mode]
            if n_key in prev:
                self._norm_pars[prev_mode] = (n_key, prev[n_key])

    @cached_property(lambda self: self.config['norm_mode'].value)
    def params(self):
        """Return the parameter dict chosen by the ``norm_mode`` config flag."""

        mode = self.config['norm_mode'].value
        if not isinstance(mode, str) or mode not in self._norm_pars:
            raise ValueError("Invalid norm_mode config; expected 'rate', 'Q0_cm', or 'Q0_s'.")

        self._sync_active_params()
        key, par = self._norm_pars[mode]
        return OrderedDict([*self._base_pars.items(), (key, par), (r'$t_0$', self._t0_par)])

    @cached_property(lambda self: self.config['redshift'].value)
    def luminosity_distance(self):
        """Luminosity distance in cm at the configured redshift (Planck18 cosmology)."""

        redshift = self.config['redshift'].value
        if redshift <= 0:
            return np.nan

        return Planck18.luminosity_distance(redshift).to(u.cm).value

    def _get_norm_value(self):
        """Read the active linear normalization value for the configured ``norm_mode``."""

        mode = self.config['norm_mode'].value
        if mode == 'rate':
            return 10.0 ** self.params[r'log$R_{inj,0}$'].value

        return 10.0 ** self.params[r'log$Q_0$'].value

    def _resolve_t_hat(self, E_arr, T):
        """Resolve observer elapsed time ``t_hat = T - t_0`` matching ``E_arr``."""

        if T is None:
            raise ValueError('T is required for eatssync.')

        T_arr = np.asarray(T)
        if T_arr.dtype == object:
            if any(ti is None for ti in T_arr.ravel()):
                raise ValueError('T contains None; eatssync requires numeric observer times.')
            T_arr = T_arr.astype(float)
        else:
            T_arr = np.asarray(T, dtype=float)

        t0 = self.params[r'$t_0$'].value
        if E_arr.ndim == 0:
            if T_arr.ndim != 0:
                raise ValueError('E and T must have the same shape')
            return float(T_arr) - t0

        if T_arr.ndim == 0:
            return np.full_like(E_arr, float(T_arr) - t0, dtype=float)

        if E_arr.shape != T_arr.shape:
            raise ValueError('E and T must have the same shape')

        return T_arr - t0

    def _valid_time_interval(self, t1, t2):

        return bool(t1 >= self.params[r'$t_0$'].value)

    @cached_property(lambda self: tuple(cg.value for cg in self.config.values()))
    def _validated_cfg(self):
        """Validated static numerical and cosmology configuration dictionary."""

        norm_mode = self.config['norm_mode'].value
        if not isinstance(norm_mode, str) or norm_mode not in self._norm_pars:
            raise ValueError("Invalid norm_mode config; expected 'rate', 'Q0_cm', or 'Q0_s'.")
        log_gmax = validate_scalar('log_gamma_max', self.config['log_gamma_max'].value, float)
        return {
            'redshift': validate_scalar('redshift', self.config['redshift'].value, float, gt=0.0),
            'gamma_max': 10.0**log_gmax,
            'theta_j': validate_scalar(
                'theta_j', self.config['theta_j'].value, float, allow_none=True, gt=0.0, le=np.pi
            ),
            'adiabatic': validate_scalar('adiabatic', self.config['adiabatic'].value, bool),
            'norm_mode': norm_mode,
            'n_gamma': validate_scalar(
                'n_gamma', self.config['n_gamma'].value, int, ge=MIN_N_GAMMA
            ),
            'n_quad': validate_scalar('n_quad', self.config['n_quad'].value, int, ge=MIN_N_QUAD),
            'n_radius': validate_scalar(
                'n_radius', self.config['n_radius'].value, int, ge=MIN_N_RADIUS
            ),
            'n_eats': validate_scalar('n_eats', self.config['n_eats'].value, int, ge=MIN_N_EATS),
            'n_energy': validate_scalar(
                'n_energy', self.config['n_energy'].value, int, ge=MIN_N_ENERGY
            ),
        }

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the eatssync EATS photon flux density at energies ``E`` and time ``T``."""

        E_arr = np.asarray(E, dtype=float)
        t_hat = self._resolve_t_hat(E_arr, T)
        cfg = self._validated_cfg

        B0 = 10.0 ** self.params[r'log$B_0$'].value
        alpha_B = self.params[r'$\alpha_B$'].value
        gamma_m = 10.0 ** self.params[r'log$\gamma_m$'].value
        Gamma = 10.0 ** self.params[r'log$\Gamma$'].value
        p = self.params[r'$p$'].value
        t_inj = self.params[r'$t_{inj}$'].value
        q = self.params[r'$q$'].value
        R_0 = 10.0 ** self.params[r'log$R_0$'].value
        norm_val = self._get_norm_value()

        return calc_eatssync_phtspec(
            E_arr,
            t_hat,
            B0,
            alpha_B,
            gamma_m,
            Gamma,
            p,
            q,
            t_inj,
            R_0,
            norm_val,
            cfg['redshift'],
            self.luminosity_distance,
            norm_mode=cfg['norm_mode'],
            gamma_max=cfg['gamma_max'],
            theta_j=cfg['theta_j'],
            adiabatic=cfg['adiabatic'],
            n_gamma=cfg['n_gamma'],
            n_quad=cfg['n_quad'],
            n_radius=cfg['n_radius'],
            n_eats=cfg['n_eats'],
            n_energy=cfg['n_energy'],
        )

    def elecspec(self, t_obs=None, t_src=None, R=None, gamma_min=1.0):
        r"""Return comoving electron spectra :math:`\mathrm{d}N'_e/\mathrm{d}\gamma'_e`.

        Supply exactly one of ``t_obs`` (observer time in s, shifted by ``t_0``),
        ``t_src`` (source-frame elapsed time since ``R_0`` in s, as in Yan et al.
        2024 Fig. 2d), or ``R`` (shell radius in cm, strictly ``> R_0``).

        Returns:
            Dict with keys ``'gamma'``, ``'Ne'``, ``'R'``, ``'B'``, ``'t_src'``,
            and ``'N_below'`` (electrons cooled below the lowest grid edge).
        """

        cfg = self._validated_cfg

        n_given = sum(arg is not None for arg in (t_obs, t_src, R))
        if n_given != 1:
            raise ValueError('Provide exactly one of t_obs, t_src, or R.')

        if t_obs is not None:
            coord_arr = np.asarray(t_obs, dtype=float) - self.params[r'$t_0$'].value
            coord = float(coord_arr) if coord_arr.ndim == 0 else coord_arr
            coord_type = 't_obs'
        elif t_src is not None:
            coord = t_src
            coord_type = 't_src'
        else:
            coord = R
            coord_type = 'R'

        gamma_grid, Ne_grid, R_val, B_val, t_src_val, N_below = calc_eatssync_electrons(
            coord,
            10.0 ** self.params[r'log$B_0$'].value,
            self.params[r'$\alpha_B$'].value,
            10.0 ** self.params[r'log$\gamma_m$'].value,
            10.0 ** self.params[r'log$\Gamma$'].value,
            self.params[r'$p$'].value,
            self.params[r'$q$'].value,
            self.params[r'$t_{inj}$'].value,
            10.0 ** self.params[r'log$R_0$'].value,
            self._get_norm_value(),
            redshift=cfg['redshift'],
            norm_mode=cfg['norm_mode'],
            gamma_max=cfg['gamma_max'],
            adiabatic=cfg['adiabatic'],
            gamma_min=gamma_min,
            n_gamma=cfg['n_gamma'],
            n_quad=cfg['n_quad'],
            coord_type=coord_type,
            return_below=True,
        )

        return {
            'gamma': gamma_grid,
            'Ne': Ne_grid,
            'R': R_val,
            'B': B_val,
            't_src': t_src_val,
            'N_below': N_below,
        }

    def flux_density(self, E, T=None, unit='mJy'):
        r"""Return EATS synchrotron flux density :math:`F_\nu` in ``'mJy'`` or ``'cgs'``."""

        if unit not in ('mJy', 'cgs'):
            raise ValueError("unit must be 'mJy' or 'cgs'.")

        return phtspec_to_flux_density(E, self.func(E, T), unit=unit)

    def lightcurve(self, response_list, time_list, t_obs):
        """Return model-predicted detector count-rate spectra across ``t_obs``.

        Evaluates every valid epoch in ``t_obs`` in a single batched pass over
        the shared electron-cooling grid before folding each epoch through its
        nearest response matrix in ``response_list``. Epochs with ``t - t_0 <= 0``
        yield all-NaN arrays without affecting valid epochs.
        """

        if len(response_list) == 0 or len(response_list) != len(time_list):
            raise ValueError('response_list and time_list must be non-empty with equal length.')

        t_obs_arr = np.atleast_1d(np.asarray(t_obs, dtype=float))
        if t_obs_arr.ndim != 1:
            raise ValueError('t_obs must be a scalar or 1D sequence of observer times.')
        if t_obs_arr.size == 0:
            return []

        # Normalise scalar or (t1, t2) interval entries to (lo, hi) bounds.
        bounds = []
        for entry in time_list:
            parsed = parse_time(entry)
            if parsed is None:
                raise ValueError('time_list entries must be finite scalars or (t1, t2) intervals.')
            bounds.append(parsed if isinstance(parsed, tuple) else (parsed, parsed))
        bounds_arr = np.asarray(bounds, dtype=float)
        lo, hi = bounds_arr[:, 0], bounds_arr[:, 1]
        mid = 0.5 * (lo + hi)

        # Match epochs inside [lo, hi] first (distance 0), breaking ties by midpoint distance.
        dist_edge = np.maximum(
            0.0, np.maximum(lo[None, :] - t_obs_arr[:, None], t_obs_arr[:, None] - hi[None, :])
        )
        dist_mid = np.abs(t_obs_arr[:, None] - mid[None, :])
        idx = np.lexsort((dist_mid.T, dist_edge.T), axis=0)[0]

        t0 = self.params[r'$t_0$'].value
        valid_mask = np.isfinite(t_obs_arr) & ((t_obs_arr - t0) > 0.0)

        negrid = 5
        scale = np.linspace(0.0, 1.0, negrid, dtype=float)

        egrids = []
        tgrids = []
        valid_entries = []
        for pos, (ti, j, is_valid) in enumerate(zip(t_obs_arr, idx, valid_mask, strict=False)):
            if not is_valid:
                continue
            ebin = response_list[j].phbin
            eg = ebin[:, [0]] + (ebin[:, [1]] - ebin[:, [0]]) * scale
            np.maximum(eg, 1.0e-10, out=eg)
            eg_flat = eg.ravel()
            egrids.append(eg_flat)
            tgrids.append(np.full_like(eg_flat, ti, dtype=float))
            valid_entries.append((pos, ebin.shape[0], j))

        lc = [np.full(response_list[j].drm.shape[1], np.nan, dtype=float) for j in idx]
        if not valid_entries:
            return lc

        flat_phtflux = self.integ(np.concatenate(egrids), np.concatenate(tgrids), negrid)

        offset = 0
        for pos, nebin, j in valid_entries:
            phtflux = flat_phtflux[offset : offset + nebin]
            offset += nebin
            lc[pos] = np.dot(phtflux, response_list[j].drm)

        return lc


class zxhsync(Additive):
    """Time-dependent synchrotron model (ZXH provider, reads an external ``.o`` kernel)."""

    def __init__(self):
        """Initialise ZXH synchrotron: magnetic, electron, jet, injection."""

        self.expr = 'zxhsync'
        self.comment = "zxh's synchrotron model"

        self.mo_prefix = docs_path + '/zxhsync'
        self.mo_dir = self.mo_prefix + '/spec_lc_ele_z_dL_gm_gmax_injpl_v2.o'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(1.0)
        self.config['max_time'] = Cfg(26.0)
        self.config['zero_offset'] = Cfg(0.0)
        self.config['spec_prec'] = Cfg(2)
        self.config['temp_prec'] = Cfg(25)

        self.params = OrderedDict()
        self.params[r'log$B_0$'] = Par(1, unif(0, 2))
        self.params[r'$\alpha_B$'] = Par(2, unif(0, 3))
        self.params[r'log$\gamma_{min}$'] = Par(5, unif(3, 7))
        self.params[r'log$\gamma_{max}$'] = Par(7, unif(5, 9))
        self.params[r'log$\Gamma$'] = Par(2, unif(1, 3))
        self.params[r'$p$'] = Par(2, unif(1.5, 3.5))
        self.params[r'$t_{inj}$'] = Par(10, unif(-0.5, 26.00))
        self.params[r'$q$'] = Par(5, unif(0, 10))
        self.params[r'log$R_0$'] = Par(15, unif(12, 17))
        self.params[r'log$Q_0$'] = Par(40, unif(30, 50))

    def func(self, E, T, O=None):  # noqa: E741
        """Return the ZXH synchrotron spectrum via the external kernel."""

        logB0 = self.params[r'log$B_0$'].value
        alphaB = self.params[r'$\alpha_B$'].value
        loggamma_min = self.params[r'log$\gamma_{min}$'].value
        loggamma_max = self.params[r'log$\gamma_{max}$'].value
        logGamma = self.params[r'log$\Gamma$'].value
        p = self.params[r'$p$'].value
        tinj = self.params[r'$t_{inj}$'].value
        q = self.params[r'$q$'].value
        logR0 = self.params[r'log$R_0$'].value
        logQ0 = self.params[r'log$Q_0$'].value  # in unit of s^-1

        B0 = 10**logB0
        gamma_min = 10**loggamma_min
        gamma_max = 10**loggamma_max
        Gamma = 10**logGamma
        R0 = 10**logR0
        Q0 = 10**logQ0

        B0_str = str(B0)
        alphaB_str = str(alphaB)
        gamma_min_str = str(gamma_min)
        gamma_max_str = str(gamma_max)
        Gamma_str = str(Gamma)
        p_str = str(p)

        zero_dt_str = '{:.4f}'.format(self.config['zero_offset'].value)
        tinj_str = str(tinj)
        q_str = str(q)
        max_time_str = '{:.4f}'.format(self.config['max_time'].value)
        R0_str = str(R0)
        Q0_str = str(Q0)
        z_str = '{:.4f}'.format(self.config['redshift'].value)
        dL_str = f'{self.luminosity_distance:.4e}'
        spec_prec_str = '{:.2f}'.format(self.config['spec_prec'].value)
        temp_prec_str = '{:.2f}'.format(self.config['temp_prec'].value)

        E = np.asarray(E)
        E_scalar = E.ndim == 0
        if E_scalar:
            E = E[np.newaxis]

        T = np.asarray(T)
        T_scalar = T.ndim == 0
        if T_scalar:
            T = T[np.newaxis]

        if E_scalar == T_scalar:
            if E.shape != T.shape:
                raise ValueError('E and T must have the same shape')
            else:
                scalar = E_scalar
        else:
            raise ValueError('E and T must both be scalars or both be arrays')

        phtspec = np.zeros_like(E, dtype=float)

        for Ti in set(T):
            idx = np.where(Ti == T)[0]
            t_obs_str = str(Ti)
            E_str = ' '.join([str(Ei) for Ei in E[idx]])
            n_str = str(len(E[idx]))
            it_str = '0'
            ielec_str = '0'

            cmd = (
                self.mo_dir
                + ' '
                + self.mo_prefix
                + ' '
                + B0_str
                + ' '
                + alphaB_str
                + ' '
                + gamma_min_str
                + ' '
                + gamma_max_str
                + ' '
                + Gamma_str
                + ' '
                + p_str
                + ' '
                + t_obs_str
                + ' '
                + zero_dt_str
                + ' '
                + tinj_str
                + ' '
                + q_str
                + ' '
                + max_time_str
                + ' '
                + R0_str
                + ' '
                + Q0_str
                + ' '
                + z_str
                + ' '
                + dL_str
                + ' '
                + n_str
                + ' '
                + it_str
                + ' '
                + ielec_str
                + ' '
                + spec_prec_str
                + ' '
                + temp_prec_str
                + ' '
                + E_str
            )

            process = sp.Popen(
                cmd, shell=True, stdout=sp.PIPE, stderr=sp.PIPE, universal_newlines=True
            )
            (out, err) = process.communicate()
            Fd_str = out.split()
            if out == '' or len(Fd_str) != len(E[idx]):
                print('+++++ Error Message +++++')
                print('out: ', out)
                print('err: ', err)
                print('cmd: ', cmd)
                print('+++++ +++++++++++++ +++++')
                raise RuntimeError('ZXHSYNC model execution failed')
            Fd = np.array([float(Fdi) for Fdi in Fd_str])  # in unit of mJy
            Fv = (
                Fd / (E[idx] * 1.6022e-9) / (6.62607e-34 * 6.2415e15) / 1.0e26
            )  # in unit of photons/s/cm^2/keV
            phtspec[idx] = Fv

        return phtspec[0] if scalar else phtspec

    @property
    def luminosity_distance(self):
        """Luminosity distance in cm at the configured redshift (Planck18 cosmology)."""

        return Planck18.luminosity_distance(self.config['redshift'].value).to(u.cm).value

    def elecspec(self, ielec_list=None):
        """
        Generate the electron spectrum for each step
        ielec_list: list of steps
        return: list of electron spectra
        """
        logB0 = self.params[r'log$B_0$'].value
        alphaB = self.params[r'$\alpha_B$'].value
        loggamma_min = self.params[r'log$\gamma_{min}$'].value
        loggamma_max = self.params[r'log$\gamma_{max}$'].value
        logGamma = self.params[r'log$\Gamma$'].value
        p = self.params[r'$p$'].value
        tinj = self.params[r'$t_{inj}$'].value
        q = self.params[r'$q$'].value
        logR0 = self.params[r'log$R_0$'].value
        logQ0 = self.params[r'log$Q_0$'].value  # in unit of s^-1

        B0 = 10**logB0
        gamma_min = 10**loggamma_min
        gamma_max = 10**loggamma_max
        Gamma = 10**logGamma
        R0 = 10**logR0
        Q0 = 10**logQ0

        B0_str = str(B0)
        alphaB_str = str(alphaB)
        gamma_min_str = str(gamma_min)
        gamma_max_str = str(gamma_max)
        Gamma_str = str(Gamma)
        p_str = str(p)

        zero_dt_str = '{:.4f}'.format(self.config['zero_offset'].value)
        tinj_str = str(tinj)
        q_str = str(q)
        max_time_str = '{:.4f}'.format(self.config['max_time'].value)
        R0_str = str(R0)
        Q0_str = str(Q0)
        z_str = '{:.4f}'.format(self.config['redshift'].value)
        dL_str = f'{self.luminosity_distance:.4e}'
        spec_prec_str = '{:.2f}'.format(self.config['spec_prec'].value)
        temp_prec_str = '{:.2f}'.format(self.config['temp_prec'].value)

        t_obs_str = '1.0'
        n_str = '0'
        it_str = '0'

        if ielec_list is None:
            ielec_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

        beta = np.sqrt(Gamma**2 - 1) / Gamma
        tobspre = self.config['zero_offset'].value
        tobs0 = R0 * (1 - beta) * (1 + 0.36) / beta / 3e10
        tobsmax = self.config['max_time'].value
        Rmax = 3e10 * beta * (tobsmax + tobs0 + tobspre) / (1 + 0.36) / (1 - beta)

        elec_spec = []

        for ielec in ielec_list:
            Rn = 10 ** (np.log10(R0) + (ielec - 1) * np.log10(Rmax / R0) / 399)
            tn = (Rn - R0) / beta / 3e10

            ielec_str = str(ielec)

            cmd = (
                self.mo_dir
                + ' '
                + self.mo_prefix
                + ' '
                + B0_str
                + ' '
                + alphaB_str
                + ' '
                + gamma_min_str
                + ' '
                + gamma_max_str
                + ' '
                + Gamma_str
                + ' '
                + p_str
                + ' '
                + t_obs_str
                + ' '
                + zero_dt_str
                + ' '
                + tinj_str
                + ' '
                + q_str
                + ' '
                + max_time_str
                + ' '
                + R0_str
                + ' '
                + Q0_str
                + ' '
                + z_str
                + ' '
                + dL_str
                + ' '
                + n_str
                + ' '
                + it_str
                + ' '
                + ielec_str
                + ' '
                + spec_prec_str
                + ' '
                + temp_prec_str
            )

            process = sp.Popen(
                cmd, shell=True, stdout=sp.PIPE, stderr=sp.PIPE, universal_newlines=True
            )
            (out, err) = process.communicate()
            ge_str = out.split()[::2]
            Ne_str = out.split()[1::2]
            if err != '':
                print('+++++ Error Message +++++')
                print('out: ', out)
                print('err: ', err)
                print('cmd: ', cmd)
                print('+++++ +++++++++++++ +++++')
                raise RuntimeError('ZXHSYNC model execution failed')
            ge = np.array([float(gei) for gei in ge_str])
            Ne = np.array([float(Nei) for Nei in Ne_str])

            elec_spec.append({'nstep': ielec, 'Rn': Rn, 'tn': tn, 'ge': ge, 'Ne': Ne})

        return elec_spec

    def lightcurve(self, response_list, time_list, tarr):
        """
        Generate the model-predicted counts spectrum for each time
        response_list: list of response files
        time_list: list of times
        tarr: time array of the light curve
        return: list of model-predicted counts spectrum for each time
        """
        idx = np.argmin(np.abs(tarr[:, None] - time_list), axis=1)

        lc = []
        for i, j in enumerate(idx):
            ctsrate, _ = self.convolve_response(response_list[j], tarr[i])
            lc.append(ctsrate)

        return lc


class katu(Additive):
    """External KATU provider invoked through a TOML-configured subprocess."""

    def __init__(self):
        """Initialise KATU wrapper: load TOML, expose jet/injection params."""

        self.expr = 'katu'
        self.comment = 'katu model'

        self.pwd = os.getcwd()
        self.mo_prefix = docs_path + '/katu'
        self.mo_dir = self.mo_prefix + '/GRB_MZ'
        self.cfg_dir = self.mo_prefix + '/prompt.toml'

        with open(self.cfg_dir) as f_obj:
            self.mo_cfg = toml.load(f_obj)

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(1.0)
        self.config['t_obs_start'] = Cfg(0)
        self.config['t_obs_end'] = Cfg(20)

        self.params = OrderedDict()
        self.params[r'log$B_0$'] = Par(1, unif(0, 2))
        self.params[r'$\alpha_B$'] = Par(1, unif(0, 3))
        self.params[r'log$\gamma_{min}$'] = Par(5, unif(3, 7))
        self.params[r'log$\Gamma$'] = Par(2, unif(1, 3))
        self.params[r'$p$'] = Par(3, unif(1.5, 3.5))
        self.params[r'$t_{inj}$'] = Par(10, unif(0, 20))
        self.params[r'log$R_0$'] = Par(15, unif(12, 17))
        self.params[r'log$Q_0$'] = Par(40, unif(30, 50))

    def func(self, E, T, O=None):  # noqa: E741
        """Return the KATU photon spectrum via the external binary."""

        redshift = self.config['redshift'].value
        t_obs_start = self.config['t_obs_start'].value
        t_obs_end = self.config['t_obs_end'].value

        self.set_cfg('Flux.z', redshift)
        self.set_cfg('General.t_obs_start', t_obs_start)
        self.set_cfg('General.t_obs_end', t_obs_end)

        logB0 = self.params[r'log$B_0$'].value
        alphaB = self.params[r'$\alpha_B$'].value
        loggamma_min = self.params[r'log$\gamma_{min}$'].value
        logGamma = self.params[r'log$\Gamma$'].value
        p = self.params[r'$p$'].value
        tinj = self.params[r'$t_{inj}$'].value
        logR0 = self.params[r'log$R_0$'].value
        logQ0 = self.params[r'log$Q_0$'].value

        self.set_cfg('Prompt.B_0', logB0)
        self.set_cfg('Prompt.alpha', alphaB)
        self.set_cfg('Prompt.prompt_gmin', loggamma_min)
        self.set_cfg('Prompt.Gamma_init', logGamma)
        self.set_cfg('Prompt.prompt_p', p)
        self.set_cfg('Prompt.t_inj', tinj)
        self.set_cfg('Prompt.R_0', logR0)
        self.set_cfg('Prompt.Q_0', logQ0)

        with open(self.cfg_dir, 'w') as f_obj:
            toml.dump(self.mo_cfg, f_obj)

        E = np.asarray(E)
        E_scalar = E.ndim == 0
        if E_scalar:
            E = E[np.newaxis]

        T = np.asarray(T)
        T_scalar = T.ndim == 0
        if T_scalar:
            T = T[np.newaxis]

        if E_scalar == T_scalar:
            if E.shape != T.shape:
                raise ValueError('E and T must have the same shape')
            else:
                scalar = E_scalar
        else:
            raise ValueError('E and T must both be scalars or both be arrays')

        E_list = [str(Ei) for Ei in E]
        T_list = [str(Ti) for Ti in T]

        E_split_list = [E_list[i : i + 10000] for i in range(0, len(E_list), 10000)]
        T_split_list = [T_list[i : i + 10000] for i in range(0, len(T_list), 10000)]

        os.chdir(self.mo_prefix)

        sed_split_list = []
        for E_split, T_split in zip(E_split_list, T_split_list, strict=False):
            cmd = [self.mo_dir, 'prompt.toml', '--energy', *E_split, '--time', *T_split]
            process = sp.Popen(
                cmd, shell=False, stdout=sp.PIPE, stderr=sp.PIPE, universal_newlines=True
            )
            (out, err) = process.communicate()
            if out == '':
                print('+++++ Error Message +++++')
                print('out: ', out)
                print('err: ', err)
                print('cmd: ', cmd)
                print('+++++ +++++++++++++ +++++')
                raise RuntimeError('Katu model execution failed')
            sed_split = np.array([float(val) for val in out.split()[3::4]])
            sed_split_list.append(sed_split)

        os.chdir(self.pwd)

        sed = np.concatenate(sed_split_list)  # in unit of erg/cm^2/s
        phtspec = sed / (E * E * 1.60218e-9)  # in unit of photons/s/cm^2/keV

        return phtspec[0] if scalar else phtspec

    def set_cfg(self, key, value):
        """Set a nested KATU TOML key ``a.b.c`` in ``mo_cfg`` to ``value``."""

        key_list = key.split('.')
        n_key = len(key_list)

        cfg_ = self.mo_cfg
        for i, key_i in enumerate(key_list):
            assert key_i in cfg_, f'no key ({key_i}) in cfg'
            if i < n_key - 1:
                cfg_ = cfg_[key_i]
            else:
                cfg_[key_i] = value


__all__ = [
    'bb',
    'eatssync',
    'katu',
    'mbb',
    'uzsync',
    'zxhsync',
]
