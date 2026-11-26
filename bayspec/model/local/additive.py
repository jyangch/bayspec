"""Additive photon-spectrum components shipped with bayspec.

Each class implements a concrete analytic family (power-law, cutoff
power-law, Band function, blackbody, synchrotron, etc.) and returns the
photon flux density :math:`N(E, T)` from :meth:`func`. Most components
expose a ``vfv_peak`` configuration flag that switches between
peak-energy and break-energy parameterizations, and every component
accepts an optional ``redshift`` configuration that blueshifts ``E`` by
``1 + redshift`` before evaluation.
"""

from collections import OrderedDict
import os
from os.path import abspath, dirname
import subprocess as sp

from astropy.cosmology import Planck18
import astropy.units as u
import numba as nb
import numpy as np
from scipy.optimize import brentq
import toml

from ...util.param import Cfg, Par
from ...util.prior import unif
from ...util.tools import cached_property
from ..model import Additive
from ..physics.synchrotron import (
    ERG_S_CM2_HZ_TO_MJY,
    H_PLANCK,
    calc_eatssync_electrons,
    calc_eatssync_phtspec,
    calc_uzsync_electrons,
    calc_uzsync_phtspec,
)

docs_path = dirname(dirname(dirname(abspath(__file__)))) + '/docs'


class pl(Additive):
    """Single power-law photon spectrum."""

    def __init__(self):
        """Initialise power-law with spectral index and log-normalisation."""

        self.expr = 'pl'
        self.comment = 'power-law model'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)
        self.config['pivot_energy'] = Cfg(1.0)

        self.params = OrderedDict()
        self.params[r'$\alpha$'] = Par(0, unif(-10, 10))
        self.params[r'log$A$'] = Par(0, unif(-10, 10))

    def func(self, E, T=None, O=None):  # noqa: E741
        r"""Return the power-law photon flux density :math:`A (E/E_0)^\alpha`."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value

        alpha = self.params[r'$\alpha$'].value

        logA = self.params[r'log$A$'].value
        Amp = 10**logA

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        zi = 1 + redshift
        E = E * zi

        phtspec = Amp * (E / epiv) ** alpha

        return phtspec[0] if scalar else phtspec


class cpl(Additive):
    """Power law with an exponential high-energy cutoff (``vfv_peak`` aware)."""

    def __init__(self):
        """Initialise cutoff power-law; parameters switch on ``vfv_peak`` config."""

        self.expr = 'cpl'
        self.comment = 'power-law model with high-energy cutoff'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)
        self.config['pivot_energy'] = Cfg(1.0)
        self.config['vfv_peak'] = Cfg(True)

    @cached_property(lambda self: self.config['vfv_peak'].value)
    def params(self):
        """Return the parameter dict chosen by the ``vfv_peak`` config flag."""

        params = OrderedDict()

        if self.config['vfv_peak'].value:
            params[r'$\alpha$'] = Par(-1, unif(-2, 2))
            params[r'log$E_p$'] = Par(2, unif(0, 4))
            params[r'log$A$'] = Par(0, unif(-10, 10))

        elif not self.config['vfv_peak'].value:
            params[r'$\alpha$'] = Par(-1, unif(-8, 4))
            params[r'log$E_c$'] = Par(2, unif(0, 4))
            params[r'log$A$'] = Par(0, unif(-10, 10))

        else:
            raise ValueError('Invalid value for vfv_peak config.')

        return params

    def func(self, E, T=None, O=None):  # noqa: E741
        r"""Return the cutoff power-law :math:`A (E/E_0)^\alpha e^{-E/E_c}`."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value
        peak = self.config['vfv_peak'].value

        alpha = self.params[r'$\alpha$'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        if peak:
            logEp = self.params[r'log$E_p$'].value
            Ep = 10**logEp

            if not alpha > -2:
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

            Ec = Ep / (2 + alpha)

        else:
            logEc = self.params[r'log$E_c$'].value
            Ec = 10**logEc

        logA = self.params[r'log$A$'].value
        Amp = 10**logA

        zi = 1 + redshift
        E = E * zi

        phtspec = Amp * (E / epiv) ** alpha * np.exp(-E / Ec)

        return phtspec[0] if scalar else phtspec


class sbpl(Additive):
    """Smoothly broken power law (10.1086/505911)."""

    def __init__(self):
        """Initialise sbpl; params switch on ``vfv_peak`` config."""

        self.expr = 'sbpl'
        self.comment = 'smoothly broken power-law model'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)
        self.config['pivot_energy'] = Cfg(1.0)
        self.config['vfv_peak'] = Cfg(True)
        self.config['smoothness'] = Cfg(0.3)

    @cached_property(lambda self: self.config['vfv_peak'].value)
    def params(self):
        """Return the parameter dict chosen by the ``vfv_peak`` config flag."""

        params = OrderedDict()

        if self.config['vfv_peak'].value:
            params[r'$\alpha$'] = Par(-1, unif(-2, 2))
            params[r'$\beta$'] = Par(-3, unif(-6, -2))
            params[r'log$E_p$'] = Par(2, unif(0, 4))
            params[r'log$A$'] = Par(0, unif(-10, 10))

        elif not self.config['vfv_peak'].value:
            params[r'$\alpha_1$'] = Par(-1, unif(-6, 4))
            params[r'$\alpha_2$'] = Par(-3, unif(-6, 4))
            params[r'log$E_b$'] = Par(2, unif(0, 4))
            params[r'log$A$'] = Par(0, unif(-10, 10))

        else:
            raise ValueError('Invalid value for vfv_peak config.')

        return params

    @staticmethod
    def _log_cosh(q):
        """Return log(cosh(q)) without overflow."""

        return np.logaddexp(q, -q) - np.log(2.0)

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the sbpl photon spectrum joining two power laws at ``Eb``."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value
        peak = self.config['vfv_peak'].value
        delta = self.config['smoothness'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        if not (delta > 0):
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        if peak:
            alpha1 = self.params[r'$\alpha$'].value
            alpha2 = self.params[r'$\beta$'].value

            logEp = self.params[r'log$E_p$'].value
            Ep = 10**logEp

            if not (alpha1 > -2 and alpha2 < -2):
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

            Eb = Ep / (10 ** (delta * np.arctanh((alpha1 + alpha2 + 4) / (alpha1 - alpha2))))

        else:
            alpha1 = self.params[r'$\alpha_1$'].value
            alpha2 = self.params[r'$\alpha_2$'].value

            logEb = self.params[r'log$E_b$'].value
            Eb = 10**logEb

        logA = self.params[r'log$A$'].value
        Amp = 10**logA

        zi = 1 + redshift
        E = E * zi

        b = (alpha1 + alpha2) / 2
        m = (alpha2 - alpha1) / 2

        q = np.log10(E / Eb) / delta
        qpiv = np.log10(epiv / Eb) / delta

        a = m * delta * self._log_cosh(q)
        apiv = m * delta * self._log_cosh(qpiv)

        shape_term = a - apiv
        phtspec = Amp * (E / epiv) ** b * 10**shape_term

        return phtspec[0] if scalar else phtspec

    def slope_func(self, E, T=None, O=None):  # noqa: E741
        """Return the local spectral slope of the sbpl model at ``E``."""

        redshift = self.config['redshift'].value
        peak = self.config['vfv_peak'].value
        delta = self.config['smoothness'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        if not (delta > 0):
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        if peak:
            alpha1 = self.params[r'$\alpha$'].value
            alpha2 = self.params[r'$\beta$'].value

            logEp = self.params[r'log$E_p$'].value
            Ep = 10**logEp

            if not (alpha1 > -2 and alpha2 < -2):
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

            Eb = Ep / (10 ** (delta * np.arctanh((alpha1 + alpha2 + 4) / (alpha1 - alpha2))))

        else:
            alpha1 = self.params[r'$\alpha_1$'].value
            alpha2 = self.params[r'$\alpha_2$'].value

            logEb = self.params[r'log$E_b$'].value
            Eb = 10**logEb

        zi = 1 + redshift
        E = E * zi

        b = (alpha1 + alpha2) / 2
        m = (alpha2 - alpha1) / 2

        q = np.log10(E / Eb) / delta

        slope = b + m * np.tanh(q)

        return slope[0] if scalar else slope


class csbpl(Additive):
    """Smoothly broken power law with an added exponential cutoff.

    In peak mode, ``Ep`` is the highest-energy strict maximum of the full
    rest-frame ``E**2 N(E)`` spectrum, observed at ``Ep / (1 + z)``.
    Both index orders are allowed; a lower-energy peak may be taller.
    Degenerate stationary points with zero curvature are rejected.
    ``Eb`` is the transition center of the underlying SBPL component.
    Cutoff mode parameterizes ``Ec`` directly without peak restrictions.
    """

    def __init__(self):
        """Initialise csbpl; params switch on ``vfv_peak`` config."""

        self.expr = 'csbpl'
        self.comment = 'smoothly broken power-law model with high-energy cutoff'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)
        self.config['pivot_energy'] = Cfg(1.0)
        self.config['vfv_peak'] = Cfg(True)
        self.config['smoothness'] = Cfg(0.3)

    @cached_property(lambda self: self.config['vfv_peak'].value)
    def params(self):
        """Return the parameter dict chosen by the ``vfv_peak`` config flag."""

        params = OrderedDict()

        if self.config['vfv_peak'].value:
            params[r'$\alpha_1$'] = Par(1, unif(-2, 2))
            params[r'$\alpha_2$'] = Par(-1, unif(-2, 2))
            params[r'log$E_b$'] = Par(1, unif(-1, 3))
            params[r'log$E_p$'] = Par(2, unif(0, 4))
            params[r'log$A$'] = Par(0, unif(-10, 10))

        elif not self.config['vfv_peak'].value:
            params[r'$\alpha_1$'] = Par(1, unif(-6, 4))
            params[r'$\alpha_2$'] = Par(-1, unif(-6, 4))
            params[r'log$E_b$'] = Par(1, unif(-1, 3))
            params[r'log$E_c$'] = Par(2, unif(0, 4))
            params[r'log$A$'] = Par(0, unif(-10, 10))

        else:
            raise ValueError('Invalid value for vfv_peak config.')

        return params

    @staticmethod
    def _log_cosh(q):
        """Return log(cosh(q)) without overflow."""

        return np.logaddexp(q, -q) - np.log(2.0)

    @staticmethod
    def _is_high_energy_peak(alpha1, alpha2, qp, delta, cutoff_factor):
        """Require a local maximum at Ep and exclude higher-energy maxima.

        The cutoff model reduces the remaining-extrema condition to a
        quadratic in tanh(q), so the check uses an analytic solution.
        """

        if alpha1 >= alpha2:
            return True

        # Check that Ep is a local maximum.
        m = (alpha2 - alpha1) / 2
        width = delta * np.log(10.0)
        peak_curvature = m / width * np.exp(-2 * csbpl._log_cosh(qp)) - cutoff_factor
        if peak_curvature >= 0:
            return False

        # Check that no higher-energy maximum exists.
        # Stationary points satisfy K(q) = K(qp), where
        # K(q) = (2 + b + m*tanh(q))*exp(-width*q).
        # Its only possible local maximum is the larger root of
        # t**2 + width*t + width*(2 + b)/m - 1 = 0, t = tanh(q).
        b = (alpha1 + alpha2) / 2
        discriminant = width**2 + 4 * (1 - width * (2 + b) / m)
        if discriminant > 0:
            tmax = (np.sqrt(discriminant) - width) / 2
            if -1 < tmax < 1 and tmax > np.tanh(qp):
                qmax = np.arctanh(tmax)
                cutoff_factor_max = 2 + b + m * tmax
                if cutoff_factor_max > 0:
                    log_ratio = np.log(cutoff_factor_max / cutoff_factor) - width * (qmax - qp)
                    if log_ratio > 0:
                        return False

        return True

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the csbpl photon spectrum with exponential cutoff."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value
        peak = self.config['vfv_peak'].value
        delta = self.config['smoothness'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        if not (delta > 0):
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        alpha1 = self.params[r'$\alpha_1$'].value
        alpha2 = self.params[r'$\alpha_2$'].value

        logEb = self.params[r'log$E_b$'].value
        Eb = 10**logEb

        if peak:
            logEp = self.params[r'log$E_p$'].value
            Ep = 10**logEp

            if not alpha2 > -2:
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

            qp = (logEp - logEb) / delta
            cutoff_factor = 2 + alpha2 + (alpha1 - alpha2) * np.exp(-np.logaddexp(0.0, 2 * qp))

            if cutoff_factor <= 0:
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

            if not self._is_high_energy_peak(alpha1, alpha2, qp, delta, cutoff_factor):
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

            Ec = Ep / cutoff_factor

        else:
            logEc = self.params[r'log$E_c$'].value
            Ec = 10**logEc

        logA = self.params[r'log$A$'].value
        Amp = 10**logA

        zi = 1 + redshift
        E = E * zi

        b = (alpha1 + alpha2) / 2
        m = (alpha2 - alpha1) / 2

        q = np.log10(E / Eb) / delta
        qpiv = np.log10(epiv / Eb) / delta

        a = m * delta * self._log_cosh(q)
        apiv = m * delta * self._log_cosh(qpiv)

        shape_term = a - apiv
        phtspec = Amp * (E / epiv) ** b * 10**shape_term * np.exp(-E / Ec)

        return phtspec[0] if scalar else phtspec

    def slope_func(self, E, T=None, O=None):  # noqa: E741
        """Return the local spectral slope of the csbpl model at ``E``."""

        redshift = self.config['redshift'].value
        peak = self.config['vfv_peak'].value
        delta = self.config['smoothness'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        if not (delta > 0):
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        alpha1 = self.params[r'$\alpha_1$'].value
        alpha2 = self.params[r'$\alpha_2$'].value

        logEb = self.params[r'log$E_b$'].value
        Eb = 10**logEb

        if peak:
            logEp = self.params[r'log$E_p$'].value
            Ep = 10**logEp

            if not alpha2 > -2:
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

            qp = (logEp - logEb) / delta
            cutoff_factor = 2 + alpha2 + (alpha1 - alpha2) * np.exp(-np.logaddexp(0.0, 2 * qp))

            if cutoff_factor <= 0:
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

            if not self._is_high_energy_peak(alpha1, alpha2, qp, delta, cutoff_factor):
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

            Ec = Ep / cutoff_factor

        else:
            logEc = self.params[r'log$E_c$'].value
            Ec = 10**logEc

        zi = 1 + redshift
        E = E * zi

        b = (alpha1 + alpha2) / 2
        m = (alpha2 - alpha1) / 2

        q = np.log10(E / Eb) / delta

        slope = b + m * np.tanh(q) - E / Ec

        return slope[0] if scalar else slope


class dsbpl(Additive):
    """Double smoothly broken power law (three segments, two smooth breaks).

    With ``vfv_peak=True`` (default), ``Ep`` is the highest-energy peak of the full
    rest-frame ``E**2 N(E)`` spectrum; the observed peak is ``Ep / (1 + z)``.
    Both index orders are allowed, and a lower-energy peak may be taller.
    This mode requires ``alpha1 > -2``, ``alpha2 > -2 > beta``, positive
    smoothness values, and a finite second break satisfying the peak condition.
    Valleys and degenerate stationary points with zero curvature are rejected.
    Set ``vfv_peak=False`` to use the original two-break parameterization.
    """

    def __init__(self):
        """Initialise dsbpl; params switch on ``vfv_peak`` config."""

        self.expr = 'dsbpl'
        self.comment = 'double smoothly broken power-law model'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)
        self.config['pivot_energy'] = Cfg(1.0)
        self.config['vfv_peak'] = Cfg(True)
        self.config['smoothness1'] = Cfg(0.3)
        self.config['smoothness2'] = Cfg(0.3)

    @cached_property(lambda self: self.config['vfv_peak'].value)
    def params(self):
        """Return the parameter dict chosen by the ``vfv_peak`` config flag."""

        params = OrderedDict()

        if self.config['vfv_peak'].value:
            params[r'$\alpha_1$'] = Par(1, unif(-2, 2))
            params[r'$\alpha_2$'] = Par(-1, unif(-2, 2))
            params[r'$\beta$'] = Par(-3, unif(-6, -2))
            params[r'log$E_b$'] = Par(1, unif(-1, 3))
            params[r'log$E_p$'] = Par(2, unif(0, 4))
            params[r'log$A$'] = Par(0, unif(-10, 10))

        elif not self.config['vfv_peak'].value:
            params[r'$\alpha_1$'] = Par(1, unif(-6, 4))
            params[r'$\alpha_2$'] = Par(-1, unif(-6, 4))
            params[r'$\alpha_3$'] = Par(-3, unif(-6, 4))
            params[r'log$E_{b1}$'] = Par(1, unif(-1, 3))
            params[r'log$E_{b2}$'] = Par(2, unif(0, 4))
            params[r'log$A$'] = Par(0, unif(-10, 10))

        else:
            raise ValueError('Invalid value for vfv_peak config.')

        return params

    @staticmethod
    def _log_cosh(q):
        """Return log(cosh(q)) without overflow."""

        return np.logaddexp(q, -q) - np.log(2.0)

    @staticmethod
    def _is_high_energy_peak(alpha1, alpha2, alpha3, qp1, qp2, delta1, delta2):
        """Require a local maximum at Ep and exclude higher-energy maxima.

        Independent transition widths give different powers of E/Ep.
        Use analytic exclusions first, then a bounded derivative-root solve
        only when a higher-energy maximum remains possible.
        """

        if alpha1 >= alpha2:
            return True

        # Check that Ep is a local maximum.
        width1, width2 = delta1 * np.log(10.0), delta2 * np.log(10.0)
        log_hardening = np.log((alpha2 - alpha1) / (2 * width1)) - 2 * dsbpl._log_cosh(qp1)
        log_softening = np.log((alpha2 - alpha3) / (2 * width2)) - 2 * dsbpl._log_cosh(qp2)
        if log_hardening >= log_softening:
            return False

        # Check that no higher-energy maximum exists.
        p, r = 2 / width1, 2 / width2
        if p <= r:
            return True

        # With x = E/Ep, multiplying the slope+2 by its positive denominators
        # gives G(x) = C0 + C1*x**p - C2*x**r - C3*x**(p+r).
        # H = G/x**r has derivative sign -r*C0*x**(-p) + (p-r)*C1
        # - p*C3*x**r. The sum of the two negative terms has one minimum.
        log_c0 = np.log(alpha1 + 2)
        log_c1 = np.log(alpha2 + 2) + 2 * qp1
        log_c2 = np.log(alpha2 - alpha1 - alpha3 - 2) + 2 * qp2
        log_c3 = np.log(-alpha3 - 2) + 2 * (qp1 + qp2)
        logx_turn = (log_c0 - log_c3) / (p + r)
        if logx_turn <= 0:
            return True

        log_left = np.log(r) + log_c0
        log_middle = np.log(p - r) + log_c1
        log_right = np.log(p) + log_c3

        def derivative_balance(logx):
            return np.logaddexp(log_left - p * logx, log_right + r * logx) - log_middle

        if derivative_balance(logx_turn) >= 0:
            return True

        # Only a possible low-energy peak needs this bounded scalar solve.
        # The larger derivative root is the only possible future maximum of H.
        logx_upper = (log_middle - log_right + 1) / r
        logx = brentq(derivative_balance, logx_turn, logx_upper, xtol=1e-12, rtol=1e-14)
        log_positive = np.logaddexp(log_c0 - r * logx, log_c1 + (p - r) * logx)
        log_negative = np.logaddexp(log_c2, log_c3 + p * logx)

        return log_positive <= log_negative

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the dsbpl photon spectrum, joining three power laws."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value
        peak = self.config['vfv_peak'].value
        delta1 = self.config['smoothness1'].value
        delta2 = self.config['smoothness2'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        if not (delta1 > 0 and delta2 > 0):
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        alpha1 = self.params[r'$\alpha_1$'].value
        alpha2 = self.params[r'$\alpha_2$'].value

        if peak:
            alpha3 = self.params[r'$\beta$'].value

            logEb1 = self.params[r'log$E_b$'].value
            logEp = self.params[r'log$E_p$'].value

            if not (alpha1 > -2 and alpha2 > -2 > alpha3):
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

            qp1 = (logEp - logEb1) / delta1
            c = (alpha1 - alpha2) * np.exp(-np.logaddexp(0.0, 2.0 * qp1))
            numerator = alpha2 + 2.0 + c
            if alpha1 < alpha2:
                numerator = (
                    alpha1 + 2.0 + (alpha2 - alpha1) * np.exp(-np.logaddexp(0.0, -2.0 * qp1))
                )
            denominator = -alpha3 - 2.0 - c

            if numerator <= 0 or denominator <= 0:
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

            logEb2 = logEp - 0.5 * delta2 * (np.log(numerator) - np.log(denominator))
            qp2 = 0.5 * (np.log(numerator) - np.log(denominator))

            if not self._is_high_energy_peak(alpha1, alpha2, alpha3, qp1, qp2, delta1, delta2):
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        else:
            alpha3 = self.params[r'$\alpha_3$'].value
            logEb1 = self.params[r'log$E_{b1}$'].value
            logEb2 = self.params[r'log$E_{b2}$'].value

        Eb1 = 10**logEb1
        Eb2 = 10**logEb2

        logA = self.params[r'log$A$'].value
        Amp = 10**logA

        zi = 1 + redshift
        E = E * zi

        b = (alpha1 + alpha3) / 2
        m1 = (alpha2 - alpha1) / 2
        m2 = (alpha3 - alpha2) / 2

        q1 = np.log10(E / Eb1) / delta1
        q2 = np.log10(E / Eb2) / delta2

        qpiv1 = np.log10(epiv / Eb1) / delta1
        qpiv2 = np.log10(epiv / Eb2) / delta2

        a1 = m1 * delta1 * self._log_cosh(q1)
        a2 = m2 * delta2 * self._log_cosh(q2)

        apiv1 = m1 * delta1 * self._log_cosh(qpiv1)
        apiv2 = m2 * delta2 * self._log_cosh(qpiv2)

        shape_term = (a1 + a2) - (apiv1 + apiv2)
        phtspec = Amp * (E / epiv) ** b * 10**shape_term

        return phtspec[0] if scalar else phtspec

    def slope_func(self, E, T=None, O=None):  # noqa: E741
        """Return the local spectral slope of the dsbpl model at ``E``."""

        redshift = self.config['redshift'].value
        peak = self.config['vfv_peak'].value
        delta1 = self.config['smoothness1'].value
        delta2 = self.config['smoothness2'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        if not (delta1 > 0 and delta2 > 0):
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        alpha1 = self.params[r'$\alpha_1$'].value
        alpha2 = self.params[r'$\alpha_2$'].value

        if peak:
            alpha3 = self.params[r'$\beta$'].value

            logEb1 = self.params[r'log$E_b$'].value
            logEp = self.params[r'log$E_p$'].value

            if not (alpha1 > -2 and alpha2 > -2 > alpha3):
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

            qp1 = (logEp - logEb1) / delta1
            c = (alpha1 - alpha2) * np.exp(-np.logaddexp(0.0, 2.0 * qp1))
            numerator = alpha2 + 2.0 + c
            if alpha1 < alpha2:
                numerator = (
                    alpha1 + 2.0 + (alpha2 - alpha1) * np.exp(-np.logaddexp(0.0, -2.0 * qp1))
                )
            denominator = -alpha3 - 2.0 - c

            if numerator <= 0 or denominator <= 0:
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

            logEb2 = logEp - 0.5 * delta2 * (np.log(numerator) - np.log(denominator))
            qp2 = 0.5 * (np.log(numerator) - np.log(denominator))

            if not self._is_high_energy_peak(alpha1, alpha2, alpha3, qp1, qp2, delta1, delta2):
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        else:
            alpha3 = self.params[r'$\alpha_3$'].value
            logEb1 = self.params[r'log$E_{b1}$'].value
            logEb2 = self.params[r'log$E_{b2}$'].value

        Eb1 = 10**logEb1
        Eb2 = 10**logEb2

        zi = 1 + redshift
        E = E * zi

        b = (alpha1 + alpha3) / 2
        m1 = (alpha2 - alpha1) / 2
        m2 = (alpha3 - alpha2) / 2

        q1 = np.log10(E / Eb1) / delta1
        q2 = np.log10(E / Eb2) / delta2

        slope = b + m1 * np.tanh(q1) + m2 * np.tanh(q2)

        return slope[0] if scalar else slope


class tsbpl(Additive):
    """Triple smoothly broken power law (four segments, three smooth breaks)."""

    def __init__(self):
        """Initialise tsbpl with four indices and three breaks."""

        self.expr = 'tsbpl'
        self.comment = 'triple smoothly broken power-law model'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)
        self.config['pivot_energy'] = Cfg(1.0)
        self.config['smoothness1'] = Cfg(0.3)
        self.config['smoothness2'] = Cfg(0.3)
        self.config['smoothness3'] = Cfg(0.3)

        self.params = OrderedDict()
        self.params[r'$\alpha_1$'] = Par(2, unif(-6, 4))
        self.params[r'$\alpha_2$'] = Par(1, unif(-6, 4))
        self.params[r'$\alpha_3$'] = Par(-1, unif(-6, 4))
        self.params[r'$\alpha_4$'] = Par(-3, unif(-6, 4))
        self.params[r'log$E_{b1}$'] = Par(1, unif(-1, 3))
        self.params[r'log$E_{b2}$'] = Par(2, unif(0, 4))
        self.params[r'log$E_{b3}$'] = Par(3, unif(1, 5))
        self.params[r'log$A$'] = Par(0, unif(-10, 10))

    @staticmethod
    def _log_cosh(q):
        """Return log(cosh(q)) without overflow."""

        return np.logaddexp(q, -q) - np.log(2.0)

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the tsbpl photon spectrum, joining four power laws."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value
        delta1 = self.config['smoothness1'].value
        delta2 = self.config['smoothness2'].value
        delta3 = self.config['smoothness3'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        if not (delta1 > 0 and delta2 > 0 and delta3 > 0):
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        alpha1 = self.params[r'$\alpha_1$'].value
        alpha2 = self.params[r'$\alpha_2$'].value
        alpha3 = self.params[r'$\alpha_3$'].value
        alpha4 = self.params[r'$\alpha_4$'].value

        logEb1 = self.params[r'log$E_{b1}$'].value
        logEb2 = self.params[r'log$E_{b2}$'].value
        logEb3 = self.params[r'log$E_{b3}$'].value

        Eb1 = 10**logEb1
        Eb2 = 10**logEb2
        Eb3 = 10**logEb3

        logA = self.params[r'log$A$'].value
        Amp = 10**logA

        zi = 1 + redshift
        E = E * zi

        b = (alpha1 + alpha4) / 2
        m1 = (alpha2 - alpha1) / 2
        m2 = (alpha3 - alpha2) / 2
        m3 = (alpha4 - alpha3) / 2

        q1 = np.log10(E / Eb1) / delta1
        q2 = np.log10(E / Eb2) / delta2
        q3 = np.log10(E / Eb3) / delta3

        qpiv1 = np.log10(epiv / Eb1) / delta1
        qpiv2 = np.log10(epiv / Eb2) / delta2
        qpiv3 = np.log10(epiv / Eb3) / delta3

        a1 = m1 * delta1 * self._log_cosh(q1)
        a2 = m2 * delta2 * self._log_cosh(q2)
        a3 = m3 * delta3 * self._log_cosh(q3)

        apiv1 = m1 * delta1 * self._log_cosh(qpiv1)
        apiv2 = m2 * delta2 * self._log_cosh(qpiv2)
        apiv3 = m3 * delta3 * self._log_cosh(qpiv3)

        shape_term = (a1 + a2 + a3) - (apiv1 + apiv2 + apiv3)
        phtspec = Amp * (E / epiv) ** b * 10**shape_term

        return phtspec[0] if scalar else phtspec

    def slope_func(self, E, T=None, O=None):  # noqa: E741
        """Return the local spectral slope of the tsbpl model at ``E``."""

        redshift = self.config['redshift'].value
        delta1 = self.config['smoothness1'].value
        delta2 = self.config['smoothness2'].value
        delta3 = self.config['smoothness3'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        if not (delta1 > 0 and delta2 > 0 and delta3 > 0):
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        alpha1 = self.params[r'$\alpha_1$'].value
        alpha2 = self.params[r'$\alpha_2$'].value
        alpha3 = self.params[r'$\alpha_3$'].value
        alpha4 = self.params[r'$\alpha_4$'].value

        logEb1 = self.params[r'log$E_{b1}$'].value
        logEb2 = self.params[r'log$E_{b2}$'].value
        logEb3 = self.params[r'log$E_{b3}$'].value

        Eb1 = 10**logEb1
        Eb2 = 10**logEb2
        Eb3 = 10**logEb3

        zi = 1 + redshift
        E = E * zi

        b = (alpha1 + alpha4) / 2
        m1 = (alpha2 - alpha1) / 2
        m2 = (alpha3 - alpha2) / 2
        m3 = (alpha4 - alpha3) / 2

        q1 = np.log10(E / Eb1) / delta1
        q2 = np.log10(E / Eb2) / delta2
        q3 = np.log10(E / Eb3) / delta3

        slope = b + m1 * np.tanh(q1) + m2 * np.tanh(q2) + m3 * np.tanh(q3)

        return slope[0] if scalar else slope


class sb2pl(Additive):
    """Smoothly broken power law variant (10.1051/0004-6361/201732245)."""

    def __init__(self):
        """Initialise convex two-segment sbpl; uses ``vfv_peak`` config."""

        self.expr = 'sb2pl'
        self.comment = '2-segment smoothly broken power-law model (always convex)'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)
        self.config['pivot_energy'] = Cfg(1.0)
        self.config['vfv_peak'] = Cfg(True)
        self.config['smoothness'] = Cfg(2.0)

    @cached_property(lambda self: self.config['vfv_peak'].value)
    def params(self):
        """Return the parameter dict chosen by the ``vfv_peak`` config flag."""

        params = OrderedDict()

        if self.config['vfv_peak'].value:
            params[r'$\alpha$'] = Par(-1, unif(-2, 2))
            params[r'$\beta$'] = Par(-3, unif(-6, -2))
            params[r'log$E_p$'] = Par(2, unif(0, 4))
            params[r'log$A$'] = Par(0, unif(-10, 10))

        elif not self.config['vfv_peak'].value:
            params[r'$\alpha_1$'] = Par(-1, unif(-6, 4))
            params[r'$\alpha_2$'] = Par(-3, unif(-6, 4))
            params[r'log$E_b$'] = Par(2, unif(0, 4))
            params[r'log$A$'] = Par(0, unif(-10, 10))

        else:
            raise ValueError('Invalid value for vfv_peak config.')

        return params

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the sb2pl photon spectrum (convex join of two power laws)."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value
        peak = self.config['vfv_peak'].value
        omega = self.config['smoothness'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        if not (omega > 0):
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        if peak:
            alpha1 = self.params[r'$\alpha$'].value
            alpha2 = self.params[r'$\beta$'].value

            logEp = self.params[r'log$E_p$'].value

            if not (alpha1 > -2 and alpha2 < -2):
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

            Ep = 10**logEp
            Eb = Ep * (-(alpha1 + 2) / (alpha2 + 2)) ** (1 / ((alpha2 - alpha1) * omega))

        else:
            alpha1 = self.params[r'$\alpha_1$'].value
            alpha2 = self.params[r'$\alpha_2$'].value

            logEb = self.params[r'log$E_b$'].value
            Eb = 10**logEb

            if not alpha1 > alpha2:
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        logA = self.params[r'log$A$'].value

        zi = 1 + redshift
        E = E * zi

        logx = np.log(E) - np.log(Eb)
        logxpiv = np.log(epiv) - np.log(Eb)

        logf = -np.logaddexp(-alpha1 * omega * logx, -alpha2 * omega * logx) / omega
        logfpiv = -np.logaddexp(-alpha1 * omega * logxpiv, -alpha2 * omega * logxpiv) / omega

        phtspec = np.exp(logA * np.log(10.0) + (logf - logfpiv))

        return phtspec[0] if scalar else phtspec


class csb2pl(Additive):
    """Convex 2-segment smoothly broken power law with an exponential cutoff.

    Positive smoothness preserves the convex shape. In peak mode, ``Ep`` is
    the exact peak of the full rest-frame ``E**2 N(E)`` spectrum, observed at
    ``Ep / (1 + z)``. ``Eb`` is the underlying two-component crossing energy.
    """

    def __init__(self):
        """Initialise convex two-segment sbpl with cutoff; uses ``vfv_peak``."""

        self.expr = 'csb2pl'
        self.comment = (
            '2-segment smoothly broken power-law model (always convex) with high-energy cutoff'
        )

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)
        self.config['pivot_energy'] = Cfg(1.0)
        self.config['vfv_peak'] = Cfg(True)
        self.config['smoothness'] = Cfg(2.0)

    @cached_property(lambda self: self.config['vfv_peak'].value)
    def params(self):
        """Return the parameter dict chosen by the ``vfv_peak`` config flag."""

        params = OrderedDict()

        if self.config['vfv_peak'].value:
            params[r'$\alpha_1$'] = Par(1, unif(-2, 2))
            params[r'$\alpha_2$'] = Par(-1, unif(-2, 2))
            params[r'log$E_b$'] = Par(1, unif(-1, 3))
            params[r'log$E_p$'] = Par(2, unif(0, 4))
            params[r'log$A$'] = Par(0, unif(-10, 10))

        elif not self.config['vfv_peak'].value:
            params[r'$\alpha_1$'] = Par(1, unif(-6, 4))
            params[r'$\alpha_2$'] = Par(-1, unif(-6, 4))
            params[r'log$E_b$'] = Par(1, unif(-1, 3))
            params[r'log$E_c$'] = Par(2, unif(0, 4))
            params[r'log$A$'] = Par(0, unif(-10, 10))

        else:
            raise ValueError('Invalid value for vfv_peak config.')

        return params

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the csb2pl photon spectrum (convex sb2pl plus cutoff)."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value
        peak = self.config['vfv_peak'].value
        omega = self.config['smoothness'].value

        alpha1 = self.params[r'$\alpha_1$'].value
        alpha2 = self.params[r'$\alpha_2$'].value

        logEb = self.params[r'log$E_b$'].value
        Eb = 10**logEb

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        if not (omega > 0):
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        if not alpha1 > alpha2:
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        if peak:
            logEp = self.params[r'log$E_p$'].value
            Ep = 10**logEp

            if not alpha2 > -2:
                return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

            qp = (alpha1 - alpha2) * omega * (logEp - logEb) * np.log(10.0)
            cutoff_factor = alpha2 + 2 + (alpha1 - alpha2) * np.exp(-np.logaddexp(0.0, qp))
            Ec = Ep / cutoff_factor

        else:
            logEc = self.params[r'log$E_c$'].value
            Ec = 10**logEc

        logA = self.params[r'log$A$'].value

        zi = 1 + redshift
        E = E * zi

        logx = np.log(E) - np.log(Eb)
        logxpiv = np.log(epiv) - np.log(Eb)

        logf = -np.logaddexp(-alpha1 * omega * logx, -alpha2 * omega * logx) / omega - E / Ec
        logfpiv = -np.logaddexp(-alpha1 * omega * logxpiv, -alpha2 * omega * logxpiv) / omega

        phtspec = np.exp(logA * np.log(10.0) + (logf - logfpiv))

        return phtspec[0] if scalar else phtspec


class sb3pl(Additive):
    """Convex 3-segment smoothly broken power law."""

    def __init__(self):
        """Initialise convex three-segment smoothly broken power-law."""

        self.expr = 'sb3pl'
        self.comment = '3-segment smoothly broken power-law model (always convex)'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)
        self.config['pivot_energy'] = Cfg(1.0)
        self.config['smoothness1'] = Cfg(2.0)
        self.config['smoothness2'] = Cfg(2.0)

        self.params = OrderedDict()
        self.params[r'$\alpha_1$'] = Par(1, unif(-6, 4))
        self.params[r'$\alpha_2$'] = Par(-1, unif(-6, 4))
        self.params[r'$\alpha_3$'] = Par(-3, unif(-6, 4))
        self.params[r'log$E_{b1}$'] = Par(1, unif(-1, 3))
        self.params[r'log$E_{b2}$'] = Par(2, unif(0, 4))
        self.params[r'log$A$'] = Par(0, unif(-10, 10))

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the sb3pl spectrum (convex join of three power laws)."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value
        omega1 = self.config['smoothness1'].value
        omega2 = self.config['smoothness2'].value

        alpha1 = self.params[r'$\alpha_1$'].value
        alpha2 = self.params[r'$\alpha_2$'].value
        alpha3 = self.params[r'$\alpha_3$'].value
        logEb1 = self.params[r'log$E_{b1}$'].value
        logEb2 = self.params[r'log$E_{b2}$'].value
        logA = self.params[r'log$A$'].value

        Eb1 = 10**logEb1
        Eb2 = 10**logEb2

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        if not (omega1 > 0 and omega2 > 0):
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        if not alpha1 > alpha2 > alpha3:
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        zi = 1 + redshift
        E = E * zi

        logf = self._log_sb3pl(E, [alpha1, alpha2, alpha3, Eb1, Eb2, omega1, omega2])
        logfpiv = self._log_sb3pl(epiv, [alpha1, alpha2, alpha3, Eb1, Eb2, omega1, omega2])

        phtspec = np.exp(logA * np.log(10.0) + (logf - logfpiv))

        return phtspec[0] if scalar else phtspec

    def _pl(self, E, P):

        return np.exp(self._log_pl(E, P))

    def _sb2pl(self, E, P):

        return np.exp(self._log_sb2pl(E, P))

    def _sb3pl(self, E, P):

        return np.exp(self._log_sb3pl(E, P))

    def _log_pl(self, E, P):
        """Return the logarithm of a power-law component."""

        alpha, Eb = P

        return alpha * (np.log(E) - np.log(Eb))

    def _log_sb2pl(self, E, P):
        """Join two components in log space, preserving the original formula."""

        alpha1, alpha2, Eb, omega = P
        logF1 = self._log_pl(E, [alpha1, Eb])
        logF2 = self._log_pl(E, [alpha2, Eb])

        return -np.logaddexp(-omega * logF1, -omega * logF2) / omega

    def _log_sb3pl(self, E, P):
        """Join the two-segment spectrum to the third power law."""

        alpha1, alpha2, alpha3, Eb1, Eb2, omega1, omega2 = P
        logF12 = self._log_sb2pl(E, [alpha1, alpha2, Eb1, omega1])
        logF3 = self._log_pl(E, [alpha3, Eb2])
        logF3 += self._log_sb2pl(Eb2, [alpha1, alpha2, Eb1, omega1])

        return -np.logaddexp(-omega2 * logF12, -omega2 * logF3) / omega2


class sb4pl(Additive):
    """Convex 4-segment smoothly broken power law."""

    def __init__(self):
        """Initialise convex four-segment smoothly broken power-law."""

        self.expr = 'sb4pl'
        self.comment = '4-segment smoothly broken power-law model (always convex)'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)
        self.config['pivot_energy'] = Cfg(1.0)
        self.config['smoothness1'] = Cfg(2.0)
        self.config['smoothness2'] = Cfg(2.0)
        self.config['smoothness3'] = Cfg(2.0)

        self.params = OrderedDict()
        self.params[r'$\alpha_1$'] = Par(2, unif(-6, 4))
        self.params[r'$\alpha_2$'] = Par(1, unif(-6, 4))
        self.params[r'$\alpha_3$'] = Par(-1, unif(-6, 4))
        self.params[r'$\alpha_4$'] = Par(-3, unif(-6, 4))
        self.params[r'log$E_{b1}$'] = Par(1, unif(-1, 3))
        self.params[r'log$E_{b2}$'] = Par(2, unif(0, 4))
        self.params[r'log$E_{b3}$'] = Par(3, unif(1, 5))
        self.params[r'log$A$'] = Par(0, unif(-10, 10))

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the sb4pl photon spectrum (convex join of four power laws)."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value
        omega1 = self.config['smoothness1'].value
        omega2 = self.config['smoothness2'].value
        omega3 = self.config['smoothness3'].value

        alpha1 = self.params[r'$\alpha_1$'].value
        alpha2 = self.params[r'$\alpha_2$'].value
        alpha3 = self.params[r'$\alpha_3$'].value
        alpha4 = self.params[r'$\alpha_4$'].value
        logEb1 = self.params[r'log$E_{b1}$'].value
        logEb2 = self.params[r'log$E_{b2}$'].value
        logEb3 = self.params[r'log$E_{b3}$'].value
        logA = self.params[r'log$A$'].value

        Eb1 = 10**logEb1
        Eb2 = 10**logEb2
        Eb3 = 10**logEb3

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        if not (omega1 > 0 and omega2 > 0 and omega3 > 0):
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        zi = 1 + redshift
        E = E * zi

        if not alpha1 > alpha2 > alpha3 > alpha4:
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        logf = self._log_sb4pl(
            E, [alpha1, alpha2, alpha3, alpha4, Eb1, Eb2, Eb3, omega1, omega2, omega3]
        )
        logfpiv = self._log_sb4pl(
            epiv, [alpha1, alpha2, alpha3, alpha4, Eb1, Eb2, Eb3, omega1, omega2, omega3]
        )
        phtspec = np.exp(logA * np.log(10.0) + (logf - logfpiv))

        return phtspec[0] if scalar else phtspec

    def _pl(self, E, P):

        return np.exp(self._log_pl(E, P))

    def _sb2pl(self, E, P):

        return np.exp(self._log_sb2pl(E, P))

    def _sb3pl(self, E, P):

        return np.exp(self._log_sb3pl(E, P))

    def _sb4pl(self, E, P):

        return np.exp(self._log_sb4pl(E, P))

    def _log_pl(self, E, P):
        """Return the logarithm of a power-law component."""

        alpha, Eb = P

        return alpha * (np.log(E) - np.log(Eb))

    def _log_sb2pl(self, E, P):
        """Join two components in log space, preserving the original formula."""

        alpha1, alpha2, Eb, omega = P
        logF1 = self._log_pl(E, [alpha1, Eb])
        logF2 = self._log_pl(E, [alpha2, Eb])

        return -np.logaddexp(-omega * logF1, -omega * logF2) / omega

    def _log_sb3pl(self, E, P):
        """Join the two-segment spectrum to the third power law."""

        alpha1, alpha2, alpha3, Eb1, Eb2, omega1, omega2 = P
        logF12 = self._log_sb2pl(E, [alpha1, alpha2, Eb1, omega1])
        logF3 = self._log_pl(E, [alpha3, Eb2])
        logF3 += self._log_sb2pl(Eb2, [alpha1, alpha2, Eb1, omega1])

        return -np.logaddexp(-omega2 * logF12, -omega2 * logF3) / omega2

    def _log_sb4pl(self, E, P):
        """Join the three-segment spectrum to the fourth power law."""

        alpha1, alpha2, alpha3, alpha4, Eb1, Eb2, Eb3, omega1, omega2, omega3 = P
        logF123 = self._log_sb3pl(E, [alpha1, alpha2, alpha3, Eb1, Eb2, omega1, omega2])
        logF4 = self._log_pl(E, [alpha4, Eb3])
        logF4 += self._log_sb3pl(Eb3, [alpha1, alpha2, alpha3, Eb1, Eb2, omega1, omega2])

        return -np.logaddexp(-omega3 * logF123, -omega3 * logF4) / omega3


class band(Additive):
    """Band function (10.1086/172995)."""

    def __init__(self):
        """Initialise Band function with low/high indices, log-Ep, log-A."""

        self.expr = 'band'
        self.comment = 'band function'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)
        self.config['pivot_energy'] = Cfg(100.0)

        self.params = OrderedDict()
        self.params[r'$\alpha$'] = Par(-1, unif(-2, 2))
        self.params[r'$\beta$'] = Par(-3, unif(-6, -2))
        self.params[r'log$E_p$'] = Par(2, unif(0, 4))
        self.params[r'log$A$'] = Par(0, unif(-10, 10))

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the Band-function photon spectrum; piecewise below/above ``Ebreak``."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value

        alpha = self.params[r'$\alpha$'].value
        beta = self.params[r'$\beta$'].value
        logEp = self.params[r'log$E_p$'].value
        logA = self.params[r'log$A$'].value

        Ep = 10**logEp
        Amp = 10**logA

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        zi = 1 + redshift
        E = E * zi

        Ec = Ep / (2 + alpha)
        Eb = (alpha - beta) * Ec
        phtspec = np.zeros_like(E, dtype=float)

        i1 = Eb >= E
        i2 = Eb < E
        phtspec[i1] = Amp * (E[i1] / epiv) ** alpha * np.exp(-E[i1] / Ec)
        phtspec[i2] = (
            Amp * (Eb / epiv) ** (alpha - beta) * np.exp(beta - alpha) * (E[i2] / epiv) ** beta
        )

        return phtspec[0] if scalar else phtspec


class cband(Additive):
    """Band function with an exponential high-energy cutoff (10.1088/0004-637X/751/2/90)."""

    def __init__(self):
        """Initialise Band function with high-energy exponential cutoff."""

        self.expr = 'cband'
        self.comment = 'band function with high-energy cutoff'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)
        self.config['pivot_energy'] = Cfg(1.0)

        self.params = OrderedDict()
        self.params[r'$\alpha_1$'] = Par(1, unif(-2, 2))
        self.params[r'$\alpha_2$'] = Par(-1, unif(-2, 2))
        self.params[r'log$E_b$'] = Par(1, unif(0, 3))
        self.params[r'log$E_p$'] = Par(3, unif(1, 4))
        self.params[r'log$A$'] = Par(0, unif(-10, 10))

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the cband spectrum: Band function with exponential cutoff."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value

        alpha1 = self.params[r'$\alpha_1$'].value
        alpha2 = self.params[r'$\alpha_2$'].value
        logEb = self.params[r'log$E_b$'].value
        logEp = self.params[r'log$E_p$'].value
        logA = self.params[r'log$A$'].value

        Eb = 10**logEb
        Ep = 10**logEp
        Amp = 10**logA

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        zi = 1 + redshift
        E = E * zi

        Ec2 = Ep / (2 + alpha2)
        Ec1 = 1 / (1 / Ec2 + (alpha1 - alpha2) / Eb)
        phtspec = np.zeros_like(E, dtype=float)

        i1 = Eb >= E
        i2 = Eb < E
        phtspec[i1] = Amp * (E[i1] / epiv) ** alpha1 * np.exp(-E[i1] / Ec1)
        phtspec[i2] = (
            Amp
            * (Eb / epiv) ** (alpha1 - alpha2)
            * np.exp(alpha2 - alpha1)
            * (E[i2] / epiv) ** alpha2
            * np.exp(-E[i2] / Ec2)
        )

        return phtspec[0] if scalar else phtspec


class dband(Additive):
    """Double Band function (two adjoining Band segments) (10.1088/0004-637X/751/2/90)."""

    def __init__(self):
        """Initialise double Band: two low indices, high index, two breaks."""

        self.expr = 'dband'
        self.comment = 'double band functions'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)
        self.config['pivot_energy'] = Cfg(1.0)

        self.params = OrderedDict()
        self.params[r'$\alpha_1$'] = Par(1, unif(-2, 2))
        self.params[r'$\alpha_2$'] = Par(-1, unif(-2, 2))
        self.params[r'$\beta$'] = Par(-3, unif(-6, -2))
        self.params[r'log$E_b$'] = Par(1, unif(0, 3))
        self.params[r'log$E_p$'] = Par(3, unif(1, 4))
        self.params[r'log$A$'] = Par(0, unif(-10, 10))

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the dband spectrum with three piecewise Band-like segments."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value

        alpha1 = self.params[r'$\alpha_1$'].value
        alpha2 = self.params[r'$\alpha_2$'].value
        beta = self.params[r'$\beta$'].value
        logEb = self.params[r'log$E_b$'].value
        logEp = self.params[r'log$E_p$'].value
        logA = self.params[r'log$A$'].value

        Eb = 10**logEb
        Ep = 10**logEp
        Amp = 10**logA

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        zi = 1 + redshift
        E = E * zi

        Eb1 = Eb
        Ec2 = Ep / (2 + alpha2)
        Ec1 = 1 / (1 / Ec2 + (alpha1 - alpha2) / Eb1)
        Eb2 = Ec2 * (alpha2 - beta)
        phtspec = np.zeros_like(E, dtype=float)

        i1 = Eb1 >= E
        i2 = (Eb1 < E) & (Eb2 >= E)
        i3 = Eb2 < E
        phtspec[i1] = Amp * (E[i1] / epiv) ** alpha1 * np.exp(-E[i1] / Ec1)
        phtspec[i2] = (
            Amp
            * (Eb1 / epiv) ** (alpha1 - alpha2)
            * np.exp(alpha2 - alpha1)
            * (E[i2] / epiv) ** alpha2
            * np.exp(-E[i2] / Ec2)
        )
        phtspec[i3] = (
            Amp
            * (Eb1 / epiv) ** (alpha1 - alpha2)
            * np.exp(alpha2 - alpha1)
            * (Eb2 / epiv) ** (alpha2 - beta)
            * np.exp(beta - alpha2)
            * (E[i3] / epiv) ** beta
        )

        return phtspec[0] if scalar else phtspec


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

        kTmin = 10**logkTmin
        kTmax = 10**logkTmax
        Amp = 10**logA

        E = np.asarray(E, dtype=np.float64)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        phtspec = self._func_nb(
            E, redshift, kTmin, kTmax, m, Amp, self._MBB_GAUSS_NODES, self._MBB_GAUSS_WEIGHTS
        )

        return phtspec[0] if scalar else phtspec

    @staticmethod
    @nb.njit(cache=True, fastmath=True)
    def _func_nb(E, redshift, kTmin, kTmax, m, amp, nodes, weights):

        n = E.shape[0]
        phtspec = np.empty(n, dtype=np.float64)

        if not kTmax > kTmin:
            for i in range(n):
                phtspec[i] = np.nan
            return phtspec

        zi = 1.0 + redshift
        ratio_T = kTmax / kTmin

        term1 = 8.0525 * (m + 1.0) * amp
        term2 = ratio_T ** (m + 1.0) - 1.0
        term3 = kTmin ** (-2.0)
        prefactor = (term1 / term2) * term3

        for i in range(n):
            Ei = E[i] * zi
            lower_limit = Ei / kTmax
            upper_limit = Ei / kTmin

            if upper_limit <= lower_limit:
                integral_val = 0.0
            else:
                half_width = 0.5 * (upper_limit - lower_limit)
                center = 0.5 * (upper_limit + lower_limit)
                acc = 0.0

                for j in range(nodes.shape[0]):
                    x = half_width * nodes[j] + center
                    y = 0.0 if x > 700.0 else x ** (2.0 - m) / np.expm1(x)
                    acc += weights[j] * y

                integral_val = half_width * acc

            scaling_factor = (Ei / kTmin) ** (m - 1.0)
            phtspec[i] = prefactor * scaling_factor * integral_val

        return phtspec


class hlecpl(Additive):
    """High-latitude-emission curvature model for a cutoff power law (time-dependent)."""

    def __init__(self):
        """Initialise HLE cutoff power-law: alpha, log-Ep/c, log-Ac, t0, tc."""

        self.expr = 'hlecpl'
        self.comment = 'curvature effect model for cpl function'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)
        self.config['pivot_energy'] = Cfg(1.0)

        self.params = OrderedDict()
        self.params[r'$\alpha$'] = Par(-1, unif(-2, 2))
        self.params[r'log$E_{p,c}$'] = Par(2, unif(0, 4))
        self.params[r'log$A_c$'] = Par(0, unif(-6, 6))
        self.params[r'$t_0$'] = Par(0, unif(-20, 20))
        self.params[r'$t_c$'] = Par(10, unif(0, 50))

    def func(self, E, T, O=None):  # noqa: E741
        """Return the time-dependent HLE cutoff-power-law at ``(E, T)``."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value

        alpha = self.params[r'$\alpha$'].value
        logEpc = self.params[r'log$E_{p,c}$'].value
        logAc = self.params[r'log$A_c$'].value
        t0 = self.params[r'$t_0$'].value
        tc = self.params[r'$t_c$'].value

        Epc = 10**logEpc
        Ac = 10**logAc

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

        if tc <= t0 or tc > np.min(T):
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        zi = 1 + redshift
        E = E * zi

        Ept = Epc * ((T - t0) / (tc - t0)) ** (-1)
        At = Ac * ((T - t0) / (tc - t0)) ** (alpha - 1)
        phtspec = At * (E / epiv) ** alpha * np.exp(-(2 + alpha) * E / Ept)

        return phtspec[0] if scalar else phtspec

    def _valid_time_interval(self, t1, t2):

        t0 = self.params[r'$t_0$'].value
        tc = self.params[r'$t_c$'].value

        return bool(tc > t0 and t1 >= tc)


class hleband(Additive):
    """High-latitude-emission curvature model for a Band function (time-dependent)."""

    def __init__(self):
        """Initialise HLE Band with alpha, beta, log-Ep/c, log-Ac, t0, tc."""

        self.expr = 'hleband'
        self.comment = 'curvature effect model for band function'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)
        self.config['pivot_energy'] = Cfg(100.0)

        self.params = OrderedDict()
        self.params[r'$\alpha$'] = Par(-1, unif(-2, 2))
        self.params[r'$\beta$'] = Par(-4, unif(-6, -2))
        self.params[r'log$E_{p,c}$'] = Par(2, unif(0, 4))
        self.params[r'log$A_c$'] = Par(0, unif(-6, 6))
        self.params[r'$t_0$'] = Par(0, unif(-20, 20))
        self.params[r'$t_c$'] = Par(10, unif(0, 50))

    def func(self, E, T, O=None):  # noqa: E741
        """Return the time-dependent HLE Band-function at ``(E, T)``."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value

        alpha = self.params[r'$\alpha$'].value
        beta = self.params[r'$\beta$'].value
        logEpc = self.params[r'log$E_{p,c}$'].value
        logAc = self.params[r'log$A_c$'].value
        t0 = self.params[r'$t_0$'].value
        tc = self.params[r'$t_c$'].value

        Epc = 10**logEpc
        Ac = 10**logAc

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

        if tc <= t0 or tc > np.min(T):
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        zi = 1 + redshift
        E = E * zi

        Ept = Epc * ((T - t0) / (tc - t0)) ** (-1)
        At = Ac * ((T - t0) / (tc - t0)) ** (alpha - 1)
        Ebt = (alpha - beta) / (alpha + 2) * Ept
        phtspec = np.zeros_like(E, dtype=float)

        i1 = Ebt > E
        i2 = Ebt <= E
        phtspec[i1] = At[i1] * (E[i1] / epiv) ** alpha * np.exp(-(2 + alpha) * E[i1] / Ept[i1])
        phtspec[i2] = (
            At[i2]
            * (Ebt[i2] / epiv) ** (alpha - beta)
            * np.exp(beta - alpha)
            * (E[i2] / epiv) ** beta
        )

        return phtspec[0] if scalar else phtspec

    def _valid_time_interval(self, t1, t2):

        t0 = self.params[r'$t_0$'].value
        tc = self.params[r'$t_c$'].value

        return bool(tc > t0 and t1 >= tc)


class uzsync(Additive):
    """Fast-cooling synchrotron emission in a decaying magnetic field.

    Implements the single-zone model of Uhm & Zhang (2014, Nature Physics,
    10, 351) and Zhang et al. (2016, ApJ, 816, 72) backed by the pure-Python
    Numba solver in :mod:`bayspec.model.physics.synchrotron`.

    With ``time_dependent=True`` (default), ``func(E, T)`` evaluates the
    spectrum at observer cooling age ``t_hat = T - t_0`` (with ``t_0`` frozen
    at ``0.0`` by default). Set ``time_dependent=False`` for single-epoch
    fitting with a free cooling age parameter ``t_hat``.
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

        self._base_params = OrderedDict()
        self._base_params[r'log$B_0$'] = Par(1.5, unif(0, 3))
        self._base_params[r'$b$'] = Par(1.0, unif(0, 2.5))
        self._base_params[r'log$\gamma_m$'] = Par(5.0, unif(2, 7))
        self._base_params[r'log$\Gamma$'] = Par(2.5, unif(1, 3.5))
        self._base_params[r'$p$'] = Par(2.8, unif(1.5, 6.0))
        self._base_params[r'$q$'] = Par(0.0, unif(-2, 5))
        self._base_params[r'log$R_{inj,0}$'] = Par(47.0, unif(40, 54))
        self._t0_par = Par(0.0, unif(-20, 20), frozen=True)
        self._that_par = Par(1.0, unif(0.01, 20.0))
        self._active_params = None
        self._active_time_mode = None

    @cached_property(lambda self: self.config['time_dependent'].value)
    def params(self):
        """Return the parameter dict chosen by the ``time_dependent`` config flag."""

        if self._active_params is not None:
            for key in self._base_params:
                if key in self._active_params:
                    self._base_params[key] = self._active_params[key]
            if self._active_time_mode is True and r'$t_0$' in self._active_params:
                self._t0_par = self._active_params[r'$t_0$']
            elif self._active_time_mode is False and r'$\hat{t}$' in self._active_params:
                self._that_par = self._active_params[r'$\hat{t}$']

        mode = self.config['time_dependent'].value
        params = OrderedDict(self._base_params)
        if mode is True:
            params[r'$t_0$'] = self._t0_par

        elif mode is False:
            params[r'$\hat{t}$'] = self._that_par

        else:
            raise ValueError('Invalid value for time_dependent config.')

        self._active_params = params
        self._active_time_mode = mode

        return params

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
        if time_dependent is True:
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

        if time_dependent is False:
            return float(self.params[r'$\hat{t}$'].value)

        raise ValueError('Invalid value for time_dependent config.')

    def _valid_time_interval(self, t1, t2):

        if self.config['time_dependent'].value is True:
            return bool(t1 >= self.params[r'$t_0$'].value)

        return True

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the uzsync photon flux density at energies ``E`` and time ``T``."""

        E_arr = np.asarray(E, dtype=float)
        t_hat = self._resolve_t_hat(E_arr, T)

        redshift = self.config['redshift'].value
        r_0 = self.config['r_0'].value
        r_start = self.config['r_start'].value
        gamma_max = 10.0 ** self.config['log_gamma_max'].value
        adiabatic = self.config['adiabatic'].value
        n_gamma = int(self.config['n_gamma'].value)
        n_quad = int(self.config['n_quad'].value)
        n_energy = int(self.config['n_energy'].value)
        DL = self.luminosity_distance

        B0 = 10.0 ** self.params[r'log$B_0$'].value
        b = self.params[r'$b$'].value
        gamma_m = 10.0 ** self.params[r'log$\gamma_m$'].value
        Gamma = 10.0 ** self.params[r'log$\Gamma$'].value
        p = self.params[r'$p$'].value
        q = self.params[r'$q$'].value
        R_inj0 = 10.0 ** self.params[r'log$R_{inj,0}$'].value

        phtspec = calc_uzsync_phtspec(
            E_arr,
            t_hat,
            B0,
            b,
            gamma_m,
            Gamma,
            p,
            q,
            R_inj0,
            redshift,
            DL,
            r_0=r_0,
            r_start=r_start,
            gamma_max=gamma_max,
            adiabatic=adiabatic,
            n_gamma=n_gamma,
            n_quad=n_quad,
            n_energy=n_energy,
        )

        return phtspec

    def elecspec(self, t_obs=None, gamma_min=1.0):
        r"""Return the comoving electron distribution :math:`\mathrm{d}N'_e/\mathrm{d}\gamma'_e`.

        Args:
            t_obs: Observer-frame time(s) in seconds since injection start (or
                since ``t_0`` when ``time_dependent=True``). If ``None`` and
                ``time_dependent=False``, defaults to the ``t_hat`` parameter.
            gamma_min: Lower bound of the electron Lorentz-factor grid.

        Returns:
            Dict with keys ``'gamma'``, ``'Ne'``, ``'R'``, ``'B'``, ``'t_hat'``,
            and ``'N_below'`` (electrons cooled below the lowest grid edge).
        """

        if t_obs is None:
            if self.config['time_dependent'].value is False:
                t_hat = float(self.params[r'$\hat{t}$'].value)
            else:
                raise ValueError('t_obs is required when time_dependent is True')
        else:
            t_arr = np.asarray(t_obs, dtype=float)
            if self.config['time_dependent'].value is True:
                t_hat = t_arr - self.params[r'$t_0$'].value
            else:
                t_hat = t_arr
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
            redshift=self.config['redshift'].value,
            r_0=self.config['r_0'].value,
            r_start=self.config['r_start'].value,
            gamma_max=10.0 ** self.config['log_gamma_max'].value,
            adiabatic=self.config['adiabatic'].value,
            gamma_min=gamma_min,
            n_gamma=int(self.config['n_gamma'].value),
            n_quad=int(self.config['n_quad'].value),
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
        r"""Return the synchrotron flux density :math:`F_\nu` in ``'mJy'`` or ``'cgs'``."""

        if unit not in ('mJy', 'cgs'):
            raise ValueError("unit must be 'mJy' or 'cgs'.")

        phtspec = self.func(E, T)
        F_nu_cgs = phtspec * H_PLANCK * np.asarray(E, dtype=float)
        if np.ndim(phtspec) == 0:
            F_nu_cgs = float(F_nu_cgs)

        if unit == 'mJy':
            return F_nu_cgs * ERG_S_CM2_HZ_TO_MJY

        return F_nu_cgs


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

        self._base_params = OrderedDict()
        self._base_params[r'log$B_0$'] = Par(1.5, unif(-1, 4))
        self._base_params[r'$\alpha_B$'] = Par(1.5, unif(0, 3))
        self._base_params[r'log$\gamma_m$'] = Par(5.0, unif(2, 7))
        self._base_params[r'log$\Gamma$'] = Par(2.2, unif(1, 3.5))
        self._base_params[r'$p$'] = Par(3.0, unif(1.5, 6.0))
        self._base_params[r'$t_{inj}$'] = Par(3.0, unif(0.01, 50.0))
        self._base_params[r'$q$'] = Par(0.0, unif(-2, 10), frozen=True)
        self._base_params[r'log$R_0$'] = Par(15.0, unif(12, 17))
        self._norm_pars = {
            'rate': Par(48.0, unif(40, 56)),
            'Q0_cm': Par(50.0, unif(30, 65)),
            'Q0_s': Par(60.0, unif(40, 75)),
        }
        self._t0_par = Par(0.0, unif(-20, 20), frozen=True)
        self._active_params = None
        self._active_norm_mode = None

    @cached_property(lambda self: self.config['norm_mode'].value)
    def params(self):
        """Return the parameter dict chosen by the ``norm_mode`` config flag."""

        if self._active_params is not None:
            for key in self._base_params:
                if key in self._active_params:
                    self._base_params[key] = self._active_params[key]
            if r'$t_0$' in self._active_params:
                self._t0_par = self._active_params[r'$t_0$']
            if self._active_norm_mode == 'rate' and r'log$R_{inj,0}$' in self._active_params:
                self._norm_pars['rate'] = self._active_params[r'log$R_{inj,0}$']
            elif self._active_norm_mode in ('Q0_cm', 'Q0_s') and r'log$Q_0$' in self._active_params:
                self._norm_pars[self._active_norm_mode] = self._active_params[r'log$Q_0$']

        mode = self.config['norm_mode'].value
        params = OrderedDict(self._base_params)

        if mode == 'rate':
            params[r'log$R_{inj,0}$'] = self._norm_pars['rate']
        elif mode == 'Q0_cm':
            params[r'log$Q_0$'] = self._norm_pars['Q0_cm']
        elif mode == 'Q0_s':
            params[r'log$Q_0$'] = self._norm_pars['Q0_s']
        else:
            raise ValueError("Invalid norm_mode config; expected 'rate', 'Q0_cm', or 'Q0_s'.")

        params[r'$t_0$'] = self._t0_par

        self._active_params = params
        self._active_norm_mode = mode

        return params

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

    def func(self, E, T, O=None):  # noqa: E741
        """Return the eatssync EATS photon flux density at energies ``E`` and time ``T``."""

        E_arr = np.asarray(E, dtype=float)
        t_hat = self._resolve_t_hat(E_arr, T)

        redshift = self.config['redshift'].value
        gamma_max = 10.0 ** self.config['log_gamma_max'].value
        theta_j = self.config['theta_j'].value
        adiabatic = self.config['adiabatic'].value
        norm_mode = self.config['norm_mode'].value
        n_gamma = int(self.config['n_gamma'].value)
        n_quad = int(self.config['n_quad'].value)
        n_radius = int(self.config['n_radius'].value)
        n_eats = int(self.config['n_eats'].value)
        n_energy = int(self.config['n_energy'].value)
        DL = self.luminosity_distance

        B0 = 10.0 ** self.params[r'log$B_0$'].value
        alpha_B = self.params[r'$\alpha_B$'].value
        gamma_m = 10.0 ** self.params[r'log$\gamma_m$'].value
        Gamma = 10.0 ** self.params[r'log$\Gamma$'].value
        p = self.params[r'$p$'].value
        t_inj = self.params[r'$t_{inj}$'].value
        q = self.params[r'$q$'].value
        R_0 = 10.0 ** self.params[r'log$R_0$'].value
        norm_val = self._get_norm_value()

        phtspec = calc_eatssync_phtspec(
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
            redshift,
            DL,
            norm_mode=norm_mode,
            gamma_max=gamma_max,
            theta_j=theta_j,
            adiabatic=adiabatic,
            n_gamma=n_gamma,
            n_quad=n_quad,
            n_radius=n_radius,
            n_eats=n_eats,
            n_energy=n_energy,
        )

        return phtspec

    def elecspec(self, t_obs=None, t_src=None, R=None, gamma_min=1.0):
        r"""Return comoving electron spectra :math:`\mathrm{d}N'_e/\mathrm{d}\gamma'_e`.

        Supply exactly one of ``t_obs`` (observer time in s, shifted by ``t_0``),
        ``t_src`` (source-frame elapsed time since ``R_0`` in s, as in Yan et al.
        2024 Fig. 2d), or ``R`` (shell radius in cm, strictly ``> R_0``).

        Returns:
            Dict with keys ``'gamma'``, ``'Ne'``, ``'R'``, ``'B'``, ``'t_src'``,
            and ``'N_below'`` (electrons cooled below the lowest grid edge).
        """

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
            redshift=self.config['redshift'].value,
            norm_mode=self.config['norm_mode'].value,
            gamma_max=10.0 ** self.config['log_gamma_max'].value,
            adiabatic=self.config['adiabatic'].value,
            gamma_min=gamma_min,
            n_gamma=int(self.config['n_gamma'].value),
            n_quad=int(self.config['n_quad'].value),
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

    def flux_density(self, E, T, unit='mJy'):
        r"""Return the EATS synchrotron flux density :math:`F_\nu` in ``'mJy'`` or ``'cgs'``."""

        if unit not in ('mJy', 'cgs'):
            raise ValueError("unit must be 'mJy' or 'cgs'.")

        phtspec = self.func(E, T)
        F_nu_cgs = phtspec * H_PLANCK * np.asarray(E, dtype=float)
        if np.ndim(phtspec) == 0:
            F_nu_cgs = float(F_nu_cgs)

        if unit == 'mJy':
            return F_nu_cgs * ERG_S_CM2_HZ_TO_MJY

        return F_nu_cgs

    def lightcurve(self, response_list, time_list, tarr):
        """Return model-predicted detector count-rate spectra across ``tarr``.

        Evaluates every valid epoch in ``tarr`` in a single batched pass over
        the shared electron-cooling grid before folding each epoch through its
        nearest response matrix in ``response_list``. Epochs with ``t - t_0 <= 0``
        yield all-NaN arrays without affecting valid epochs.
        """

        if len(response_list) == 0 or len(response_list) != len(time_list):
            raise ValueError('response_list and time_list must be non-empty with equal length.')

        tarr_arr = np.atleast_1d(np.asarray(tarr, dtype=float))
        if tarr_arr.ndim != 1:
            raise ValueError('tarr must be a scalar or 1D sequence of observer times.')
        if tarr_arr.size == 0:
            return []

        time_arr = np.asarray(time_list, dtype=float)
        idx = np.argmin(np.abs(tarr_arr[:, None] - time_arr[None, :]), axis=1)

        t0 = self.params[r'$t_0$'].value
        valid_mask = np.isfinite(tarr_arr) & ((tarr_arr - t0) > 0.0)

        negrid = 5
        scale = np.linspace(0.0, 1.0, negrid, dtype=float)

        egrids = []
        tgrids = []
        valid_entries = []
        for pos, (ti, j, is_valid) in enumerate(zip(tarr_arr, idx, valid_mask, strict=False)):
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
        for pos, nbin, j in valid_entries:
            phtflux = flat_phtflux[offset : offset + nbin]
            offset += nbin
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
