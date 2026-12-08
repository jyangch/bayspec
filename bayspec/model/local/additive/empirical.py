"""Empirical additive photon-spectrum models shipped with bayspec.

Includes standard power-law, cutoff power-law, smoothly broken power-law
(``sbpl``--``sb4pl``), Band-function families, and time-dependent
high-latitude curvature-effect parameterizations (``hlecpl``, ``hleband``).
"""

from collections import OrderedDict

import numpy as np
from scipy.optimize import brentq

from ....util.param import Cfg, Par
from ....util.prior import unif
from ....util.tools import cached_property
from ...model import Additive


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
        self._init_mode_pars()

    def _init_mode_pars(self):
        self._mode_pars = {
            True: OrderedDict(
                [
                    (r'$\alpha$', Par(-1, unif(-2, 2))),
                    (r'log$E_p$', Par(2, unif(0, 4))),
                    (r'log$A$', Par(0, unif(-10, 10))),
                ]
            ),
            False: OrderedDict(
                [
                    (r'$\alpha$', Par(-1, unif(-8, 4))),
                    (r'log$E_c$', Par(2, unif(0, 4))),
                    (r'log$A$', Par(0, unif(-10, 10))),
                ]
            ),
        }
        if '_cached_params' in self.__dict__ and isinstance(
            self.__dict__.get('_cached_dep_params'), (bool, np.bool_)
        ):
            self._mode_pars[bool(self.__dict__['_cached_dep_params'])] = OrderedDict(
                self.__dict__['_cached_params']
            )

    @cached_property(lambda self: self.config['vfv_peak'].value)
    def params(self):
        """Return the parameter dict chosen by the ``vfv_peak`` config flag."""

        peak = self.config['vfv_peak'].value
        if not isinstance(peak, (bool, np.bool_)):
            raise ValueError('Invalid value for vfv_peak config.')
        if not hasattr(self, '_mode_pars'):
            self._init_mode_pars()

        return self._mode_pars[bool(peak)]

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
        self._init_mode_pars()

    def _init_mode_pars(self):
        self._mode_pars = {
            True: OrderedDict(
                [
                    (r'$\alpha$', Par(-1, unif(-2, 2))),
                    (r'$\beta$', Par(-3, unif(-6, -2))),
                    (r'log$E_p$', Par(2, unif(0, 4))),
                    (r'log$A$', Par(0, unif(-10, 10))),
                ]
            ),
            False: OrderedDict(
                [
                    (r'$\alpha_1$', Par(-1, unif(-6, 4))),
                    (r'$\alpha_2$', Par(-3, unif(-6, 4))),
                    (r'log$E_b$', Par(2, unif(0, 4))),
                    (r'log$A$', Par(0, unif(-10, 10))),
                ]
            ),
        }
        if '_cached_params' in self.__dict__ and isinstance(
            self.__dict__.get('_cached_dep_params'), (bool, np.bool_)
        ):
            self._mode_pars[bool(self.__dict__['_cached_dep_params'])] = OrderedDict(
                self.__dict__['_cached_params']
            )

    @cached_property(lambda self: self.config['vfv_peak'].value)
    def params(self):
        """Return the parameter dict chosen by the ``vfv_peak`` config flag."""

        peak = self.config['vfv_peak'].value
        if not isinstance(peak, (bool, np.bool_)):
            raise ValueError('Invalid value for vfv_peak config.')
        if not hasattr(self, '_mode_pars'):
            self._init_mode_pars()

        return self._mode_pars[bool(peak)]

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
        self._init_mode_pars()

    def _init_mode_pars(self):
        self._mode_pars = {
            True: OrderedDict(
                [
                    (r'$\alpha_1$', Par(1, unif(-2, 2))),
                    (r'$\alpha_2$', Par(-1, unif(-2, 2))),
                    (r'log$E_b$', Par(1, unif(-1, 3))),
                    (r'log$E_p$', Par(2, unif(0, 4))),
                    (r'log$A$', Par(0, unif(-10, 10))),
                ]
            ),
            False: OrderedDict(
                [
                    (r'$\alpha_1$', Par(1, unif(-6, 4))),
                    (r'$\alpha_2$', Par(-1, unif(-6, 4))),
                    (r'log$E_b$', Par(1, unif(-1, 3))),
                    (r'log$E_c$', Par(2, unif(0, 4))),
                    (r'log$A$', Par(0, unif(-10, 10))),
                ]
            ),
        }
        if '_cached_params' in self.__dict__ and isinstance(
            self.__dict__.get('_cached_dep_params'), (bool, np.bool_)
        ):
            self._mode_pars[bool(self.__dict__['_cached_dep_params'])] = OrderedDict(
                self.__dict__['_cached_params']
            )

    @cached_property(lambda self: self.config['vfv_peak'].value)
    def params(self):
        """Return the parameter dict chosen by the ``vfv_peak`` config flag."""

        peak = self.config['vfv_peak'].value
        if not isinstance(peak, (bool, np.bool_)):
            raise ValueError('Invalid value for vfv_peak config.')
        if not hasattr(self, '_mode_pars'):
            self._init_mode_pars()

        return self._mode_pars[bool(peak)]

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
        self._init_mode_pars()

    def _init_mode_pars(self):
        self._mode_pars = {
            True: OrderedDict(
                [
                    (r'$\alpha_1$', Par(1, unif(-2, 2))),
                    (r'$\alpha_2$', Par(-1, unif(-2, 2))),
                    (r'$\beta$', Par(-3, unif(-6, -2))),
                    (r'log$E_b$', Par(1, unif(-1, 3))),
                    (r'log$E_p$', Par(2, unif(0, 4))),
                    (r'log$A$', Par(0, unif(-10, 10))),
                ]
            ),
            False: OrderedDict(
                [
                    (r'$\alpha_1$', Par(1, unif(-6, 4))),
                    (r'$\alpha_2$', Par(-1, unif(-6, 4))),
                    (r'$\alpha_3$', Par(-3, unif(-6, 4))),
                    (r'log$E_{b1}$', Par(1, unif(-1, 3))),
                    (r'log$E_{b2}$', Par(2, unif(0, 4))),
                    (r'log$A$', Par(0, unif(-10, 10))),
                ]
            ),
        }
        if '_cached_params' in self.__dict__ and isinstance(
            self.__dict__.get('_cached_dep_params'), (bool, np.bool_)
        ):
            self._mode_pars[bool(self.__dict__['_cached_dep_params'])] = OrderedDict(
                self.__dict__['_cached_params']
            )

    @cached_property(lambda self: self.config['vfv_peak'].value)
    def params(self):
        """Return the parameter dict chosen by the ``vfv_peak`` config flag."""

        peak = self.config['vfv_peak'].value
        if not isinstance(peak, (bool, np.bool_)):
            raise ValueError('Invalid value for vfv_peak config.')
        if not hasattr(self, '_mode_pars'):
            self._init_mode_pars()

        return self._mode_pars[bool(peak)]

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
        self._init_mode_pars()

    def _init_mode_pars(self):
        self._mode_pars = {
            True: OrderedDict(
                [
                    (r'$\alpha$', Par(-1, unif(-2, 2))),
                    (r'$\beta$', Par(-3, unif(-6, -2))),
                    (r'log$E_p$', Par(2, unif(0, 4))),
                    (r'log$A$', Par(0, unif(-10, 10))),
                ]
            ),
            False: OrderedDict(
                [
                    (r'$\alpha_1$', Par(-1, unif(-6, 4))),
                    (r'$\alpha_2$', Par(-3, unif(-6, 4))),
                    (r'log$E_b$', Par(2, unif(0, 4))),
                    (r'log$A$', Par(0, unif(-10, 10))),
                ]
            ),
        }
        if '_cached_params' in self.__dict__ and isinstance(
            self.__dict__.get('_cached_dep_params'), (bool, np.bool_)
        ):
            self._mode_pars[bool(self.__dict__['_cached_dep_params'])] = OrderedDict(
                self.__dict__['_cached_params']
            )

    @cached_property(lambda self: self.config['vfv_peak'].value)
    def params(self):
        """Return the parameter dict chosen by the ``vfv_peak`` config flag."""

        peak = self.config['vfv_peak'].value
        if not isinstance(peak, (bool, np.bool_)):
            raise ValueError('Invalid value for vfv_peak config.')
        if not hasattr(self, '_mode_pars'):
            self._init_mode_pars()

        return self._mode_pars[bool(peak)]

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
        self._init_mode_pars()

    def _init_mode_pars(self):
        self._mode_pars = {
            True: OrderedDict(
                [
                    (r'$\alpha_1$', Par(1, unif(-2, 2))),
                    (r'$\alpha_2$', Par(-1, unif(-2, 2))),
                    (r'log$E_b$', Par(1, unif(-1, 3))),
                    (r'log$E_p$', Par(2, unif(0, 4))),
                    (r'log$A$', Par(0, unif(-10, 10))),
                ]
            ),
            False: OrderedDict(
                [
                    (r'$\alpha_1$', Par(1, unif(-6, 4))),
                    (r'$\alpha_2$', Par(-1, unif(-6, 4))),
                    (r'log$E_b$', Par(1, unif(-1, 3))),
                    (r'log$E_c$', Par(2, unif(0, 4))),
                    (r'log$A$', Par(0, unif(-10, 10))),
                ]
            ),
        }
        if '_cached_params' in self.__dict__ and isinstance(
            self.__dict__.get('_cached_dep_params'), (bool, np.bool_)
        ):
            self._mode_pars[bool(self.__dict__['_cached_dep_params'])] = OrderedDict(
                self.__dict__['_cached_params']
            )

    @cached_property(lambda self: self.config['vfv_peak'].value)
    def params(self):
        """Return the parameter dict chosen by the ``vfv_peak`` config flag."""

        peak = self.config['vfv_peak'].value
        if not isinstance(peak, (bool, np.bool_)):
            raise ValueError('Invalid value for vfv_peak config.')
        if not hasattr(self, '_mode_pars'):
            self._init_mode_pars()

        return self._mode_pars[bool(peak)]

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

        if tc <= t0:
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        phtspec = np.full_like(E, np.nan, dtype=float)
        valid = tc <= T
        if np.any(valid):
            Ev = E[valid] * (1 + redshift)
            tv = (T[valid] - t0) / (tc - t0)
            Ept = Epc * tv ** (-1)
            At = Ac * tv ** (alpha - 1)
            phtspec[valid] = At * (Ev / epiv) ** alpha * np.exp(-(2 + alpha) * Ev / Ept)

        return float(phtspec[0]) if scalar else phtspec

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

        if tc <= t0:
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        phtspec = np.full_like(E, np.nan, dtype=float)
        valid = tc <= T
        if np.any(valid):
            Ev = E[valid] * (1 + redshift)
            tv = (T[valid] - t0) / (tc - t0)
            Ept = Epc * tv ** (-1)
            At = Ac * tv ** (alpha - 1)
            Ebt = (alpha - beta) / (alpha + 2) * Ept
            spec_v = np.empty_like(Ev, dtype=float)

            i1 = Ebt > Ev
            i2 = ~i1
            spec_v[i1] = At[i1] * (Ev[i1] / epiv) ** alpha * np.exp(-(2 + alpha) * Ev[i1] / Ept[i1])
            spec_v[i2] = (
                At[i2]
                * (Ebt[i2] / epiv) ** (alpha - beta)
                * np.exp(beta - alpha)
                * (Ev[i2] / epiv) ** beta
            )
            phtspec[valid] = spec_v

        return float(phtspec[0]) if scalar else phtspec

    def _valid_time_interval(self, t1, t2):

        t0 = self.params[r'$t_0$'].value
        tc = self.params[r'$t_c$'].value

        return bool(tc > t0 and t1 >= tc)


__all__ = [
    'band',
    'cband',
    'cpl',
    'csb2pl',
    'csbpl',
    'dband',
    'dsbpl',
    'hleband',
    'hlecpl',
    'pl',
    'sb2pl',
    'sb3pl',
    'sb4pl',
    'sbpl',
    'tsbpl',
]
