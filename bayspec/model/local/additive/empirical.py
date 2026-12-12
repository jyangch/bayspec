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
from ....util.tools import log_cosh, match_energy_time
from ...model import Additive, _ModeParamsMixin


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


class _PeakSwitchAdditive(_ModeParamsMixin, Additive):
    """Private base for additive models whose parameter table switches on ``vfv_peak``."""

    _MODE_KEY = 'vfv_peak'


class cpl(_PeakSwitchAdditive):
    """Power law with an exponential high-energy cutoff (``vfv_peak`` aware)."""

    def __init__(self):
        """Initialise cutoff power-law; parameters switch on ``vfv_peak`` config."""

        self.expr = 'cpl'
        self.comment = 'power-law model with high-energy cutoff'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0.0)
        self.config['pivot_energy'] = Cfg(1.0)
        self.config['vfv_peak'] = Cfg(True)

        self._init_mode_params()

    def _build_mode_params(self):

        return {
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


class _LogCoshMath:
    r"""Private mixin with the log-cosh multi-break shape of the ``*sbpl`` family.

    Breaks add linearly in ``log10 N`` and in the local slope:

    .. math::

        \log_{10} N = \log_{10} A + b \log_{10}(E/E_{piv})
        + \sum_i m_i \delta_i [\ln\cosh q_i - \ln\cosh q_{i,piv}],
        \quad \frac{d\ln N}{d\ln E} = b + \sum_i m_i \tanh q_i,

    with ``b = (alpha_first + alpha_last) / 2``, ``m_i = (alpha_{i+1} - alpha_i) / 2``
    and ``q_i = log10(E / Eb_i) / delta_i``. Energies are in keV and the
    smoothness ``delta_i`` is the break half-width in decades of energy.
    """

    @staticmethod
    def _logcosh_spec(E, epiv, Amp, alphas, breaks, deltas):
        """Return the multi-break photon spectrum normalised to ``Amp`` at ``epiv``."""

        b = (alphas[0] + alphas[-1]) / 2
        shape, shape_piv = 0.0, 0.0
        for alpha_lo, alpha_hi, Eb, delta in zip(
            alphas[:-1], alphas[1:], breaks, deltas, strict=True
        ):
            m = (alpha_hi - alpha_lo) / 2
            shape = shape + m * delta * log_cosh(np.log10(E / Eb) / delta)
            shape_piv = shape_piv + m * delta * log_cosh(np.log10(epiv / Eb) / delta)

        return Amp * (E / epiv) ** b * 10 ** (shape - shape_piv)

    @staticmethod
    def _logcosh_slope(E, alphas, breaks, deltas):
        """Return the local slope ``d ln N / d ln E`` of the multi-break shape."""

        slope = (alphas[0] + alphas[-1]) / 2
        for alpha_lo, alpha_hi, Eb, delta in zip(
            alphas[:-1], alphas[1:], breaks, deltas, strict=True
        ):
            m = (alpha_hi - alpha_lo) / 2
            slope = slope + m * np.tanh(np.log10(E / Eb) / delta)

        return slope


class sbpl(_LogCoshMath, _PeakSwitchAdditive):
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

        self._init_mode_params()

    def _build_mode_params(self):

        return {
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

    def _resolve_shape_pars(self):
        """Return ``(alphas, breaks, deltas)`` of the active mode.

        Returns:
            Tuple of photon indices, break energies (keV) and smoothness
            widths (decades), or ``None`` when the parameters leave the valid domain.
        """

        peak = self.config['vfv_peak'].value
        delta = self.config['smoothness'].value

        if not (delta > 0):
            return None

        if peak:
            alpha1 = self.params[r'$\alpha$'].value
            alpha2 = self.params[r'$\beta$'].value

            logEp = self.params[r'log$E_p$'].value
            Ep = 10**logEp

            if not (alpha1 > -2 and alpha2 < -2):
                return None

            Eb = Ep / (10 ** (delta * np.arctanh((alpha1 + alpha2 + 4) / (alpha1 - alpha2))))

        else:
            alpha1 = self.params[r'$\alpha_1$'].value
            alpha2 = self.params[r'$\alpha_2$'].value

            logEb = self.params[r'log$E_b$'].value
            Eb = 10**logEb

        return (alpha1, alpha2), (Eb,), (delta,)

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the sbpl photon spectrum joining two power laws at ``Eb``."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        shape_pars = self._resolve_shape_pars()
        if shape_pars is None:
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)
        alphas, breaks, deltas = shape_pars

        logA = self.params[r'log$A$'].value
        Amp = 10**logA

        zi = 1 + redshift
        E = E * zi

        phtspec = self._logcosh_spec(E, epiv, Amp, alphas, breaks, deltas)

        return phtspec[0] if scalar else phtspec

    def slope_func(self, E, T=None, O=None):  # noqa: E741
        """Return the local spectral slope of the sbpl model at ``E``."""

        redshift = self.config['redshift'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        shape_pars = self._resolve_shape_pars()
        if shape_pars is None:
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)
        alphas, breaks, deltas = shape_pars

        zi = 1 + redshift
        E = E * zi

        slope = self._logcosh_slope(E, alphas, breaks, deltas)

        return slope[0] if scalar else slope


class csbpl(_LogCoshMath, _PeakSwitchAdditive):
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

        self._init_mode_params()

    def _build_mode_params(self):

        return {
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

    @staticmethod
    def _is_high_energy_peak(alpha1, alpha2, qp, delta, cutoff_factor):
        """Require a local maximum at Ep and exclude higher-energy maxima.

        The cutoff model reduces the remaining-extrema condition to a
        quadratic in tanh(q), so the check uses an analytic solution.
        """

        if alpha1 >= alpha2:
            return True

        m = (alpha2 - alpha1) / 2
        width = delta * np.log(10.0)
        peak_curvature = m / width * np.exp(-2 * log_cosh(qp)) - cutoff_factor
        if peak_curvature >= 0:
            return False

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

    def _resolve_shape_pars(self):
        """Return ``(alphas, breaks, deltas, Ec)`` of the active mode.

        Returns:
            Tuple of photon indices, break energies (keV), smoothness widths (decades)
            and cutoff energy (keV), or ``None`` when the parameters leave the valid domain.
        """

        peak = self.config['vfv_peak'].value
        delta = self.config['smoothness'].value

        if not (delta > 0):
            return None

        alpha1 = self.params[r'$\alpha_1$'].value
        alpha2 = self.params[r'$\alpha_2$'].value

        logEb = self.params[r'log$E_b$'].value
        Eb = 10**logEb

        if peak:
            logEp = self.params[r'log$E_p$'].value
            Ep = 10**logEp

            if not alpha2 > -2:
                return None

            qp = (logEp - logEb) / delta
            cutoff_factor = 2 + alpha2 + (alpha1 - alpha2) * np.exp(-np.logaddexp(0.0, 2 * qp))

            if cutoff_factor <= 0:
                return None

            if not self._is_high_energy_peak(alpha1, alpha2, qp, delta, cutoff_factor):
                return None

            Ec = Ep / cutoff_factor

        else:
            logEc = self.params[r'log$E_c$'].value
            Ec = 10**logEc

        return (alpha1, alpha2), (Eb,), (delta,), Ec

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the csbpl photon spectrum with exponential cutoff."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        shape_pars = self._resolve_shape_pars()
        if shape_pars is None:
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)
        alphas, breaks, deltas, Ec = shape_pars

        logA = self.params[r'log$A$'].value
        Amp = 10**logA

        zi = 1 + redshift
        E = E * zi

        phtspec = self._logcosh_spec(E, epiv, Amp, alphas, breaks, deltas) * np.exp(-E / Ec)

        return phtspec[0] if scalar else phtspec

    def slope_func(self, E, T=None, O=None):  # noqa: E741
        """Return the local spectral slope of the csbpl model at ``E``."""

        redshift = self.config['redshift'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        shape_pars = self._resolve_shape_pars()
        if shape_pars is None:
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)
        alphas, breaks, deltas, Ec = shape_pars

        zi = 1 + redshift
        E = E * zi

        slope = self._logcosh_slope(E, alphas, breaks, deltas) - E / Ec

        return slope[0] if scalar else slope


class dsbpl(_LogCoshMath, _PeakSwitchAdditive):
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

        self._init_mode_params()

    def _build_mode_params(self):

        return {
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

    @staticmethod
    def _is_high_energy_peak(alpha1, alpha2, alpha3, qp1, qp2, delta1, delta2):
        """Require a local maximum at Ep and exclude higher-energy maxima.

        Independent transition widths give different powers of E/Ep.
        Use analytic exclusions first, then a bounded derivative-root solve
        only when a higher-energy maximum remains possible.
        """

        if alpha1 >= alpha2:
            return True

        width1, width2 = delta1 * np.log(10.0), delta2 * np.log(10.0)
        log_hardening = np.log((alpha2 - alpha1) / (2 * width1)) - 2 * log_cosh(qp1)
        log_softening = np.log((alpha2 - alpha3) / (2 * width2)) - 2 * log_cosh(qp2)
        if log_hardening >= log_softening:
            return False

        p, r = 2 / width1, 2 / width2
        if p <= r:
            return True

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

        logx_upper = (log_middle - log_right + 1) / r
        logx = brentq(derivative_balance, logx_turn, logx_upper, xtol=1e-12, rtol=1e-14)
        log_positive = np.logaddexp(log_c0 - r * logx, log_c1 + (p - r) * logx)
        log_negative = np.logaddexp(log_c2, log_c3 + p * logx)

        return log_positive <= log_negative

    def _resolve_shape_pars(self):
        """Return ``(alphas, breaks, deltas)`` of the active mode.

        Returns:
            Tuple of photon indices, break energies (keV) and smoothness
            widths (decades), or ``None`` when the parameters leave the valid domain.
        """

        peak = self.config['vfv_peak'].value
        delta1 = self.config['smoothness1'].value
        delta2 = self.config['smoothness2'].value

        if not (delta1 > 0 and delta2 > 0):
            return None

        alpha1 = self.params[r'$\alpha_1$'].value
        alpha2 = self.params[r'$\alpha_2$'].value

        if peak:
            alpha3 = self.params[r'$\beta$'].value

            logEb1 = self.params[r'log$E_b$'].value
            logEp = self.params[r'log$E_p$'].value

            if not (alpha1 > -2 and alpha2 > -2 > alpha3):
                return None

            qp1 = (logEp - logEb1) / delta1
            c = (alpha1 - alpha2) * np.exp(-np.logaddexp(0.0, 2.0 * qp1))
            numerator = alpha2 + 2.0 + c
            if alpha1 < alpha2:
                numerator = (
                    alpha1 + 2.0 + (alpha2 - alpha1) * np.exp(-np.logaddexp(0.0, -2.0 * qp1))
                )
            denominator = -alpha3 - 2.0 - c

            if numerator <= 0 or denominator <= 0:
                return None

            logEb2 = logEp - 0.5 * delta2 * (np.log(numerator) - np.log(denominator))
            qp2 = 0.5 * (np.log(numerator) - np.log(denominator))

            if not self._is_high_energy_peak(alpha1, alpha2, alpha3, qp1, qp2, delta1, delta2):
                return None

        else:
            alpha3 = self.params[r'$\alpha_3$'].value
            logEb1 = self.params[r'log$E_{b1}$'].value
            logEb2 = self.params[r'log$E_{b2}$'].value

        Eb1 = 10**logEb1
        Eb2 = 10**logEb2

        return (alpha1, alpha2, alpha3), (Eb1, Eb2), (delta1, delta2)

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the dsbpl photon spectrum, joining three power laws."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        shape_pars = self._resolve_shape_pars()
        if shape_pars is None:
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)
        alphas, breaks, deltas = shape_pars

        logA = self.params[r'log$A$'].value
        Amp = 10**logA

        zi = 1 + redshift
        E = E * zi

        phtspec = self._logcosh_spec(E, epiv, Amp, alphas, breaks, deltas)

        return phtspec[0] if scalar else phtspec

    def slope_func(self, E, T=None, O=None):  # noqa: E741
        """Return the local spectral slope of the dsbpl model at ``E``."""

        redshift = self.config['redshift'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        shape_pars = self._resolve_shape_pars()
        if shape_pars is None:
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)
        alphas, breaks, deltas = shape_pars

        zi = 1 + redshift
        E = E * zi

        slope = self._logcosh_slope(E, alphas, breaks, deltas)

        return slope[0] if scalar else slope


class tsbpl(_LogCoshMath, Additive):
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

    def _resolve_shape_pars(self):
        """Return ``(alphas, breaks, deltas)`` of the active mode.

        Returns:
            Tuple of photon indices, break energies (keV) and smoothness
            widths (decades), or ``None`` when the parameters leave the valid domain.
        """

        delta1 = self.config['smoothness1'].value
        delta2 = self.config['smoothness2'].value
        delta3 = self.config['smoothness3'].value

        if not (delta1 > 0 and delta2 > 0 and delta3 > 0):
            return None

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

        return (alpha1, alpha2, alpha3, alpha4), (Eb1, Eb2, Eb3), (delta1, delta2, delta3)

    def func(self, E, T=None, O=None):  # noqa: E741
        """Return the tsbpl photon spectrum, joining four power laws."""

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        shape_pars = self._resolve_shape_pars()
        if shape_pars is None:
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)
        alphas, breaks, deltas = shape_pars

        logA = self.params[r'log$A$'].value
        Amp = 10**logA

        zi = 1 + redshift
        E = E * zi

        phtspec = self._logcosh_spec(E, epiv, Amp, alphas, breaks, deltas)

        return phtspec[0] if scalar else phtspec

    def slope_func(self, E, T=None, O=None):  # noqa: E741
        """Return the local spectral slope of the tsbpl model at ``E``."""

        redshift = self.config['redshift'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        shape_pars = self._resolve_shape_pars()
        if shape_pars is None:
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)
        alphas, breaks, deltas = shape_pars

        zi = 1 + redshift
        E = E * zi

        slope = self._logcosh_slope(E, alphas, breaks, deltas)

        return slope[0] if scalar else slope


class _ConvexJoinMath:
    r"""Private mixin with the log-space convex joins of the ``sb*pl`` family.

    Each join returns :math:`\ln N(E)` up to a constant. The smooth minimum
    ``-logaddexp(-omega * a, -omega * b) / omega`` keeps the lower of ``a`` and
    ``b`` and sharpens as ``omega`` grows. Segment ``k + 1`` is scaled to meet
    the ``k``-segment spectrum at its break energy ``Eb_k`` (keV).
    """

    @staticmethod
    def _ln_pl(E, alpha, Eb):
        """Return the natural log of a power law ``(E / Eb) ** alpha``."""

        return alpha * (np.log(E) - np.log(Eb))

    @classmethod
    def _ln_convex_join(cls, E, alphas, breaks, omegas):
        """Return the natural log of the convex join of ``len(alphas)`` power laws.

        Args:
            E: Energy in keV, scalar or array.
            alphas: Photon indices of the segments, low to high energy.
            breaks: Break energies in keV, one fewer than ``alphas``.
            omegas: Smoothness of each break, same length as ``breaks``.

        Returns:
            ``ln N(E)`` up to a constant. The last segment is scaled to meet the
            join of the earlier segments at ``breaks[-1]``.
        """

        if len(alphas) == 2:
            logF_lo = cls._ln_pl(E, alphas[0], breaks[0])
            logF_hi = cls._ln_pl(E, alphas[1], breaks[0])
        else:
            logF_lo = cls._ln_convex_join(E, alphas[:-1], breaks[:-1], omegas[:-1])
            logF_hi = cls._ln_pl(E, alphas[-1], breaks[-1])
            logF_hi += cls._ln_convex_join(breaks[-1], alphas[:-1], breaks[:-1], omegas[:-1])

        omega = omegas[-1]

        return -np.logaddexp(-omega * logF_lo, -omega * logF_hi) / omega


class sb2pl(_ConvexJoinMath, _PeakSwitchAdditive):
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

        self._init_mode_params()

    def _build_mode_params(self):

        return {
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

        logf = self._ln_convex_join(E, (alpha1, alpha2), (Eb,), (omega,))
        logfpiv = self._ln_convex_join(epiv, (alpha1, alpha2), (Eb,), (omega,))

        phtspec = np.exp(logA * np.log(10.0) + (logf - logfpiv))

        return phtspec[0] if scalar else phtspec


class csb2pl(_ConvexJoinMath, _PeakSwitchAdditive):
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

        self._init_mode_params()

    def _build_mode_params(self):

        return {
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

        logf = self._ln_convex_join(E, (alpha1, alpha2), (Eb,), (omega,)) - E / Ec
        logfpiv = self._ln_convex_join(epiv, (alpha1, alpha2), (Eb,), (omega,))

        phtspec = np.exp(logA * np.log(10.0) + (logf - logfpiv))

        return phtspec[0] if scalar else phtspec


class sb3pl(_ConvexJoinMath, Additive):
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

        alphas = (alpha1, alpha2, alpha3)
        breaks = (Eb1, Eb2)
        omegas = (omega1, omega2)

        logf = self._ln_convex_join(E, alphas, breaks, omegas)
        logfpiv = self._ln_convex_join(epiv, alphas, breaks, omegas)

        phtspec = np.exp(logA * np.log(10.0) + (logf - logfpiv))

        return phtspec[0] if scalar else phtspec


class sb4pl(_ConvexJoinMath, Additive):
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

        if not alpha1 > alpha2 > alpha3 > alpha4:
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        zi = 1 + redshift
        E = E * zi

        alphas = (alpha1, alpha2, alpha3, alpha4)
        breaks = (Eb1, Eb2, Eb3)
        omegas = (omega1, omega2, omega3)

        logf = self._ln_convex_join(E, alphas, breaks, omegas)
        logfpiv = self._ln_convex_join(epiv, alphas, breaks, omegas)
        phtspec = np.exp(logA * np.log(10.0) + (logf - logfpiv))

        return phtspec[0] if scalar else phtspec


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
        """Return the Band-function photon spectrum; piecewise below/above ``Ebreak``.

        Returns NaN when ``alpha <= -2`` or ``alpha < beta``, where the break
        energy is not positive.
        """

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

        if not (alpha > -2 and alpha >= beta):
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        zi = 1 + redshift
        E = E * zi

        Ec = Ep / (2 + alpha)
        Eb = (alpha - beta) * Ec
        phtspec = np.zeros_like(E, dtype=float)

        i1 = Eb >= E
        i2 = ~i1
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
        """Return the cband spectrum: Band function with exponential cutoff.

        The cutoffs enter through their inverses ``1/Ec``, so a vanishing
        inverse (an infinite cutoff energy) gives a pure power law instead of
        a division by zero.
        """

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

        inv_Ec2 = (2 + alpha2) / Ep
        inv_Ec1 = inv_Ec2 + (alpha1 - alpha2) / Eb
        phtspec = np.full_like(E, np.nan, dtype=float)

        i1 = Eb >= E
        i2 = Eb < E
        phtspec[i1] = Amp * (E[i1] / epiv) ** alpha1 * np.exp(-E[i1] * inv_Ec1)
        phtspec[i2] = (
            Amp
            * (Eb / epiv) ** (alpha1 - alpha2)
            * np.exp(alpha2 - alpha1)
            * (E[i2] / epiv) ** alpha2
            * np.exp(-E[i2] * inv_Ec2)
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
        """Return the dband spectrum with three piecewise Band-like segments.

        Returns NaN unless ``alpha2 > -2`` and the second break ``Eb2`` lies
        above ``Eb``; otherwise the segments would overlap.
        """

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
        Eb2 = Ep * (alpha2 - beta) / (2 + alpha2) if alpha2 > -2 else np.nan
        if not Eb2 > Eb1:
            return np.nan if scalar else np.full_like(E, np.nan, dtype=float)

        inv_Ec2 = (2 + alpha2) / Ep
        inv_Ec1 = inv_Ec2 + (alpha1 - alpha2) / Eb1
        phtspec = np.full_like(E, np.nan, dtype=float)

        i1 = Eb1 >= E
        i2 = (Eb1 < E) & (Eb2 >= E)
        i3 = Eb2 < E
        phtspec[i1] = Amp * (E[i1] / epiv) ** alpha1 * np.exp(-E[i1] * inv_Ec1)
        phtspec[i2] = (
            Amp
            * (Eb1 / epiv) ** (alpha1 - alpha2)
            * np.exp(alpha2 - alpha1)
            * (E[i2] / epiv) ** alpha2
            * np.exp(-E[i2] * inv_Ec2)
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

    def _is_in_domain(self, t1, t2):

        t0 = self.params[r'$t_0$'].value
        tc = self.params[r'$t_c$'].value

        return bool(tc > t0 and t1 >= tc)

    def func(self, E, T, O=None):  # noqa: E741
        """Return the time-dependent HLE cutoff-power-law at ``(E, T)``.

        Returns NaN when ``tc <= t0`` or ``alpha <= -2`` (no peak), as ``cpl`` does.

        Raises:
            ValueError: If ``T`` is None or does not match ``E``.
        """

        redshift = self.config['redshift'].value
        epiv = self.config['pivot_energy'].value

        alpha = self.params[r'$\alpha$'].value
        logEpc = self.params[r'log$E_{p,c}$'].value
        logAc = self.params[r'log$A_c$'].value
        t0 = self.params[r'$t_0$'].value
        tc = self.params[r'$t_c$'].value

        Epc = 10**logEpc
        Ac = 10**logAc

        if T is None:
            raise ValueError(f'T is required for {self.expr}')
        E, T, scalar = match_energy_time(E, T)

        if tc <= t0 or alpha <= -2:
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

    def _is_in_domain(self, t1, t2):

        t0 = self.params[r'$t_0$'].value
        tc = self.params[r'$t_c$'].value

        return bool(tc > t0 and t1 >= tc)

    def func(self, E, T, O=None):  # noqa: E741
        """Return the time-dependent HLE Band-function at ``(E, T)``.

        Returns NaN when ``tc <= t0``, ``alpha <= -2`` or ``alpha < beta``.

        Raises:
            ValueError: If ``T`` is None or does not match ``E``.
        """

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

        if T is None:
            raise ValueError(f'T is required for {self.expr}')
        E, T, scalar = match_energy_time(E, T)

        if not (tc > t0 and alpha > -2 and alpha >= beta):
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
