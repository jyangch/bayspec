"""Bayspec wrappers for ``astromodels`` spectral functions.

Iterates curated lists of additive, multiplicative, and mathematical
``astromodels`` functions and synthesizes a bayspec :class:`Model`
subclass for each one under an ``AS_<name>`` alias. ``list_astro_models``
enumerates the wrapped models; normalization-type parameters are
expressed in log-space when useful, and ``NH`` columns get a dedicated
prior range.
"""

from collections import OrderedDict

import astromodels
import numpy as np

from ...util.param import Cfg, Par
from ...util.prior import unif
from ..model import Model


__all__ = []

add_model_list = [
    'Blackbody',
    'ModifiedBlackbody',
    'NonDissipativePhotosphere',
    'NonDissipativePhotosphere_Deep',
    'Log_parabola',
    'Exponential_cutoff',
    'Powerlaw',
    'Powerlaw_flux',
    'Powerlaw_Eflux',
    'Cutoff_powerlaw',
    'Cutoff_powerlaw_Ep',
    'Inverse_cutoff_powerlaw',
    'Super_cutoff_powerlaw',
    'SmoothlyBrokenPowerLaw',
    'Broken_powerlaw',
    'Band',
    'Band_grbm',
    'Band_Calderone',
    'DoubleSmoothlyBrokenPowerlaw',
    'DMFitFunction',
    'DMSpectra',
]

mul_model_list = ['PhAbs', 'TbAbs', 'WAbs', 'EBLattenuation', 'ZDust']

math_model_list = [
    'Sin',
    'StepFunction',
    'StepFunctionUpper',
    'DiracDelta',
    'Line',
    'Quadratic',
    'Cubic',
    'Quartic',
]

model_classes = {}
model_types = {}
for mtype, model_list in (
    ('add', add_model_list),
    ('mul', mul_model_list),
    ('math', math_model_list),
):
    for name in model_list:
        if hasattr(astromodels, name):
            model_classes[name] = getattr(astromodels, name)
            model_types[name] = mtype


def list_astro_models():
    """Return the ``AS_<name>`` aliases of every wrapped astromodels function."""

    return [f'AS_{name}' for name in model_classes]


__all__.append('list_astro_models')


def make_init(name):
    """Closure that produces the ``__init__`` for the wrapped ``AS_<name>`` class.

    Free parameters without astromodels limits get a uniform prior spanning a
    factor of 10 around the default value on each side, ordered by sign, or
    ``[-1, 1]`` when the default value is zero.
    """

    def __init__(self):

        self.asexpr = name
        self.expr = f'AS_{name}'
        self.type = model_types[name]

        self.asmodel = model_classes[name]()
        self.comment = self.asmodel.description

        self.params = OrderedDict()
        self.config = OrderedDict()

        for pl, pr in self.asmodel.parameters.items():
            if pr.free:
                value = float(pr.value)
                min_value = None if pr.min_value is None else float(pr.min_value)
                max_value = None if pr.max_value is None else float(pr.max_value)
                if pr.is_normalization and pl != 'NH':
                    if min_value is None or min_value == 0:
                        min_value = value / 1e5
                    if max_value is None:
                        max_value = value * 1e5
                    log_value, log_min, log_max = np.log10([value, min_value, max_value])
                    self.params[f'log{pl}'] = Par(
                        float(log_value), unif(float(log_min), float(log_max))
                    )
                else:
                    default_min, default_max = (
                        sorted((value / 10, value * 10)) if value != 0 else (-1.0, 1.0)
                    )
                    if min_value is None:
                        min_value = default_min
                    if max_value is None:
                        max_value = default_max
                    if pl == 'NH':
                        self.params[pl] = Par(value, unif(min_value, 20))
                    else:
                        self.params[pl] = Par(value, unif(min_value, max_value))
            else:
                value = pr.value
                if pl == 'piv':
                    pl = 'pivot_energy'
                self.config[pl] = Cfg(value)

        if 'redshift' not in self.asmodel.parameters:
            self.config['redshift'] = Cfg(0)

    return __init__


def func(self, E, T=None, O=None):  # noqa: E741
    """Push parameters to the astromodels instance and evaluate at ``E``.

    The result is reshaped to ``E``, since some astromodels functions return a
    bare float for a one-element input.
    """

    for pl, pr in self.asmodel.parameters.items():
        if pr.free:
            if pr.is_normalization and pl != 'NH':
                pr.value = 10 ** self.params[f'log{pl}'].value
            else:
                pr.value = self.params[pl].value
        else:
            if pl == 'piv':
                pl = 'pivot_energy'
            pr.value = self.config[pl].value

    E = np.asarray(E, dtype=float)
    scalar = E.ndim == 0
    if scalar:
        E = E[np.newaxis]

    if 'redshift' not in self.asmodel.parameters:
        redshift = self.config['redshift'].value
        zi = 1 + redshift
        E = E * zi

    asres = np.asarray(self.asmodel(E), dtype=float).reshape(E.shape)

    return asres[0] if scalar else asres


for name in model_classes:
    new_class = type(
        f'AS_{name}',
        (Model,),
        {
            '__init__': make_init(name),
            'func': func,
            '__doc__': f'astromodels ``{name}`` model bridged into bayspec.',
        },
    )

    globals()[f'AS_{name}'] = new_class

    __all__.append(f'AS_{name}')


astro_models = {
    name: cls
    for name, cls in globals().items()
    if isinstance(cls, type) and issubclass(cls, Model) and name[:2] == 'AS'
}
__all__.append('astro_models')
