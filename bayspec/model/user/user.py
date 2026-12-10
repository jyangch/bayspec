"""Template for user-defined spectral models.

The ``user`` class below is a redshifted power law. To define a new component,
copy this file and edit:

- the imports: outside the package use absolute ones
  (``from bayspec.model.model import Model``, ``from bayspec.util.param import Cfg, Par``,
  ``from bayspec.util.prior import unif``) and add any others the model needs;
- the class name, so it does not shadow this template;
- ``expr`` (short name in tables and composite expressions), ``type``
  (``'add'``, ``'mul'`` or ``'math'``) and ``comment``;
- the ``config`` (fixed settings, ``Cfg``) and ``params`` (fit parameters,
  ``Par`` with a prior) entries;
- the body of ``func``: read the entries above and compute the spectrum. Drop
  the redshift lines together with the ``redshift`` config if the model has none.

``func`` returns the photon spectrum N(E, T) in photons/cm²/s/keV for an
``add`` model, or the dimensionless F(E, T) for ``mul`` and ``math`` models.
"""

from collections import OrderedDict

import numpy as np

from ...util.param import Cfg, Par
from ...util.prior import unif
from ..model import Model


class user(Model):
    """Example user-defined model scaffold; edit to implement your spectrum."""

    def __init__(self):
        """Initialise a redshifted power law with ``lognorm`` and ``index`` parameters."""

        self.expr = 'model'
        self.type = 'add'  # 'add' | 'mul' | 'math'
        self.comment = 'user-defined model'

        self.config = OrderedDict()
        self.config['redshift'] = Cfg(0)

        self.params = OrderedDict()
        self.params['lognorm'] = Par(1.0, unif(-5, 5))  # log10 of N(E) at rest-frame 1 keV
        self.params['index'] = Par(-2.0, unif(-5, 0))

    def func(self, E, T=None, O=None):  # noqa: E741
        """Evaluate the model spectrum at energies ``E``.

        Args:
            E: Energy grid in keV; redshift correction is applied internally.
            T: Optional time or time array in seconds; unused here, but a
                time-dependent model reads it.
            O: Nested model passed by a convolution operator; unused here.

        Returns:
            Photon spectrum N(E, T) in photons/cm²/s/keV for the ``add`` type,
            or dimensionless F(E, T) for the ``mul``/``math`` types.
        """

        redshift = self.config['redshift'].value

        lognorm = self.params['lognorm'].value
        index = self.params['index'].value

        E = np.asarray(E)
        scalar = E.ndim == 0
        if scalar:
            E = E[np.newaxis]

        zi = 1 + redshift
        E = E * zi

        phtspec = 10**lognorm * E**index

        return phtspec[0] if scalar else phtspec
