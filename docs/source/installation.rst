Installation
============

*BaySpec* requires Python 3.10+ and is available on PyPI:

.. code:: bash

   pip install bayspec

The base installation includes ``emcee``, ``lmfit``, ``iminuit``, and the
``pymultinest`` interface. To install all pure-pip optional dependencies
(the ``nautilus``, ``UltraNest``, and ``dynesty`` samplers together with
``bayspec-mcp``):

.. code:: bash

   pip install "bayspec[all]"

Compiled or external tools (``MultiNest``, ``mpi4py``, ``astromodels``,
and ``Xspec``) are installed separately as described below.


Optional: ``nautilus``, ``UltraNest``, and ``dynesty`` samplers
---------------------------------------------------------------

.. code:: bash

   pip install "bayspec[samplers]"

installs all three; ``bayspec[nautilus]``, ``bayspec[ultranest]``, or
``bayspec[dynesty]`` installs one. MPI runs also need
`mpi4py <https://mpi4py.readthedocs.io/>`_.


Optional: chat assistants (MCP)
-------------------------------

.. code:: bash

   pip install "bayspec[mcp]"

installs the ``bayspec-mcp`` server for Claude, Cursor, Antigravity and other
MCP chat apps, together with the pure-pip samplers; see
:doc:`mcp` for the client setup.


Optional: ``MultiNest`` sampler
-------------------------------

To enable `MultiNest <https://github.com/rjw57/MultiNest>`_ for nested
sampling, follow the
`pymultinest <https://johannesbuchner.github.io/PyMultiNest/>`_ install
guide.


Optional: ``astromodels`` components
------------------------------------

To pull components from
`astromodels <https://astromodels.readthedocs.io/en/latest/notebooks/function_list.html>`_,
install ``astromodels`` in your Python environment.


Optional: ``Xspec`` components
------------------------------

To pull components from
`Xspec <https://heasarc.gsfc.nasa.gov/xanadu/xspec/manual/Models.html>`_:

1. Install ``HEASoft`` and ``Xspec v12.12.1+``.
2. After initialising the ``HEASoft`` environment, install
   `xspec-models-cxc <https://github.com/cxcsds/xspec-models-cxc>`_.

.. note::

   *BaySpec* currently supports only ``Additive`` and ``Multiplicative``
   ``Xspec`` models.

.. note::

   ``xspec-models-cxc`` starts with ``h0 = 0``, so models that use the
   cosmology (such as ``zkerrbb``) return ``NaN`` until it is set, for
   example to the ``Xspec`` defaults:

   .. code:: python

      from bayspec.model.xspec import cosmo

      cosmo({'h0': 70.0, 'q0': 0.0, 'lambda0': 0.73})
