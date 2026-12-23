Spectral Models
===============

Building, comparing, and composing spectral models across all three backends
supported by *BaySpec* (source notebook: ``examples/model.ipynb``): native local
models (:mod:`bayspec.model.local`), ``astromodels`` wrappers
(:mod:`bayspec.model.astro`), and ``Xspec`` wrappers
(:mod:`bayspec.model.xspec`).

.. code:: ipython3

    import numpy as np

    from bayspec import Plot
    from bayspec.model.astro import *
    from bayspec.model.local import *
    from bayspec.model.xspec import *

1. Native local models
----------------------

.. code:: ipython3

    local_models

.. parsed-literal::

    {'band': bayspec.model.local.additive.empirical.band,
     'bb': bayspec.model.local.additive.physical.bb,
     'cband': bayspec.model.local.additive.empirical.cband,
     'cpl': bayspec.model.local.additive.empirical.cpl,
     'csb2pl': bayspec.model.local.additive.empirical.csb2pl,
     'csbpl': bayspec.model.local.additive.empirical.csbpl,
     'dband': bayspec.model.local.additive.empirical.dband,
     'dsbpl': bayspec.model.local.additive.empirical.dsbpl,
     'eatssync': bayspec.model.local.additive.physical.eatssync,
     'hleband': bayspec.model.local.additive.empirical.hleband,
     'hlecpl': bayspec.model.local.additive.empirical.hlecpl,
     'katu': bayspec.model.local.additive.physical.katu,
     'mbb': bayspec.model.local.additive.physical.mbb,
     'pl': bayspec.model.local.additive.empirical.pl,
     'sb2pl': bayspec.model.local.additive.empirical.sb2pl,
     'sb3pl': bayspec.model.local.additive.empirical.sb3pl,
     'sb4pl': bayspec.model.local.additive.empirical.sb4pl,
     'sbpl': bayspec.model.local.additive.empirical.sbpl,
     'tsbpl': bayspec.model.local.additive.empirical.tsbpl,
     'uzsync': bayspec.model.local.additive.physical.uzsync,
     'zxhsync': bayspec.model.local.additive.physical.zxhsync,
     'const': bayspec.model.local.mathematic.const,
     'hecut': bayspec.model.local.multiplicative.hecut,
     'phabs': bayspec.model.local.multiplicative.phabs,
     'redden': bayspec.model.local.multiplicative.redden,
     'tbabs': bayspec.model.local.multiplicative.tbabs,
     'tinvabs': bayspec.model.local.multiplicative.tinvabs,
     'wabs': bayspec.model.local.multiplicative.wabs,
     'zdust': bayspec.model.local.multiplicative.zdust}

.. code:: ipython3

    bb_ins = bb()
    bb_ins

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Model</b></summary><p><b>bb [add]</b></p><p style="white-space: pre-wrap;">black-body model</p><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">    bb     </td><td style="text-align: center;"> redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">    Prior    </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">    bb     </td><td style="text-align: center;">  log$kT$  </td><td style="text-align: center;">   1   </td><td style="text-align: center;"> unif(-2, 4) </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;">    bb     </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;">unif(-10, 10)</td></tr>
    </tbody>
    </table></details></details>

.. code:: ipython3

    cpl_ins = cpl()
    cpl_ins.cfg[3].val = False
    cpl_ins

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Model</b></summary><p><b>cpl [add]</b></p><p style="white-space: pre-wrap;">power-law model with high-energy cutoff</p><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter  </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">pivot_energy</td><td style="text-align: center;"> 1.000 </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  vfv_peak  </td><td style="text-align: center;"> False </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">    Prior    </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">  -1   </td><td style="text-align: center;"> unif(-8, 4) </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_c$  </td><td style="text-align: center;">   2   </td><td style="text-align: center;"> unif(0, 4)  </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;">unif(-10, 10)</td></tr>
    </tbody>
    </table></details></details>

.. code:: ipython3

    tbabs_ins = tbabs()
    tbabs_ins

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Model</b></summary><p><b>tbabs [mul]</b></p><p style="white-space: pre-wrap;">Tuebingen-Boulder ISM absorption model</p><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">   tbabs   </td><td style="text-align: center;"> redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">     Prior      </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">   tbabs   </td><td style="text-align: center;">   $N_H$   </td><td style="text-align: center;">   1   </td><td style="text-align: center;">unif(0.0001, 50)</td></tr>
    </tbody>
    </table></details></details>

.. code:: ipython3

    ztbabs_ins = tbabs()
    ztbabs_ins.expr = 'ztbabs'
    ztbabs_ins.config['redshift'].val = 1
    ztbabs_ins

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Model</b></summary><p><b>ztbabs [mul]</b></p><p style="white-space: pre-wrap;">Tuebingen-Boulder ISM absorption model</p><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">  ztbabs   </td><td style="text-align: center;"> redshift  </td><td style="text-align: center;">   1   </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">     Prior      </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">  ztbabs   </td><td style="text-align: center;">   $N_H$   </td><td style="text-align: center;">   1   </td><td style="text-align: center;">unif(0.0001, 50)</td></tr>
    </tbody>
    </table></details></details>

2. ``astromodels`` components
-----------------------------

.. code:: ipython3

    astro_models

.. parsed-literal::

    {'AS_Blackbody': bayspec.model.astro.AS_Blackbody,
     'AS_ModifiedBlackbody': bayspec.model.astro.AS_ModifiedBlackbody,
     'AS_NonDissipativePhotosphere': bayspec.model.astro.AS_NonDissipativePhotosphere,
     'AS_NonDissipativePhotosphere_Deep': bayspec.model.astro.AS_NonDissipativePhotosphere_Deep,
     'AS_Log_parabola': bayspec.model.astro.AS_Log_parabola,
     'AS_Exponential_cutoff': bayspec.model.astro.AS_Exponential_cutoff,
     'AS_Powerlaw': bayspec.model.astro.AS_Powerlaw,
     'AS_Powerlaw_flux': bayspec.model.astro.AS_Powerlaw_flux,
     'AS_Powerlaw_Eflux': bayspec.model.astro.AS_Powerlaw_Eflux,
     'AS_Cutoff_powerlaw': bayspec.model.astro.AS_Cutoff_powerlaw,
     'AS_Cutoff_powerlaw_Ep': bayspec.model.astro.AS_Cutoff_powerlaw_Ep,
     'AS_Inverse_cutoff_powerlaw': bayspec.model.astro.AS_Inverse_cutoff_powerlaw,
     'AS_Super_cutoff_powerlaw': bayspec.model.astro.AS_Super_cutoff_powerlaw,
     'AS_SmoothlyBrokenPowerLaw': bayspec.model.astro.AS_SmoothlyBrokenPowerLaw,
     'AS_Broken_powerlaw': bayspec.model.astro.AS_Broken_powerlaw,
     'AS_Band': bayspec.model.astro.AS_Band,
     'AS_Band_grbm': bayspec.model.astro.AS_Band_grbm,
     'AS_Band_Calderone': bayspec.model.astro.AS_Band_Calderone,
     'AS_DoubleSmoothlyBrokenPowerlaw': bayspec.model.astro.AS_DoubleSmoothlyBrokenPowerlaw,
     'AS_DMFitFunction': bayspec.model.astro.AS_DMFitFunction,
     'AS_DMSpectra': bayspec.model.astro.AS_DMSpectra,
     'AS_PhAbs': bayspec.model.astro.AS_PhAbs,
     'AS_TbAbs': bayspec.model.astro.AS_TbAbs,
     'AS_WAbs': bayspec.model.astro.AS_WAbs,
     'AS_EBLattenuation': bayspec.model.astro.AS_EBLattenuation,
     'AS_ZDust': bayspec.model.astro.AS_ZDust,
     'AS_Sin': bayspec.model.astro.AS_Sin,
     'AS_StepFunction': bayspec.model.astro.AS_StepFunction,
     'AS_StepFunctionUpper': bayspec.model.astro.AS_StepFunctionUpper,
     'AS_DiracDelta': bayspec.model.astro.AS_DiracDelta,
     'AS_Line': bayspec.model.astro.AS_Line,
     'AS_Quadratic': bayspec.model.astro.AS_Quadratic,
     'AS_Cubic': bayspec.model.astro.AS_Cubic,
     'AS_Quartic': bayspec.model.astro.AS_Quartic}

.. code:: ipython3

    as_cpl_ins = AS_Cutoff_powerlaw()
    as_cpl_ins.params['index'].val = -1
    as_cpl_ins.params['xc'].val = 100
    as_cpl_ins.params['logK'].val = 0
    as_cpl_ins

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Model</b></summary><p><b>AS_Cutoff_powerlaw [add]</b></p><p style="white-space: pre-wrap;">A power law multiplied by an exponential cutoff</p><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;">    Component     </th><th style="text-align: center;"> Parameter  </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">AS_Cutoff_powerlaw</td><td style="text-align: center;">pivot_energy</td><td style="text-align: center;"> 1.000 </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;">AS_Cutoff_powerlaw</td><td style="text-align: center;">  redshift  </td><td style="text-align: center;">   0   </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;">    Component     </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">      Prior      </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">AS_Cutoff_powerlaw</td><td style="text-align: center;">   logK    </td><td style="text-align: center;">   0   </td><td style="text-align: center;">unif(-30.0, 3.0) </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;">AS_Cutoff_powerlaw</td><td style="text-align: center;">   index   </td><td style="text-align: center;">  -1   </td><td style="text-align: center;">unif(-10.0, 10.0)</td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;">AS_Cutoff_powerlaw</td><td style="text-align: center;">    xc     </td><td style="text-align: center;">  100  </td><td style="text-align: center;">unif(1.0, 100.0) </td></tr>
    </tbody>
    </table></details></details>

.. code:: ipython3

    as_tbabs_ins = AS_TbAbs()
    as_tbabs_ins

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Model</b></summary><p><b>AS_TbAbs [mul]</b></p><p style="white-space: pre-wrap;">Photometric absorption (Tbabs implementation), f(E) = exp(- NH * sigma(E)) contributed by Dominique Eckert</p><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> AS_TbAbs  </td><td style="text-align: center;"> redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">     Prior      </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> AS_TbAbs  </td><td style="text-align: center;">    NH     </td><td style="text-align: center;"> 1.000 </td><td style="text-align: center;">unif(0.0001, 20)</td></tr>
    </tbody>
    </table></details></details>

.. code:: ipython3

    as_ztbabs_ins = AS_TbAbs()
    as_ztbabs_ins.expr = 'AS_zTbAbs'
    as_ztbabs_ins.config['redshift'].val = 1
    as_ztbabs_ins

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Model</b></summary><p><b>AS_zTbAbs [mul]</b></p><p style="white-space: pre-wrap;">Photometric absorption (Tbabs implementation), f(E) = exp(- NH * sigma(E)) contributed by Dominique Eckert</p><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> AS_zTbAbs </td><td style="text-align: center;"> redshift  </td><td style="text-align: center;">   1   </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">     Prior      </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> AS_zTbAbs </td><td style="text-align: center;">    NH     </td><td style="text-align: center;"> 1.000 </td><td style="text-align: center;">unif(0.0001, 20)</td></tr>
    </tbody>
    </table></details></details>

3. ``Xspec`` components
-----------------------

.. note::

   *BaySpec* integrates composite models pointwise over each response energy
   bin as :math:`\int m_1(E)\,m_2(E)\,\mathrm{d}E` using five-point
   trapezoidal quadrature, whereas native ``Xspec`` evaluates bin-integrated
   components separately and multiplies the bin integrals. To compose
   ``Xspec`` models consistently with local and ``astromodels`` components,
   *BaySpec* evaluates each wrapped ``XS_*`` model on a narrow micro-bin
   (relative width :math:`10^{-5}`) around every integration node to obtain
   its differential spectrum, then integrates the full composite product.
   This is accurate for smooth continua; very narrow emission-line or
   grid-sensitive models (such as ``apec``, narrow ``gaussian`` lines, or
   ``nteea``) are not strictly flux-conserved across coarse detector bins.

.. code:: ipython3

    xspec_models

.. parsed-literal::

    {'XS_agauss': bayspec.model.xspec.XS_agauss,
     'XS_agnsed': bayspec.model.xspec.XS_agnsed,
     'XS_agnslim': bayspec.model.xspec.XS_agnslim,
     'XS_apec': bayspec.model.xspec.XS_apec,
     'XS_bapec': bayspec.model.xspec.XS_bapec,
     'XS_bbody': bayspec.model.xspec.XS_bbody,
     'XS_bbodyrad': bayspec.model.xspec.XS_bbodyrad,
     'XS_bcempow': bayspec.model.xspec.XS_bcempow,
     'XS_bcheb6': bayspec.model.xspec.XS_bcheb6,
     'XS_bcie': bayspec.model.xspec.XS_bcie,
     'XS_bcoolflow': bayspec.model.xspec.XS_bcoolflow,
     'XS_bcph': bayspec.model.xspec.XS_bcph,
     'XS_bequil': bayspec.model.xspec.XS_bequil,
     'XS_bexpcheb6': bayspec.model.xspec.XS_bexpcheb6,
     'XS_bexrav': bayspec.model.xspec.XS_bexrav,
     'XS_bexriv': bayspec.model.xspec.XS_bexriv,
     'XS_bgadem': bayspec.model.xspec.XS_bgadem,
     'XS_bgnei': bayspec.model.xspec.XS_bgnei,
     'XS_bkn2pow': bayspec.model.xspec.XS_bkn2pow,
     'XS_bknpower': bayspec.model.xspec.XS_bknpower,
     'XS_bmc': bayspec.model.xspec.XS_bmc,
     'XS_bnei': bayspec.model.xspec.XS_bnei,
     'XS_bnpshock': bayspec.model.xspec.XS_bnpshock,
     'XS_bpshock': bayspec.model.xspec.XS_bpshock,
     'XS_bremss': bayspec.model.xspec.XS_bremss,
     'XS_brnei': bayspec.model.xspec.XS_brnei,
     'XS_bsedov': bayspec.model.xspec.XS_bsedov,
     'XS_bsnapec': bayspec.model.xspec.XS_bsnapec,
     'XS_btapec': bayspec.model.xspec.XS_btapec,
     'XS_bvapec': bayspec.model.xspec.XS_bvapec,
     'XS_bvcempow': bayspec.model.xspec.XS_bvcempow,
     'XS_bvcheb6': bayspec.model.xspec.XS_bvcheb6,
     'XS_bvcie': bayspec.model.xspec.XS_bvcie,
     'XS_bvcoolflow': bayspec.model.xspec.XS_bvcoolflow,
     'XS_bvcph': bayspec.model.xspec.XS_bvcph,
     'XS_bvequil': bayspec.model.xspec.XS_bvequil,
     'XS_bvexpcheb6': bayspec.model.xspec.XS_bvexpcheb6,
     'XS_bvgadem': bayspec.model.xspec.XS_bvgadem,
     'XS_bvgnei': bayspec.model.xspec.XS_bvgnei,
     'XS_bvnei': bayspec.model.xspec.XS_bvnei,
     'XS_bvnpshock': bayspec.model.xspec.XS_bvnpshock,
     'XS_bvpshock': bayspec.model.xspec.XS_bvpshock,
     'XS_bvrnei': bayspec.model.xspec.XS_bvrnei,
     'XS_bvsedov': bayspec.model.xspec.XS_bvsedov,
     'XS_bvtapec': bayspec.model.xspec.XS_bvtapec,
     'XS_bvvapec': bayspec.model.xspec.XS_bvvapec,
     'XS_bvvcie': bayspec.model.xspec.XS_bvvcie,
     'XS_bvvgadem': bayspec.model.xspec.XS_bvvgadem,
     'XS_bvvgnei': bayspec.model.xspec.XS_bvvgnei,
     'XS_bvvnei': bayspec.model.xspec.XS_bvvnei,
     'XS_bvvnpshock': bayspec.model.xspec.XS_bvvnpshock,
     'XS_bvvpshock': bayspec.model.xspec.XS_bvvpshock,
     'XS_bvvrnei': bayspec.model.xspec.XS_bvvrnei,
     'XS_bvvsedov': bayspec.model.xspec.XS_bvvsedov,
     'XS_bvvtapec': bayspec.model.xspec.XS_bvvtapec,
     'XS_bvvwdem': bayspec.model.xspec.XS_bvvwdem,
     'XS_bvwdem': bayspec.model.xspec.XS_bvwdem,
     'XS_bwcycl': bayspec.model.xspec.XS_bwcycl,
     'XS_bwdem': bayspec.model.xspec.XS_bwdem,
     'XS_c6mekl': bayspec.model.xspec.XS_c6mekl,
     'XS_c6pmekl': bayspec.model.xspec.XS_c6pmekl,
     'XS_c6pvmkl': bayspec.model.xspec.XS_c6pvmkl,
     'XS_c6vmekl': bayspec.model.xspec.XS_c6vmekl,
     'XS_carbatm': bayspec.model.xspec.XS_carbatm,
     'XS_cemekl': bayspec.model.xspec.XS_cemekl,
     'XS_cempow': bayspec.model.xspec.XS_cempow,
     'XS_cevmkl': bayspec.model.xspec.XS_cevmkl,
     'XS_cflow': bayspec.model.xspec.XS_cflow,
     'XS_cheb6': bayspec.model.xspec.XS_cheb6,
     'XS_cie': bayspec.model.xspec.XS_cie,
     'XS_compLS': bayspec.model.xspec.XS_compLS,
     'XS_compPS': bayspec.model.xspec.XS_compPS,
     'XS_compST': bayspec.model.xspec.XS_compST,
     'XS_compTT': bayspec.model.xspec.XS_compTT,
     'XS_compbb': bayspec.model.xspec.XS_compbb,
     'XS_compmag': bayspec.model.xspec.XS_compmag,
     'XS_comptb': bayspec.model.xspec.XS_comptb,
     'XS_compth': bayspec.model.xspec.XS_compth,
     'XS_coolflow': bayspec.model.xspec.XS_coolflow,
     'XS_cph': bayspec.model.xspec.XS_cph,
     'XS_cplinear': bayspec.model.xspec.XS_cplinear,
     'XS_cutoffpl': bayspec.model.xspec.XS_cutoffpl,
     'XS_disk': bayspec.model.xspec.XS_disk,
     'XS_diskbb': bayspec.model.xspec.XS_diskbb,
     'XS_diskir': bayspec.model.xspec.XS_diskir,
     'XS_diskline': bayspec.model.xspec.XS_diskline,
     'XS_diskm': bayspec.model.xspec.XS_diskm,
     'XS_disko': bayspec.model.xspec.XS_disko,
     'XS_diskpbb': bayspec.model.xspec.XS_diskpbb,
     'XS_diskpn': bayspec.model.xspec.XS_diskpn,
     'XS_eebremss': bayspec.model.xspec.XS_eebremss,
     'XS_eplogpar': bayspec.model.xspec.XS_eplogpar,
     'XS_eqpair': bayspec.model.xspec.XS_eqpair,
     'XS_eqtherm': bayspec.model.xspec.XS_eqtherm,
     'XS_equil': bayspec.model.xspec.XS_equil,
     'XS_expcheb6': bayspec.model.xspec.XS_expcheb6,
     'XS_expdec': bayspec.model.xspec.XS_expdec,
     'XS_ezdiskbb': bayspec.model.xspec.XS_ezdiskbb,
     'XS_gadem': bayspec.model.xspec.XS_gadem,
     'XS_gaussian': bayspec.model.xspec.XS_gaussian,
     'XS_gnei': bayspec.model.xspec.XS_gnei,
     'XS_grad': bayspec.model.xspec.XS_grad,
     'XS_grbcomp': bayspec.model.xspec.XS_grbcomp,
     'XS_grbjet': bayspec.model.xspec.XS_grbjet,
     'XS_grbm': bayspec.model.xspec.XS_grbm,
     'XS_hatm': bayspec.model.xspec.XS_hatm,
     'XS_jet': bayspec.model.xspec.XS_jet,
     'XS_kerrbb': bayspec.model.xspec.XS_kerrbb,
     'XS_kerrd': bayspec.model.xspec.XS_kerrd,
     'XS_kerrdisk': bayspec.model.xspec.XS_kerrdisk,
     'XS_kyrline': bayspec.model.xspec.XS_kyrline,
     'XS_laor': bayspec.model.xspec.XS_laor,
     'XS_laor2': bayspec.model.xspec.XS_laor2,
     'XS_logpar': bayspec.model.xspec.XS_logpar,
     'XS_lorentz': bayspec.model.xspec.XS_lorentz,
     'XS_meka': bayspec.model.xspec.XS_meka,
     'XS_mekal': bayspec.model.xspec.XS_mekal,
     'XS_mkcflow': bayspec.model.xspec.XS_mkcflow,
     'XS_nei': bayspec.model.xspec.XS_nei,
     'XS_nlapec': bayspec.model.xspec.XS_nlapec,
     'XS_npshock': bayspec.model.xspec.XS_npshock,
     'XS_nsa': bayspec.model.xspec.XS_nsa,
     'XS_nsagrav': bayspec.model.xspec.XS_nsagrav,
     'XS_nsatmos': bayspec.model.xspec.XS_nsatmos,
     'XS_nsmax': bayspec.model.xspec.XS_nsmax,
     'XS_nsmaxg': bayspec.model.xspec.XS_nsmaxg,
     'XS_nsx': bayspec.model.xspec.XS_nsx,
     'XS_nteea': bayspec.model.xspec.XS_nteea,
     'XS_nthComp': bayspec.model.xspec.XS_nthComp,
     'XS_optxagn': bayspec.model.xspec.XS_optxagn,
     'XS_optxagnf': bayspec.model.xspec.XS_optxagnf,
     'XS_pegpwrlw': bayspec.model.xspec.XS_pegpwrlw,
     'XS_pexmon': bayspec.model.xspec.XS_pexmon,
     'XS_pexrav': bayspec.model.xspec.XS_pexrav,
     'XS_pexriv': bayspec.model.xspec.XS_pexriv,
     'XS_plcabs': bayspec.model.xspec.XS_plcabs,
     'XS_posm': bayspec.model.xspec.XS_posm,
     'XS_powerlaw': bayspec.model.xspec.XS_powerlaw,
     'XS_pshock': bayspec.model.xspec.XS_pshock,
     'XS_qsosed': bayspec.model.xspec.XS_qsosed,
     'XS_raymond': bayspec.model.xspec.XS_raymond,
     'XS_redge': bayspec.model.xspec.XS_redge,
     'XS_refsch': bayspec.model.xspec.XS_refsch,
     'XS_rnei': bayspec.model.xspec.XS_rnei,
     'XS_sedov': bayspec.model.xspec.XS_sedov,
     'XS_sirf': bayspec.model.xspec.XS_sirf,
     'XS_slimbh': bayspec.model.xspec.XS_slimbh,
     'XS_smaug': bayspec.model.xspec.XS_smaug,
     'XS_snapec': bayspec.model.xspec.XS_snapec,
     'XS_srcut': bayspec.model.xspec.XS_srcut,
     'XS_sresc': bayspec.model.xspec.XS_sresc,
     'XS_ssa': bayspec.model.xspec.XS_ssa,
     'XS_sssed': bayspec.model.xspec.XS_sssed,
     'XS_step': bayspec.model.xspec.XS_step,
     'XS_tapec': bayspec.model.xspec.XS_tapec,
     'XS_vagauss': bayspec.model.xspec.XS_vagauss,
     'XS_vapec': bayspec.model.xspec.XS_vapec,
     'XS_vbremss': bayspec.model.xspec.XS_vbremss,
     'XS_vcempow': bayspec.model.xspec.XS_vcempow,
     'XS_vcheb6': bayspec.model.xspec.XS_vcheb6,
     'XS_vcie': bayspec.model.xspec.XS_vcie,
     'XS_vcoolflow': bayspec.model.xspec.XS_vcoolflow,
     'XS_vcph': bayspec.model.xspec.XS_vcph,
     'XS_vequil': bayspec.model.xspec.XS_vequil,
     'XS_vexpcheb6': bayspec.model.xspec.XS_vexpcheb6,
     'XS_vgadem': bayspec.model.xspec.XS_vgadem,
     'XS_vgaussian': bayspec.model.xspec.XS_vgaussian,
     'XS_vgnei': bayspec.model.xspec.XS_vgnei,
     'XS_vmcflow': bayspec.model.xspec.XS_vmcflow,
     'XS_vmeka': bayspec.model.xspec.XS_vmeka,
     'XS_vmekal': bayspec.model.xspec.XS_vmekal,
     'XS_vnei': bayspec.model.xspec.XS_vnei,
     'XS_vnpshock': bayspec.model.xspec.XS_vnpshock,
     'XS_voigt': bayspec.model.xspec.XS_voigt,
     'XS_vpshock': bayspec.model.xspec.XS_vpshock,
     'XS_vraymond': bayspec.model.xspec.XS_vraymond,
     'XS_vrnei': bayspec.model.xspec.XS_vrnei,
     'XS_vsedov': bayspec.model.xspec.XS_vsedov,
     'XS_vtapec': bayspec.model.xspec.XS_vtapec,
     'XS_vvapec': bayspec.model.xspec.XS_vvapec,
     'XS_vvcie': bayspec.model.xspec.XS_vvcie,
     'XS_vvgadem': bayspec.model.xspec.XS_vvgadem,
     'XS_vvgnei': bayspec.model.xspec.XS_vvgnei,
     'XS_vvnei': bayspec.model.xspec.XS_vvnei,
     'XS_vvnpshock': bayspec.model.xspec.XS_vvnpshock,
     'XS_vvpshock': bayspec.model.xspec.XS_vvpshock,
     'XS_vvrnei': bayspec.model.xspec.XS_vvrnei,
     'XS_vvsedov': bayspec.model.xspec.XS_vvsedov,
     'XS_vvtapec': bayspec.model.xspec.XS_vvtapec,
     'XS_vvwdem': bayspec.model.xspec.XS_vvwdem,
     'XS_vwdem': bayspec.model.xspec.XS_vwdem,
     'XS_wdem': bayspec.model.xspec.XS_wdem,
     'XS_zagauss': bayspec.model.xspec.XS_zagauss,
     'XS_zbbody': bayspec.model.xspec.XS_zbbody,
     'XS_zbknpower': bayspec.model.xspec.XS_zbknpower,
     'XS_zbremss': bayspec.model.xspec.XS_zbremss,
     'XS_zcutoffpl': bayspec.model.xspec.XS_zcutoffpl,
     'XS_zgauss': bayspec.model.xspec.XS_zgauss,
     'XS_zkerrbb': bayspec.model.xspec.XS_zkerrbb,
     'XS_zlogpar': bayspec.model.xspec.XS_zlogpar,
     'XS_zpowerlw': bayspec.model.xspec.XS_zpowerlw,
     'XS_zvagauss': bayspec.model.xspec.XS_zvagauss,
     'XS_zvgaussian': bayspec.model.xspec.XS_zvgaussian,
     'XS_SSS_ice': bayspec.model.xspec.XS_SSS_ice,
     'XS_TBabs': bayspec.model.xspec.XS_TBabs,
     'XS_TBfeo': bayspec.model.xspec.XS_TBfeo,
     'XS_TBgas': bayspec.model.xspec.XS_TBgas,
     'XS_TBgrain': bayspec.model.xspec.XS_TBgrain,
     'XS_TBpcf': bayspec.model.xspec.XS_TBpcf,
     'XS_TBrel': bayspec.model.xspec.XS_TBrel,
     'XS_TBvarabs': bayspec.model.xspec.XS_TBvarabs,
     'XS_absori': bayspec.model.xspec.XS_absori,
     'XS_acisabs': bayspec.model.xspec.XS_acisabs,
     'XS_cabs': bayspec.model.xspec.XS_cabs,
     'XS_constant': bayspec.model.xspec.XS_constant,
     'XS_cyclabs': bayspec.model.xspec.XS_cyclabs,
     'XS_dust': bayspec.model.xspec.XS_dust,
     'XS_edge': bayspec.model.xspec.XS_edge,
     'XS_expabs': bayspec.model.xspec.XS_expabs,
     'XS_expfac': bayspec.model.xspec.XS_expfac,
     'XS_gabs': bayspec.model.xspec.XS_gabs,
     'XS_heilin': bayspec.model.xspec.XS_heilin,
     'XS_highecut': bayspec.model.xspec.XS_highecut,
     'XS_hrefl': bayspec.model.xspec.XS_hrefl,
     'XS_ismabs': bayspec.model.xspec.XS_ismabs,
     'XS_ismdust': bayspec.model.xspec.XS_ismdust,
     'XS_log10con': bayspec.model.xspec.XS_log10con,
     'XS_logconst': bayspec.model.xspec.XS_logconst,
     'XS_lyman': bayspec.model.xspec.XS_lyman,
     'XS_notch': bayspec.model.xspec.XS_notch,
     'XS_olivineabs': bayspec.model.xspec.XS_olivineabs,
     'XS_pcfabs': bayspec.model.xspec.XS_pcfabs,
     'XS_phabs': bayspec.model.xspec.XS_phabs,
     'XS_plabs': bayspec.model.xspec.XS_plabs,
     'XS_polconst': bayspec.model.xspec.XS_polconst,
     'XS_pollin': bayspec.model.xspec.XS_pollin,
     'XS_polpow': bayspec.model.xspec.XS_polpow,
     'XS_pwab': bayspec.model.xspec.XS_pwab,
     'XS_redden': bayspec.model.xspec.XS_redden,
     'XS_smedge': bayspec.model.xspec.XS_smedge,
     'XS_spexpcut': bayspec.model.xspec.XS_spexpcut,
     'XS_spline': bayspec.model.xspec.XS_spline,
     'XS_swind1': bayspec.model.xspec.XS_swind1,
     'XS_uvred': bayspec.model.xspec.XS_uvred,
     'XS_varabs': bayspec.model.xspec.XS_varabs,
     'XS_vgabs': bayspec.model.xspec.XS_vgabs,
     'XS_vphabs': bayspec.model.xspec.XS_vphabs,
     'XS_wabs': bayspec.model.xspec.XS_wabs,
     'XS_wndabs': bayspec.model.xspec.XS_wndabs,
     'XS_xion': bayspec.model.xspec.XS_xion,
     'XS_xscat': bayspec.model.xspec.XS_xscat,
     'XS_zTBabs': bayspec.model.xspec.XS_zTBabs,
     'XS_zbabs': bayspec.model.xspec.XS_zbabs,
     'XS_zdust': bayspec.model.xspec.XS_zdust,
     'XS_zedge': bayspec.model.xspec.XS_zedge,
     'XS_zgabs': bayspec.model.xspec.XS_zgabs,
     'XS_zhighect': bayspec.model.xspec.XS_zhighect,
     'XS_zigm': bayspec.model.xspec.XS_zigm,
     'XS_zpcfabs': bayspec.model.xspec.XS_zpcfabs,
     'XS_zphabs': bayspec.model.xspec.XS_zphabs,
     'XS_zredden': bayspec.model.xspec.XS_zredden,
     'XS_zsmdust': bayspec.model.xspec.XS_zsmdust,
     'XS_zvarabs': bayspec.model.xspec.XS_zvarabs,
     'XS_zvfeabs': bayspec.model.xspec.XS_zvfeabs,
     'XS_zvgabs': bayspec.model.xspec.XS_zvgabs,
     'XS_zvphabs': bayspec.model.xspec.XS_zvphabs,
     'XS_zwabs': bayspec.model.xspec.XS_zwabs,
     'XS_zwndabs': bayspec.model.xspec.XS_zwndabs,
     'XS_zxipab': bayspec.model.xspec.XS_zxipab,
     'XS_zxipcf': bayspec.model.xspec.XS_zxipcf}

.. code:: ipython3

    len(xspec_models)

.. parsed-literal::

    270

.. code:: ipython3

    xs_cutoffpl_ins = XS_cutoffpl()
    xs_cutoffpl_ins.params['PhoIndex'].val = 1
    xs_cutoffpl_ins.params['HighECut'].val = 100
    xs_cutoffpl_ins.params['logNorm'].val = 0
    xs_cutoffpl_ins

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Model</b></summary><p><b>XS_cutoffpl [add]</b></p><p style="white-space: pre-wrap;">xspec model cutoffpl</p><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">XS_cutoffpl</td><td style="text-align: center;"> redshift  </td><td style="text-align: center;">   0   </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">     Prior      </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">XS_cutoffpl</td><td style="text-align: center;"> PhoIndex  </td><td style="text-align: center;">   1   </td><td style="text-align: center;">unif(-2.0, 9.0) </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;">XS_cutoffpl</td><td style="text-align: center;"> HighECut  </td><td style="text-align: center;">  100  </td><td style="text-align: center;">unif(1.0, 500.0)</td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;">XS_cutoffpl</td><td style="text-align: center;">  logNorm  </td><td style="text-align: center;">   0   </td><td style="text-align: center;"> unif(-10, 10)  </td></tr>
    </tbody>
    </table></details></details>

.. code:: ipython3

    abund('wilm')
    xsect('vern')

.. parsed-literal::

     Solar Abundance Vector set to angr:  Anders E. & Grevesse N. Geochimica et Cosmochimica Acta 53, 197 (1989)
     Cross Section Table set to vern:  Verner, Ferland, Korista, and Yakovlev 1996

.. parsed-literal::

     Solar Abundance Vector set to wilm:  Wilms, J., Allen, A. & McCray, R. ApJ 542 914 (2000) (abundances are set to zero for those elements not included in the paper).
     Cross Section Table set to vern:  Verner, Ferland, Korista, and Yakovlev 1996

.. code:: ipython3

    xs_tbabs_ins = XS_TBabs()
    xs_tbabs_ins

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Model</b></summary><p><b>XS_TBabs [mul]</b></p><p style="white-space: pre-wrap;">xspec model TBabs</p><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> XS_TBabs  </td><td style="text-align: center;"> redshift  </td><td style="text-align: center;">   0   </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">       Prior       </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> XS_TBabs  </td><td style="text-align: center;">    nH     </td><td style="text-align: center;"> 1.000 </td><td style="text-align: center;">unif(0.0, 100000.0)</td></tr>
    </tbody>
    </table></details></details>

.. code:: ipython3

    xs_ztbabs_ins = XS_zTBabs()
    xs_ztbabs_ins.config['redshift'].val = 1
    xs_ztbabs_ins

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Model</b></summary><p><b>XS_zTBabs [mul]</b></p><p style="white-space: pre-wrap;">xspec model zTBabs</p><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> XS_zTBabs </td><td style="text-align: center;"> redshift  </td><td style="text-align: center;">   1   </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">       Prior       </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> XS_zTBabs </td><td style="text-align: center;">    nH     </td><td style="text-align: center;"> 1.000 </td><td style="text-align: center;">unif(0.0, 100000.0)</td></tr>
    </tbody>
    </table></details></details>

4. Comparing equivalent models across libraries
-----------------------------------------------

.. code:: ipython3

    earr = np.logspace(1, 3, 1000)

    modelplot = Plot.model(ploter='plotly', style='NE', post=False)
    modelplot.add_model(cpl_ins, E=earr)
    modelplot.add_model(as_cpl_ins, E=earr)
    modelplot.add_model(xs_cutoffpl_ins, E=earr)
    fig = modelplot.get_fig()

.. raw:: html

    <iframe src="_static/model_cpl_cmp.html" style="height: 620px;"></iframe>

.. code:: ipython3

    earr = np.logspace(-1, 1, 1000)

    modelplot = Plot.model(ploter='plotly', style='NoU', post=False, yrange=[1e-15, 1e1])
    modelplot.add_model(tbabs_ins, E=earr)
    modelplot.add_model(ztbabs_ins, E=earr)
    modelplot.add_model(as_tbabs_ins, E=earr)
    modelplot.add_model(as_ztbabs_ins, E=earr)
    modelplot.add_model(xs_tbabs_ins, E=earr)
    modelplot.add_model(xs_ztbabs_ins, E=earr)
    fig = modelplot.get_fig()

.. raw:: html

    <iframe src="_static/model_tbabs_cmp.html" style="height: 620px;"></iframe>

5. Composing multi-backend models
---------------------------------

.. code:: ipython3

    mo = as_tbabs_ins * xs_ztbabs_ins * (xs_cutoffpl_ins + bb_ins)
    mo

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Model</b></summary><p><b>((AS_TbAbs*XS_zTBabs)*(XS_cutoffpl+bb)) [add]</b></p><p style="white-space: pre-wrap;">AS_TbAbs: Photometric absorption (Tbabs implementation), f(E) = exp(- NH * sigma(E)) contributed by Dominique Eckert
    XS_zTBabs: xspec model zTBabs
    XS_cutoffpl: xspec model cutoffpl
    bb: black-body model</p><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> AS_TbAbs  </td><td style="text-align: center;"> redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> XS_zTBabs </td><td style="text-align: center;"> redshift  </td><td style="text-align: center;">   1   </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;">XS_cutoffpl</td><td style="text-align: center;"> redshift  </td><td style="text-align: center;">   0   </td></tr>
    <tr><td style="text-align: center;">  4   </td><td style="text-align: center;">    bb     </td><td style="text-align: center;"> redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">       Prior       </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> AS_TbAbs  </td><td style="text-align: center;">    NH     </td><td style="text-align: center;"> 1.000 </td><td style="text-align: center;"> unif(0.0001, 20)  </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> XS_zTBabs </td><td style="text-align: center;">    nH     </td><td style="text-align: center;"> 1.000 </td><td style="text-align: center;">unif(0.0, 100000.0)</td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;">XS_cutoffpl</td><td style="text-align: center;"> PhoIndex  </td><td style="text-align: center;">   1   </td><td style="text-align: center;">  unif(-2.0, 9.0)  </td></tr>
    <tr><td style="text-align: center;">  4   </td><td style="text-align: center;">XS_cutoffpl</td><td style="text-align: center;"> HighECut  </td><td style="text-align: center;">  100  </td><td style="text-align: center;"> unif(1.0, 500.0)  </td></tr>
    <tr><td style="text-align: center;">  5   </td><td style="text-align: center;">XS_cutoffpl</td><td style="text-align: center;">  logNorm  </td><td style="text-align: center;">   0   </td><td style="text-align: center;">   unif(-10, 10)   </td></tr>
    <tr><td style="text-align: center;">  6   </td><td style="text-align: center;">    bb     </td><td style="text-align: center;">  log$kT$  </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    unif(-2, 4)    </td></tr>
    <tr><td style="text-align: center;">  7   </td><td style="text-align: center;">    bb     </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;">   unif(-10, 10)   </td></tr>
    </tbody>
    </table></details></details>

.. code:: ipython3

    mo.cfg[3].val = 0.065
    mo.par[1].frozen_at(0.126)
    mo

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Model</b></summary><p><b>((AS_TbAbs*XS_zTBabs)*(XS_cutoffpl+bb)) [add]</b></p><p style="white-space: pre-wrap;">AS_TbAbs: Photometric absorption (Tbabs implementation), f(E) = exp(- NH * sigma(E)) contributed by Dominique Eckert
    XS_zTBabs: xspec model zTBabs
    XS_cutoffpl: xspec model cutoffpl
    bb: black-body model</p><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> AS_TbAbs  </td><td style="text-align: center;"> redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> XS_zTBabs </td><td style="text-align: center;"> redshift  </td><td style="text-align: center;">   1   </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;">XS_cutoffpl</td><td style="text-align: center;"> redshift  </td><td style="text-align: center;"> 0.065 </td></tr>
    <tr><td style="text-align: center;">  4   </td><td style="text-align: center;">    bb     </td><td style="text-align: center;"> redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">       Prior       </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> AS_TbAbs  </td><td style="text-align: center;">    NH     </td><td style="text-align: center;"> 0.126 </td><td style="text-align: center;">      frozen       </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> XS_zTBabs </td><td style="text-align: center;">    nH     </td><td style="text-align: center;"> 1.000 </td><td style="text-align: center;">unif(0.0, 100000.0)</td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;">XS_cutoffpl</td><td style="text-align: center;"> PhoIndex  </td><td style="text-align: center;">   1   </td><td style="text-align: center;">  unif(-2.0, 9.0)  </td></tr>
    <tr><td style="text-align: center;">  4   </td><td style="text-align: center;">XS_cutoffpl</td><td style="text-align: center;"> HighECut  </td><td style="text-align: center;">  100  </td><td style="text-align: center;"> unif(1.0, 500.0)  </td></tr>
    <tr><td style="text-align: center;">  5   </td><td style="text-align: center;">XS_cutoffpl</td><td style="text-align: center;">  logNorm  </td><td style="text-align: center;">   0   </td><td style="text-align: center;">   unif(-10, 10)   </td></tr>
    <tr><td style="text-align: center;">  6   </td><td style="text-align: center;">    bb     </td><td style="text-align: center;">  log$kT$  </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    unif(-2, 4)    </td></tr>
    <tr><td style="text-align: center;">  7   </td><td style="text-align: center;">    bb     </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;">   unif(-10, 10)   </td></tr>
    </tbody>
    </table></details></details>
