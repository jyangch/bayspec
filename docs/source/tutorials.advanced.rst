Advanced: Multi-Component Joint Fit
===================================

Broad-band multi-instrument spectral fitting with Galactic plus host-galaxy
absorption and two additive emission components
(source notebook: ``examples/advanced.ipynb``):

- **Data** — synthetic ``le.src``, ``me.src``, and ``he.src`` spectra
  forward-simulated with EP-WXT (``cstat``) and Fermi/GBM NaI + BGO (``pgstat``)
  responses and backgrounds.
- **Model** — ``tbabs * ztbabs * (cpl + csbpl)`` paired across two ``(Data, Model)``
  entries with shared component instances, fixed Galactic :math:`N_H = 0.126`,
  and host redshift :math:`z = 0.065`.
- **Inference** — neural importance nested sampling via ``nautilus`` with
  4 multiprocessing workers (``n_workers=4``).

.. code:: ipython3

    import numpy as np

    from bayspec import BayesInfer, Data, DataUnit, Plot
    from bayspec.model.local import *

.. code:: ipython3

    savepath = 'advanced'

1. Load X-ray and gamma-ray datasets into two ``Data`` groups.

.. code:: ipython3

    le = DataUnit(
        src='./data/advanced/le.src',
        bkg='./data/advanced/le.bkg',
        rmf='./data/advanced/le.rmf',
        arf='./data/advanced/le.arf',
        notc=[0.5, 4],
        stat='cstat',
        grpg={'min_nevt': 10},
    )

    me = DataUnit(
        src='./data/advanced/me.src',
        bkg='./data/advanced/me.bkg',
        rsp='./data/advanced/me.rsp',
        notc=[8, 900],
        stat='pgstat',
        rebn={'min_sigma': 3, 'max_bin': 20},
    )

    he = DataUnit(
        src='./data/advanced/he.src',
        bkg='./data/advanced/he.bkg',
        rsp='./data/advanced/he.rsp',
        notc=[300, 38000],
        stat='pgstat',
        rebn={'min_sigma': 3, 'max_bin': 20},
    )

    data1 = Data([('LE', le)])

    data2 = Data([('ME', me), ('HE', he)])

2. Build the composite absorbed two-component model.

.. code:: ipython3

    tbabs_ins = tbabs()

    ztbabs_ins = tbabs()
    ztbabs_ins.expr = 'ztbabs'

    cpl_ins = cpl()
    csbpl_ins = csbpl()

    model1 = tbabs_ins * ztbabs_ins * (cpl_ins + csbpl_ins)
    model2 = cpl_ins + csbpl_ins

3. Pair datasets with models, configure redshift/priors, and inspect free parameters.

.. code:: ipython3

    infer = BayesInfer([(data1, model1), (data2, model2)])
    infer

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Bayesian Inference</b></summary><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Class </th><th style="text-align: center;">         Expression         </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter  </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   tbabs   </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">  ztbabs   </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  4   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">pivot_energy</td><td style="text-align: center;"> 1.000 </td></tr>
    <tr><td style="text-align: center;">  5   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  vfv_peak  </td><td style="text-align: center;"> True  </td></tr>
    <tr><td style="text-align: center;">  6   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  7   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">pivot_energy</td><td style="text-align: center;"> 1.000 </td></tr>
    <tr><td style="text-align: center;">  8   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">  vfv_peak  </td><td style="text-align: center;"> True  </td></tr>
    <tr><td style="text-align: center;">  9   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;"> smoothness </td><td style="text-align: center;"> 0.300 </td></tr>
    <tr><td style="text-align: center;">  10  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  11  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">pivot_energy</td><td style="text-align: center;"> 1.000 </td></tr>
    <tr><td style="text-align: center;">  12  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  vfv_peak  </td><td style="text-align: center;"> True  </td></tr>
    <tr><td style="text-align: center;">  13  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  14  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">pivot_energy</td><td style="text-align: center;"> 1.000 </td></tr>
    <tr><td style="text-align: center;">  15  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">  vfv_peak  </td><td style="text-align: center;"> True  </td></tr>
    <tr><td style="text-align: center;">  16  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;"> smoothness </td><td style="text-align: center;"> 0.300 </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;">         Expression         </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">     Prior      </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   tbabs   </td><td style="text-align: center;">   $N_H$   </td><td style="text-align: center;">   1   </td><td style="text-align: center;">unif(0.0001, 50)</td></tr>
    <tr><td style="text-align: center;">  2*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">  ztbabs   </td><td style="text-align: center;">   $N_H$   </td><td style="text-align: center;">   1   </td><td style="text-align: center;">unif(0.0001, 50)</td></tr>
    <tr><td style="text-align: center;">  3*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">  -1   </td><td style="text-align: center;">  unif(-2, 2)   </td></tr>
    <tr><td style="text-align: center;">  4*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">   2   </td><td style="text-align: center;">   unif(0, 4)   </td></tr>
    <tr><td style="text-align: center;">  5*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;"> unif(-10, 10)  </td></tr>
    <tr><td style="text-align: center;">  6*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">$\alpha_1$ </td><td style="text-align: center;">   1   </td><td style="text-align: center;">  unif(-2, 2)   </td></tr>
    <tr><td style="text-align: center;">  7*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">$\alpha_2$ </td><td style="text-align: center;">  -1   </td><td style="text-align: center;">  unif(-2, 2)   </td></tr>
    <tr><td style="text-align: center;">  8*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;"> log$E_b$  </td><td style="text-align: center;">   1   </td><td style="text-align: center;">  unif(-1, 3)   </td></tr>
    <tr><td style="text-align: center;">  9*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">   2   </td><td style="text-align: center;">   unif(0, 4)   </td></tr>
    <tr><td style="text-align: center;"> 10*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;"> unif(-10, 10)  </td></tr>
    <tr><td style="text-align: center;">  11  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">  -1   </td><td style="text-align: center;">    =par#{3}    </td></tr>
    <tr><td style="text-align: center;">  12  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">   2   </td><td style="text-align: center;">    =par#{4}    </td></tr>
    <tr><td style="text-align: center;">  13  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;">    =par#{5}    </td></tr>
    <tr><td style="text-align: center;">  14  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">$\alpha_1$ </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    =par#{6}    </td></tr>
    <tr><td style="text-align: center;">  15  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">$\alpha_2$ </td><td style="text-align: center;">  -1   </td><td style="text-align: center;">    =par#{7}    </td></tr>
    <tr><td style="text-align: center;">  16  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;"> log$E_b$  </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    =par#{8}    </td></tr>
    <tr><td style="text-align: center;">  17  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">   2   </td><td style="text-align: center;">    =par#{9}    </td></tr>
    <tr><td style="text-align: center;">  18  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;">   =par#{10}    </td></tr>
    </tbody>
    </table></details></details>

.. code:: ipython3

    infer.cfg[2].val = 0.065
    infer.cfg[5].val = False
    infer.cfg_info

.. raw:: html

    <table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Class </th><th style="text-align: center;">         Expression         </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter  </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   tbabs   </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">  ztbabs   </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.065 </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  4   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">pivot_energy</td><td style="text-align: center;"> 1.000 </td></tr>
    <tr><td style="text-align: center;">  5   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  vfv_peak  </td><td style="text-align: center;"> False </td></tr>
    <tr><td style="text-align: center;">  6   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  7   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">pivot_energy</td><td style="text-align: center;"> 1.000 </td></tr>
    <tr><td style="text-align: center;">  8   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">  vfv_peak  </td><td style="text-align: center;"> True  </td></tr>
    <tr><td style="text-align: center;">  9   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;"> smoothness </td><td style="text-align: center;"> 0.300 </td></tr>
    <tr><td style="text-align: center;">  10  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  11  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">pivot_energy</td><td style="text-align: center;"> 1.000 </td></tr>
    <tr><td style="text-align: center;">  12  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  vfv_peak  </td><td style="text-align: center;"> False </td></tr>
    <tr><td style="text-align: center;">  13  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  14  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">pivot_energy</td><td style="text-align: center;"> 1.000 </td></tr>
    <tr><td style="text-align: center;">  15  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">  vfv_peak  </td><td style="text-align: center;"> True  </td></tr>
    <tr><td style="text-align: center;">  16  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;"> smoothness </td><td style="text-align: center;"> 0.300 </td></tr>
    </tbody>
    </table>

.. code:: ipython3

    infer.par[1].val = 0.126
    infer.par[1].frozen = True

    infer.par[2].val = 0.392
    infer.par[2].frozen = True

    infer.par[4].frozen_at(1.72)
    infer.par[6].frozen_at(1.5)
    infer.par[8].frozen_at(0.87)

    infer.par_info

.. raw:: html

    <table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;">         Expression         </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">    Prior    </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   tbabs   </td><td style="text-align: center;">   $N_H$   </td><td style="text-align: center;"> 0.126 </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">  ztbabs   </td><td style="text-align: center;">   $N_H$   </td><td style="text-align: center;"> 0.392 </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  3*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">  -1   </td><td style="text-align: center;"> unif(-8, 4) </td></tr>
    <tr><td style="text-align: center;">  4   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_c$  </td><td style="text-align: center;"> 1.720 </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  5*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;">unif(-10, 10)</td></tr>
    <tr><td style="text-align: center;">  6   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">$\alpha_1$ </td><td style="text-align: center;"> 1.500 </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  7*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">$\alpha_2$ </td><td style="text-align: center;">  -1   </td><td style="text-align: center;"> unif(-2, 2) </td></tr>
    <tr><td style="text-align: center;">  8   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;"> log$E_b$  </td><td style="text-align: center;"> 0.870 </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  9*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">   2   </td><td style="text-align: center;"> unif(0, 4)  </td></tr>
    <tr><td style="text-align: center;"> 10*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;">unif(-10, 10)</td></tr>
    <tr><td style="text-align: center;">  11  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">  -1   </td><td style="text-align: center;">  =par#{3}   </td></tr>
    <tr><td style="text-align: center;">  12  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_c$  </td><td style="text-align: center;"> 1.720 </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  13  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;">  =par#{5}   </td></tr>
    <tr><td style="text-align: center;">  14  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">$\alpha_1$ </td><td style="text-align: center;"> 1.500 </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  15  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">$\alpha_2$ </td><td style="text-align: center;">  -1   </td><td style="text-align: center;">  =par#{7}   </td></tr>
    <tr><td style="text-align: center;">  16  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;"> log$E_b$  </td><td style="text-align: center;"> 0.870 </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  17  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">   2   </td><td style="text-align: center;">  =par#{9}   </td></tr>
    <tr><td style="text-align: center;">  18  </td><td style="text-align: center;"> model </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;">  =par#{10}  </td></tr>
    <tr><td style="text-align: center;">  19  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">           data1            </td><td style="text-align: center;">    LE     </td><td style="text-align: center;">    sf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  20  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">           data1            </td><td style="text-align: center;">    LE     </td><td style="text-align: center;">    bf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  21  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">           data1            </td><td style="text-align: center;">    LE     </td><td style="text-align: center;">    rf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  22  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">           data1            </td><td style="text-align: center;">    LE     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">   0   </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  23  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">           data1            </td><td style="text-align: center;">    LE     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">   0   </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  24  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">           data2            </td><td style="text-align: center;">    ME     </td><td style="text-align: center;">    sf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  25  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">           data2            </td><td style="text-align: center;">    ME     </td><td style="text-align: center;">    bf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  26  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">           data2            </td><td style="text-align: center;">    ME     </td><td style="text-align: center;">    rf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  27  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">           data2            </td><td style="text-align: center;">    ME     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">   0   </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  28  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">           data2            </td><td style="text-align: center;">    ME     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">   0   </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  29  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">           data2            </td><td style="text-align: center;">    HE     </td><td style="text-align: center;">    sf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  30  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">           data2            </td><td style="text-align: center;">    HE     </td><td style="text-align: center;">    bf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  31  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">           data2            </td><td style="text-align: center;">    HE     </td><td style="text-align: center;">    rf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  32  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">           data2            </td><td style="text-align: center;">    HE     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">   0   </td><td style="text-align: center;">   frozen    </td></tr>
    <tr><td style="text-align: center;">  33  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">           data2            </td><td style="text-align: center;">    HE     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">   0   </td><td style="text-align: center;">   frozen    </td></tr>
    </tbody>
    </table>

.. code:: ipython3

    infer.free_par_info

.. raw:: html

    <table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;">         Expression         </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">    Prior    </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">  -1   </td><td style="text-align: center;"> unif(-8, 4) </td></tr>
    <tr><td style="text-align: center;">  5   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;">unif(-10, 10)</td></tr>
    <tr><td style="text-align: center;">  7   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">$\alpha_2$ </td><td style="text-align: center;">  -1   </td><td style="text-align: center;"> unif(-2, 2) </td></tr>
    <tr><td style="text-align: center;">  9   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">   2   </td><td style="text-align: center;"> unif(0, 4)  </td></tr>
    <tr><td style="text-align: center;">  10  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;">unif(-10, 10)</td></tr>
    </tbody>
    </table>

4. Run multi-core ``nautilus`` sampling and plot outputs.

.. code:: ipython3

    post = infer.nautilus(n_workers=4, resume=True, savepath=savepath)
    post.save(savepath)
    post

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Posterior Results</b></summary><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;">         Expression         </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Mean </th><th style="text-align: center;"> Median </th><th style="text-align: center;"> Best </th><th style="text-align: center;"> 1sigma Best </th><th style="text-align: center;">   1sigma CI    </th><th style="text-align: center;">     90% CI     </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">-1.478</td><td style="text-align: center;"> -1.463 </td><td style="text-align: center;">-1.436</td><td style="text-align: center;">   -1.436    </td><td style="text-align: center;">[-1.624, -1.337]</td><td style="text-align: center;">[-1.728, -1.268]</td></tr>
    <tr><td style="text-align: center;">  5   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">1.704 </td><td style="text-align: center;"> 1.705  </td><td style="text-align: center;">1.701 </td><td style="text-align: center;">    1.701    </td><td style="text-align: center;"> [1.670, 1.739] </td><td style="text-align: center;"> [1.647, 1.760] </td></tr>
    <tr><td style="text-align: center;">  7   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">$\alpha_2$ </td><td style="text-align: center;">-1.284</td><td style="text-align: center;"> -1.286 </td><td style="text-align: center;">-1.279</td><td style="text-align: center;">   -1.279    </td><td style="text-align: center;">[-1.311, -1.257]</td><td style="text-align: center;">[-1.322, -1.236]</td></tr>
    <tr><td style="text-align: center;">  9   </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">2.602 </td><td style="text-align: center;"> 2.602  </td><td style="text-align: center;">2.601 </td><td style="text-align: center;">    2.601    </td><td style="text-align: center;"> [2.596, 2.609] </td><td style="text-align: center;"> [2.593, 2.613] </td></tr>
    <tr><td style="text-align: center;">  10  </td><td style="text-align: center;"> model </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   csbpl   </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">-0.224</td><td style="text-align: center;"> -0.220 </td><td style="text-align: center;">-0.228</td><td style="text-align: center;">   -0.228    </td><td style="text-align: center;">[-0.258, -0.188]</td><td style="text-align: center;">[-0.289, -0.174]</td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Statistics</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Data </th><th style="text-align: center;">           Model            </th><th style="text-align: center;"> Statistic </th><th style="text-align: center;">   Value   </th><th style="text-align: center;"> Bins </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  LE  </td><td style="text-align: center;">((tbabs*ztbabs)*(cpl+csbpl))</td><td style="text-align: center;">   cstat   </td><td style="text-align: center;">  16.905   </td><td style="text-align: center;">  22  </td></tr>
    <tr><td style="text-align: center;">  ME  </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  85.095   </td><td style="text-align: center;"> 119  </td></tr>
    <tr><td style="text-align: center;">  HE  </td><td style="text-align: center;">        (cpl+csbpl)         </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  117.568  </td><td style="text-align: center;"> 117  </td></tr>
    <tr><td style="text-align: center;">Total </td><td style="text-align: center;">           Total            </td><td style="text-align: center;"> stat/dof  </td><td style="text-align: center;">219.568/253</td><td style="text-align: center;"> 258  </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Information Criteria</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;">  AIC  </th><th style="text-align: center;"> AICc  </th><th style="text-align: center;">  BIC  </th><th style="text-align: center;">      WAIC      </th><th style="text-align: center;">      lnZ       </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">229.568</td><td style="text-align: center;">229.806</td><td style="text-align: center;">247.332</td><td style="text-align: center;">228.986 ± 18.135</td><td style="text-align: center;">-139.114 ± 0.018</td></tr>
    </tbody>
    </table></details></details>

.. code:: ipython3

    fig = Plot.infer(post, style='CE')
    fig.save(f'{savepath}/ctsspec')

.. raw:: html

    <iframe src="_static/adv_ctsspec.html" style="height: 720px;"></iframe>

.. code:: ipython3

    fig = Plot.infer(post, style='NE')
    fig.save(f'{savepath}/phtspec')

.. raw:: html

    <iframe src="_static/adv_phtspec.html" style="height: 720px;"></iframe>

.. code:: ipython3

    fig = Plot.post_corner(post, ploter='plotly')
    fig.save(f'{savepath}/corner')

.. raw:: html

    <iframe src="_static/adv_corner.html" style="height: 760px;"></iframe>

.. code:: ipython3

    earr = np.logspace(np.log10(0.5), 3, 100)

    modelplot = Plot.model(ploter='plotly', style='vFv', post=True)
    modelplot.add_model(model1, E=earr)
    modelplot.add_model(model2, E=earr)
    modelplot.add_model(cpl_ins, E=earr)
    modelplot.add_model(csbpl_ins, E=earr)
    fig = modelplot.get_fig()
    fig.save(f'{savepath}/model')

.. raw:: html

    <iframe src="_static/adv_model.html" style="height: 620px;"></iframe>
