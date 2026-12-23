Intermediate: Joint X-ray & Gamma-ray Fit
=========================================

Joint soft X-ray and gamma-ray spectral fitting using mixed likelihood statistics
(source notebook: ``examples/intermediate.ipynb``):

- **Data** — synthetic ``le.src`` and ``me.src`` spectra forward-simulated with
  EP-WXT (``cstat`` with ``grpg={'min_nevt': 5}``) and Fermi/GBM NaI (``pgstat``)
  responses and backgrounds (input truth: ``tbabs * cpl`` with
  :math:`N_H = 1.0`, :math:`\alpha = -1.3`, :math:`\log E_p = 2.30`,
  :math:`\log A = 0.70`).
- **Model** — photoelectrically absorbed cutoff power-law (``tbabs * cpl``).
- **Inference** — ensemble MCMC via ``emcee`` with default ``nstep=3000`` and
  ``discard=500``.

.. code:: ipython3

    import numpy as np

    from bayspec import BayesInfer, Data, DataUnit, Plot
    from bayspec.model.local import *

.. code:: ipython3

    savepath = 'intermediate'

1. Load mixed-statistic X-ray (``rmf`` + ``arf``) and gamma-ray (``rsp``) units.

.. code:: ipython3

    le = DataUnit(
        src='./data/intermediate/le.src',
        bkg='./data/intermediate/le.bkg',
        rmf='./data/intermediate/le.rmf',
        arf='./data/intermediate/le.arf',
        notc=[0.5, 4],
        stat='cstat',
        grpg={'min_nevt': 5},
    )

    me = DataUnit(
        src='./data/intermediate/me.src',
        bkg='./data/intermediate/me.bkg',
        rsp='./data/intermediate/me.rsp',
        notc=[8, 900],
        stat='pgstat',
        rebn={'min_sigma': 3, 'max_bin': 20},
    )

    data = Data([('LE', le), ('ME', me)])

    data.save(savepath)
    data

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Data</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Name </th><th style="text-align: center;"> Noticing </th><th style="text-align: center;"> Statistic </th><th style="text-align: center;">   Grouping    </th><th style="text-align: center;"> Time </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  LE  </td><td style="text-align: center;">[[0.5, 4]]</td><td style="text-align: center;">   cstat   </td><td style="text-align: center;">{&#x27;min_nevt&#x27;: 5}</td><td style="text-align: center;"> None </td></tr>
    <tr><td style="text-align: center;">  ME  </td><td style="text-align: center;">[[8, 900]]</td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">     None      </td><td style="text-align: center;"> None </td></tr>
    </tbody>
    </table><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Data Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;"> Prior </th><th style="text-align: center;"> Frozen </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">    LE     </td><td style="text-align: center;">    sf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;">    LE     </td><td style="text-align: center;">    bf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;">    LE     </td><td style="text-align: center;">    rf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  4   </td><td style="text-align: center;">    LE     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">   0   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  5   </td><td style="text-align: center;">    LE     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">   0   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  6   </td><td style="text-align: center;">    ME     </td><td style="text-align: center;">    sf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  7   </td><td style="text-align: center;">    ME     </td><td style="text-align: center;">    bf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  8   </td><td style="text-align: center;">    ME     </td><td style="text-align: center;">    rf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  9   </td><td style="text-align: center;">    ME     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">   0   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  10  </td><td style="text-align: center;">    ME     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">   0   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    </tbody>
    </table></details></details>

2. Compose the absorbed spectral model.

.. code:: ipython3

    tbabs_ins = tbabs()

    cpl_ins = cpl()

    model = tbabs_ins * cpl_ins

    model.save(savepath)
    model

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Model</b></summary><p><b>(tbabs*cpl) [add]</b></p><p style="white-space: pre-wrap;">tbabs: Tuebingen-Boulder ISM absorption model
    cpl: power-law model with high-energy cutoff</p><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter  </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">   tbabs   </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">pivot_energy</td><td style="text-align: center;"> 1.000 </td></tr>
    <tr><td style="text-align: center;">  4   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  vfv_peak  </td><td style="text-align: center;"> True  </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">     Prior      </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">   tbabs   </td><td style="text-align: center;">   $N_H$   </td><td style="text-align: center;">   1   </td><td style="text-align: center;">unif(0.0001, 50)</td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">  -1   </td><td style="text-align: center;">  unif(-2, 2)   </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">   2   </td><td style="text-align: center;">   unif(0, 4)   </td></tr>
    <tr><td style="text-align: center;">  4   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;"> unif(-10, 10)  </td></tr>
    </tbody>
    </table></details></details>

3. Sample the posterior with ``emcee`` and plot diagnostics.

.. code:: ipython3

    infer = BayesInfer([(data, model)])
    infer.save(savepath)
    infer

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Bayesian Inference</b></summary><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Class </th><th style="text-align: center;"> Expression </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter  </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> model </td><td style="text-align: center;">(tbabs*cpl) </td><td style="text-align: center;">   tbabs   </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> model </td><td style="text-align: center;">(tbabs*cpl) </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">(tbabs*cpl) </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">pivot_energy</td><td style="text-align: center;"> 1.000 </td></tr>
    <tr><td style="text-align: center;">  4   </td><td style="text-align: center;"> model </td><td style="text-align: center;">(tbabs*cpl) </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  vfv_peak  </td><td style="text-align: center;"> True  </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;"> Expression </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">     Prior      </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">(tbabs*cpl) </td><td style="text-align: center;">   tbabs   </td><td style="text-align: center;">   $N_H$   </td><td style="text-align: center;">   1   </td><td style="text-align: center;">unif(0.0001, 50)</td></tr>
    <tr><td style="text-align: center;">  2*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">(tbabs*cpl) </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">  -1   </td><td style="text-align: center;">  unif(-2, 2)   </td></tr>
    <tr><td style="text-align: center;">  3*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">(tbabs*cpl) </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">   2   </td><td style="text-align: center;">   unif(0, 4)   </td></tr>
    <tr><td style="text-align: center;">  4*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">(tbabs*cpl) </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;"> unif(-10, 10)  </td></tr>
    </tbody>
    </table></details></details>

.. code:: ipython3

    post = infer.emcee(resume=True, savepath=savepath)
    post.save(savepath)
    post

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Posterior Results</b></summary><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;"> Expression </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Mean </th><th style="text-align: center;"> Median </th><th style="text-align: center;"> Best </th><th style="text-align: center;"> 1sigma Best </th><th style="text-align: center;">   1sigma CI    </th><th style="text-align: center;">     90% CI     </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> model </td><td style="text-align: center;">(tbabs*cpl) </td><td style="text-align: center;">   tbabs   </td><td style="text-align: center;">   $N_H$   </td><td style="text-align: center;">0.969 </td><td style="text-align: center;"> 0.967  </td><td style="text-align: center;">0.957 </td><td style="text-align: center;">    0.957    </td><td style="text-align: center;"> [0.885, 1.053] </td><td style="text-align: center;"> [0.836, 1.110] </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> model </td><td style="text-align: center;">(tbabs*cpl) </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">-1.291</td><td style="text-align: center;"> -1.291 </td><td style="text-align: center;">-1.285</td><td style="text-align: center;">   -1.285    </td><td style="text-align: center;">[-1.316, -1.265]</td><td style="text-align: center;">[-1.332, -1.249]</td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">(tbabs*cpl) </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">2.290 </td><td style="text-align: center;"> 2.289  </td><td style="text-align: center;">2.283 </td><td style="text-align: center;">    2.283    </td><td style="text-align: center;"> [2.260, 2.321] </td><td style="text-align: center;"> [2.243, 2.342] </td></tr>
    <tr><td style="text-align: center;">  4   </td><td style="text-align: center;"> model </td><td style="text-align: center;">(tbabs*cpl) </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">0.691 </td><td style="text-align: center;"> 0.691  </td><td style="text-align: center;">0.684 </td><td style="text-align: center;">    0.684    </td><td style="text-align: center;"> [0.658, 0.724] </td><td style="text-align: center;"> [0.637, 0.745] </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Statistics</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Data </th><th style="text-align: center;">   Model   </th><th style="text-align: center;"> Statistic </th><th style="text-align: center;">   Value   </th><th style="text-align: center;"> Bins </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  LE  </td><td style="text-align: center;">(tbabs*cpl)</td><td style="text-align: center;">   cstat   </td><td style="text-align: center;">  38.094   </td><td style="text-align: center;">  43  </td></tr>
    <tr><td style="text-align: center;">  ME  </td><td style="text-align: center;">(tbabs*cpl)</td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  95.050   </td><td style="text-align: center;"> 119  </td></tr>
    <tr><td style="text-align: center;">Total </td><td style="text-align: center;">   Total   </td><td style="text-align: center;"> stat/dof  </td><td style="text-align: center;">133.144/158</td><td style="text-align: center;"> 162  </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Information Criteria</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;">  AIC  </th><th style="text-align: center;"> AICc  </th><th style="text-align: center;">  BIC  </th><th style="text-align: center;">      WAIC      </th><th style="text-align: center;"> lnZ </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">141.144</td><td style="text-align: center;">141.399</td><td style="text-align: center;">153.494</td><td style="text-align: center;">140.765 ± 13.625</td><td style="text-align: center;">None </td></tr>
    </tbody>
    </table></details></details>

.. code:: ipython3

    fig = Plot.infer(post, style='CE')
    fig.save(f'{savepath}/ctsspec')

.. raw:: html

    <iframe src="_static/int_ctsspec.html" style="height: 720px;"></iframe>

.. code:: ipython3

    fig = Plot.infer(post, style='NE')
    fig.save(f'{savepath}/phtspec')

.. raw:: html

    <iframe src="_static/int_phtspec.html" style="height: 720px;"></iframe>

.. code:: ipython3

    fig = Plot.post_corner(post, ploter='cornerpy')
    fig.save(f'{savepath}/corner')

.. image:: _static/int_corner.png
   :width: 82%
   :align: center

.. code:: ipython3

    earr = np.logspace(np.log10(0.5), 4, 100)

    modelplot = Plot.model(ploter='plotly', style='vFv', post=True)
    modelplot.add_model(model, E=earr)
    modelplot.add_model(cpl_ins, E=earr)
    fig = modelplot.get_fig()
    fig.save(f'{savepath}/model')

.. raw:: html

    <iframe src="_static/int_model.html" style="height: 620px;"></iframe>
