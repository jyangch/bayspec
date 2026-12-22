Quickstart
==========

A short walk-through of fitting a gamma-ray spectrum with *BaySpec*.
It covers the three stages of a typical session:

- **Data** — synthetic ``me.src`` and ``he.src`` spectra forward-simulated
  using Fermi/GBM NaI and BGO responses and backgrounds (input truth: ``cpl``
  with :math:`\alpha = -1.0`, :math:`\log E_p = 2.50`, :math:`\log A = 1.25`).
- **Model** — a cutoff power-law (``cpl``).
- **Inference** — Bayesian posterior sampling via ``multinest``
  (``emcee`` works as a drop-in replacement).


.. code:: ipython3

    import numpy as np

    from bayspec import BayesInfer, Data, DataUnit, Plot
    from bayspec.model.local import *


.. code:: ipython3

    savepath = 'quickstart'


1. Load spectra and response data.


.. code:: ipython3

    me = DataUnit(
        src='./data/quickstart/me.src',
        bkg='./data/quickstart/me.bkg',
        rsp='./data/quickstart/me.rsp',
        notc=[8, 900],
        stat='pgstat',
        rebn={'min_sigma': 3, 'max_bin': 20},
    )

    he = DataUnit(
        src='./data/quickstart/he.src',
        bkg='./data/quickstart/he.bkg',
        rsp='./data/quickstart/he.rsp',
        notc=[300, 38000],
        stat='pgstat',
        rebn={'min_sigma': 3, 'max_bin': 20},
    )

    data = Data([('ME', me), ('HE', he)])

    data.save(savepath)
    data


.. raw:: html

    <style>
                .my-table {
                    border-collapse: collapse;
                    font-family: sans-serif;
                }
                .my-table th, .my-table td {
                    padding-left: 12px;
                    padding-right: 12px;

                    padding-top: 8px;
                    padding-bottom: 8px;

                    text-align: center;
                    border: none;
                }
                </style>
                <details open><summary style="margin-bottom: 10px;"><b>Data</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Name </th><th style="text-align: center;">   Noticing   </th><th style="text-align: center;"> Statistic </th><th style="text-align: center;"> Grouping </th><th style="text-align: center;"> Time </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  ME  </td><td style="text-align: center;">  [[8, 900]]  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">   None   </td><td style="text-align: center;"> None </td></tr>
    <tr><td style="text-align: center;">  HE  </td><td style="text-align: center;">[[300, 38000]]</td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">   None   </td><td style="text-align: center;"> None </td></tr>
    </tbody>
    </table><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Data Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;"> Prior </th><th style="text-align: center;"> Frozen </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">    ME     </td><td style="text-align: center;">    sf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;">    ME     </td><td style="text-align: center;">    bf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;">    ME     </td><td style="text-align: center;">    rf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  4   </td><td style="text-align: center;">    ME     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">   0   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  5   </td><td style="text-align: center;">    ME     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">   0   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  6   </td><td style="text-align: center;">    HE     </td><td style="text-align: center;">    sf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  7   </td><td style="text-align: center;">    HE     </td><td style="text-align: center;">    bf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  8   </td><td style="text-align: center;">    HE     </td><td style="text-align: center;">    rf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  9   </td><td style="text-align: center;">    HE     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">   0   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  10  </td><td style="text-align: center;">    HE     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">   0   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    </tbody>
    </table></details></details>


2. Define the spectral model.


.. code:: ipython3

    model = cpl()
    model.save(savepath)
    model


.. raw:: html


                <style>
                .my-table {
                    border-collapse: collapse;
                    font-family: sans-serif;
                }
                .my-table th, .my-table td {
                    padding-left: 12px;
                    padding-right: 12px;

                    padding-top: 8px;
                    padding-bottom: 8px;

                    text-align: center;
                    border: none;
                }
                </style>
                <details open><summary style="margin-bottom: 10px;"><b>Model</b></summary><p><b>cpl [add]</b></p><p style="white-space: pre-wrap;">power-law model with high-energy cutoff</p><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter  </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">pivot_energy</td><td style="text-align: center;"> 1.000 </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  vfv_peak  </td><td style="text-align: center;"> True  </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Model Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">    Prior    </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">  -1   </td><td style="text-align: center;"> unif(-2, 2) </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">   2   </td><td style="text-align: center;"> unif(0, 4)  </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;">unif(-10, 10)</td></tr>
    </tbody>
    </table></details></details>


3. Run Bayesian inference.


.. code:: ipython3

    infer = BayesInfer([(data, model)])
    infer.save(savepath)
    infer


.. raw:: html


                <style>
                .my-table {
                    border-collapse: collapse;
                    font-family: sans-serif;
                }
                .my-table th, .my-table td {
                    padding-left: 12px;
                    padding-right: 12px;

                    padding-top: 8px;
                    padding-bottom: 8px;

                    text-align: center;
                    border: none;
                }
                </style>
                <details open><summary style="margin-bottom: 10px;"><b>Bayesian Inference</b></summary><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Class </th><th style="text-align: center;"> Expression </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter  </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">pivot_energy</td><td style="text-align: center;"> 1.000 </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  vfv_peak  </td><td style="text-align: center;"> True  </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;"> Expression </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">    Prior    </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">  -1   </td><td style="text-align: center;"> unif(-2, 2) </td></tr>
    <tr><td style="text-align: center;">  2*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">   2   </td><td style="text-align: center;"> unif(0, 4)  </td></tr>
    <tr><td style="text-align: center;">  3*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;">unif(-10, 10)</td></tr>
    </tbody>
    </table></details></details>


.. code:: ipython3

    post = infer.multinest(nlive=400, resume=True, verbose=False, savepath=savepath)
    post.save(savepath)
    post


.. raw:: html

    <style>
                .my-table {
                    border-collapse: collapse;
                    font-family: sans-serif;
                }
                .my-table th, .my-table td {
                    padding-left: 12px;
                    padding-right: 12px;

                    padding-top: 8px;
                    padding-bottom: 8px;

                    text-align: center;
                    border: none;
                }
                </style>
                <details open><summary style="margin-bottom: 10px;"><b>Posterior Results</b></summary><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;"> Expression </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Mean </th><th style="text-align: center;"> Median </th><th style="text-align: center;"> Best </th><th style="text-align: center;"> 1sigma Best </th><th style="text-align: center;">   1sigma CI    </th><th style="text-align: center;">     90% CI     </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">-0.988</td><td style="text-align: center;"> -0.988 </td><td style="text-align: center;">-0.989</td><td style="text-align: center;">   -0.989    </td><td style="text-align: center;">[-1.001, -0.974]</td><td style="text-align: center;">[-1.009, -0.966]</td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">2.488 </td><td style="text-align: center;"> 2.488  </td><td style="text-align: center;">2.489 </td><td style="text-align: center;">    2.489    </td><td style="text-align: center;"> [2.481, 2.495] </td><td style="text-align: center;"> [2.478, 2.500] </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">1.235 </td><td style="text-align: center;"> 1.236  </td><td style="text-align: center;">1.237 </td><td style="text-align: center;">    1.237    </td><td style="text-align: center;"> [1.213, 1.256] </td><td style="text-align: center;"> [1.199, 1.268] </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Statistics</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Data </th><th style="text-align: center;"> Model </th><th style="text-align: center;"> Statistic </th><th style="text-align: center;"> Weight </th><th style="text-align: center;">   Value   </th><th style="text-align: center;"> Bins </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  ME  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;"> 1.000  </td><td style="text-align: center;">  94.534   </td><td style="text-align: center;"> 119  </td></tr>
    <tr><td style="text-align: center;">  HE  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;"> 1.000  </td><td style="text-align: center;">  85.251   </td><td style="text-align: center;"> 117  </td></tr>
    <tr><td style="text-align: center;">Total </td><td style="text-align: center;"> Total </td><td style="text-align: center;"> stat/dof  </td><td style="text-align: center;">   -    </td><td style="text-align: center;">179.785/233</td><td style="text-align: center;"> 236  </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Information Criteria</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;">  AIC  </th><th style="text-align: center;"> AICc  </th><th style="text-align: center;">  BIC  </th><th style="text-align: center;">      WAIC      </th><th style="text-align: center;">      lnZ       </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">185.785</td><td style="text-align: center;">185.889</td><td style="text-align: center;">196.177</td><td style="text-align: center;">185.041 ± 17.930</td><td style="text-align: center;">-108.408 ± 0.019</td></tr>
    </tbody>
    </table></details></details>


.. code:: ipython3

    fig = Plot.infer(post, style='CE')
    fig.save(f'{savepath}/ctsspec')


.. raw:: html

    <iframe src="_static/qs_ctsspec.html" style="height: 720px;"></iframe>


.. code:: ipython3

    fig = Plot.infer(post, style='NE')
    fig.save(f'{savepath}/phtspec')


.. raw:: html

    <iframe src="_static/qs_phtspec.html" style="height: 720px;"></iframe>


.. code:: ipython3

    fig = Plot.post_corner(post, ploter='plotly')
    fig.save(f'{savepath}/corner')


.. raw:: html

    <iframe src="_static/qs_corner.html" style="height: 620px;"></iframe>


.. code:: ipython3

    earr = np.logspace(1, 3, 100)

    modelplot = Plot.model(ploter='plotly', style='vFv', post=True)
    modelplot.add_model(model, E=earr)
    fig = modelplot.get_fig()
    fig.save(f'{savepath}/model')


.. raw:: html

    <iframe src="_static/qs_model.html" style="height: 620px;"></iframe>


.. code:: ipython3

    ergflux = model.best_ergflux(emin=10, emax=1000, negrid=1000)
    ergflux_sample = model.ergflux_sample(emin=10, emax=1000, negrid=1000)

    print(ergflux)
    print(ergflux_sample)


.. parsed-literal::

    8.298313768142444e-06
    {'mean': np.float64(8.303508344898106e-06), 'median': np.float64(8.303396007334402e-06), 'Isigma': array([8.24317992e-06, 8.36516099e-06]), 'IIsigma': array([8.18385324e-06, 8.42611615e-06]), 'IIIsigma': array([8.12810733e-06, 8.48028326e-06]), '90%': array([8.20115278e-06, 8.40891574e-06])}
