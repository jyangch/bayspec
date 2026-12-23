Maximum Likelihood Fitting
==========================

Fast point-estimate and covariance-bootstrap fitting with :class:`~bayspec.MaxLikeFit`
(source notebook: ``examples/quickstart-maxlikefit.ipynb``). Using the same
synthetic ``ME + HE`` dataset as :doc:`tutorials.quickstart`, this tutorial runs
both ``lmfit`` and ``iminuit`` and feeds the resulting :class:`~bayspec.Bootstrap`
object into the same plotting and flux utilities used for Bayesian posteriors.

.. note::

   Both ``lmfit`` and ``iminuit`` default to ``verbose=False`` (silent), matching
   the five Bayesian samplers. Pass ``verbose=True`` as shown below to display the
   native minimiser diagnostic tables.

.. code:: ipython3

    import numpy as np

    from bayspec import Data, DataUnit, MaxLikeFit, Plot
    from bayspec.model.local import *

1. Load data, model, and set up ``MaxLikeFit``.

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

    data

.. raw:: html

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

.. code:: ipython3

    model = cpl()
    model

.. raw:: html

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

.. code:: ipython3

    infer = MaxLikeFit([(data, model)])
    infer

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Maximum Likelihood Estimation</b></summary><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Configurations</b></summary><table class="my-table">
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

2. Minimise with ``lmfit`` and ``iminuit``.

.. code:: ipython3

    boot = infer.lmfit(verbose=True)
    boot

.. raw:: html

    <h2>Fit Result</h2> <table class="jp-toc-ignore"><caption class="jp-toc-ignore">Fit Statistics</caption><tr><td style='text-align:left'>fitting method</td><td style='text-align:right'>leastsq</td></tr><tr><td style='text-align:left'># function evals</td><td style='text-align:right'>39</td></tr><tr><td style='text-align:left'># data points</td><td style='text-align:right'>236</td></tr><tr><td style='text-align:left'># variables</td><td style='text-align:right'>3</td></tr><tr><td style='text-align:left'>chi-square</td><td style='text-align:right'> 179.763114</td></tr><tr><td style='text-align:left'>reduced chi-square</td><td style='text-align:right'> 0.77151551</td></tr><tr><td style='text-align:left'>Akaike info crit.</td><td style='text-align:right'>-58.2372772</td></tr><tr><td style='text-align:left'>Bayesian info crit.</td><td style='text-align:right'>-47.8457817</td></tr></table><table class="jp-toc-ignore"><caption>Parameters</caption><tr><th style='text-align:left'>name</th><th style='text-align:left'>value</th><th style='text-align:left'>standard error</th><th style='text-align:left'>relative error</th><th style='text-align:left'>initial value</th><th style='text-align:left'>min</th><th style='text-align:left'>max</th><th style='text-align:right'>vary</th></tr><tr><td style='text-align:left'>p1_alpha</td><td style='text-align:left'>-0.98809088</td><td style='text-align:left'> 0.01169856</td><td style='text-align:left'>(1.18%)</td><td style='text-align:left'>-1.0</td><td style='text-align:left'>-2.00000000</td><td style='text-align:left'> 2.00000000</td><td style='text-align:right'>True</td></tr><tr><td style='text-align:left'>p2_logE_p</td><td style='text-align:left'> 2.48884917</td><td style='text-align:left'> 0.00584337</td><td style='text-align:left'>(0.23%)</td><td style='text-align:left'>2.0</td><td style='text-align:left'> 0.00000000</td><td style='text-align:left'> 4.00000000</td><td style='text-align:right'>True</td></tr><tr><td style='text-align:left'>p3_logA</td><td style='text-align:left'> 1.23546157</td><td style='text-align:left'> 0.01876231</td><td style='text-align:left'>(1.52%)</td><td style='text-align:left'>0.0</td><td style='text-align:left'>-10.0000000</td><td style='text-align:left'> 10.0000000</td><td style='text-align:right'>True</td></tr></table><table class="jp-toc-ignore"><caption>Correlations (unreported values are < 0.100)</caption><tr><th style='text-align:left'>Parameter1</th><th style='text-align:left'>Parameter 2</th><th style='text-align:right'>Correlation</th></tr><tr><td style='text-align:left'>p1_alpha</td><td style='text-align:left'>p3_logA</td><td style='text-align:right'>-0.9847</td></tr><tr><td style='text-align:left'>p1_alpha</td><td style='text-align:left'>p2_logE_p</td><td style='text-align:right'>-0.6418</td></tr><tr><td style='text-align:left'>p2_logE_p</td><td style='text-align:left'>p3_logA</td><td style='text-align:right'>+0.5358</td></tr></table>

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Bootstrap Results</b></summary><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;"> Expression </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Truth </th><th style="text-align: center;"> Mean </th><th style="text-align: center;"> Median </th><th style="text-align: center;"> Best </th><th style="text-align: center;"> 1sigma Best </th><th style="text-align: center;">   1sigma CI    </th><th style="text-align: center;">     90% CI     </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">-0.988 </td><td style="text-align: center;">-0.988</td><td style="text-align: center;"> -0.988 </td><td style="text-align: center;">-0.988</td><td style="text-align: center;">   -0.988    </td><td style="text-align: center;">[-0.999, -0.977]</td><td style="text-align: center;">[-1.007, -0.970]</td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;"> 2.489 </td><td style="text-align: center;">2.489 </td><td style="text-align: center;"> 2.489  </td><td style="text-align: center;">2.489 </td><td style="text-align: center;">    2.489    </td><td style="text-align: center;"> [2.483, 2.494] </td><td style="text-align: center;"> [2.479, 2.498] </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;"> 1.235 </td><td style="text-align: center;">1.236 </td><td style="text-align: center;"> 1.235  </td><td style="text-align: center;">1.235 </td><td style="text-align: center;">    1.235    </td><td style="text-align: center;"> [1.218, 1.254] </td><td style="text-align: center;"> [1.207, 1.266] </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Statistics</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Data </th><th style="text-align: center;"> Model </th><th style="text-align: center;"> Statistic </th><th style="text-align: center;">   Value   </th><th style="text-align: center;"> Bins </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  ME  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  94.425   </td><td style="text-align: center;"> 119  </td></tr>
    <tr><td style="text-align: center;">  HE  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  85.338   </td><td style="text-align: center;"> 117  </td></tr>
    <tr><td style="text-align: center;">Total </td><td style="text-align: center;"> Total </td><td style="text-align: center;"> stat/dof  </td><td style="text-align: center;">179.763/233</td><td style="text-align: center;"> 236  </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Information Criteria</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;">  AIC  </th><th style="text-align: center;"> AICc  </th><th style="text-align: center;">  BIC  </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">185.763</td><td style="text-align: center;">185.867</td><td style="text-align: center;">196.155</td></tr>
    </tbody>
    </table></details></details>

.. code:: ipython3

    boot = infer.iminuit(verbose=True)
    boot

.. raw:: html

    <table>
        <tr>
            <th colspan="2" style="text-align:center" title="Minimizer"> Migrad </th>
        </tr>
        <tr>
            <td style="text-align:left" title="Minimum value of function"> FCN = 179.8 </td>
            <td style="text-align:center" title="Total number of function and (optional) gradient evaluations"> Nfcn = 168 </td>
        </tr>
        <tr>
            <td style="text-align:left" title="Estimated distance to minimum and goal"> EDM = 2.13e-11 (Goal: 0.0002) </td>
            <td style="text-align:center" title="Total run time of algorithms">  </td>
        </tr>
        <tr>
            <td style="text-align:center;background-color:#92CCA6;color:black"> Valid Minimum </td>
            <td style="text-align:center;background-color:#92CCA6;color:black"> Below EDM threshold (goal x 10) </td>
        </tr>
        <tr>
            <td style="text-align:center;background-color:#92CCA6;color:black"> No parameters at limit </td>
            <td style="text-align:center;background-color:#92CCA6;color:black"> Below call limit </td>
        </tr>
        <tr>
            <td style="text-align:center;background-color:#92CCA6;color:black"> Hesse ok </td>
            <td style="text-align:center;background-color:#92CCA6;color:black"> Covariance accurate </td>
        </tr>
    </table><table>
        <tr>
            <td></td>
            <th title="Variable name"> Name </th>
            <th title="Value of parameter"> Value </th>
            <th title="Hesse error"> Hesse Error </th>
            <th title="Minos lower error"> Minos Error- </th>
            <th title="Minos upper error"> Minos Error+ </th>
            <th title="Lower limit of the parameter"> Limit- </th>
            <th title="Upper limit of the parameter"> Limit+ </th>
            <th title="Is the parameter fixed in the fit"> Fixed </th>
        </tr>
        <tr>
            <th> 0 </th>
            <td> p1(alpha) </td>
            <td> -0.988 </td>
            <td> 0.013 </td>
            <td> -0.013 </td>
            <td> 0.013 </td>
            <td> -2 </td>
            <td> 2 </td>
            <td>  </td>
        </tr>
        <tr>
            <th> 1 </th>
            <td> p2(logE_p) </td>
            <td> 2.489 </td>
            <td> 0.007 </td>
            <td> -0.007 </td>
            <td> 0.007 </td>
            <td> 0 </td>
            <td> 4 </td>
            <td>  </td>
        </tr>
        <tr>
            <th> 2 </th>
            <td> p3(logA) </td>
            <td> 1.235 </td>
            <td> 0.021 </td>
            <td> -0.021 </td>
            <td> 0.021 </td>
            <td> -10 </td>
            <td> 10 </td>
            <td>  </td>
        </tr>
    </table><table>
        <tr>
            <td></td>
            <th colspan="2" style="text-align:center" title="Parameter name"> p1(alpha) </th>
            <th colspan="2" style="text-align:center" title="Parameter name"> p2(logE_p) </th>
            <th colspan="2" style="text-align:center" title="Parameter name"> p3(logA) </th>
        </tr>
        <tr>
            <th title="Lower and upper minos error of the parameter"> Error </th>
            <td> -0.013 </td>
            <td> 0.013 </td>
            <td> -0.007 </td>
            <td> 0.007 </td>
            <td> -0.021 </td>
            <td> 0.021 </td>
        </tr>
        <tr>
            <th title="Validity of lower/upper minos error"> Valid </th>
            <td style="background-color:#92CCA6;color:black"> True </td>
            <td style="background-color:#92CCA6;color:black"> True </td>
            <td style="background-color:#92CCA6;color:black"> True </td>
            <td style="background-color:#92CCA6;color:black"> True </td>
            <td style="background-color:#92CCA6;color:black"> True </td>
            <td style="background-color:#92CCA6;color:black"> True </td>
        </tr>
        <tr>
            <th title="Did scan hit limit of any parameter?"> At Limit </th>
            <td style="background-color:#92CCA6;color:black"> False </td>
            <td style="background-color:#92CCA6;color:black"> False </td>
            <td style="background-color:#92CCA6;color:black"> False </td>
            <td style="background-color:#92CCA6;color:black"> False </td>
            <td style="background-color:#92CCA6;color:black"> False </td>
            <td style="background-color:#92CCA6;color:black"> False </td>
        </tr>
        <tr>
            <th title="Did scan hit function call limit?"> Max FCN </th>
            <td style="background-color:#92CCA6;color:black"> False </td>
            <td style="background-color:#92CCA6;color:black"> False </td>
            <td style="background-color:#92CCA6;color:black"> False </td>
            <td style="background-color:#92CCA6;color:black"> False </td>
            <td style="background-color:#92CCA6;color:black"> False </td>
            <td style="background-color:#92CCA6;color:black"> False </td>
        </tr>
        <tr>
            <th title="New minimum found when doing scan?"> New Min </th>
            <td style="background-color:#92CCA6;color:black"> False </td>
            <td style="background-color:#92CCA6;color:black"> False </td>
            <td style="background-color:#92CCA6;color:black"> False </td>
            <td style="background-color:#92CCA6;color:black"> False </td>
            <td style="background-color:#92CCA6;color:black"> False </td>
            <td style="background-color:#92CCA6;color:black"> False </td>
        </tr>
    </table><table>
        <tr>
            <td></td>
            <th> p1(alpha) </th>
            <th> p2(logE_p) </th>
            <th> p3(logA) </th>
        </tr>
        <tr>
            <th> p1(alpha) </th>
            <td> 0.000178 </td>
            <td style="background-color:rgb(166,166,250);color:black"> -0.06e-3 <strong>(-0.644)</strong> </td>
            <td style="background-color:rgb(122,122,250);color:black"> -0.28e-3 <strong>(-0.985)</strong> </td>
        </tr>
        <tr>
            <th> p2(logE_p) </th>
            <td style="background-color:rgb(166,166,250);color:black"> -0.06e-3 <strong>(-0.644)</strong> </td>
            <td> 4.47e-05 </td>
            <td style="background-color:rgb(250,169,169);color:black"> 0.08e-3 <strong>(0.539)</strong> </td>
        </tr>
        <tr>
            <th> p3(logA) </th>
            <td style="background-color:rgb(122,122,250);color:black"> -0.28e-3 <strong>(-0.985)</strong> </td>
            <td style="background-color:rgb(250,169,169);color:black"> 0.08e-3 <strong>(0.539)</strong> </td>
            <td> 0.000457 </td>
        </tr>
    </table>

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Bootstrap Results</b></summary><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;"> Expression </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Truth </th><th style="text-align: center;"> Mean </th><th style="text-align: center;"> Median </th><th style="text-align: center;"> Best </th><th style="text-align: center;"> 1sigma Best </th><th style="text-align: center;">   1sigma CI    </th><th style="text-align: center;">     90% CI     </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">-0.988 </td><td style="text-align: center;">-0.988</td><td style="text-align: center;"> -0.988 </td><td style="text-align: center;">-0.988</td><td style="text-align: center;">   -0.988    </td><td style="text-align: center;">[-1.001, -0.976]</td><td style="text-align: center;">[-1.009, -0.968]</td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;"> 2.489 </td><td style="text-align: center;">2.489 </td><td style="text-align: center;"> 2.489  </td><td style="text-align: center;">2.489 </td><td style="text-align: center;">    2.489    </td><td style="text-align: center;"> [2.482, 2.495] </td><td style="text-align: center;"> [2.478, 2.500] </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;"> 1.235 </td><td style="text-align: center;">1.236 </td><td style="text-align: center;"> 1.235  </td><td style="text-align: center;">1.235 </td><td style="text-align: center;">    1.235    </td><td style="text-align: center;"> [1.216, 1.256] </td><td style="text-align: center;"> [1.202, 1.270] </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Statistics</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Data </th><th style="text-align: center;"> Model </th><th style="text-align: center;"> Statistic </th><th style="text-align: center;">   Value   </th><th style="text-align: center;"> Bins </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  ME  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  94.425   </td><td style="text-align: center;"> 119  </td></tr>
    <tr><td style="text-align: center;">  HE  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  85.338   </td><td style="text-align: center;"> 117  </td></tr>
    <tr><td style="text-align: center;">Total </td><td style="text-align: center;"> Total </td><td style="text-align: center;"> stat/dof  </td><td style="text-align: center;">179.763/233</td><td style="text-align: center;"> 236  </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Information Criteria</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;">  AIC  </th><th style="text-align: center;"> AICc  </th><th style="text-align: center;">  BIC  </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">185.763</td><td style="text-align: center;">185.867</td><td style="text-align: center;">196.155</td></tr>
    </tbody>
    </table></details></details>

3. Visualise the best fit, bootstrap corner, model spectrum, and energy flux.

.. code:: ipython3

    fig = Plot.infer(boot, style='CE')

.. raw:: html

    <iframe src="_static/ml_ctsspec.html" style="height: 720px;"></iframe>

.. code:: ipython3

    fig = Plot.infer(boot, style='NE')

.. raw:: html

    <iframe src="_static/ml_phtspec.html" style="height: 720px;"></iframe>

.. code:: ipython3

    fig = Plot.post_corner(boot, ploter='plotly')

.. raw:: html

    <iframe src="_static/ml_corner.html" style="height: 620px;"></iframe>

.. code:: ipython3

    earr = np.logspace(1, 3, 100)

    modelplot = Plot.model(ploter='plotly', style='vFv', post=True)
    modelplot.add_model(model, E=earr)
    fig = modelplot.get_fig()

.. raw:: html

    <iframe src="_static/ml_model.html" style="height: 620px;"></iframe>

.. code:: ipython3

    ergflux = model.best_ergflux(emin=10, emax=1000, negrid=1000)
    ergflux_sample = model.ergflux_sample(emin=10, emax=1000, negrid=1000)

    print(ergflux)
    print(ergflux_sample)

.. parsed-literal::

    8.305214069563114e-06
    {'mean': np.float64(8.301811742583247e-06), 'median': np.float64(8.30471023417411e-06), 'Isigma': array([8.23744789e-06, 8.36443698e-06]), 'IIsigma': array([8.17097313e-06, 8.41220104e-06]), 'IIIsigma': array([8.12775569e-06, 8.48027090e-06]), '90%': array([8.19242550e-06, 8.39962757e-06])}
