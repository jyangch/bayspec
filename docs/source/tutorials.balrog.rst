BALROG Joint Localization & Spectroscopy
========================================

Joint sky localization and gamma-ray spectral fitting with Fermi/GBM using
:class:`~bayspec.BalrogResponse` (source notebook: ``examples/balrog.ipynb``).
Passing the same ``Par`` instances for right ascension (``ra``) and declination
(``dec``) to every detector automatically links sky coordinates across all
seven detectors (six NaI and one BGO) while fitting the spectrum simultaneously.

.. note::

   This workflow requires optional Fermi/GBM response tooling
   (``gbm_drm_gen`` and ``heapy``) in addition to *BaySpec*.

.. code:: ipython3

    from gbm_drm_gen.drmgen_tte import DRMGenTTE
    from heapy.data.retrieve import gbmRetrieve
    from heapy.util.time import fermi_utc_to_met

    from bayspec import Background, BalrogResponse, BayesInfer, Data, DataUnit, Plot, Source
    from bayspec.model.local import *
    from bayspec.util.param import Par
    from bayspec.util.prior import unif

.. code:: ipython3

    savepath = './balrog'

1. Retrieve Fermi/GBM TTE and position history files for the burst.

.. code:: ipython3

    utc = '2013-03-05T11:39:12.37'
    fermi_met = fermi_utc_to_met(utc)
    gbm_rtv = gbmRetrieve.from_utc(utc=utc, t1=-200, t2=200)

    ref_time = (2 + 9) / 2

2. Bind shared ``ra`` and ``dec`` parameters across seven ``BalrogResponse`` units.

.. code:: ipython3

    ra = Par(115, unif(0, 360))
    dec = Par(52, unif(-90, 90))

    n6_src = Source.from_src('./data/balrog/n6.src')
    n6_bkg = Background.from_bkg('./data/balrog/n6.bkg')

    n6_balrog = DRMGenTTE(
        tte_file=gbm_rtv.rtv_res['tte']['n6'][0],
        time=ref_time,
        poshist=gbm_rtv.rtv_res['poshist'][0],
        T0=fermi_met,
        mat_type=2,
        occult=False,
    )
    n6_rsp = BalrogResponse(n6_balrog, ra=ra, dec=dec)

    n6 = DataUnit(
        src=n6_src,
        bkg=n6_bkg,
        rsp=n6_rsp,
        notc=[8, 900],
        stat='pgstat',
        rebn={'min_sigma': 2, 'max_bin': 10},
    )

    n7_src = Source.from_src('./data/balrog/n7.src')
    n7_bkg = Background.from_bkg('./data/balrog/n7.bkg')

    n7_balrog = DRMGenTTE(
        tte_file=gbm_rtv.rtv_res['tte']['n7'][0],
        time=ref_time,
        poshist=gbm_rtv.rtv_res['poshist'][0],
        T0=fermi_met,
        mat_type=2,
        occult=False,
    )
    n7_rsp = BalrogResponse(n7_balrog, ra=ra, dec=dec)

    n7 = DataUnit(
        src=n7_src,
        bkg=n7_bkg,
        rsp=n7_rsp,
        notc=[8, 900],
        stat='pgstat',
        rebn={'min_sigma': 2, 'max_bin': 10},
    )

    n8_src = Source.from_src('./data/balrog/n8.src')
    n8_bkg = Background.from_bkg('./data/balrog/n8.bkg')

    n8_balrog = DRMGenTTE(
        tte_file=gbm_rtv.rtv_res['tte']['n8'][0],
        time=ref_time,
        poshist=gbm_rtv.rtv_res['poshist'][0],
        T0=fermi_met,
        mat_type=2,
        occult=False,
    )
    n8_rsp = BalrogResponse(n8_balrog, ra=ra, dec=dec)

    n8 = DataUnit(
        src=n8_src,
        bkg=n8_bkg,
        rsp=n8_rsp,
        notc=[8, 900],
        stat='pgstat',
        rebn={'min_sigma': 2, 'max_bin': 10},
    )

    n9_src = Source.from_src('./data/balrog/n9.src')
    n9_bkg = Background.from_bkg('./data/balrog/n9.bkg')

    n9_balrog = DRMGenTTE(
        tte_file=gbm_rtv.rtv_res['tte']['n9'][0],
        time=ref_time,
        poshist=gbm_rtv.rtv_res['poshist'][0],
        T0=fermi_met,
        mat_type=2,
        occult=False,
    )
    n9_rsp = BalrogResponse(n9_balrog, ra=ra, dec=dec)

    n9 = DataUnit(
        src=n9_src,
        bkg=n9_bkg,
        rsp=n9_rsp,
        notc=[8, 900],
        stat='pgstat',
        rebn={'min_sigma': 2, 'max_bin': 10},
    )

    na_src = Source.from_src('./data/balrog/na.src')
    na_bkg = Background.from_bkg('./data/balrog/na.bkg')

    na_balrog = DRMGenTTE(
        tte_file=gbm_rtv.rtv_res['tte']['na'][0],
        time=ref_time,
        poshist=gbm_rtv.rtv_res['poshist'][0],
        T0=fermi_met,
        mat_type=2,
        occult=False,
    )
    na_rsp = BalrogResponse(na_balrog, ra=ra, dec=dec)

    na = DataUnit(
        src=na_src,
        bkg=na_bkg,
        rsp=na_rsp,
        notc=[8, 900],
        stat='pgstat',
        rebn={'min_sigma': 2, 'max_bin': 10},
    )

    nb_src = Source.from_src('./data/balrog/nb.src')
    nb_bkg = Background.from_bkg('./data/balrog/nb.bkg')

    nb_balrog = DRMGenTTE(
        tte_file=gbm_rtv.rtv_res['tte']['nb'][0],
        time=ref_time,
        poshist=gbm_rtv.rtv_res['poshist'][0],
        T0=fermi_met,
        mat_type=2,
        occult=False,
    )
    nb_rsp = BalrogResponse(nb_balrog, ra=ra, dec=dec)

    nb = DataUnit(
        src=nb_src,
        bkg=nb_bkg,
        rsp=nb_rsp,
        notc=[8, 900],
        stat='pgstat',
        rebn={'min_sigma': 2, 'max_bin': 10},
    )

    b1_src = Source.from_src('./data/balrog/b1.src')
    b1_bkg = Background.from_bkg('./data/balrog/b1.bkg')

    b1_balrog = DRMGenTTE(
        tte_file=gbm_rtv.rtv_res['tte']['b1'][0],
        time=ref_time,
        poshist=gbm_rtv.rtv_res['poshist'][0],
        T0=fermi_met,
        mat_type=2,
        occult=False,
    )
    b1_rsp = BalrogResponse(b1_balrog, ra=ra, dec=dec)

    b1 = DataUnit(
        src=b1_src,
        bkg=b1_bkg,
        rsp=b1_rsp,
        notc=[300, 38000],
        stat='pgstat',
        rebn={'min_sigma': 2, 'max_bin': 10},
    )

    data = Data([('n6', n6), ('n7', n7), ('n8', n8), ('n9', n9), ('na', na), ('nb', nb), ('b1', b1)])
    data.save(savepath)
    data

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Data</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Name </th><th style="text-align: center;">   Noticing   </th><th style="text-align: center;"> Statistic </th><th style="text-align: center;"> Grouping </th><th style="text-align: center;"> Time </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  n6  </td><td style="text-align: center;">  [[8, 900]]  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">   None   </td><td style="text-align: center;"> None </td></tr>
    <tr><td style="text-align: center;">  n7  </td><td style="text-align: center;">  [[8, 900]]  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">   None   </td><td style="text-align: center;"> None </td></tr>
    <tr><td style="text-align: center;">  n8  </td><td style="text-align: center;">  [[8, 900]]  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">   None   </td><td style="text-align: center;"> None </td></tr>
    <tr><td style="text-align: center;">  n9  </td><td style="text-align: center;">  [[8, 900]]  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">   None   </td><td style="text-align: center;"> None </td></tr>
    <tr><td style="text-align: center;">  na  </td><td style="text-align: center;">  [[8, 900]]  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">   None   </td><td style="text-align: center;"> None </td></tr>
    <tr><td style="text-align: center;">  nb  </td><td style="text-align: center;">  [[8, 900]]  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">   None   </td><td style="text-align: center;"> None </td></tr>
    <tr><td style="text-align: center;">  b1  </td><td style="text-align: center;">[[300, 38000]]</td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">   None   </td><td style="text-align: center;"> None </td></tr>
    </tbody>
    </table><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Data Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">    Prior    </th><th style="text-align: center;"> Frozen </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;">    n6     </td><td style="text-align: center;">    sf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;">    n6     </td><td style="text-align: center;">    bf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;">    n6     </td><td style="text-align: center;">    rf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  4   </td><td style="text-align: center;">    n6     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">  115  </td><td style="text-align: center;">unif(0, 360) </td><td style="text-align: center;"> False  </td></tr>
    <tr><td style="text-align: center;">  5   </td><td style="text-align: center;">    n6     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">  52   </td><td style="text-align: center;">unif(-90, 90)</td><td style="text-align: center;"> False  </td></tr>
    <tr><td style="text-align: center;">  6   </td><td style="text-align: center;">    n7     </td><td style="text-align: center;">    sf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  7   </td><td style="text-align: center;">    n7     </td><td style="text-align: center;">    bf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  8   </td><td style="text-align: center;">    n7     </td><td style="text-align: center;">    rf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  9   </td><td style="text-align: center;">    n7     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">  115  </td><td style="text-align: center;">unif(0, 360) </td><td style="text-align: center;"> False  </td></tr>
    <tr><td style="text-align: center;">  10  </td><td style="text-align: center;">    n7     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">  52   </td><td style="text-align: center;">unif(-90, 90)</td><td style="text-align: center;"> False  </td></tr>
    <tr><td style="text-align: center;">  11  </td><td style="text-align: center;">    n8     </td><td style="text-align: center;">    sf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  12  </td><td style="text-align: center;">    n8     </td><td style="text-align: center;">    bf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  13  </td><td style="text-align: center;">    n8     </td><td style="text-align: center;">    rf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  14  </td><td style="text-align: center;">    n8     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">  115  </td><td style="text-align: center;">unif(0, 360) </td><td style="text-align: center;"> False  </td></tr>
    <tr><td style="text-align: center;">  15  </td><td style="text-align: center;">    n8     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">  52   </td><td style="text-align: center;">unif(-90, 90)</td><td style="text-align: center;"> False  </td></tr>
    <tr><td style="text-align: center;">  16  </td><td style="text-align: center;">    n9     </td><td style="text-align: center;">    sf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  17  </td><td style="text-align: center;">    n9     </td><td style="text-align: center;">    bf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  18  </td><td style="text-align: center;">    n9     </td><td style="text-align: center;">    rf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  19  </td><td style="text-align: center;">    n9     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">  115  </td><td style="text-align: center;">unif(0, 360) </td><td style="text-align: center;"> False  </td></tr>
    <tr><td style="text-align: center;">  20  </td><td style="text-align: center;">    n9     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">  52   </td><td style="text-align: center;">unif(-90, 90)</td><td style="text-align: center;"> False  </td></tr>
    <tr><td style="text-align: center;">  21  </td><td style="text-align: center;">    na     </td><td style="text-align: center;">    sf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  22  </td><td style="text-align: center;">    na     </td><td style="text-align: center;">    bf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  23  </td><td style="text-align: center;">    na     </td><td style="text-align: center;">    rf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  24  </td><td style="text-align: center;">    na     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">  115  </td><td style="text-align: center;">unif(0, 360) </td><td style="text-align: center;"> False  </td></tr>
    <tr><td style="text-align: center;">  25  </td><td style="text-align: center;">    na     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">  52   </td><td style="text-align: center;">unif(-90, 90)</td><td style="text-align: center;"> False  </td></tr>
    <tr><td style="text-align: center;">  26  </td><td style="text-align: center;">    nb     </td><td style="text-align: center;">    sf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  27  </td><td style="text-align: center;">    nb     </td><td style="text-align: center;">    bf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  28  </td><td style="text-align: center;">    nb     </td><td style="text-align: center;">    rf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  29  </td><td style="text-align: center;">    nb     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">  115  </td><td style="text-align: center;">unif(0, 360) </td><td style="text-align: center;"> False  </td></tr>
    <tr><td style="text-align: center;">  30  </td><td style="text-align: center;">    nb     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">  52   </td><td style="text-align: center;">unif(-90, 90)</td><td style="text-align: center;"> False  </td></tr>
    <tr><td style="text-align: center;">  31  </td><td style="text-align: center;">    b1     </td><td style="text-align: center;">    sf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  32  </td><td style="text-align: center;">    b1     </td><td style="text-align: center;">    bf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  33  </td><td style="text-align: center;">    b1     </td><td style="text-align: center;">    rf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;">    None     </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  34  </td><td style="text-align: center;">    b1     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">  115  </td><td style="text-align: center;">unif(0, 360) </td><td style="text-align: center;"> False  </td></tr>
    <tr><td style="text-align: center;">  35  </td><td style="text-align: center;">    b1     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">  52   </td><td style="text-align: center;">unif(-90, 90)</td><td style="text-align: center;"> False  </td></tr>
    </tbody>
    </table></details></details>

3. Define the spectral model and run joint Bayesian inference.

.. code:: ipython3

    model = cpl()
    model.cfg[3].val = False
    model.save(savepath)
    model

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

    infer = BayesInfer([(data, model)])
    infer.save(savepath)
    infer

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Bayesian Inference</b></summary><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Configurations</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> cfg# </th><th style="text-align: center;"> Class </th><th style="text-align: center;"> Expression </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter  </th><th style="text-align: center;"> Value </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  redshift  </td><td style="text-align: center;"> 0.000 </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">pivot_energy</td><td style="text-align: center;"> 1.000 </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  vfv_peak  </td><td style="text-align: center;"> False </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;"> Expression </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Value </th><th style="text-align: center;">         Prior         </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">  -1   </td><td style="text-align: center;">      unif(-8, 4)      </td></tr>
    <tr><td style="text-align: center;">  2*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_c$  </td><td style="text-align: center;">   2   </td><td style="text-align: center;">      unif(0, 4)       </td></tr>
    <tr><td style="text-align: center;">  3*  </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">   0   </td><td style="text-align: center;">     unif(-10, 10)     </td></tr>
    <tr><td style="text-align: center;">  7*  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">    data    </td><td style="text-align: center;">    n6     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">  115  </td><td style="text-align: center;">     unif(0, 360)      </td></tr>
    <tr><td style="text-align: center;">  8*  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">    data    </td><td style="text-align: center;">    n6     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">  52   </td><td style="text-align: center;">     unif(-90, 90)     </td></tr>
    <tr><td style="text-align: center;">  12  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">    data    </td><td style="text-align: center;">    n7     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">  115  </td><td style="text-align: center;">=par#{7,17,22,27,32,37}</td></tr>
    <tr><td style="text-align: center;">  13  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">    data    </td><td style="text-align: center;">    n7     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">  52   </td><td style="text-align: center;">=par#{8,18,23,28,33,38}</td></tr>
    <tr><td style="text-align: center;">  17  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">    data    </td><td style="text-align: center;">    n8     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">  115  </td><td style="text-align: center;">=par#{7,12,22,27,32,37}</td></tr>
    <tr><td style="text-align: center;">  18  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">    data    </td><td style="text-align: center;">    n8     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">  52   </td><td style="text-align: center;">=par#{8,13,23,28,33,38}</td></tr>
    <tr><td style="text-align: center;">  22  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">    data    </td><td style="text-align: center;">    n9     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">  115  </td><td style="text-align: center;">=par#{7,12,17,27,32,37}</td></tr>
    <tr><td style="text-align: center;">  23  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">    data    </td><td style="text-align: center;">    n9     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">  52   </td><td style="text-align: center;">=par#{8,13,18,28,33,38}</td></tr>
    <tr><td style="text-align: center;">  27  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">    data    </td><td style="text-align: center;">    na     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">  115  </td><td style="text-align: center;">=par#{7,12,17,22,32,37}</td></tr>
    <tr><td style="text-align: center;">  28  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">    data    </td><td style="text-align: center;">    na     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">  52   </td><td style="text-align: center;">=par#{8,13,18,23,33,38}</td></tr>
    <tr><td style="text-align: center;">  32  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">    data    </td><td style="text-align: center;">    nb     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">  115  </td><td style="text-align: center;">=par#{7,12,17,22,27,37}</td></tr>
    <tr><td style="text-align: center;">  33  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">    data    </td><td style="text-align: center;">    nb     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">  52   </td><td style="text-align: center;">=par#{8,13,18,23,28,38}</td></tr>
    <tr><td style="text-align: center;">  37  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">    data    </td><td style="text-align: center;">    b1     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">  115  </td><td style="text-align: center;">=par#{7,12,17,22,27,32}</td></tr>
    <tr><td style="text-align: center;">  38  </td><td style="text-align: center;"> data  </td><td style="text-align: center;">    data    </td><td style="text-align: center;">    b1     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">  52   </td><td style="text-align: center;">=par#{8,13,18,23,28,33}</td></tr>
    </tbody>
    </table></details></details>

.. code:: ipython3

    post = infer.multinest(nlive=100, resume=True, savepath=savepath)
    post.save(savepath)
    post

.. parsed-literal::

    [multinest] resuming from ./balrog

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Posterior Results</b></summary><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;"> Expression </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Mean  </th><th style="text-align: center;"> Median </th><th style="text-align: center;"> Best  </th><th style="text-align: center;"> 1sigma Best </th><th style="text-align: center;">    1sigma CI     </th><th style="text-align: center;">      90% CI      </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">-0.512 </td><td style="text-align: center;"> -0.512 </td><td style="text-align: center;">-0.512 </td><td style="text-align: center;">   -0.512    </td><td style="text-align: center;"> [-0.528, -0.498] </td><td style="text-align: center;"> [-0.539, -0.488] </td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_c$  </td><td style="text-align: center;"> 2.626 </td><td style="text-align: center;"> 2.626  </td><td style="text-align: center;"> 2.625 </td><td style="text-align: center;">    2.625    </td><td style="text-align: center;">  [2.612, 2.640]  </td><td style="text-align: center;">  [2.604, 2.649]  </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">-0.239 </td><td style="text-align: center;"> -0.240 </td><td style="text-align: center;">-0.240 </td><td style="text-align: center;">   -0.240    </td><td style="text-align: center;"> [-0.265, -0.211] </td><td style="text-align: center;"> [-0.284, -0.194] </td></tr>
    <tr><td style="text-align: center;">  7   </td><td style="text-align: center;"> data  </td><td style="text-align: center;">    data    </td><td style="text-align: center;">    n6     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">115.035</td><td style="text-align: center;">115.039 </td><td style="text-align: center;">114.793</td><td style="text-align: center;">   114.793   </td><td style="text-align: center;">[114.480, 115.583]</td><td style="text-align: center;">[114.114, 115.962]</td></tr>
    <tr><td style="text-align: center;">  8   </td><td style="text-align: center;"> data  </td><td style="text-align: center;">    data    </td><td style="text-align: center;">    n6     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">52.264 </td><td style="text-align: center;"> 52.261 </td><td style="text-align: center;">52.342 </td><td style="text-align: center;">   52.342    </td><td style="text-align: center;"> [51.671, 52.852] </td><td style="text-align: center;"> [51.298, 53.197] </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Statistics</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Data </th><th style="text-align: center;"> Model </th><th style="text-align: center;"> Statistic </th><th style="text-align: center;">   Value    </th><th style="text-align: center;"> Bins </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  n6  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  157.028   </td><td style="text-align: center;"> 121  </td></tr>
    <tr><td style="text-align: center;">  n7  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  126.229   </td><td style="text-align: center;"> 119  </td></tr>
    <tr><td style="text-align: center;">  n8  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  159.991   </td><td style="text-align: center;"> 120  </td></tr>
    <tr><td style="text-align: center;">  n9  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  143.448   </td><td style="text-align: center;"> 119  </td></tr>
    <tr><td style="text-align: center;">  na  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  138.869   </td><td style="text-align: center;"> 119  </td></tr>
    <tr><td style="text-align: center;">  nb  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  166.652   </td><td style="text-align: center;"> 119  </td></tr>
    <tr><td style="text-align: center;">  b1  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  150.927   </td><td style="text-align: center;"> 117  </td></tr>
    <tr><td style="text-align: center;">Total </td><td style="text-align: center;"> Total </td><td style="text-align: center;"> stat/dof  </td><td style="text-align: center;">1043.145/829</td><td style="text-align: center;"> 834  </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Information Criteria</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;">  AIC   </th><th style="text-align: center;">  AICc  </th><th style="text-align: center;">  BIC   </th><th style="text-align: center;">      WAIC       </th><th style="text-align: center;">      lnZ       </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">1053.145</td><td style="text-align: center;">1053.218</td><td style="text-align: center;">1076.777</td><td style="text-align: center;">1054.843 ± 52.141</td><td style="text-align: center;">-551.134 ± 0.031</td></tr>
    </tbody>
    </table></details></details>

4. Inspect count spectra, deconvolved spectra, and the 5D corner plot.

.. code:: ipython3

    fig = Plot.infer(post, style='CE')
    fig.save(f'{savepath}/ctsspec')

.. raw:: html

    <iframe src="_static/balrog_ctsspec.html" style="height: 720px;"></iframe>

.. code:: ipython3

    fig = Plot.infer(post, style='NE')
    fig.save(f'{savepath}/phtspec')

.. raw:: html

    <iframe src="_static/balrog_phtspec.html" style="height: 720px;"></iframe>

.. code:: ipython3

    fig = Plot.post_corner(post)
    fig.save(f'{savepath}/corner')

.. raw:: html

    <iframe src="_static/balrog_corner.html" style="height: 760px;"></iframe>
