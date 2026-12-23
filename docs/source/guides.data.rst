Data & Spectral Units
=====================

Configuring individual :class:`~bayspec.DataUnit` objects and grouping them into
a :class:`~bayspec.Data` container (source notebook: ``examples/data.ipynb``).
This guide covers single-spectrum PHA I files, PHA II row slicing (``:ii``),
separate ``rmf`` + ``arf`` vs. combined ``rsp`` responses, multi-interval
noticing (``notc``), grouping (``grpg``), fit statistics (``pgstat`` and
``cstat``), and interactive data plotting.

.. code:: ipython3

    from bayspec import Data, DataUnit, Plot

1. Single-detector PHA I unit (``rsp`` + ``pgstat``)
----------------------------------------------------

.. code:: ipython3

    me = DataUnit(
        src='./data/quickstart/me.src',
        bkg='./data/quickstart/me.bkg',
        rsp='./data/quickstart/me.rsp',
        notc=[8, 900],
        stat='pgstat',
        grpg={'min_sigma': 3, 'max_bin': 10},
    )
    me

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>DataUnit</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Property </th><th style="text-align: center;">              me               </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">   src    </td><td style="text-align: center;">            me.src             </td></tr>
    <tr><td style="text-align: center;">   bkg    </td><td style="text-align: center;">            me.bkg             </td></tr>
    <tr><td style="text-align: center;">   rmf    </td><td style="text-align: center;">             None              </td></tr>
    <tr><td style="text-align: center;">   arf    </td><td style="text-align: center;">             None              </td></tr>
    <tr><td style="text-align: center;">   rsp    </td><td style="text-align: center;">            me.rsp             </td></tr>
    <tr><td style="text-align: center;">   notc   </td><td style="text-align: center;">          [[8, 900]]           </td></tr>
    <tr><td style="text-align: center;">   stat   </td><td style="text-align: center;">            pgstat             </td></tr>
    <tr><td style="text-align: center;">   grpg   </td><td style="text-align: center;">{&#x27;min_sigma&#x27;: 3, &#x27;max_bin&#x27;: 10}</td></tr>
    <tr><td style="text-align: center;">   time   </td><td style="text-align: center;">             None              </td></tr>
    <tr><td style="text-align: center;">  weight  </td><td style="text-align: center;">               1               </td></tr>
    <tr><td style="text-align: center;">  negrid  </td><td style="text-align: center;">               5               </td></tr>
    <tr><td style="text-align: center;">  ntgrid  </td><td style="text-align: center;">               5               </td></tr>
    </tbody>
    </table></details>

.. code:: ipython3

    fig = Plot.dataunit(me, style='CC')

.. raw:: html

    <iframe src="_static/data_me_cc.html" style="height: 620px;"></iframe>

.. code:: ipython3

    fig = Plot.dataunit(me, style='CE')

.. raw:: html

    <iframe src="_static/data_me_ce.html" style="height: 620px;"></iframe>

2. PHA II slicing and multi-interval noticing
---------------------------------------------

.. code:: ipython3

    me2 = DataUnit(
        src='./data/phaii/me.src2:4',
        bkg='./data/phaii/me.bkg2:4',
        rsp='./data/phaii/me.rsp2',
        notc=[[15, 35], [42, 100]],
        stat='pgstat',
        grpg={'min_sigma': 3, 'max_bin': 10},
    )
    me2

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>DataUnit</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Property </th><th style="text-align: center;">              me2              </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">   src    </td><td style="text-align: center;">           me.src2:4           </td></tr>
    <tr><td style="text-align: center;">   bkg    </td><td style="text-align: center;">           me.bkg2:4           </td></tr>
    <tr><td style="text-align: center;">   rmf    </td><td style="text-align: center;">             None              </td></tr>
    <tr><td style="text-align: center;">   arf    </td><td style="text-align: center;">             None              </td></tr>
    <tr><td style="text-align: center;">   rsp    </td><td style="text-align: center;">            me.rsp2            </td></tr>
    <tr><td style="text-align: center;">   notc   </td><td style="text-align: center;">     [[15, 35], [42, 100]]     </td></tr>
    <tr><td style="text-align: center;">   stat   </td><td style="text-align: center;">            pgstat             </td></tr>
    <tr><td style="text-align: center;">   grpg   </td><td style="text-align: center;">{&#x27;min_sigma&#x27;: 3, &#x27;max_bin&#x27;: 10}</td></tr>
    <tr><td style="text-align: center;">   time   </td><td style="text-align: center;">             None              </td></tr>
    <tr><td style="text-align: center;">  weight  </td><td style="text-align: center;">               1               </td></tr>
    <tr><td style="text-align: center;">  negrid  </td><td style="text-align: center;">               5               </td></tr>
    <tr><td style="text-align: center;">  ntgrid  </td><td style="text-align: center;">               5               </td></tr>
    </tbody>
    </table></details>

3. High-energy (``rsp``) and soft X-ray (``rmf`` + ``arf``, ``cstat``) units
----------------------------------------------------------------------------

.. code:: ipython3

    he = DataUnit(
        src='./data/quickstart/he.src',
        bkg='./data/quickstart/he.bkg',
        rsp='./data/quickstart/he.rsp',
        notc=[300, 38000],
        stat='pgstat',
        grpg={'min_sigma': 3, 'max_bin': 10},
    )
    he

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>DataUnit</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Property </th><th style="text-align: center;">              he               </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">   src    </td><td style="text-align: center;">            he.src             </td></tr>
    <tr><td style="text-align: center;">   bkg    </td><td style="text-align: center;">            he.bkg             </td></tr>
    <tr><td style="text-align: center;">   rmf    </td><td style="text-align: center;">             None              </td></tr>
    <tr><td style="text-align: center;">   arf    </td><td style="text-align: center;">             None              </td></tr>
    <tr><td style="text-align: center;">   rsp    </td><td style="text-align: center;">            he.rsp             </td></tr>
    <tr><td style="text-align: center;">   notc   </td><td style="text-align: center;">        [[300, 38000]]         </td></tr>
    <tr><td style="text-align: center;">   stat   </td><td style="text-align: center;">            pgstat             </td></tr>
    <tr><td style="text-align: center;">   grpg   </td><td style="text-align: center;">{&#x27;min_sigma&#x27;: 3, &#x27;max_bin&#x27;: 10}</td></tr>
    <tr><td style="text-align: center;">   time   </td><td style="text-align: center;">             None              </td></tr>
    <tr><td style="text-align: center;">  weight  </td><td style="text-align: center;">               1               </td></tr>
    <tr><td style="text-align: center;">  negrid  </td><td style="text-align: center;">               5               </td></tr>
    <tr><td style="text-align: center;">  ntgrid  </td><td style="text-align: center;">               5               </td></tr>
    </tbody>
    </table></details>

.. code:: ipython3

    le = DataUnit(
        src='./data/advanced/le.src',
        bkg='./data/advanced/le.bkg',
        rmf='./data/advanced/le.rmf',
        arf='./data/advanced/le.arf',
        notc=[0.5, 4],
        stat='cstat',
        grpg={'min_evt': 10},
    )
    le

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>DataUnit</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Property </th><th style="text-align: center;">      le       </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">   src    </td><td style="text-align: center;">    le.src     </td></tr>
    <tr><td style="text-align: center;">   bkg    </td><td style="text-align: center;">    le.bkg     </td></tr>
    <tr><td style="text-align: center;">   rmf    </td><td style="text-align: center;">    le.rmf     </td></tr>
    <tr><td style="text-align: center;">   arf    </td><td style="text-align: center;">    le.arf     </td></tr>
    <tr><td style="text-align: center;">   rsp    </td><td style="text-align: center;">     None      </td></tr>
    <tr><td style="text-align: center;">   notc   </td><td style="text-align: center;">  [[0.5, 4]]   </td></tr>
    <tr><td style="text-align: center;">   stat   </td><td style="text-align: center;">     cstat     </td></tr>
    <tr><td style="text-align: center;">   grpg   </td><td style="text-align: center;">{&#x27;min_evt&#x27;: 10}</td></tr>
    <tr><td style="text-align: center;">   time   </td><td style="text-align: center;">     None      </td></tr>
    <tr><td style="text-align: center;">  weight  </td><td style="text-align: center;">       1       </td></tr>
    <tr><td style="text-align: center;">  negrid  </td><td style="text-align: center;">       5       </td></tr>
    <tr><td style="text-align: center;">  ntgrid  </td><td style="text-align: center;">       5       </td></tr>
    </tbody>
    </table></details>

4. Combining and editing units in a ``Data`` container
------------------------------------------------------

.. code:: ipython3

    data = Data([('LE', le), ('ME', me)])
    data

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Data</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Name </th><th style="text-align: center;"> Noticing </th><th style="text-align: center;"> Statistic </th><th style="text-align: center;">           Grouping            </th><th style="text-align: center;"> Time </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  LE  </td><td style="text-align: center;">[[0.5, 4]]</td><td style="text-align: center;">   cstat   </td><td style="text-align: center;">        {&#x27;min_evt&#x27;: 10}        </td><td style="text-align: center;"> None </td></tr>
    <tr><td style="text-align: center;">  ME  </td><td style="text-align: center;">[[8, 900]]</td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">{&#x27;min_sigma&#x27;: 3, &#x27;max_bin&#x27;: 10}</td><td style="text-align: center;"> None </td></tr>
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

.. code:: ipython3

    del data['ME']
    'ME' in data

.. parsed-literal::

    False

.. code:: ipython3

    data['ME'] = me
    data['HE'] = he
    data

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Data</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Name </th><th style="text-align: center;">   Noticing   </th><th style="text-align: center;"> Statistic </th><th style="text-align: center;">           Grouping            </th><th style="text-align: center;"> Time </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  LE  </td><td style="text-align: center;">  [[0.5, 4]]  </td><td style="text-align: center;">   cstat   </td><td style="text-align: center;">        {&#x27;min_evt&#x27;: 10}        </td><td style="text-align: center;"> None </td></tr>
    <tr><td style="text-align: center;">  ME  </td><td style="text-align: center;">  [[8, 900]]  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">{&#x27;min_sigma&#x27;: 3, &#x27;max_bin&#x27;: 10}</td><td style="text-align: center;"> None </td></tr>
    <tr><td style="text-align: center;">  HE  </td><td style="text-align: center;">[[300, 38000]]</td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">{&#x27;min_sigma&#x27;: 3, &#x27;max_bin&#x27;: 10}</td><td style="text-align: center;"> None </td></tr>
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
    <tr><td style="text-align: center;">  11  </td><td style="text-align: center;">    HE     </td><td style="text-align: center;">    sf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  12  </td><td style="text-align: center;">    HE     </td><td style="text-align: center;">    bf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  13  </td><td style="text-align: center;">    HE     </td><td style="text-align: center;">    rf     </td><td style="text-align: center;">   1   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  14  </td><td style="text-align: center;">    HE     </td><td style="text-align: center;">    ra     </td><td style="text-align: center;">   0   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    <tr><td style="text-align: center;">  15  </td><td style="text-align: center;">    HE     </td><td style="text-align: center;">    dec    </td><td style="text-align: center;">   0   </td><td style="text-align: center;"> None  </td><td style="text-align: center;">  True  </td></tr>
    </tbody>
    </table></details></details>

.. code:: ipython3

    fig = Plot.data(data, style='CC')

.. raw:: html

    <iframe src="_static/data_all_cc.html" style="height: 620px;"></iframe>

.. code:: ipython3

    fig = Plot.data(data, style='CE')

.. raw:: html

    <iframe src="_static/data_all_ce.html" style="height: 620px;"></iframe>
