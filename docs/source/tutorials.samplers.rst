Samplers & Offline Reloading
============================

*BaySpec* 0.5+ provides a unified interface across five Bayesian samplers,
optional in-memory execution (``savepath=None``), offline posterior reloading
(:meth:`~bayspec.Posterior.load`), single-machine multiprocessing (``n_workers``),
and native MPI parallelism (see :doc:`tutorials.parallel`). ``ultranest``,
``dynesty``, and ``nautilus`` accept ``savepath=None`` to run purely in memory
without writing checkpoint or output files to disk.

.. list-table:: Sampler comparison
   :header-rows: 1
   :widths: 12 20 12 16 40

   * - Sampler
     - Family
     - Evidence (``lnZ``)
     - Parallelism
     - Best for
   * - ``ultranest``
     - Reactive nested sampling
     - Yes
     - ``n_workers`` or MPI
     - Pure-Python default for fast low-D empirical models; multimodal posteriors; conservative ``lnZ`` error
   * - ``dynesty``
     - Static / dynamic nested sampling
     - Yes
     - ``n_workers``
     - Pure-Python nested sampling; balancing posterior vs. evidence precision (``dynamic=True``)
   * - ``nautilus``
     - Neural importance nested sampling
     - Yes
     - ``n_workers``
     - Moderate-to-high dimensions (``>= 5D``; requires ``>= 2`` free params), curved/degenerate posteriors, expensive physical models (``>= 10 ms``/eval)
   * - ``multinest``
     - Ellipsoidal nested sampling (Fortran)
     - Yes
     - Native MPI
     - Fast-to-medium low/mid-D batch fits under ``mpirun``
   * - ``emcee``
     - Affine-invariant ensemble MCMC
     - No
     - ``n_workers``
     - Fast local posterior exploration & walker diagnostics when ``lnZ`` is not needed

This walkthrough (source notebook: ``examples/samplers.ipynb``) runs all five
samplers with their default settings on the same synthetic ``ME + HE`` dataset
(``cpl`` truth: :math:`\alpha = -1.0`, :math:`\log E_p = 2.50`,
:math:`\log A = 1.25`) using a shared ``seed = 2026`` (set ``seed = None`` for
unseeded runs).

.. code:: ipython3

    import shutil
    import tempfile
    import time

    import numpy as np

    from bayspec import BayesInfer, Data, DataUnit, MaxLikeFit, Posterior
    from bayspec.model.local import cpl
    from bayspec.util.info import Info

1. Load data and set up inference
---------------------------------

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
    model = cpl()

    infer = BayesInfer([(data, model)])
    infer

.. raw:: html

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

    results = {}
    seed = 2026
    tmp_root = tempfile.mkdtemp(prefix='bayspec_samplers_')

2. UltraNest (in-memory with ``savepath=None``)
-----------------------------------------------

Default: ``nlive=400``, ``dlogz=0.5``. Pure-Python reactive nested sampling with conservative bootstrap evidence uncertainties. For curved ``>= 5D`` problems, pass ``step_sampler='slice'``.

.. code:: ipython3

    t0 = time.perf_counter()
    post_ultranest = infer.ultranest(savepath=None, random_seed=seed)
    results['ultranest'] = (post_ultranest, time.perf_counter() - t0)
    post_ultranest

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Posterior Results</b></summary><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;"> Expression </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Mean </th><th style="text-align: center;"> Median </th><th style="text-align: center;"> Best </th><th style="text-align: center;"> 1sigma Best </th><th style="text-align: center;">   1sigma CI    </th><th style="text-align: center;">     90% CI     </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">-0.988</td><td style="text-align: center;"> -0.988 </td><td style="text-align: center;">-0.988</td><td style="text-align: center;">   -0.988    </td><td style="text-align: center;">[-1.001, -0.974]</td><td style="text-align: center;">[-1.010, -0.964]</td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">2.489 </td><td style="text-align: center;"> 2.489  </td><td style="text-align: center;">2.488 </td><td style="text-align: center;">    2.488    </td><td style="text-align: center;"> [2.482, 2.496] </td><td style="text-align: center;"> [2.478, 2.500] </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">1.235 </td><td style="text-align: center;"> 1.234  </td><td style="text-align: center;">1.235 </td><td style="text-align: center;">    1.235    </td><td style="text-align: center;"> [1.213, 1.257] </td><td style="text-align: center;"> [1.197, 1.271] </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Statistics</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Data </th><th style="text-align: center;"> Model </th><th style="text-align: center;"> Statistic </th><th style="text-align: center;">   Value   </th><th style="text-align: center;"> Bins </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  ME  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  94.441   </td><td style="text-align: center;"> 119  </td></tr>
    <tr><td style="text-align: center;">  HE  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  85.327   </td><td style="text-align: center;"> 117  </td></tr>
    <tr><td style="text-align: center;">Total </td><td style="text-align: center;"> Total </td><td style="text-align: center;"> stat/dof  </td><td style="text-align: center;">179.768/233</td><td style="text-align: center;"> 236  </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Information Criteria</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;">  AIC  </th><th style="text-align: center;"> AICc  </th><th style="text-align: center;">  BIC  </th><th style="text-align: center;">      WAIC      </th><th style="text-align: center;">      lnZ       </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">185.768</td><td style="text-align: center;">185.872</td><td style="text-align: center;">196.160</td><td style="text-align: center;">185.091 ± 17.941</td><td style="text-align: center;">-108.538 ± 0.229</td></tr>
    </tbody>
    </table></details></details>

3. dynesty (in-memory with ``savepath=None``)
---------------------------------------------

Default: ``nlive=500``, ``dynamic=False``, ``dlogz=0.5``. Pure-Python static (``dynamic=False``) or dynamic (``dynamic=True``) nested sampling. On curved higher-dimensional posteriors, switch ``sample='rslice'`` or ``'rwalk'``.

.. code:: ipython3

    t0 = time.perf_counter()
    post_dynesty = infer.dynesty(savepath=None, random_seed=seed)
    results['dynesty'] = (post_dynesty, time.perf_counter() - t0)
    post_dynesty

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Posterior Results</b></summary><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;"> Expression </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Mean </th><th style="text-align: center;"> Median </th><th style="text-align: center;"> Best </th><th style="text-align: center;"> 1sigma Best </th><th style="text-align: center;">   1sigma CI    </th><th style="text-align: center;">     90% CI     </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">-0.988</td><td style="text-align: center;"> -0.988 </td><td style="text-align: center;">-0.987</td><td style="text-align: center;">   -0.987    </td><td style="text-align: center;">[-1.002, -0.975]</td><td style="text-align: center;">[-1.012, -0.968]</td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">2.489 </td><td style="text-align: center;"> 2.489  </td><td style="text-align: center;">2.489 </td><td style="text-align: center;">    2.489    </td><td style="text-align: center;"> [2.482, 2.496] </td><td style="text-align: center;"> [2.478, 2.500] </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">1.236 </td><td style="text-align: center;"> 1.235  </td><td style="text-align: center;">1.234 </td><td style="text-align: center;">    1.234    </td><td style="text-align: center;"> [1.214, 1.257] </td><td style="text-align: center;"> [1.203, 1.272] </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Statistics</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Data </th><th style="text-align: center;"> Model </th><th style="text-align: center;"> Statistic </th><th style="text-align: center;">   Value   </th><th style="text-align: center;"> Bins </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  ME  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  94.364   </td><td style="text-align: center;"> 119  </td></tr>
    <tr><td style="text-align: center;">  HE  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  85.414   </td><td style="text-align: center;"> 117  </td></tr>
    <tr><td style="text-align: center;">Total </td><td style="text-align: center;"> Total </td><td style="text-align: center;"> stat/dof  </td><td style="text-align: center;">179.779/233</td><td style="text-align: center;"> 236  </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Information Criteria</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;">  AIC  </th><th style="text-align: center;"> AICc  </th><th style="text-align: center;">  BIC  </th><th style="text-align: center;">      WAIC      </th><th style="text-align: center;">      lnZ       </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">185.779</td><td style="text-align: center;">185.882</td><td style="text-align: center;">196.170</td><td style="text-align: center;">184.918 ± 17.912</td><td style="text-align: center;">-108.603 ± 0.338</td></tr>
    </tbody>
    </table></details></details>

4. Nautilus (in-memory with ``savepath=None``, multiprocessing via ``n_workers``)
---------------------------------------------------------------------------------

Default: ``nlive=1000``, ``neff=3000``. ``nautilus`` uses neural networks to learn complex high-dimensional likelihood bounds and evaluates batches in parallel across ``n_workers`` processes.

- Keep ``n_workers=1`` on ultra-fast empirical models (``< 1 ms``/eval) where process-pool IPC dominates; use physical core count (``n_workers=4..16``) on expensive physical models (e.g. synchrotron models at ``>= 10 ms``/eval).
- Here we pass ``n_workers=4`` and ``savepath=None`` to demonstrate multiprocessing inside a notebook; pass a directory ``savepath`` (with ``h5py`` installed) to write ``1-nautilus.hdf5`` checkpoints for resuming.

.. code:: ipython3

    t0 = time.perf_counter()
    post_nautilus = infer.nautilus(n_workers=4, savepath=None, random_seed=seed)
    results['nautilus'] = (post_nautilus, time.perf_counter() - t0)
    post_nautilus

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Posterior Results</b></summary><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;"> Expression </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Mean </th><th style="text-align: center;"> Median </th><th style="text-align: center;"> Best </th><th style="text-align: center;"> 1sigma Best </th><th style="text-align: center;">   1sigma CI    </th><th style="text-align: center;">     90% CI     </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">-0.989</td><td style="text-align: center;"> -0.988 </td><td style="text-align: center;">-0.988</td><td style="text-align: center;">   -0.988    </td><td style="text-align: center;">[-1.002, -0.975]</td><td style="text-align: center;">[-1.011, -0.967]</td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">2.489 </td><td style="text-align: center;"> 2.489  </td><td style="text-align: center;">2.488 </td><td style="text-align: center;">    2.488    </td><td style="text-align: center;"> [2.483, 2.496] </td><td style="text-align: center;"> [2.478, 2.500] </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">1.236 </td><td style="text-align: center;"> 1.236  </td><td style="text-align: center;">1.236 </td><td style="text-align: center;">    1.236    </td><td style="text-align: center;"> [1.215, 1.258] </td><td style="text-align: center;"> [1.202, 1.272] </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Statistics</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Data </th><th style="text-align: center;"> Model </th><th style="text-align: center;"> Statistic </th><th style="text-align: center;">   Value   </th><th style="text-align: center;"> Bins </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  ME  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  94.463   </td><td style="text-align: center;"> 119  </td></tr>
    <tr><td style="text-align: center;">  HE  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  85.308   </td><td style="text-align: center;"> 117  </td></tr>
    <tr><td style="text-align: center;">Total </td><td style="text-align: center;"> Total </td><td style="text-align: center;"> stat/dof  </td><td style="text-align: center;">179.771/233</td><td style="text-align: center;"> 236  </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Information Criteria</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;">  AIC  </th><th style="text-align: center;"> AICc  </th><th style="text-align: center;">  BIC  </th><th style="text-align: center;">      WAIC      </th><th style="text-align: center;">      lnZ       </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">185.771</td><td style="text-align: center;">185.874</td><td style="text-align: center;">196.162</td><td style="text-align: center;">185.049 ± 17.936</td><td style="text-align: center;">-108.418 ± 0.018</td></tr>
    </tbody>
    </table></details></details>

5. MultiNest
------------

Default: ``nlive=500``. Requires a directory ``savepath``. For multi-core execution of MultiNest, launch a script via MPI (``OMP_NUM_THREADS=1 mpirun -np 4 python parallel.py multinest``).

.. code:: ipython3

    multinest_dir = f'{tmp_root}/multinest'
    t0 = time.perf_counter()
    post_multinest = infer.multinest(
        resume=False,
        savepath=multinest_dir,
        random_seed=seed,
    )
    results['multinest'] = (post_multinest, time.perf_counter() - t0)
    post_multinest

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Posterior Results</b></summary><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;"> Expression </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Mean </th><th style="text-align: center;"> Median </th><th style="text-align: center;"> Best </th><th style="text-align: center;"> 1sigma Best </th><th style="text-align: center;">   1sigma CI    </th><th style="text-align: center;">     90% CI     </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">-0.988</td><td style="text-align: center;"> -0.988 </td><td style="text-align: center;">-0.988</td><td style="text-align: center;">   -0.988    </td><td style="text-align: center;">[-1.001, -0.974]</td><td style="text-align: center;">[-1.010, -0.967]</td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">2.489 </td><td style="text-align: center;"> 2.489  </td><td style="text-align: center;">2.489 </td><td style="text-align: center;">    2.489    </td><td style="text-align: center;"> [2.482, 2.496] </td><td style="text-align: center;"> [2.478, 2.500] </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">1.236 </td><td style="text-align: center;"> 1.236  </td><td style="text-align: center;">1.235 </td><td style="text-align: center;">    1.235    </td><td style="text-align: center;"> [1.213, 1.257] </td><td style="text-align: center;"> [1.200, 1.272] </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Statistics</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Data </th><th style="text-align: center;"> Model </th><th style="text-align: center;"> Statistic </th><th style="text-align: center;">   Value   </th><th style="text-align: center;"> Bins </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  ME  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  94.412   </td><td style="text-align: center;"> 119  </td></tr>
    <tr><td style="text-align: center;">  HE  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  85.355   </td><td style="text-align: center;"> 117  </td></tr>
    <tr><td style="text-align: center;">Total </td><td style="text-align: center;"> Total </td><td style="text-align: center;"> stat/dof  </td><td style="text-align: center;">179.767/233</td><td style="text-align: center;"> 236  </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Information Criteria</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;">  AIC  </th><th style="text-align: center;"> AICc  </th><th style="text-align: center;">  BIC  </th><th style="text-align: center;">      WAIC      </th><th style="text-align: center;">      lnZ       </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">185.767</td><td style="text-align: center;">185.870</td><td style="text-align: center;">196.158</td><td style="text-align: center;">184.901 ± 17.912</td><td style="text-align: center;">-108.442 ± 0.016</td></tr>
    </tbody>
    </table></details></details>

6. emcee (initialized from ``MaxLikeFit``)
------------------------------------------

Default: ``nstep=3000``, ``discard=500``. ``emcee`` works best when initialized near the posterior mode (for example via ``MaxLikeFit.iminuit()``). It retains the full walker chain for trace inspection via ``Plot.emcee_walker``.

.. code:: ipython3

    emcee_dir = f'{tmp_root}/emcee'

    ml = MaxLikeFit([(data, cpl())])
    boot = ml.iminuit()
    infer.at_par(boot.par_truth)

    t0 = time.perf_counter()
    post_emcee = infer.emcee(
        resume=False,
        savepath=emcee_dir,
        random_seed=seed,
    )
    results['emcee'] = (post_emcee, time.perf_counter() - t0)
    post_emcee

.. raw:: html

    <details open><summary style="margin-bottom: 10px;"><b>Posterior Results</b></summary><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Parameters</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> par# </th><th style="text-align: center;"> Class </th><th style="text-align: center;"> Expression </th><th style="text-align: center;"> Component </th><th style="text-align: center;"> Parameter </th><th style="text-align: center;"> Mean </th><th style="text-align: center;"> Median </th><th style="text-align: center;"> Best </th><th style="text-align: center;"> 1sigma Best </th><th style="text-align: center;">   1sigma CI    </th><th style="text-align: center;">     90% CI     </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  1   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> $\alpha$  </td><td style="text-align: center;">-0.988</td><td style="text-align: center;"> -0.988 </td><td style="text-align: center;">-0.989</td><td style="text-align: center;">   -0.989    </td><td style="text-align: center;">[-1.001, -0.974]</td><td style="text-align: center;">[-1.010, -0.966]</td></tr>
    <tr><td style="text-align: center;">  2   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;"> log$E_p$  </td><td style="text-align: center;">2.489 </td><td style="text-align: center;"> 2.489  </td><td style="text-align: center;">2.489 </td><td style="text-align: center;">    2.489    </td><td style="text-align: center;"> [2.482, 2.496] </td><td style="text-align: center;"> [2.478, 2.500] </td></tr>
    <tr><td style="text-align: center;">  3   </td><td style="text-align: center;"> model </td><td style="text-align: center;">    cpl     </td><td style="text-align: center;">    cpl    </td><td style="text-align: center;">  log$A$   </td><td style="text-align: center;">1.234 </td><td style="text-align: center;"> 1.234  </td><td style="text-align: center;">1.237 </td><td style="text-align: center;">    1.237    </td><td style="text-align: center;"> [1.213, 1.256] </td><td style="text-align: center;"> [1.199, 1.270] </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Statistics</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Data </th><th style="text-align: center;"> Model </th><th style="text-align: center;"> Statistic </th><th style="text-align: center;">   Value   </th><th style="text-align: center;"> Bins </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">  ME  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  94.441   </td><td style="text-align: center;"> 119  </td></tr>
    <tr><td style="text-align: center;">  HE  </td><td style="text-align: center;">  cpl  </td><td style="text-align: center;">  pgstat   </td><td style="text-align: center;">  85.326   </td><td style="text-align: center;"> 117  </td></tr>
    <tr><td style="text-align: center;">Total </td><td style="text-align: center;"> Total </td><td style="text-align: center;"> stat/dof  </td><td style="text-align: center;">179.767/233</td><td style="text-align: center;"> 236  </td></tr>
    </tbody>
    </table></details><details open style="margin-top: 10px;"><summary style="margin-bottom: 10px;"><b>Information Criteria</b></summary><table class="my-table">
    <thead>
    <tr><th style="text-align: center;">  AIC  </th><th style="text-align: center;"> AICc  </th><th style="text-align: center;">  BIC  </th><th style="text-align: center;">      WAIC      </th><th style="text-align: center;"> lnZ </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">185.767</td><td style="text-align: center;">185.870</td><td style="text-align: center;">196.158</td><td style="text-align: center;">185.029 ± 17.913</td><td style="text-align: center;">None </td></tr>
    </tbody>
    </table></details></details>

7. Offline reloading with ``Posterior.load``
--------------------------------------------

Any completed run written to ``savepath`` can be reconstructed into an identical :class:`~bayspec.Posterior` without invoking the sampler again.

.. code:: ipython3

    infer_reload = BayesInfer([(data, cpl())])
    post_reloaded = Posterior.load(infer_reload, multinest_dir, sampler='multinest')

    assert np.allclose(post_reloaded.par_median, post_multinest.par_median)
    assert np.isclose(post_reloaded.lnZ, post_multinest.lnZ)
    print('Reloaded medians match:', np.round(post_reloaded.par_median, 4))
    print(f'Reloaded lnZ: {post_reloaded.lnZ:.3f} +/- {post_reloaded.lnZ_err:.3f}')

.. parsed-literal::

    Reloaded medians match: [-0.9885  2.4891  1.2359]
    Reloaded lnZ: -108.442 +/- 0.016

8. Side-by-side comparison across all five samplers
---------------------------------------------------

.. code:: ipython3

    rows = []
    for name, (post, elapsed) in results.items():
        med = post.par_median
        err = post.par_error(med)
        lnz = f'{post.lnZ:.2f} +/- {post.lnZ_err:.3f}' if post.lnZ is not None else 'N/A'
        rows.append(
            {
                'Sampler': name,
                'alpha': f'{med[0]:.3f} (-{err[0][0]:.3f}/+{err[0][1]:.3f})',
                'logEp': f'{med[1]:.3f} (-{err[1][0]:.3f}/+{err[1][1]:.3f})',
                'logA': f'{med[2]:.3f} (-{err[2][0]:.3f}/+{err[2][1]:.3f})',
                'lnZ': lnz,
                'Samples': len(post.param_sample),
                'Time (s)': f'{elapsed:.1f}',
            }
        )

    shutil.rmtree(tmp_root, ignore_errors=True)
    Info.from_list_dict(rows)

.. raw:: html

    <table class="my-table">
    <thead>
    <tr><th style="text-align: center;"> Sampler </th><th style="text-align: center;">        alpha         </th><th style="text-align: center;">        logEp        </th><th style="text-align: center;">        logA         </th><th style="text-align: center;">       lnZ       </th><th style="text-align: center;"> Samples </th><th style="text-align: center;"> Time (s) </th></tr>
    </thead>
    <tbody>
    <tr><td style="text-align: center;">ultranest</td><td style="text-align: center;">-0.988 (-0.013/+0.014)</td><td style="text-align: center;">2.489 (-0.007/+0.007)</td><td style="text-align: center;">1.234 (-0.022/+0.022)</td><td style="text-align: center;">-108.54 +/- 0.229</td><td style="text-align: center;">  9502   </td><td style="text-align: center;">   7.0    </td></tr>
    <tr><td style="text-align: center;"> dynesty </td><td style="text-align: center;">-0.988 (-0.014/+0.013)</td><td style="text-align: center;">2.489 (-0.006/+0.007)</td><td style="text-align: center;">1.235 (-0.021/+0.022)</td><td style="text-align: center;">-108.60 +/- 0.338</td><td style="text-align: center;">  1831   </td><td style="text-align: center;">   9.1    </td></tr>
    <tr><td style="text-align: center;">nautilus </td><td style="text-align: center;">-0.988 (-0.014/+0.013)</td><td style="text-align: center;">2.489 (-0.006/+0.007)</td><td style="text-align: center;">1.236 (-0.022/+0.022)</td><td style="text-align: center;">-108.42 +/- 0.018</td><td style="text-align: center;">  3065   </td><td style="text-align: center;">   21.5   </td></tr>
    <tr><td style="text-align: center;">multinest</td><td style="text-align: center;">-0.988 (-0.013/+0.014)</td><td style="text-align: center;">2.489 (-0.007/+0.006)</td><td style="text-align: center;">1.236 (-0.023/+0.021)</td><td style="text-align: center;">-108.44 +/- 0.016</td><td style="text-align: center;">  2082   </td><td style="text-align: center;">   6.4    </td></tr>
    <tr><td style="text-align: center;">  emcee  </td><td style="text-align: center;">-0.988 (-0.013/+0.013)</td><td style="text-align: center;">2.489 (-0.007/+0.007)</td><td style="text-align: center;">1.234 (-0.021/+0.021)</td><td style="text-align: center;">       N/A       </td><td style="text-align: center;">  80000  </td><td style="text-align: center;">   14.5   </td></tr>
    </tbody>
    </table>
