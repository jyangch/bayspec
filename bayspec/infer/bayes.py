"""Bayesian inference driver wrapping the modular sampler backends."""

from .infer import Infer
from .samplers import (
    run_dynesty,
    run_emcee,
    run_multinest,
    run_nautilus,
    run_ultranest,
)


class BayesInfer(Infer):
    """:class:`Infer` extension exposing Bayesian nested and MCMC samplers.

    All sampler backends live in :mod:`bayspec.infer.samplers` and return a
    unified :class:`~bayspec.infer.analyzer.Posterior` object. Optional
    samplers (``nautilus``, ``ultranest``, ``dynesty``) are lazily imported.

    Quick sampler selection guide:
        - :meth:`multinest`: Best for low-to-moderate dimensional (``~2-6D``)
          regular empirical models and ``mpirun -np N`` batch jobs.
        - :meth:`nautilus`: Best for expensive (``>= 5 ms``/eval) or strongly
          curved/degenerate physical models (``>= 5D``, e.g. multi-epoch
          ``uzsync`` / ``eatssync``) and multi-core ``n_workers`` runs inside
          Python scripts or Jupyter notebooks without ``mpirun``.
        - :meth:`ultranest`: Best for fast low-dimensional empirical models
          (fewest calls on single core), multimodal posteriors, and
          referee-grade evidence/convergence checks (supports native
          ``mpirun`` and ``step_sampler='slice'`` for curved ``>= 5D`` fits).
        - :meth:`dynesty`: Best for pure-Python static or dynamic nested
          sampling when avoiding compiled C/Fortran dependencies or tuning
          posterior-vs-evidence sample allocation (``dynamic=True``).
        - :meth:`emcee`: Best for fast local posterior exploration around a
          good starting point and walker-trace diagnostics when Bayesian
          evidence (``logZ``) is not needed.

    Note on ``n_workers > 1``:
        Worker pools serialise the inference object once at startup. Custom
        callbacks should pass runtime state via closures or instance
        attributes rather than mutating module-level globals in external
        imported modules.
    """

    def __init__(self, pairs=None):
        """Initialise like :class:`Infer` and tag the inference type."""
        super().__init__(pairs=pairs)

        self.inference_type = 'Bayesian Inference'

    def _clear_sampler_outputs(self):
        """Drop sampler-specific outputs from any previous run on this instance."""

        for attr in (
            'posterior_sample',
            'logevidence',
            'logevidence_err',
            'mcmc_chain',
            'sampler_type',
        ):
            self.__dict__.pop(attr, None)

    def multinest(
        self,
        nlive=500,
        resume=True,
        verbose=False,
        max_iter=None,
        ins=True,
        savepath='./',
        random_seed=None,
    ):
        """Run MultiNest and return a :class:`Posterior` wrapping the result.

        Advantages / when to use:
            Fast, mature ellipsoidal nested sampling with native Fortran MPI
            parallelism (``OMP_NUM_THREADS=1 mpirun -np N python run.py``).
            Excels on low-to-moderate dimensional (``~2-6D``) regular
            empirical models (``pl``, ``cpl``, ``band``, ``bb``) and scripted
            MPI batch fits. On strongly curved high-D physical posteriors
            (e.g. multi-epoch ``uzsync`` / ``eatssync``) or interactive
            notebooks without ``mpirun``, prefer :meth:`nautilus`.

        Args:
            nlive: Number of live points.
            resume: Resume from any chain already present under ``savepath``.
            verbose: Forward MultiNest's verbose flag.
            max_iter: Hard cap on nested-sampling iterations; ``None`` caps at
                ``nlive * 50``, and ``0`` matches MultiNest's unlimited mode.
            ins: Enable Importance Nested Sampling (INS) evidence. Set
                ``False`` for boundary-pinned fits where INS underflows.
            savepath: Directory for MultiNest outputs and parameter samples.
            random_seed: Optional integer seed forwarded to MultiNest.

        Returns:
            A :class:`~bayspec.infer.analyzer.Posterior`.
        """

        return run_multinest(
            self,
            nlive=nlive,
            resume=resume,
            verbose=verbose,
            max_iter=max_iter,
            ins=ins,
            savepath=savepath,
            random_seed=random_seed,
        )

    def nautilus(
        self,
        nlive=1000,
        neff=3000,
        f_live=0.01,
        discard_exploration=True,
        n_batch=None,
        n_workers=1,
        resume=True,
        verbose=False,
        savepath='./',
        random_seed=None,
        sampler_kwargs=None,
        run_kwargs=None,
    ):
        """Run Nautilus neural-network-guided nested sampling and return a :class:`Posterior`.

        Advantages / when to use:
            Excels on expensive likelihoods (``>= 5 ms``/eval) and strongly
            curved or degenerate physical models with ``>= 2`` free parameters
            (especially ``>= 5D``, e.g. multi-epoch ``uzsync`` and ``eatssync``
            joint fits). In our 6D ``uzsync`` / 7D ``eatssync`` benchmarks,
            adaptive neural bounds cut likelihood calls by ~2x relative to
            MultiNest and yielded ~4-9x speedup on 8 cores directly inside
            scripts or Jupyter notebooks (no ``mpirun`` needed), with HDF5
            checkpointing. Requires at least 2 free parameters (use
            :meth:`ultranest`, :meth:`dynesty`, or :meth:`multinest` for 1D
            fits); on ultra-fast (``< 1 ms``) low-D empirical models,
            single-core :meth:`ultranest`, :meth:`multinest`, or :meth:`dynesty`
            avoids the ~15-30 s neural-network training overhead observed in
            our 3D CPL benchmark. Reported ``logevidence_err`` uses Nautilus's
            ``1 / sqrt(n_eff)`` approximation for converged runs.

        Args:
            nlive: Number of live points.
            neff: Target effective sample size of the posterior.
            f_live: Fraction of remaining evidence tolerated in the live set.
            discard_exploration: Discard the exploration phase for unbiased
                evidence and cleaner posterior weights.
            n_batch: Likelihood batch size; ``None`` picks ``max(100, 16 * n_workers)``.
            n_workers: Number of worker processes (keep ``1`` for fast models;
                use physical CPU core count for expensive physical models).
            resume: Resume from ``1-nautilus.hdf5`` when ``savepath`` is set.
            verbose: Show Nautilus progress output.
            savepath: Directory for HDF5 checkpoint and posterior outputs, or
                ``None`` to run purely in memory.
            random_seed: Optional integer seed for Nautilus and equal-weight
                systematic resampling.
            sampler_kwargs: Optional extra kwargs forwarded to ``nautilus.Sampler``.
            run_kwargs: Optional extra kwargs forwarded to ``sampler.run``.

        Returns:
            A :class:`~bayspec.infer.analyzer.Posterior`.
        """

        return run_nautilus(
            self,
            nlive=nlive,
            neff=neff,
            f_live=f_live,
            discard_exploration=discard_exploration,
            n_batch=n_batch,
            n_workers=n_workers,
            resume=resume,
            verbose=verbose,
            savepath=savepath,
            random_seed=random_seed,
            sampler_kwargs=sampler_kwargs,
            run_kwargs=run_kwargs,
        )

    def ultranest(
        self,
        nlive=400,
        dlogz=0.5,
        frac_remain=0.01,
        min_ess=400,
        step_sampler=None,
        n_workers=1,
        resume=True,
        verbose=False,
        savepath='./',
        random_seed=None,
        sampler_kwargs=None,
        run_kwargs=None,
    ):
        """Run UltraNest reactive nested sampling and return a :class:`Posterior`.

        Advantages / when to use:
            Excels on fast low-dimensional empirical models (``~2-5D``, fewest
            calls and fastest single-core runtime in benchmarks), multimodal
            or non-Gaussian targets needing conservative bootstrap evidence
            uncertainties and insertion-order convergence diagnostics, and
            referee-grade cross-checks under native MPI
            (``OMP_NUM_THREADS=1 mpirun -np N python -m mpi4py run.py``). For
            curved ``>= 5D`` targets, set ``step_sampler='slice'`` or prefer
            :meth:`nautilus`.

        Args:
            nlive: Minimum number of live points (``min_num_live_points``).
            dlogz: Target uncertainty on log-evidence.
            frac_remain: Remaining live-point evidence fraction stopping rule.
            min_ess: Minimum effective sample size target.
            step_sampler: Optional step sampler: ``None`` (default MLFriends),
                ``'slice'`` (recommended for curved ``>= 5D`` posteriors), or
                an UltraNest step-sampler instance.
            n_workers: Number of worker processes for vectorised batches
                outside MPI (keep ``1`` under ``mpirun`` or for fast models).
            resume: ``True`` (``'resume'``), ``False`` (``'overwrite'``), or
                any UltraNest resume mode string (e.g. ``'subfolder'``).
            verbose: Show UltraNest status output.
            savepath: Directory for ``1-ultranest/`` logs and posterior files,
                or ``None`` to run purely in memory.
            random_seed: Optional integer seed for NumPy's RNG.
            sampler_kwargs: Optional extra kwargs for ``ReactiveNestedSampler``.
            run_kwargs: Optional extra kwargs for ``sampler.run``.

        Returns:
            A :class:`~bayspec.infer.analyzer.Posterior`.
        """

        return run_ultranest(
            self,
            nlive=nlive,
            dlogz=dlogz,
            frac_remain=frac_remain,
            min_ess=min_ess,
            step_sampler=step_sampler,
            n_workers=n_workers,
            resume=resume,
            verbose=verbose,
            savepath=savepath,
            random_seed=random_seed,
            sampler_kwargs=sampler_kwargs,
            run_kwargs=run_kwargs,
        )

    def dynesty(
        self,
        nlive=500,
        dynamic=False,
        bound='multi',
        sample='auto',
        dlogz=0.5,
        n_workers=1,
        resume=True,
        verbose=False,
        savepath='./',
        random_seed=None,
        sampler_kwargs=None,
        run_kwargs=None,
    ):
        """Run dynesty static or dynamic nested sampling and return a :class:`Posterior`.

        Advantages / when to use:
            Pure-Python nested sampling requiring no compiled Fortran/C
            libraries. Excels on low-to-moderate dimensional empirical models
            and when explicitly balancing posterior precision vs evidence
            precision via ``dynamic=True``. On strongly curved ``>= 6D``
            posteriors, default ``bound='multi', sample='auto'`` may suffer
            ellipsoid enlargement; switch to ``sample='rslice'``/``'rwalk'``
            or prefer :meth:`nautilus`.

        Args:
            nlive: Live points (``nlive_init`` when ``dynamic=True``).
            dynamic: Use ``DynamicNestedSampler`` instead of static
                ``NestedSampler``.
            bound: Bounding method (e.g. ``'multi'``, ``'single'``, ``'balls'``).
            sample: Proposal method (e.g. ``'auto'``, ``'unif'``, ``'rwalk'``,
                ``'rslice'``, ``'hslice'``).
            dlogz: Stopping tolerance on remaining log-evidence.
            n_workers: Number of worker processes (keep ``1`` on fast models).
            resume: Restore from ``1-dynesty.save`` (static) or
                ``1-dynesty_dynamic.save`` (dynamic) when present under ``savepath``.
            verbose: Display dynesty's progress bar.
            savepath: Directory for checkpoint and posterior outputs, or
                ``None`` to run purely in memory.
            random_seed: Optional integer seed for dynesty and resampling.
            sampler_kwargs: Optional extra kwargs for the dynesty sampler class.
            run_kwargs: Optional extra kwargs for ``sampler.run_nested``.

        Returns:
            A :class:`~bayspec.infer.analyzer.Posterior`.
        """

        return run_dynesty(
            self,
            nlive=nlive,
            dynamic=dynamic,
            bound=bound,
            sample=sample,
            dlogz=dlogz,
            n_workers=n_workers,
            resume=resume,
            verbose=verbose,
            savepath=savepath,
            random_seed=random_seed,
            sampler_kwargs=sampler_kwargs,
            run_kwargs=run_kwargs,
        )

    def emcee(
        self,
        nstep=1000,
        discard=100,
        resume=True,
        savepath='./',
        random_seed=None,
        n_workers=1,
    ):
        """Run emcee and return a :class:`Posterior` wrapping the flattened chain.

        Advantages / when to use:
            Affine-invariant ensemble MCMC retaining the full walker chain
            (``mcmc_chain``) for trace inspection (``Plot.emcee_walker``).
            Excels at fast local posterior exploration around a known good
            starting point (e.g. after ``MaxLikeFit.iminuit()``) when Bayesian
            evidence (``logZ``) is not needed. Does not compute ``logZ`` and
            is less efficient than nested samplers on multimodal or strongly
            curved posteriors.

        Args:
            nstep: Number of MCMC steps per walker.
            discard: Burn-in steps discarded before flattening.
            resume: Reuse an existing chain cached under ``savepath``.
            savepath: Directory for chain outputs.
            random_seed: Optional integer seed for reproducible runs.
            n_workers: Number of worker processes (keep ``1`` on fast models;
                use ``> 1`` for expensive likelihoods).

        Returns:
            A :class:`~bayspec.infer.analyzer.Posterior`.
        """

        return run_emcee(
            self,
            nstep=nstep,
            discard=discard,
            resume=resume,
            savepath=savepath,
            random_seed=random_seed,
            n_workers=n_workers,
        )
