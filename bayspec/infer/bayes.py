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
    samplers (``nautilus``, ``ultranest``, ``dynesty``) are lazily imported:

    - :meth:`multinest`: Best for fast-to-medium (``< 1 ms`` to ``~10 ms``)
      low-to-moderate dimensional models (e.g. ``cpl``, ``band``, 6D
      ``uzsync``) launched via ``mpirun -np N`` batch jobs.
    - :meth:`nautilus`: Best for expensive (``>= 100 ms``/eval) or strongly
      curved/degenerate physical models (``>= 5D``, e.g. 7D ``eatssync``),
      and for multi-core ``n_workers`` runs inside Python scripts or Jupyter
      notebooks without ``mpirun``.
    - :meth:`ultranest`: Best for fast low-dimensional empirical models
      (fewest calls on single core), multimodal posteriors, and referee-grade
      evidence/convergence checks under ``mpirun`` (pass
      ``step_sampler='slice'`` for curved ``>= 5D`` targets, as default
      MLFriends can stall on high-D ridges).
    - :meth:`dynesty`: Best for pure-Python static or dynamic nested sampling
      when avoiding compiled C/Fortran dependencies or tuning
      posterior-vs-evidence sample allocation (``dynamic=True``).
    - :meth:`emcee`: Best for fast local posterior exploration around a good
      starting point and walker-trace diagnostics when Bayesian evidence
      (``logZ``) is not needed.

    Note:
        Both ``n_workers > 1`` pools and native multi-rank MPI automatically
        parallelise post-sampling :class:`~bayspec.infer.analyzer.Posterior`
        pointwise evaluations as well. Worker pools serialise the inference
        object once at startup; custom callbacks should pass runtime state via
        closures or instance attributes rather than mutating module-level
        globals in external imported modules. Scripts using ``n_workers > 1``
        must run the fit under ``if __name__ == '__main__':``, because each
        worker re-imports the main script.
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
            '_precomputed_posterior_eval',
        ):
            self.__dict__.pop(attr, None)

    def _begin_sampler_run(self, sampler_type):
        """Clear previous sampler outputs, tag ``sampler_type`` and rebuild free caches."""

        self._clear_sampler_outputs()
        self.sampler_type = sampler_type
        self._rebuild_free_caches()

    def _validate_free_priors(self, *, need_transform=True):
        """Ensure every free parameter has a prior when default prior hooks are used."""

        self._sync_free()
        if not (hasattr(self, '_free_par') and hasattr(self, '_free_params')):
            return

        has_custom_logprior = (
            getattr(self, '_logprior_func', None) is not None
            or type(self).calc_logprior is not Infer.calc_logprior
        )
        has_custom_ppf = (
            getattr(self, '_prior_transform_func', None) is not None
            or type(self).prior_transform is not Infer.prior_transform
        )
        need_logprior = not has_custom_logprior
        need_ppf = need_transform and not has_custom_ppf
        if not (need_logprior or need_ppf):
            return

        missing = [
            f'#{row["par#"]} ({row["Component"]}.{row["Parameter"]})'
            for row, par in zip(self.free_params, self.free_par.values(), strict=True)
            if par.prior is None
        ]
        if missing:
            raise ValueError(
                'Bayesian sampling requires a prior for every free parameter; '
                f'missing prior on {", ".join(missing)}. '
                'Assign par.prior (or freeze the parameter) before sampling.'
            )

    def multinest(
        self,
        nlive=500,
        resume=True,
        verbose=False,
        max_iter=None,
        ins=True,
        savepath='./',
        random_seed=None,
        run_kwargs=None,
    ):
        """Run MultiNest and return a :class:`Posterior` wrapping the result.

        Fast, mature ellipsoidal nested sampling with native Fortran MPI
        parallelism (``OMP_NUM_THREADS=1 mpirun -np N python run.py``). Excels
        on fast-to-medium (``< 1 ms`` to ``~10 ms``/eval) low-to-moderate
        dimensional models (``pl``, ``cpl``, ``band``, ``bb``, and 6D
        ``uzsync``) in scripted MPI batch fits. On expensive curved high-D
        physical posteriors (``>= 100 ms``/eval, e.g. 7D ``eatssync``) or
        interactive notebooks without ``mpirun``, prefer :meth:`nautilus`.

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
            run_kwargs: Optional extra kwargs forwarded to ``pymultinest.run``
                (MultiNest has a single entry point, so there is no
                ``sampler_kwargs``); ``sampling_efficiency`` defaults to ``0.3``
                (MultiNest suggests ``0.8`` for parameter estimation only) and
                ``multimodal`` to ``False``.

        Returns:
            A :class:`~bayspec.infer.analyzer.Posterior`.
        """

        self._validate_free_priors()
        return run_multinest(
            self,
            nlive=nlive,
            resume=resume,
            verbose=verbose,
            max_iter=max_iter,
            ins=ins,
            savepath=savepath,
            random_seed=random_seed,
            run_kwargs=run_kwargs,
        )

    def nautilus(
        self,
        nlive=1000,
        neff=3000,
        n_workers=1,
        resume=True,
        verbose=False,
        savepath='./',
        random_seed=None,
        sampler_kwargs=None,
        run_kwargs=None,
    ):
        """Run Nautilus importance nested sampling and return a :class:`Posterior`.

        Excels on expensive likelihoods (``>= 10 ms``/eval, especially
        ``>= 100 ms``/eval) and strongly curved or degenerate physical models
        with ``>= 2`` free parameters (especially ``>= 5D``, e.g. 7D
        ``eatssync``). In 16-core benchmarks, adaptive neural bounds beat
        MultiNest by >2x on 7D ``eatssync`` and lead on 6D ``uzsync`` whenever
        ``mpirun`` is unavailable (e.g. Jupyter notebooks), with HDF5
        checkpointing. Requires at least 2 free parameters (use
        :meth:`ultranest`, :meth:`dynesty`, or :meth:`multinest` for 1D fits);
        on fast (``< 1 ms``) low-D empirical models, :meth:`ultranest`,
        :meth:`multinest`, or :meth:`dynesty` avoids the ~15-70 s
        neural-network training overhead, and scripted HPC runs at ``~10 ms``
        can be faster with MPI :meth:`multinest`. Reported ``logevidence_err``
        uses Nautilus's ``1 / sqrt(n_eff)`` approximation for converged runs.

        Args:
            nlive: Number of live points.
            neff: Target effective sample size of the posterior.
            n_workers: Number of worker processes (keep ``1`` for fast models;
                use physical CPU core count for expensive physical models).
            resume: Resume from ``1-nautilus.hdf5`` when ``savepath`` is set.
            verbose: Show Nautilus progress output.
            savepath: Directory for HDF5 checkpoint and posterior outputs, or
                ``None`` to run purely in memory.
            random_seed: Optional integer seed for Nautilus and equal-weight
                systematic resampling.
            sampler_kwargs: Optional extra kwargs forwarded to ``nautilus.Sampler``;
                ``n_batch`` (likelihood batch size) defaults to
                ``max(100, 16 * n_workers)``.
            run_kwargs: Optional extra kwargs forwarded to ``sampler.run``;
                ``f_live`` defaults to ``0.01`` and ``discard_exploration`` to
                ``True``, which keeps the evidence and weights free of the
                exploration-phase bias.

        Returns:
            A :class:`~bayspec.infer.analyzer.Posterior`.
        """

        self._validate_free_priors()
        return run_nautilus(
            self,
            nlive=nlive,
            neff=neff,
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

        Excels on fast low-dimensional empirical models (``~2-5D``, fewest
        calls and fastest single-core runtime in benchmarks), multimodal or
        non-Gaussian targets needing conservative bootstrap evidence
        uncertainties and insertion-order convergence diagnostics, and
        referee-grade cross-checks under native MPI
        (``OMP_NUM_THREADS=1 mpirun -np N python -m mpi4py run.py``). For
        curved ``>= 5D`` targets, set ``step_sampler='slice'`` or prefer
        :meth:`nautilus`.

        Args:
            nlive: Minimum number of live points (``min_num_live_points``).
            dlogz: Target uncertainty on log-evidence.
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
            run_kwargs: Optional extra kwargs for ``sampler.run``;
                ``frac_remain`` (remaining-evidence stopping fraction) defaults
                to ``0.01`` and ``min_ess`` (minimum effective sample size) to
                ``400``.

        Returns:
            A :class:`~bayspec.infer.analyzer.Posterior`.
        """

        self._validate_free_priors()
        return run_ultranest(
            self,
            nlive=nlive,
            dlogz=dlogz,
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

        Pure-Python nested sampling requiring no compiled Fortran/C libraries.
        Excels on low-to-moderate dimensional empirical models and when
        explicitly balancing posterior precision vs evidence precision via
        ``dynamic=True``. On strongly curved ``>= 6D`` posteriors, the default
        multi-ellipsoid bound with ``sample='auto'`` may suffer ellipsoid enlargement;
        switch to ``sample='rslice'``/``'rwalk'`` or prefer :meth:`nautilus`.

        Args:
            nlive: Live points (``nlive_init`` when ``dynamic=True``).
            dynamic: Use ``DynamicNestedSampler`` instead of static
                ``NestedSampler``.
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
            sampler_kwargs: Optional extra kwargs for the dynesty sampler class;
                ``bound`` defaults to ``'multi'`` (also ``'single'``, ``'balls'``).
            run_kwargs: Optional extra kwargs for ``sampler.run_nested``.

        Returns:
            A :class:`~bayspec.infer.analyzer.Posterior`.
        """

        self._validate_free_priors()
        return run_dynesty(
            self,
            nlive=nlive,
            dynamic=dynamic,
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
        n_workers=1,
        resume=True,
        savepath='./',
        random_seed=None,
        sampler_kwargs=None,
        run_kwargs=None,
    ):
        """Run emcee and return a :class:`Posterior` wrapping the flattened chain.

        Affine-invariant ensemble MCMC retaining the full walker chain
        (``mcmc_chain``) for trace inspection (``Plot.emcee_walker``). Excels
        at fast local posterior exploration around a known good starting point
        (e.g. after ``MaxLikeFit.iminuit()``) when Bayesian evidence (``logZ``)
        is not needed. Does not compute ``logZ`` and is less efficient than
        nested samplers on multimodal or strongly curved posteriors.

        Args:
            nstep: Number of MCMC steps per walker.
            discard: Burn-in steps discarded before flattening.
            n_workers: Number of worker processes (keep ``1`` on fast models;
                use ``> 1`` for expensive likelihoods).
            resume: Reuse an existing chain cached under ``savepath``.
            savepath: Directory for chain outputs.
            random_seed: Optional integer seed for reproducible runs.
            sampler_kwargs: Optional extra kwargs for ``emcee.EnsembleSampler``
                (e.g. ``moves``); the worker ``pool`` follows ``n_workers``.
            run_kwargs: Optional extra kwargs for ``sampler.run_mcmc`` (e.g.
                ``thin_by``); ``progress`` defaults to ``True``.

        Returns:
            A :class:`~bayspec.infer.analyzer.Posterior`.
        """

        self._validate_free_priors(need_transform=False)
        return run_emcee(
            self,
            nstep=nstep,
            discard=discard,
            n_workers=n_workers,
            resume=resume,
            savepath=savepath,
            random_seed=random_seed,
            sampler_kwargs=sampler_kwargs,
            run_kwargs=run_kwargs,
        )
