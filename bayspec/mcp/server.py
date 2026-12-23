"""The bayspec MCP server: thin tool wrappers around :class:`bayspec.session.Session`.

Each tool calls one session operation and returns its envelope
``{'result', 'checks', 'next', 'files'}``, with ``next`` naming MCP tools.
Tools that draw a figure also return the PNG so it shows inline. Errors
reach the client as one readable line plus a hint, never a traceback.

Tool parameters carry type hints because FastMCP builds each tool's JSON
schema from them; the rest of bayspec stays untyped.
"""

import os
from types import MappingProxyType
from typing import Any

from mcp.server.fastmcp import FastMCP, Image
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations

from ..session import (
    Session,
    describe_local_model,
    inspect_files,
    is_local_model,
    list_local_models,
    list_prior_names,
    list_skill_topics,
    make_check,
    read_skill,
    resolve_path,
    resolve_workdir,
)

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
WRITING = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
DESTRUCTIVE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)
TOOL_PREFIX = 'bayspec_'

# session operations whose tool name is not the prefixed operation name
_TOOL_NAMES = MappingProxyType({'status': 'get_session'})


class _SessionHolder:
    """Hold the server's single open session and the allowed root directory."""

    def __init__(self, root_dir):

        self.root_dir = None if root_dir is None else os.path.realpath(os.path.expanduser(root_dir))
        self.session = None
        self.startup_error = None

    def open(self, workdir):
        """Open ``workdir``, closing any other session that was open before.

        Reopening the directory of the current session (under any path or
        letter case that names the same folder) returns that session
        while its data files are unchanged, which keeps in-memory fit results.
        When files moved or changed since (or it is in repair mode), it is
        closed and opened again, so the reopen reports them as a fresh start
        would.
        """

        if self.session is not None:
            target = resolve_workdir(workdir, self.root_dir)
            # samefile, not string equality: case-insensitive file systems give one folder two names
            if os.path.isdir(target) and os.path.samefile(target, self.session.workdir):
                current = self.session
                if not current.in_repair_mode and not current.check_files():
                    return current
                # the lock is held by this process, so release it before reopening
                current.close()
                self.session = None
        new_session = Session.open(workdir, root_dir=self.root_dir)
        if self.session is not None:
            self.session.close()
        self.session = new_session
        self.startup_error = None

        return new_session

    def require(self):
        """Return the open session, or refuse with a pointer to ``open_session``.

        Raises:
            ToolError: If no session is currently open.
        """

        if self.session is None:
            reason = 'no open session'
            if self.startup_error is not None:
                reason = f'the startup session could not be opened ({self.startup_error})'
            raise ToolError(
                f'{reason}: call {TOOL_PREFIX}open_session with a working directory first'
            )

        return self.session


def _build_envelope(result):
    """Wrap a plain result in the standard envelope."""

    return {'result': result, 'checks': [], 'next': [], 'files': []}


def _prefix_next(envelope):
    """Rename suggested next operations to their MCP tool names."""

    names = [TOOL_PREFIX + _TOOL_NAMES.get(op, op) for op in envelope['next']]

    return {**envelope, 'next': names}


def _attach_image(envelope):
    """Return ``[envelope, Image]`` when the envelope lists a PNG, else the envelope."""

    pngs = [f for f in envelope['files'] if f.endswith('.png')]
    if not pngs:
        return envelope

    return [envelope, Image(path=pngs[-1])]


def _add_plot(envelope, draw):
    """Add a figure's files to ``envelope``, warning on failure.

    The operation behind ``envelope`` has already been committed, so a
    failing plot emits a ``plot_failed`` warning instead of an error.
    """

    try:
        figure = draw()
    except Exception as exc:
        message = f'the step succeeded but its plot failed: {exc}'
        envelope['checks'].append(make_check('warn', 'plot_failed', message))
        return envelope
    envelope['files'] += figure['files']

    return envelope


def explain_error(exc):
    """Turn an exception into a short actionable message without a traceback.

    Args:
        exc: Exception raised by a session operation.

    Returns:
        Dict with ``error`` (one-line message) and ``hint`` (suggested next
        MCP call, or ``None``).
    """

    if isinstance(exc, FileNotFoundError):
        target = exc.filename or (exc.args[0] if exc.args else '')
        return {
            'error': f'file not found: {target}',
            'hint': 'check the path, or call bayspec_inspect_files on its folder',
        }
    if isinstance(exc, KeyError):
        name = exc.args[0] if exc.args else ''
        return {
            'error': f'unknown name {name!r}',
            'hint': 'call bayspec_get_session to list the objects in this session',
        }
    if isinstance(exc, (ValueError, TypeError)):
        hint = None
        if 'outside the allowed root folder' in str(exc):
            hint = (
                'use an absolute path inside that folder; only widen the server --root-dir '
                'if the user wants the server to reach further'
            )
        return {'error': str(exc), 'hint': hint}

    return {'error': f'{type(exc).__name__}: {exc}', 'hint': None}


def _call(operation, *args, **kwargs):
    """Run a session operation and translate any failure into a readable ``ToolError``."""

    try:
        envelope = operation(*args, **kwargs)
    except ToolError:
        raise
    except Exception as exc:
        explained = explain_error(exc)
        message = explained['error']
        if explained['hint']:
            message += f'\nhint: {explained["hint"]}'
        raise ToolError(message) from exc

    return _prefix_next(envelope)


def build_server(workdir=None, root_dir=None, log_level='WARNING'):
    """Build the bayspec FastMCP server.

    Args:
        workdir: Working directory to open at startup, or ``None`` to wait
            for ``bayspec_open_session``.
        root_dir: Directory every data, workdir and export path must stay
            inside; ``None`` means no restriction.
        log_level: Root logging level FastMCP sets when it configures
            logging; ``'WARNING'`` keeps request logs and the fontTools
            lines written on every PDF save out of the client's log.

    Returns:
        A ``FastMCP`` instance whose instructions are the skill protocol.
    """

    server = FastMCP(name='bayspec', instructions=read_skill('protocol'), log_level=log_level)
    holder = _SessionHolder(root_dir)
    if workdir is not None:
        try:
            holder.open(workdir)
        except Exception as exc:
            # report on the first tool call: a raise here kills the server before the handshake
            holder.startup_error = explain_error(exc)['error']

    def tool(annotations):
        """Register a tool whose result is sent as plain content (JSON text plus images).

        mcp >= 1.28 wraps ``-> Any`` results in a structured output model,
        which cannot serialise an inline ``Image``; mcp 1.27 never did.
        """

        return server.tool(annotations=annotations, structured_output=False)

    @server.resource('bayspec://skill/{topic}', mime_type='text/markdown')
    def skill_reference(topic: str) -> str:
        """One reference of the bayspec skill (protocol, data, models, sampling, ...)."""

        return read_skill(topic)

    # ---- session ----

    @tool(WRITING)
    def bayspec_open_session(workdir: str) -> Any:
        """Open or resume a fitting session in a working directory the user agreed to.

        The directory is created if needed and holds session.json, history,
        figures, exports and results. Reopening it restores every object.
        """

        return _call(lambda: holder.open(workdir).status(op='open'))

    @tool(READ_ONLY)
    def bayspec_get_session() -> Any:
        """List the session's data units, data, models, inferences, results and recent steps."""

        return _call(holder.require().status)

    @tool(READ_ONLY)
    def bayspec_get_capabilities() -> Any:
        """Report installed samplers, plotting backends, CPU count and bayspec version."""

        return _call(lambda: _build_envelope(Session.capabilities()))

    @tool(READ_ONLY)
    def bayspec_get_guide(topic: str = 'protocol') -> Any:
        """Return one section of the bayspec working guide (e.g. 'protocol')."""

        return _call(
            lambda: _build_envelope(
                {'topic': topic, 'topics': list_skill_topics(), 'text': read_skill(topic)}
            )
        )

    @tool(DESTRUCTIVE)
    def bayspec_delete_object(name: str) -> Any:
        """Delete a data unit, data container, model, inference or fit result by name.

        Also removes a finished sampling job that never became a result (for
        example one orphaned because its inputs changed), so its name is free.
        """

        return _call(holder.require().delete_object, name)

    # ---- data ----

    @tool(READ_ONLY)
    def bayspec_inspect_files(path: str) -> Any:
        """Describe spectral FITS files in a folder or file and propose src/bkg/rsp pairings.

        Reports role, telescope, exposure (s), channels, PHA II rows and the
        response energy range (keV). Confirm pairing and notc with the user.
        Prefer an absolute path (or one starting with ~); a relative path is
        read from the session folder, or from the allowed root folder before
        a session is open.
        """

        if holder.session is not None:
            return _call(holder.session.inspect_files, path)

        def inspect():

            base = holder.root_dir if holder.root_dir is not None else os.getcwd()
            resolved = resolve_path(path, base, holder.root_dir, allow_row=True)
            return _build_envelope(inspect_files(resolved, holder.root_dir))

        return _call(inspect)

    @tool(WRITING)
    def bayspec_add_data_unit(
        name: str,
        src: str,
        bkg: str | None = None,
        rsp: str | None = None,
        rmf: str | None = None,
        arf: str | None = None,
        notc: list[float] | list[list[float]] | None = None,
        stat: str = 'pgstat',
        grpg: dict[str, Any] | None = None,
        rebn: dict[str, Any] | None = None,
        time: float | list[float] | None = None,
        weight: float = 1,
    ) -> Any:
        """Add or replace one detector's spectrum (a data unit).

        Paths may be relative to the workdir; select a PHA II row as
        "file.pha:3". notc is the noticed energy range in keV, [lo, hi] or a
        list of ranges. stat: pgstat (Poisson data, Gaussian background),
        cstat (both Poisson), pstat, chi2, ... grpg and rebn are bayspec
        grouping/rebinning settings, e.g. rebn={"min_sigma": 2, "max_bin": 10}.
        Replacing a unit (e.g. to re-point a moved file in repair mode) updates
        every data container and inference that uses it: no need to rebuild them.
        """

        return _call(
            holder.require().add_data_unit,
            name,
            src,
            bkg=bkg,
            rsp=rsp,
            rmf=rmf,
            arf=arf,
            notc=notc,
            stat=stat,
            grpg=grpg,
            rebn=rebn,
            time=time,
            weight=weight,
        )

    @tool(WRITING)
    def bayspec_build_data(name: str, units: list[str]) -> Any:
        """Combine data units (detectors) into one data container for joint fitting."""

        return _call(holder.require().build_data, name, units)

    @tool(WRITING)
    def bayspec_describe_data(name: str) -> Any:
        """Summarise a data container or unit (noticed channels, counts, exposure) with a plot."""

        return _attach_image(_call(holder.require().describe_data, name))

    # ---- models ----

    @tool(READ_ONLY)
    def bayspec_list_models(kind: str | None = None, keyword: str | None = None) -> Any:
        """List bayspec's local models; kind is 'add', 'mul' or 'math', keyword filters names."""

        return _call(lambda: _build_envelope(list_local_models(kind, keyword)))

    @tool(READ_ONLY)
    def bayspec_list_priors() -> Any:
        """List prior distributions usable in update_params, e.g. unif, norm, truncnorm."""

        return _call(lambda: _build_envelope(list_prior_names()))

    @tool(READ_ONLY)
    def bayspec_describe_model(name: str) -> Any:
        """Show a model's components, parameters and configs with their addresses.

        name may be a session model or a local model such as 'cpl'.
        """

        if holder.session is not None:
            return _call(holder.session.describe_model, name)

        def describe_standalone():

            if not is_local_model(name):
                raise ValueError(f'unknown model {name!r}; call {TOOL_PREFIX}list_models')

            return _build_envelope(describe_local_model(name))

        return _call(describe_standalone)

    @tool(WRITING)
    def bayspec_build_model(name: str, expr: str) -> Any:
        """Build a named model from an expression such as 'cpl', 'band' or 'tbabs*(cpl+bb)'.

        Names in expr refer to existing session models (shared) or to local
        models (new instances); a repeated local model gets keys cpl, cpl_2, ...
        """

        return _call(holder.require().build_model, name, expr)

    @tool(WRITING)
    def bayspec_update_params(
        changes: list[dict[str, Any]],
        links: list[list[str]] | None = None,
        unlinks: list[str] | None = None,
    ) -> Any:
        """Change parameters in one atomic batch: values, priors, frozen flags, configs, links.

        Each change has 'address' ('model/component/label' or 'unit/label',
        e.g. 'm1/cpl/alpha', 'me/sf') and any of 'value', 'prior'
        ({"name": "unif", "args": [-2, 1]}), 'frozen' (bool), or a config
        value 'cfg' (e.g. {"address": "m1/cpl/pivot_energy", "cfg": 100}).
        links lists address groups to tie together; a group takes its first
        member's value and prior, and is frozen if any member was. unlinks
        lists addresses to take out of their groups, keeping the current
        setting. Order: changes, then links, then unlinks. Relay every warn check.
        """

        return _call(holder.require().update_params, changes, links=links, unlinks=unlinks)

    # ---- fitting ----

    @tool(WRITING)
    def bayspec_setup_infer(name: str, pairs: list[list[str]]) -> Any:
        """Pair data containers with models, e.g. pairs=[["gecam", "m1"]]; lists free parameters."""

        return _call(holder.require().setup_infer, name, pairs)

    @tool(READ_ONLY)
    def bayspec_preview_fit(infer: str) -> Any:
        """Evaluate the fit statistic and dof at the current parameter values (no fitting)."""

        return _call(holder.require().preview_fit, infer)

    @tool(WRITING)
    def bayspec_run_maxlike(infer: str, method: str = 'iminuit', name: str | None = None) -> Any:
        """Run a maximum-likelihood fit (iminuit or lmfit) as a diagnostic, with a plot.

        Returns best-fit values with 1-sigma errors (symmetric 'errors'; for
        iminuit also asymmetric 'minos_errors' as [lower, upper]). Parameter
        values in the session do not change. The result is stored as
        '<infer>_maxlike' unless name is given.
        """

        session = holder.require()

        def fit_and_plot():

            fitted = session.run_maxlike(infer, method=method, name=name)
            result_name = fitted['result']['name']
            return _add_plot(fitted, lambda: session.plot(result_name, kind='spectrum', style='CE'))

        return _attach_image(_call(fit_and_plot))

    # ---- sampling ----

    @tool(WRITING)
    def bayspec_plan_sampling(
        infer: str,
        sampler: str | None = None,
        settings: dict[str, Any] | None = None,
        name: str | None = None,
        seed: int = 42,
    ) -> Any:
        """Plan a Bayesian sampling run; nothing runs yet.

        Times the likelihood and recommends a sampler (multinest, nautilus,
        ultranest, dynesty, emcee) when none is given. settings are the
        sampler's own arguments (nlive, dlogz, nstep, discard, n_workers, ...).
        Show the user the plan (sampler, reason, settings, free parameters,
        result folder) and relay every warn before starting it.
        """

        return _call(
            holder.require().plan_sampling,
            infer,
            sampler=sampler,
            settings=settings,
            name=name,
            seed=seed,
        )

    @tool(WRITING)
    def bayspec_start_sampling(plan_id: str, wait: bool = False) -> Any:
        """Start a planned sampling run in the background, only after the user said yes to the plan.

        The user must approve each new plan: a yes to one plan never covers
        another, even with the same sampler and settings. Only one run at a
        time: never start a second one while a job runs. The run is a separate
        process that keeps running when the app or this server closes; a later
        session finds it with bayspec_list_jobs. wait=true waits up to 30 s,
        enough for small fits; otherwise poll bayspec_check_job. A plan made
        before the session changed is refused; plan again.
        """

        return _call(holder.require().start_sampling, plan_id, wait=wait)

    @tool(WRITING)
    def bayspec_check_job(job_id: str) -> Any:
        """Report a sampling job's state, progress and log tail.

        A finished job is registered as a posterior result and its corner
        plot is shown inline (none when its name was taken meanwhile); relay
        every warn. While it runs, tell the user the elapsed time and check
        again later rather than in a tight loop.
        """

        session = holder.require()

        def check_and_plot():

            report = session.check_job(job_id)
            if report['result']['summary'] is None:
                return report
            return _add_plot(report, lambda: session.plot(job_id, kind='corner', style='default'))

        return _attach_image(_call(check_and_plot))

    @tool(WRITING)
    def bayspec_list_jobs() -> Any:
        """List sampling jobs with their state; finished ones are registered as posterior results."""

        return _call(holder.require().list_jobs)

    @tool(DESTRUCTIVE)
    def bayspec_cancel_job(job_id: str) -> Any:
        """Stop a running sampling job; its checkpoint files stay so a restart resumes."""

        return _call(holder.require().cancel_job, job_id)

    # ---- posterior results ----

    @tool(WRITING)
    def bayspec_summarize_posterior(name: str) -> Any:
        """Summarise a posterior result with convergence and fit checks; the corner plot is inline.

        Reports per-parameter median and 68.27% interval, lnZ, WAIC, LOO, AIC,
        AICc, BIC, stat/dof and sampler diagnostics (ess, ncall, max_tau).
        Relay every warn verbatim.
        """

        return _attach_image(_call(holder.require().summarize_posterior, name))

    @tool(READ_ONLY)
    def bayspec_compare_models(names: list[str], criterion: str = 'WAIC') -> Any:
        """Compare posterior results fitted to the same data, by lnZ, BIC, AICc, WAIC and LOOIC.

        Each row gives deltas against the best model with the published
        verbal grade. Posteriors of different data are refused. Present the
        table, not just the winner, and relay every warn and info.
        """

        return _call(holder.require().compare_models, names, criterion=criterion)

    @tool(READ_ONLY)
    def bayspec_calc_flux(
        name: str,
        emin: float,
        emax: float,
        kind: str = 'erg',
        model: str | None = None,
        negrid: int = 300,
        time: float | list[float] | None = None,
    ) -> Any:
        """Compute a posterior's flux between emin and emax (keV): median and 68.27% interval.

        kind 'erg' gives erg cm^-2 s^-1, 'pht' photons cm^-2 s^-1. model is
        needed when the inference has several models.
        """

        return _call(
            holder.require().calc_flux,
            name,
            emin,
            emax,
            kind=kind,
            model=model,
            negrid=negrid,
            time=time,
        )

    @tool(READ_ONLY)
    def bayspec_calc_upperlimit(unit: str, cl: float = 0.9) -> Any:
        """Return a data unit's net-count (counts) and net-rate (counts/s) upper limits at cl."""

        return _call(holder.require().calc_upperlimit, unit, cl=cl)

    @tool(WRITING)
    def bayspec_export_results(
        name: str, format: str = 'csv', path: str | None = None, overwrite: bool = False
    ) -> Any:
        """Write a posterior's parameter table as csv, json or latex (default exports/<name>.<ext>).

        An existing file outside the workdir is only replaced with overwrite=true;
        set it only after the user confirms.
        """

        return _call(
            holder.require().export_results, name, format=format, path=path, overwrite=overwrite
        )

    # ---- results ----

    @tool(WRITING)
    def bayspec_plot(target: str, kind: str = 'spectrum', style: str = 'CE') -> Any:
        """Draw and save a figure (PDF, PNG, HTML, JSON under figures/); the PNG is shown inline.

        kind 'data' (style CC, CE) takes a data container or unit; 'spectrum'
        (CC, CE, NE, Fv, ENE, vFv, EENE) an inference or fit result (a
        posterior at its median); 'model' (NE, Fv, ENE, vFv, EENE, NoU) a
        model, inference or fit result (a posterior adds its 1-sigma band);
        'corner' (style default) a posterior result.
        """

        return _attach_image(_call(holder.require().plot, target, kind=kind, style=style))

    # ---- export ----

    @tool(WRITING)
    def bayspec_export_script(path: str | None = None, overwrite: bool = False) -> Any:
        """Write the session as a standalone bayspec Python script (default exports/fit_script.py).

        An existing file outside the workdir is only replaced with overwrite=true;
        set it only after the user confirms.
        """

        return _call(holder.require().export_script, path, overwrite=overwrite)

    @tool(WRITING)
    def bayspec_export_spec(path: str, overwrite: bool = False) -> Any:
        """Save the session snapshot to a .json file, e.g. to share it or open it in BaySpec App.

        An existing file outside the workdir is only replaced with overwrite=true;
        set it only after the user confirms.
        """

        return _call(holder.require().export_spec, path, overwrite=overwrite)

    @tool(DESTRUCTIVE)
    def bayspec_import_spec(path: str) -> Any:
        """Replace the whole session state with a snapshot file; current objects are discarded.

        Refused while a sampling job runs, and (outside repair mode) when a
        data file of the snapshot is missing or changed.
        """

        return _call(holder.require().import_spec, path)

    return server
