"""The bayspec MCP server: thin tool wrappers around :class:`bayspec.session.Session`.

Each tool calls one session operation and returns its envelope
``{'result', 'checks', 'next', 'files'}``, with ``next`` naming MCP tools.
Tools that draw a figure also return the PNG so it shows inline. Errors
reach the client as one readable line plus a hint, never a traceback.

Tool parameters carry type hints because FastMCP builds each tool's JSON
schema from them; the rest of bayspec stays untyped.
"""

import os
from typing import Any

from mcp.server.fastmcp import FastMCP, Image
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations

from ..model.local import local_models
from ..session import Session, list_skill_topics, read_skill
from ..session.data import inspect_files
from ..session.errors import explain_error
from ..session.model import describe_model, list_local_models, list_prior_names
from ..session.session import resolve_path

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
WRITING = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
DESTRUCTIVE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)
TOOL_PREFIX = 'bayspec_'


class _SessionHolder:
    """Hold the server's single open session and the allowed root directory."""

    def __init__(self, root_dir):

        self.root_dir = None if root_dir is None else os.path.realpath(os.path.expanduser(root_dir))
        self.session = None
        self.startup_error = None

    def open(self, workdir):
        """Open ``workdir``, closing any other session that was open before.

        Reopening the directory of the current session returns that session,
        since its lock is already held by this process.
        """

        if self.session is not None:
            same = os.path.realpath(os.path.abspath(os.path.expanduser(workdir)))
            if same == os.path.realpath(self.session.workdir):
                return self.session
        new_session = Session.open(workdir, root_dir=self.root_dir)
        if self.session is not None:
            self.session.close()
        self.session = new_session
        self.startup_error = None

        return new_session

    def require(self):
        """Return the open session, or refuse with a pointer to ``open_session``."""

        if self.session is None:
            reason = 'no open session'
            if self.startup_error is not None:
                reason = f'the startup session could not be opened ({self.startup_error})'
            raise ToolError(
                f'{reason}: call {TOOL_PREFIX}open_session with a working directory first'
            )

        return self.session


def _envelope(result):
    """Wrap a plain result in the standard envelope."""

    return {'result': result, 'checks': [], 'next': [], 'files': []}


def _prefix_next(envelope):
    """Rename suggested next operations to their MCP tool names."""

    return {**envelope, 'next': [TOOL_PREFIX + op for op in envelope['next']]}


def _with_image(envelope):
    """Return ``[envelope, Image]`` when the envelope lists a PNG, else the envelope."""

    pngs = [f for f in envelope['files'] if f.endswith('.png')]
    if not pngs:
        return envelope

    return [envelope, Image(path=pngs[-1])]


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


def build_server(workdir=None, root_dir=None):
    """Build the bayspec FastMCP server.

    Args:
        workdir: Working directory to open at startup, or ``None`` to wait
            for ``bayspec_open_session``.
        root_dir: Directory every data, workdir and export path must stay
            inside; ``None`` means no restriction.

    Returns:
        A ``FastMCP`` instance whose instructions are the skill protocol.
    """

    server = FastMCP(name='bayspec', instructions=read_skill('protocol'))
    holder = _SessionHolder(root_dir)
    if workdir is not None:
        try:
            holder.open(workdir)
        except Exception as exc:
            # report on the first tool call: a raise here kills the server before the handshake
            holder.startup_error = explain_error(exc)['error']

    def tool(annotations):

        return server.tool(annotations=annotations)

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

        return _call(lambda: _envelope(Session.capabilities()))

    @tool(READ_ONLY)
    def bayspec_get_guide(topic: str = 'protocol') -> Any:
        """Return one section of the bayspec working guide (e.g. 'protocol')."""

        return _call(
            lambda: _envelope(
                {'topic': topic, 'topics': list_skill_topics(), 'text': read_skill(topic)}
            )
        )

    @tool(DESTRUCTIVE)
    def bayspec_delete_object(name: str) -> Any:
        """Delete a data unit, data container, model, inference or fit result by name."""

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
            resolved = resolve_path(path, base, holder.root_dir)
            return _envelope(inspect_files(resolved))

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

        return _with_image(_call(holder.require().describe_data, name))

    # ---- models ----

    @tool(READ_ONLY)
    def bayspec_list_models(kind: str | None = None, keyword: str | None = None) -> Any:
        """List bayspec's local models; kind is 'add', 'mul' or 'math', keyword filters names."""

        return _call(lambda: _envelope(list_local_models(kind, keyword)))

    @tool(READ_ONLY)
    def bayspec_list_priors() -> Any:
        """List prior distributions usable in update_params, e.g. unif, norm, truncnorm."""

        return _call(lambda: _envelope(list_prior_names()))

    @tool(READ_ONLY)
    def bayspec_describe_model(name: str) -> Any:
        """Show a model's components, parameters (addresses, values, priors) and configs.

        name may be a session model or a local model kind such as 'cpl'.
        """

        if holder.session is not None:
            return _call(holder.session.describe_model, name)

        def describe_kind():

            if name not in local_models:
                raise ValueError(f'unknown model kind {name!r}; call {TOOL_PREFIX}list_models')
            return _envelope(describe_model(local_models[name]()))

        return _call(describe_kind)

    @tool(WRITING)
    def bayspec_build_model(name: str, expr: str) -> Any:
        """Build a named model from an expression such as 'cpl', 'band' or 'tbabs*(cpl+bb)'.

        Names in expr refer to existing session models (shared) or to local
        model kinds (new instances); repeated kinds get keys cpl, cpl_2, ...
        """

        return _call(holder.require().build_model, name, expr)

    @tool(WRITING)
    def bayspec_update_params(
        changes: list[dict[str, Any]], links: list[list[str]] | None = None
    ) -> Any:
        """Change parameters in one atomic batch: values, priors, frozen flags, configs, links.

        Each change has 'address' ('model/component/label' or 'unit/label',
        e.g. 'm1/cpl/alpha', 'me/sf') and any of 'value', 'prior'
        ({"name": "unif", "args": [-2, 1]}), 'frozen' (bool) or 'cfg'.
        links lists address groups to tie together. Relay every warn check.
        """

        return _call(holder.require().update_params, changes, links=links)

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
            try:
                figure = session.plot(fitted['result']['name'], kind='spectrum', style='CE')
            except Exception as exc:
                # the fit is already committed; report the plot failure instead of losing it
                message = f'the fit succeeded but its plot failed: {exc}'
                fitted['checks'].append(
                    {'level': 'warn', 'code': 'plot_failed', 'message': message}
                )
                return fitted
            fitted['files'] += figure['files']
            return fitted

        return _with_image(_call(fit_and_plot))

    # ---- results ----

    @tool(WRITING)
    def bayspec_plot(target: str, kind: str = 'spectrum', style: str = 'CE') -> Any:
        """Draw and save a figure (PDF, PNG, HTML, JSON under figures/); the PNG is shown inline.

        kind 'data' (style CC, CE) takes a data container or unit; 'spectrum'
        (CC, CE, NE, Fv, ENE, vFv, EENE) an inference or fit result; 'model'
        (NE, Fv, ENE, vFv, EENE, NoU) a model, inference or fit result.
        """

        return _with_image(_call(holder.require().plot, target, kind=kind, style=style))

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
        """Replace the whole session state with a snapshot file; current objects are discarded."""

        return _call(holder.require().import_spec, path)

    return server
