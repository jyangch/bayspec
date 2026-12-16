"""The :class:`Session`: one working directory, one snapshot, many operations.

Every mutating operation follows the same commit rule: copy the snapshot,
edit the copy, rebuild every bayspec object from it, and only when that
succeeds swap in both the new snapshot and the new objects and write
``session.json``. A failed operation therefore leaves the session exactly
as it was, and the live objects always equal what a reopen would rebuild.
A full rebuild of a two-detector session takes about 10 ms.

Working directory layout::

    session.json     current snapshot (atomic writes)
    history.jsonl    append-only log of mutating operations
    figures/ exports/ results/
    .lock            exclusive flock held while the session is open
"""

import copy
from datetime import datetime, timezone
import fcntl
import importlib.util
import json
import os
import shutil
import threading
import time
from types import MappingProxyType

import numpy as np

from ..__info__ import __version__
from ..data import Data, DataUnit
from ..infer import BayesInfer, Infer, MaxLikeFit
from ..model.local import local_models
from ..util.plot import _CTS_STYLES, _FIT_STYLES, _MODEL_STYLES, Plot
from . import infer as infer_ops, job, result as result_ops
from .check import check_data_unit, check_statistic, has_block, make_check
from .data import build_data_unit, describe_data_unit, inspect_files, split_row_suffix
from .model import (
    apply_changes,
    apply_links,
    build_model_from_expr,
    canonical_address,
    describe_model,
    expr_names,
    list_local_models,
    list_param_addresses,
    list_param_owners,
    list_prior_names,
    resolve_param,
)
from .plot import render
from .script import spec_to_script
from .snapshot import (
    check_name,
    fit_hash,
    fit_sections,
    hash_file,
    new_spec,
    parse_address,
    validate_spec,
)

_FILE_KEYS = ('src', 'bkg', 'rsp', 'rmf', 'arf')
_KIND_KEYS = ('data_units', 'data', 'models', 'infers')
_NAME_KINDS = (*_KIND_KEYS, 'results')
_PLOT_STYLES = MappingProxyType(
    {
        'data': _CTS_STYLES,
        'spectrum': _FIT_STYLES,
        'model': _MODEL_STYLES,
        'corner': ('default',),
    }
)
_BARE_MODEL_RANGE = (1.0, 1e4)  # keV, grid for a model drawn without data


def resolve_path(path, base_dir, root_dir=None, must_exist=True, allow_row=False):
    """Resolve a user path, keeping a ``:ii`` row suffix of a spectral file.

    ``~`` is expanded and relative paths are taken from ``base_dir``. Only
    spectral files (``allow_row=True``) carry a row suffix; any other path
    keeps a trailing ``:ii`` as part of its name.

    Args:
        path: Path as the user wrote it.
        base_dir: Directory relative paths start from.
        root_dir: Directory every resolved path must stay inside, or ``None``.
        must_exist: Require the file or directory to exist.
        allow_row: Split off and re-attach a ``:ii`` row suffix.

    Returns:
        The absolute path, with the row suffix re-attached.

    Raises:
        FileNotFoundError: If ``must_exist`` and the path is missing.
        ValueError: If the path leaves ``root_dir``.
    """

    file_path, row = split_row_suffix(str(path)) if allow_row else (str(path), None)
    file_path = os.path.expanduser(file_path)
    if not os.path.isabs(file_path):
        file_path = os.path.join(base_dir, file_path)
    file_path = os.path.abspath(file_path)

    if root_dir is not None:
        # realpath on both sides: macOS reports /var as /private/var, and links may lead out
        real, real_root = os.path.realpath(file_path), os.path.realpath(root_dir)
        if os.path.commonpath([real, real_root]) != real_root:
            raise ValueError(f'path {file_path} is outside the allowed root folder {real_root}')
    if must_exist and not os.path.exists(file_path):
        raise FileNotFoundError(2, 'No such file or directory', file_path)

    return file_path if row is None else f'{file_path}:{row}'


def resolve_workdir(workdir, root_dir=None):
    """Resolve a session folder the way every entry point does.

    A relative folder is taken from ``root_dir`` when one is set, as for
    the paths of ``inspect_files`` before a session is open, and from the
    current directory otherwise; a client may start the server anywhere.

    Args:
        workdir: Folder as the user wrote it.
        root_dir: Directory the folder must stay inside, or ``None``.

    Returns:
        The absolute folder path.

    Raises:
        ValueError: If the folder leaves ``root_dir``.
    """

    root_dir = None if root_dir is None else os.path.realpath(os.path.expanduser(root_dir))
    base_dir = os.getcwd() if root_dir is None else root_dir

    return resolve_path(workdir, base_dir, root_dir, must_exist=False)


def verify_files(name, entry):
    """Check that every file of a data-unit entry exists and is unchanged."""

    for key in _FILE_KEYS:
        if not entry.get(key):
            continue
        path = split_row_suffix(entry[key])[0]
        if not os.path.exists(path):
            raise ValueError(f'data unit {name!r}: file {path} is missing')
        expected = entry.get('hashes', {}).get(key)
        if expected is not None and hash_file(path) != expected:
            raise ValueError(f'data unit {name!r}: file {path} changed since it was added')


def build_objects(spec):
    """Rebuild every bayspec object a snapshot describes.

    Shared by the session and the sampling worker, so both build the same
    objects from the same snapshot.

    Order: data units (files verified), data containers, models in
    insertion order (later expressions may name earlier models),
    configs, parameter links, parameter settings, inferences. Links go
    before settings so a setting made on any linked parameter applies
    to its whole group.

    Returns:
        Dict with ``data_units``, ``data``, ``models`` and ``infers`` (lists
        of ``(Data, model)`` pairs).

    Raises:
        ValueError: If a data file is missing or changed, or an object
            cannot be built.
    """

    units = {}
    for name, entry in spec['data_units'].items():
        verify_files(name, entry)
        units[name] = build_data_unit(entry)
    data = {name: Data([(u, units[u]) for u in names]) for name, names in spec['data'].items()}

    models = {}
    for name, entry in spec['models'].items():
        models[name] = build_model_from_expr(entry['expr'], models)

    cfg_changes = [{'address': a, 'cfg': v} for a, v in spec['cfgs'].items()]
    apply_changes(models, units, cfg_changes)
    apply_links(models, units, spec['links'])
    par_changes = [{'address': a, **state} for a, state in spec['params'].items()]
    apply_changes(models, units, par_changes)

    infers = {
        name: [(data[d], models[m]) for d, m in entry['pairs']]
        for name, entry in spec['infers'].items()
    }

    return {'data_units': units, 'data': data, 'models': models, 'infers': infers}


class Session:
    """A fitting session bound to one working directory.

    Construct with :meth:`open`; call :meth:`close` to release the
    directory lock. Every public operation returns an envelope
    ``{'result', 'checks', 'next', 'files'}``: the operation's result, check
    records to relay (see :mod:`bayspec.session.check`), suggested next
    operations, and files written.
    """

    _NEXT = MappingProxyType(
        {
            'open': ('inspect_files', 'add_data_unit'),
            'inspect_files': ('add_data_unit',),
            'add_data_unit': ('build_data',),
            'build_data': ('describe_data', 'list_models', 'build_model'),
            'build_model': ('describe_model', 'update_params', 'setup_infer'),
            'update_params': ('setup_infer', 'preview_fit'),
            'setup_infer': ('preview_fit', 'run_maxlike'),
            'preview_fit': ('update_params', 'run_maxlike'),
            'run_maxlike': ('plot', 'export_script'),
            'plot': ('export_script',),
            'import_spec': ('get_session',),
            'plan_sampling': ('start_sampling',),
            'start_sampling': ('check_job',),
            'check_job': ('check_job',),
        }
    )

    # seconds start_sampling(wait=True) waits for a job before returning
    _START_WAIT_S = 30

    # fields of a data-unit entry that change a likelihood
    _FINGERPRINT_KEYS = ('hashes', 'notc', 'grpg', 'stat', 'weight')

    _FLUX_UNITS = MappingProxyType({'erg': 'erg cm^-2 s^-1', 'pht': 'photons cm^-2 s^-1'})
    _EXPORT_FORMATS = MappingProxyType({'csv': '.csv', 'json': '.json', 'latex': '.tex'})

    # workdir entries that exports must never replace
    _RESERVED_FILES = ('session.json', 'history.jsonl', '.lock')
    _RESERVED_FOLDERS = ('jobs', 'results')

    def __init__(self, workdir, root_dir, lock_fd):
        """Hold an opened, locked working directory; use :meth:`open` instead."""

        self._workdir = workdir
        self._root_dir = root_dir
        self._lock_fd = lock_fd
        self._mutex = threading.Lock()
        self._spec = new_spec()
        self._objects = build_objects(self._spec)
        self._results = {}
        self._problems = {}

    @classmethod
    def open(cls, workdir, root_dir=None):
        """Open (or create) the session in ``workdir`` and lock it.

        Args:
            workdir: Working directory; created with ``figures/``,
                ``exports/`` and ``results/`` when missing. A relative
                path starts at ``root_dir`` when one is set.
            root_dir: Optional directory every data or export path must stay
                inside; ``None`` means no restriction.

        Returns:
            The opened :class:`Session`, rebuilt from ``session.json`` when
            the directory already holds one.

        Raises:
            ValueError: If another process holds the session, the workdir
                or a data path is outside ``root_dir``, or the saved snapshot
                is invalid. Missing or changed data files do not raise: the
                session opens for repair and :meth:`status` lists them.
        """

        root_dir = None if root_dir is None else os.path.realpath(os.path.expanduser(root_dir))
        workdir = resolve_workdir(workdir, root_dir)
        for sub in ('', 'figures', 'exports', 'results'):
            os.makedirs(os.path.join(workdir, sub), exist_ok=True)

        lock_fd = os.open(os.path.join(workdir, '.lock'), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(lock_fd)
            raise ValueError(
                f'session is locked by another process (or another open Session): {workdir}'
            ) from None

        try:
            session = cls(workdir, root_dir, lock_fd)
            spec_path = os.path.join(workdir, 'session.json')
            if os.path.exists(spec_path):
                with open(spec_path) as f:
                    spec = json.load(f)
                validate_spec(spec)
                session._check_spec_paths(spec)
                session._problems = session._file_problems(spec)
                if not session._problems:
                    session._objects = build_objects(spec)
                session._spec = spec
        except BaseException:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
            raise

        return session

    def close(self):
        """Release the working-directory lock; the session must not be used afterwards."""

        if self._lock_fd is not None:
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            os.close(self._lock_fd)
            self._lock_fd = None

    @property
    def workdir(self):
        """Absolute path of the working directory."""

        return self._workdir

    @property
    def in_repair_mode(self):
        """Whether the session opened with data units it could not rebuild."""

        return bool(self._problems)

    def check_files(self):
        """Return ``{unit: message}`` for data units whose files are now missing or changed.

        The snapshot is not touched; reopen the session to enter repair mode.
        """

        return self._file_problems(self._spec)

    # ---- rebuild ----

    def _file_problems(self, spec):
        """Return ``{unit: message}`` for data units that cannot be rebuilt as saved.

        A unit has a problem when a file is missing or changed, or when its
        statistic is blocked for its inputs (``cstat`` without a background).
        """

        problems = {}
        for name, entry in spec['data_units'].items():
            try:
                verify_files(name, entry)
            except ValueError as exc:
                problems[name] = str(exc)
                continue
            blocks = [c['message'] for c in check_statistic(entry) if c['level'] == 'block']
            if blocks:
                problems[name] = f'data unit {name!r}: ' + '; '.join(blocks)

        return problems

    def _require_healthy(self):
        """Refuse a step while data files of the session are missing or changed.

        Raises:
            ValueError: Naming each broken data unit and how to repair it.
        """

        if self._problems:
            raise ValueError(
                'session needs repair before this step: '
                + '; '.join(self._problems.values())
                + '. Re-add each listed data unit with add_data_unit at its new path, '
                'or delete it'
            )

    def _check_spec_paths(self, spec):
        """Make every data path of ``spec`` absolute, inside the root directory.

        A relative path is taken from the workdir and stored resolved, so
        the files read are the ones checked against the root, whatever the
        current directory.

        Raises:
            ValueError: If a data path leaves the root directory.
        """

        for entry in spec['data_units'].values():
            for key in _FILE_KEYS:
                if entry.get(key):
                    entry[key] = resolve_path(
                        entry[key], self._workdir, self._root_dir, must_exist=False, allow_row=True
                    )

    def _check_result_paths(self, spec):
        """Require the sampler files of an imported posterior result inside this session.

        Only ``import_spec`` checks this; a session folder moved as a whole
        still opens, and its posterior results report missing files when read.
        """

        workdir = os.path.realpath(self._workdir)
        for name, entry in spec['results'].items():
            if entry['kind'] != 'posterior':
                continue
            if not os.path.isabs(entry['savepath']):
                raise ValueError(
                    f'result {name!r}: sampler files {entry["savepath"]} should be an absolute path'
                )
            savepath = os.path.realpath(entry['savepath'])
            if os.path.commonpath([savepath, workdir]) != workdir:
                raise ValueError(
                    f'result {name!r}: sampler files {entry["savepath"]} should be inside '
                    f'the session folder {self._workdir}'
                )

    def _commit(self, op, args, candidate):
        """Rebuild from ``candidate``, persist it, then swap it in.

        Nothing live changes until ``session.json`` holds the candidate, so
        a candidate that cannot be built or written leaves memory and disk
        as they were.

        While the session is under repair (data files missing or changed at
        open), a candidate that still has broken units is saved after a
        trial build of everything those units do not touch; the first
        candidate without them is rebuilt in full and ends the repair.

        Returns:
            The live objects after the commit.

        Raises:
            ValueError: If the candidate cannot be built or is not plain JSON.
        """

        problems = self._file_problems(candidate) if self._problems else {}
        if problems:
            build_objects(self._without_units(candidate, problems))
            objects = self._objects
        else:
            objects = build_objects(candidate)
        self._save(candidate)
        self._spec, self._objects, self._problems = candidate, objects, problems
        self._log(op, args)

        return objects

    @staticmethod
    def _without_units(spec, broken):
        """Return a copy of ``spec`` without ``broken`` data units and everything using them."""

        trial = copy.deepcopy(spec)
        for unit in broken:
            del trial['data_units'][unit]
        trial['data'] = {d: u for d, u in trial['data'].items() if not set(u) & set(broken)}
        trial['infers'] = {
            i: e
            for i, e in trial['infers'].items()
            if all(d in trial['data'] for d, _ in e['pairs'])
        }
        trial['params'] = {
            a: s for a, s in trial['params'].items() if parse_address(a)[1] not in broken
        }
        trial['links'] = [
            g for g in trial['links'] if all(parse_address(a)[1] not in broken for a in g)
        ]

        return trial

    def _save(self, spec):
        """Write ``spec`` to ``session.json`` atomically.

        Raises:
            ValueError: If ``spec`` holds a value that is not plain JSON;
                ``session.json`` is then left as it was.
        """

        try:
            text = json.dumps(spec, indent=4, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'session state should hold plain JSON values only: {exc}') from None
        path = os.path.join(self._workdir, 'session.json')
        tmp = path + '.tmp'
        with open(tmp, 'w') as f:
            f.write(text)
        os.replace(tmp, path)

    def _log(self, op, args):
        """Append one entry to ``history.jsonl``."""

        now = datetime.now(timezone.utc).isoformat()  # noqa: UP017 (datetime.UTC needs 3.11)
        entry = {'time': now, 'op': op, 'args': args}
        with open(os.path.join(self._workdir, 'history.jsonl'), 'a') as f:
            f.write(json.dumps(entry, default=str) + '\n')

    def _envelope(self, op, result, checks=(), files=()):

        return {
            'result': result,
            'checks': list(checks),
            'next': list(self._NEXT.get(op, [])),
            'files': list(files),
        }

    # ---- names and paths ----

    def _kind_of(self, name):
        """Return the snapshot section holding ``name``, or ``None``."""

        for kind in _NAME_KINDS:
            if name in self._spec[kind]:
                return kind

        return None

    def _check_new_name(self, name, kind):
        """Validate a new object name; replacing an object of the same kind is allowed.

        A running or finished sampling job also holds its name, for objects
        and maximum-likelihood results alike: it becomes a posterior result of
        that name once registered.
        """

        check_name(name)
        existing = self._kind_of(name)
        if existing is not None and existing != kind:
            raise ValueError(f'name {name!r} is already used by an object in {existing}')
        status = job.read_raw_status(job.job_dir_of(self._workdir, name))
        if status is not None and status['state'] in ('running', 'done'):
            raise ValueError(f'job {name!r} is {status["state"]}; choose another name')

    def _require(self, kind, name):
        """Raise a readable error when ``name`` is not an object of ``kind``."""

        if name not in self._spec[kind]:
            known = ', '.join(self._spec[kind]) or 'none'
            raise ValueError(f'unknown {kind[:-1].replace("_", " ")} {name!r}; known: {known}')

    def _resolve_path(self, path, must_exist=True, allow_row=False):
        """Resolve a user path against the workdir (see :func:`resolve_path`)."""

        return resolve_path(path, self._workdir, self._root_dir, must_exist, allow_row)

    # ---- read-only operations ----

    @staticmethod
    def capabilities():
        """Report optional samplers and plotting backends available here.

        Returns:
            Dict with ``samplers`` (name -> installed), ``kaleido``,
            ``cpu_count`` and ``bayspec_version``.
        """

        return {
            'samplers': infer_ops.installed_samplers(),
            'kaleido': importlib.util.find_spec('kaleido') is not None,
            'cpu_count': os.cpu_count() or 1,
            'bayspec_version': __version__,
        }

    def status(self, op='status'):
        """Summarise the session: objects by kind, results and recent history.

        Args:
            op: Operation the summary answers; ``'open'`` suggests the first
                data steps as ``next``.
        """

        history = []
        path = os.path.join(self._workdir, 'history.jsonl')
        if os.path.exists(path):
            with open(path) as f:
                history = [json.loads(line) for line in f.readlines()[-10:]]

        result = {
            'workdir': self._workdir,
            'bayspec_version': __version__,
            'objects': {kind: list(self._spec[kind]) for kind in _KIND_KEYS},
            'results': list(self._spec['results']),
            'jobs': [{'job_id': j, 'state': s['state']} for j, s in self._read_jobs().items()],
            'history': history,
        }

        if not self._problems:
            return self._envelope(op, result)
        checks = [
            make_check(
                'block',
                'data_file_problem',
                f'{message}; re-add {name!r} with add_data_unit at the new path, or delete it',
            )
            for name, message in self._problems.items()
        ]
        envelope = self._envelope(op, result, checks)
        envelope['next'] = ['add_data_unit', 'delete_object', 'import_spec']

        return envelope

    def inspect_files(self, path):
        """Describe spectral files at ``path`` and propose pairings (see ``data.inspect_files``)."""

        resolved = self._resolve_path(path, allow_row=True)

        return self._envelope('inspect_files', inspect_files(resolved))

    def describe_data(self, name):
        """Summarise a data container or a single data unit."""

        self._require_healthy()
        if name in self._spec['data_units']:
            units = [name]
        else:
            self._require('data', name)
            units = self._spec['data'][name]
        objects = self._objects['data_units']
        result = {u: describe_data_unit(objects[u]) for u in units}
        files = self.plot(name, kind='data', style='CE')['files']

        return self._envelope('describe_data', result, files=files)

    def list_models(self, kind=None, keyword=None):
        """List local model kinds (see ``model.list_local_models``)."""

        return self._envelope('list_models', list_local_models(kind, keyword))

    def list_priors(self):
        """List prior distribution names."""

        return self._envelope('list_priors', list_prior_names())

    def describe_model(self, name):
        """Describe a session model, or a fresh instance of a local model kind."""

        if name in self._spec['models']:
            self._require_healthy()
            description = describe_model(self._objects['models'][name], name)
        elif name in local_models:
            description = describe_model(local_models[name]())
        else:
            raise ValueError(f'unknown model {name!r}; not a session model nor a local model kind')

        return self._envelope('describe_model', description)

    # ---- mutating operations ----

    def add_data_unit(
        self,
        name,
        src,
        bkg=None,
        rsp=None,
        rmf=None,
        arf=None,
        notc=None,
        stat='pgstat',
        grpg=None,
        rebn=None,
        time=None,
        weight=1,
    ):
        """Add or replace a data unit.

        Paths may be relative to the workdir, start with ``~``, and carry a
        type II row as ``"path:ii"``. Each file is recorded with its
        absolute path and SHA-256 hash.

        Args:
            name: Unit name (identifier-like).
            src, bkg, rsp, rmf, arf: Spectrum and response files.
            notc: Noticed energy range(s) in keV, ``[lo, hi]`` or a list of them.
            stat: Fit statistic, e.g. ``'pgstat'``, ``'cstat'``, ``'chi2'``.
            grpg, rebn: bayspec grouping and rebinning settings.
            time: Spectrum time in s, scalar or ``[t1, t2]``.
            weight: Statistic weight of this unit.

        Raises:
            ValueError: On a bad name or a blocking data check.
            FileNotFoundError: If a file is missing.
        """

        with self._mutex:
            self._check_new_name(name, 'data_units')
            if rsp is not None and arf is not None:
                raise ValueError(
                    'rsp already includes the effective area, so bayspec would ignore arf; '
                    'pass the matrix as rmf together with arf, or drop arf'
                )
            files = {'src': src, 'bkg': bkg, 'rsp': rsp, 'rmf': rmf, 'arf': arf}
            entry = {
                k: self._resolve_path(v, allow_row=True) for k, v in files.items() if v is not None
            }
            entry['hashes'] = {k: hash_file(split_row_suffix(v)[0]) for k, v in entry.items()}
            settings = {'notc': notc, 'stat': stat, 'grpg': grpg, 'rebn': rebn, 'time': time}
            entry.update({k: v for k, v in settings.items() if v is not None})
            entry['weight'] = weight

            unit = build_data_unit(entry)
            checks = check_data_unit(unit, entry)
            if has_block(checks):
                raise ValueError('; '.join(c['message'] for c in checks if c['level'] == 'block'))

            candidate = copy.deepcopy(self._spec)
            candidate['data_units'][name] = entry
            self._commit('add_data_unit', {'name': name, **files, **settings}, candidate)
            result = {'name': name, **describe_data_unit(unit)}

        return self._envelope('add_data_unit', result, checks)

    def build_data(self, name, units):
        """Combine data units into a named data container.

        Args:
            name: Container name.
            units: Non-empty list of data-unit names.
        """

        self._require_healthy()
        with self._mutex:
            self._check_new_name(name, 'data')
            if not isinstance(units, (list, tuple)) or not units:
                raise ValueError('units should be a non-empty list of data-unit names')
            for unit in units:
                self._require('data_units', unit)
            candidate = copy.deepcopy(self._spec)
            candidate['data'][name] = list(units)
            self._commit('build_data', {'name': name, 'units': list(units)}, candidate)

        return self._envelope('build_data', {'name': name, 'units': list(units)})

    def build_model(self, name, expr):
        """Build a named model from an expression such as ``'tbabs*(cpl+bb)'``.

        Names in ``expr`` refer to session models (shared instances) or to
        local model kinds (new instances).
        """

        self._require_healthy()
        with self._mutex:
            self._check_new_name(name, 'models')
            if name in self._spec['models']:
                raise ValueError(
                    f'model {name!r} already exists; delete it first or pick a new name'
                )
            candidate = copy.deepcopy(self._spec)
            candidate['models'][name] = {'expr': expr}
            objects = self._commit('build_model', {'name': name, 'expr': expr}, candidate)
            result = {'name': name, **describe_model(objects['models'][name], name)}

        return self._envelope('build_model', result)

    def update_params(self, changes, links=None, unlinks=None):
        """Change parameter values, priors, frozen flags, configs and links.

        Args:
            changes: List of dicts with ``address`` and any of ``value``,
                ``prior`` (``{'name', 'args'}``), ``frozen`` and ``cfg``.
                Addresses: ``'<model>/<component>/<label>'`` or
                ``'<unit>/<label>'``; labels may be written loosely
                (``alpha``, ``logEp``).
            links: Optional list of address groups to link together. A group
                equal (as a set) to an existing one is skipped.
            unlinks: Optional list of addresses to take out of their link
                group; each keeps the group's current value, prior and
                frozen flag. Applied after ``links``.

        Returns:
            Envelope whose result lists the canonical addresses changed.
        """

        self._require_healthy()
        with self._mutex:
            links = list(links or [])
            unlinks = list(unlinks or [])
            trial = build_objects(self._spec)
            models, units = trial['models'], trial['data_units']
            checks = apply_changes(models, units, changes)
            owners = list_param_owners(models, units)

            candidate = copy.deepcopy(self._spec)
            touched = []
            for change in changes:
                if 'cfg' in change:
                    address = canonical_address(models, units, change['address'], cfg=True)
                    candidate['cfgs'][address] = change['cfg']
                else:
                    address = owners[id(resolve_param(models, units, change['address']))]
                    state = candidate['params'].pop(address, {})
                    state.update({k: v for k, v in change.items() if k != 'address'})
                    candidate['params'][address] = state
                touched.append(address)

            if any('cfg' in change for change in changes):
                checks.extend(self._drop_stale_settings(candidate, models, units))

            new_links = []
            for group in links:
                canonical = list(dict.fromkeys(canonical_address(models, units, a) for a in group))
                known = [set(g) for g in candidate['links'] + new_links]
                if len(canonical) > 1 and set(canonical) not in known:
                    new_links.append(canonical)
            before = self._link_settings(models, units, new_links)
            apply_links(models, units, new_links)
            checks.extend(self._replaced_link_checks(before, models, units, new_links))
            for canonical in new_links:
                candidate['links'].append(canonical)
                self._store_linked_state(candidate, models, units, owners, canonical)
            if unlinks:
                self._unlink(candidate, models, units, unlinks)

            checks.extend(self._stale_result_checks(touched))
            args = {'changes': changes, 'links': links, 'unlinks': unlinks}
            self._commit('update_params', args, candidate)

        result = {'changed': touched, 'links': new_links, 'unlinked': unlinks}

        return self._envelope('update_params', result, checks)

    @staticmethod
    def _link_settings(models, units, groups):
        """Return ``{address: (value, prior, frozen)}`` for every member of ``groups``."""

        settings = {}
        for group in groups:
            for address in group:
                par = resolve_param(models, units, address)
                settings[address] = (par.val, par.prior_info, par.frozen)

        return settings

    @classmethod
    def _replaced_link_checks(cls, before, models, units, groups):
        """Warn about link members whose value, prior or frozen flag the link replaced.

        ``Par.link`` gives a group its first member's value and prior, and
        freezes it if any member was frozen, so the other members' own
        settings are lost without this warning.
        """

        after = cls._link_settings(models, units, groups)
        checks = []
        for group in groups:
            replaced = []
            for address in group:
                if before[address] == after[address]:
                    continue
                changes = [
                    f'{field} {old} -> {new}'
                    for field, old, new in zip(
                        ('value', 'prior', 'frozen'), before[address], after[address], strict=True
                    )
                    if old != new
                ]
                replaced.append(f'{address} ({", ".join(changes)})')
            if replaced:
                message = f'the link group led by {group[0]} now shares one setting: ' + '; '.join(
                    replaced
                )
                checks.append(make_check('warn', 'link_settings_replaced', message))

        return checks

    def _unlink(self, candidate, models, units, addresses):
        """Take ``addresses`` out of their link groups in ``candidate``.

        Each unlinked parameter, and each remaining member of its group, gets
        a copy of the group's setting under its new owner address, so values,
        priors and frozen flags do not change.

        Raises:
            ValueError: If an address is not in any link group.
        """

        owners = list_param_owners(models, units)
        leaving = {}
        for address in addresses:
            canonical = canonical_address(models, units, address)
            group = next((g for g in candidate['links'] if canonical in g), None)
            if group is None:
                raise ValueError(f'{canonical} is not linked to any parameter')
            leaving.setdefault(id(group), (group, []))[1].append(canonical)

        # read each group's state once, before any group changes
        affected = {}
        for group, members in leaving.values():
            first = resolve_param(models, units, group[0])
            state = candidate['params'].pop(owners[id(first)], None)
            if state is None:
                state = {'value': first.val, 'frozen': first.frozen}
            for member in group:
                affected[member] = state
            for member in dict.fromkeys(members):
                group.remove(member)
        candidate['links'] = [g for g in candidate['links'] if len(g) > 1]

        trial = build_objects(candidate)
        new_owners = list_param_owners(trial['models'], trial['data_units'])
        for member, state in affected.items():
            par = resolve_param(trial['models'], trial['data_units'], member)
            candidate['params'][new_owners[id(par)]] = copy.deepcopy(state)

    @staticmethod
    def _drop_stale_settings(candidate, models, units):
        """Drop settings whose parameter a config change removed, with a warning.

        A config such as ``vfv_peak`` swaps a component's parameter table
        (``log$E_p$`` becomes ``log$E_c$``); settings and links that name a
        parameter of the old table no longer apply.
        """

        def resolves(address):

            try:
                resolve_param(models, units, address)
            except ValueError:
                return False
            return True

        stale = [a for a in candidate['params'] if not resolves(a)]
        for address in stale:
            del candidate['params'][address]
        kept = [g for g in candidate['links'] if all(resolves(a) for a in g)]
        stale += [a for g in candidate['links'] if g not in kept for a in g]
        candidate['links'] = kept
        if not stale:
            return []

        message = (
            'the config change removed parameters, so their settings were dropped: '
            + ', '.join(dict.fromkeys(stale))
        )

        return [make_check('warn', 'settings_dropped', message)]

    @staticmethod
    def _store_linked_state(candidate, models, units, owners_before, group):
        """Store a new link group's setting once, under the group's owner address.

        ``Par.link`` gives the whole group the first member's value, prior
        and frozen flag (frozen if any member was), so the members' earlier
        settings are replaced by one setting that reproduces that state.
        """

        pars = [resolve_param(models, units, a) for a in group]
        before = {owners_before[id(par)] for par in pars}
        source_prior = candidate['params'].get(owners_before[id(pars[0])], {}).get('prior')
        for address in before:
            candidate['params'].pop(address, None)
        owner = list_param_owners(models, units)[id(pars[0])]
        state = {'value': pars[0].val, 'frozen': pars[0].frozen}
        if source_prior is not None:
            state['prior'] = source_prior
        candidate['params'][owner] = state

    def _stale_result_checks(self, addresses):
        """Warn when an edited object feeds an inference that already has a result."""

        names = {parse_address(a)[1] for a in addresses}
        checks = []
        for result_name, entry in self._spec['results'].items():
            used = set()
            for data_name, model_name in self._spec['infers'][entry['infer']]['pairs']:
                used.add(model_name)
                used.update(self._spec['data'][data_name])
            if names & used:
                checks.append(
                    {
                        'level': 'warn',
                        'code': 'result_stale',
                        'message': f'result {result_name!r} was computed before this change; '
                        're-run it to reflect the new settings',
                    }
                )

        return checks

    def setup_infer(self, name, pairs):
        """Pair data containers with models into a named inference.

        Args:
            name: Inference name.
            pairs: List of ``[data_name, model_name]``.

        Returns:
            Envelope whose result lists the free parameters with addresses.
        """

        self._require_healthy()
        with self._mutex:
            self._check_new_name(name, 'infers')
            if not isinstance(pairs, (list, tuple)) or not pairs:
                raise ValueError('pairs should be a non-empty list of [data_name, model_name]')
            for pair in pairs:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(f'each pair should be [data_name, model_name], got {pair!r}')
                self._require('data', pair[0])
                self._require('models', pair[1])
            candidate = copy.deepcopy(self._spec)
            candidate['infers'][name] = {'pairs': [list(p) for p in pairs]}
            self._commit('setup_infer', {'name': name, 'pairs': pairs}, candidate)
            result = {'name': name, 'free_params': self._free_params(name)}

        return self._envelope('setup_infer', result)

    def _free_params(self, infer_name):
        """Return ``[{'address', 'value', 'prior'}]`` for the free parameters of an inference."""

        pairs = self._spec['infers'][infer_name]['pairs']
        model_names = list(dict.fromkeys(m for _, m in pairs))
        unit_names = list(dict.fromkeys(u for d, _ in pairs for u in self._spec['data'][d]))
        rows = list_param_addresses(
            self._objects['models'], self._objects['data_units'], model_names, unit_names
        )

        return [
            {'address': address, 'value': par.val, 'prior': par.prior_info}
            for address, par in rows
            if not par.frozen
        ]

    def delete_object(self, name):
        """Delete a data unit, data container, model, inference or result.

        Settings stored for the object (parameters, configs, links) go with
        it; an inference also takes its results. A posterior result also
        takes its job directory, but the sampler files under ``results/``
        stay.

        Raises:
            ValueError: If the name is unknown, another object uses it, or a
                sampling job of it is running.
        """

        with self._mutex:
            kind = self._kind_of(name)
            if kind is None:
                raise ValueError(f'unknown object {name!r}')
            users = self._users_of(name, kind)
            if users:
                raise ValueError(f'{name!r} is used by {", ".join(users)}; delete those first')
            self._refuse_running_job(name, kind)

            candidate = copy.deepcopy(self._spec)
            del candidate[kind][name]
            survivors = {} if self._problems else self._unlinked_survivors(name)
            for section in ('params', 'cfgs'):
                for address in [a for a in candidate[section] if parse_address(a)[1] == name]:
                    del candidate[section][address]
            candidate['links'] = [
                g for g in candidate['links'] if all(parse_address(a)[1] != name for a in g)
            ]
            for address, state in survivors.items():
                candidate['params'][address] = state
            dropped = [name] if kind == 'results' else []
            if kind == 'infers':
                dropped = [r for r, e in candidate['results'].items() if e['infer'] == name]
                for result in dropped:
                    del candidate['results'][result]
            job_ids = [
                self._spec['results'][r]['job']
                for r in dropped
                if self._spec['results'][r]['kind'] == 'posterior'
            ]
            self._commit('delete_object', {'name': name}, candidate)
            for result in dropped:
                self._results.pop(result, None)
            for job_id in job_ids:
                shutil.rmtree(job.job_dir_of(self._workdir, job_id), ignore_errors=True)

        return self._envelope('delete_object', {'deleted': name, 'kind': kind})

    def _refuse_running_job(self, name, kind):
        """Refuse deleting an inference or result while one of its jobs runs."""

        if kind not in ('infers', 'results'):
            return
        for job_id, status in self._read_jobs().items():
            if status['state'] != 'running':
                continue
            infer = job.read_plan(job.job_dir_of(self._workdir, job_id))['infer']
            if name in (job_id, infer):
                raise ValueError(
                    f'sampling job {job_id!r} of {name!r} is running; cancel it with cancel_job first'
                )

    def _unlinked_survivors(self, name):
        """Return the settings that link-group survivors keep when ``name`` is deleted.

        Deleting an object breaks every link group it belongs to. Each
        remaining member then gets its own copy of the group's setting, so
        its value, prior and frozen flag do not change.
        """

        objects = self._objects
        owners = list_param_owners(objects['models'], objects['data_units'])
        survivors = {}
        for group in self._spec['links']:
            if all(parse_address(a)[1] != name for a in group):
                continue
            first = resolve_param(objects['models'], objects['data_units'], group[0])
            state = self._spec['params'].get(owners[id(first)])
            for address in group:
                if state is not None and parse_address(address)[1] != name:
                    survivors[address] = copy.deepcopy(state)

        return survivors

    def _users_of(self, name, kind):
        """List the objects that reference ``name``."""

        spec = self._spec
        if kind == 'data_units':
            return [d for d, units in spec['data'].items() if name in units]
        if kind == 'data':
            return [i for i, e in spec['infers'].items() if any(d == name for d, _ in e['pairs'])]
        if kind == 'models':
            users = [i for i, e in spec['infers'].items() if any(m == name for _, m in e['pairs'])]
            users += [
                m for m, e in spec['models'].items() if m != name and name in expr_names(e['expr'])
            ]
            return users

        return []

    def _export_target(self, path, extension, overwrite):
        """Resolve an export path and refuse to clobber session files or files outside it.

        Inside the workdir, the session's own files (``session.json``,
        ``history.jsonl``, ``.lock``) and the ``jobs/`` and ``results/``
        folders are reserved; any other file there may be replaced.

        Raises:
            ValueError: If the extension is not ``extension``, the path is
                reserved, or the file exists outside the workdir and
                ``overwrite`` is false.
        """

        target = self._resolve_path(path, must_exist=False)
        if not target.endswith(extension):
            raise ValueError(f'export path should end in {extension}, got {target}')
        workdir = os.path.realpath(self._workdir)
        real_target = os.path.realpath(target)
        inside = os.path.commonpath([real_target, workdir]) == workdir
        if inside:
            parts = os.path.relpath(real_target, workdir).split(os.sep)
            if parts[0] in self._RESERVED_FILES or parts[0] in self._RESERVED_FOLDERS:
                raise ValueError(
                    f'{target} is reserved for the session itself; export to exports/ or '
                    'another file'
                )
        if os.path.exists(target) and not inside and not overwrite:
            raise ValueError(f'{target} already exists; pass overwrite=true to replace it')
        os.makedirs(os.path.dirname(target), exist_ok=True)

        return target

    def export_spec(self, path, overwrite=False):
        """Write the current snapshot to a ``.json`` file (relative paths: workdir).

        Args:
            path: Target file.
            overwrite: Replace an existing file outside the workdir.
        """

        target = self._export_target(path, '.json', overwrite)
        with open(target, 'w') as f:
            json.dump(self._spec, f, indent=4)

        return self._envelope('export_spec', {'path': target}, files=[target])

    def _all_addresses(self):
        """Return every parameter address of the live objects, linked members included."""

        addresses = {
            f'{name}/{component}/{label}'
            for name, model in self._objects['models'].items()
            for component, params in model.pdicts.items()
            for label in params
        }
        addresses |= {
            f'{name}/{label}'
            for name, unit in self._objects['data_units'].items()
            for label in unit.params
        }

        return addresses

    def export_script(self, path=None, overwrite=False):
        """Write the session as a standalone bayspec script.

        Args:
            path: Target ``.py`` file, default ``exports/fit_script.py`` in the workdir.
            overwrite: Replace an existing file outside the workdir.

        Returns:
            Envelope whose ``files`` holds the script path.
        """

        self._require_healthy()
        target = self._export_target(path or 'exports/fit_script.py', '.py', overwrite)
        with open(target, 'w') as f:
            f.write(spec_to_script(self._spec, addresses=self._all_addresses()))

        checks = []
        current = fit_hash(self._spec)
        for name, entry in self._spec['results'].items():
            if entry['kind'] != 'posterior':
                continue
            job_dir = job.job_dir_of(self._workdir, entry['job'])
            plan_path = os.path.join(job_dir, 'plan.json')
            if os.path.exists(plan_path) and job.read_plan(job_dir)['fit_hash'] == current:
                continue
            message = (
                f'the session changed after {name!r} was sampled; the script rebuilds the '
                f'current session, so its {name!r} run will not reproduce the saved posterior'
            )
            checks.append(make_check('warn', 'script_differs_from_posterior', message))

        return self._envelope('export_script', {'path': target}, checks, files=[target])

    def import_spec(self, path):
        """Replace the session state with a snapshot file.

        In-memory fit results are dropped. On any failure the current state
        is kept.

        Raises:
            ValueError: If the file is not a valid snapshot or cannot be rebuilt.
        """

        with self._mutex:
            source = self._resolve_path(path)
            with open(source) as f:
                spec = json.load(f)
            validate_spec(spec)
            self._check_spec_paths(spec)
            self._check_result_paths(spec)
            self._commit('import_spec', {'path': source}, spec)
            self._results = {}

        return self._envelope('import_spec', self.status()['result']['objects'])

    # ---- fitting and plots ----

    def _addresses(self, objects):
        """Map ``id(Par)`` to its canonical address for a set of built objects."""

        rows = list_param_addresses(objects['models'], objects['data_units'])

        return {id(par): address for address, par in rows}

    def preview_fit(self, infer):
        """Evaluate the fit statistic of an inference at the current values."""

        self._require_healthy()
        self._require('infers', infer)
        result = infer_ops.preview_fit(self._infer(infer), self._addresses(self._objects))

        return self._envelope('preview_fit', result)

    def run_maxlike(self, infer, method='iminuit', name=None):
        """Run a maximum-likelihood fit as a diagnostic.

        The fit runs on a private rebuild of the session objects, so session
        parameter values never change. The resulting ``Bootstrap`` stays in
        memory under ``name`` for plotting; its summary is saved in the
        snapshot and survives a restart, the ``Bootstrap`` does not.

        Args:
            infer: Inference name.
            method: ``'iminuit'`` or ``'lmfit'``.
            name: Result name, default ``'<infer>_maxlike'``.

        Returns:
            Envelope whose result is ``{'name', 'method', 'best', 'errors',
            'minos_errors', 'stat', 'dof'}`` (see ``infer.run_maxlike``).
        """

        self._require_healthy()
        with self._mutex:
            self._require('infers', infer)
            if method not in infer_ops.MAXLIKE_METHODS:
                raise ValueError(
                    f'method should be one of {infer_ops.MAXLIKE_METHODS}, got {method!r}'
                )
            name = f'{infer}_maxlike' if name is None else name
            self._check_new_name(name, 'results')

            objects = build_objects(self._spec)
            savepath = os.path.join(self._workdir, 'results', name)
            bootstrap, summary = infer_ops.run_maxlike(
                MaxLikeFit(objects['infers'][infer]), method, savepath, self._addresses(objects)
            )

            candidate = copy.deepcopy(self._spec)
            candidate['results'][name] = {
                'kind': 'maxlike',
                'infer': infer,
                'method': method,
                'savepath': savepath,
                'summary': summary,
            }
            self._commit('run_maxlike', {'infer': infer, 'method': method, 'name': name}, candidate)
            self._results[name] = {'analyzer': bootstrap, 'objects': objects}

        files = sorted(os.path.join(savepath, f) for f in os.listdir(savepath))

        return self._envelope('run_maxlike', {'name': name, **summary}, files=files)

    def plan_sampling(self, infer, sampler=None, settings=None, name=None, seed=42):
        """Write a sampling plan for the user to confirm; nothing runs yet.

        Times the likelihood, recommends a sampler (spec 10) and writes
        ``jobs/<name>/plan.json`` with a frozen copy of the fit sections of
        the snapshot. ``start_sampling`` later refuses the plan if the
        session changed in between. A plan that has not run (or that failed
        or was cancelled) can be replaced by planning again under its name.

        Args:
            infer: Inference name.
            sampler: One of ``fit.SAMPLERS``; ``None`` takes the recommendation.
            settings: Keyword arguments for the sampler (``nlive``, ``nstep``,
                ``n_workers``, ...); bayspec's defaults fill the rest.
            name: Result and job name, default ``'<infer>_<sampler>'``.
            seed: Integer random seed written into the plan.

        Returns:
            Envelope whose result is ``{'plan_id', 'sampler', 'recommended',
            'reason', 'settings', 'seed', 'free_params', 'init_values',
            'loglike_ms', 'savepath'}``.

        Raises:
            ValueError: On an unknown or uninstalled sampler, nautilus with one
                free parameter, unknown settings, a bad seed, or a name taken
                by an object or by a job that is running or done.
        """

        self._require_healthy()
        with self._mutex:
            self._require('infers', infer)
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ValueError(f'seed should be a non-negative integer, got {seed!r}')
            objects = build_objects(self._spec)
            bayes = BayesInfer(objects['infers'][infer])
            nfree = bayes.free_nparams
            if nfree == 0:
                raise ValueError(f'every parameter of {infer!r} is frozen; free at least one')
            addresses = self._addresses(objects)
            free_params = [addresses[id(par)] for par in bayes.free_par.values()]
            loglike_ms = infer_ops.time_loglike(bayes)

            installed = infer_ops.installed_samplers()
            recommended, reason = infer_ops.recommend_sampler(nfree, loglike_ms, installed)
            sampler = recommended if sampler is None else sampler
            settings = infer_ops.check_sampler_settings(sampler, settings)
            if not installed[sampler]:
                available = [s for s, ok in installed.items() if ok]
                raise ValueError(
                    f'{sampler} is not installed here; installed samplers: {", ".join(available)}'
                )
            if sampler == 'nautilus' and nfree < 2:
                raise ValueError('nautilus needs at least two free parameters; use ultranest')

            name = f'{infer}_{sampler}' if name is None else name
            job_dir = self._check_plan_name(name)
            init_values, checks = self._maxlike_start(infer, free_params, bayes)
            if nfree >= 6:
                checks.append(
                    make_check(
                        'warn',
                        'heuristic:high_dim_multimodal',
                        f'{nfree} free parameters: the posterior may have several modes or '
                        'degeneracies; ask the user whether to expect that, and consider more '
                        'live points',
                    )
                )

            plan = {
                'format': job.PLAN_FORMAT,
                'version': job.PLAN_VERSION,
                'job_id': name,
                'infer': infer,
                'sampler': sampler,
                'settings': settings,
                'seed': seed,
                'init_values': init_values,
                'savepath': os.path.join(self._workdir, 'results', name),
                'free_params': free_params,
                'loglike_ms': loglike_ms,
                'recommended': recommended,
                'reason': reason,
                'fit_hash': fit_hash(self._spec),
                'spec': fit_sections(self._spec),
                'versions': {
                    'bayspec': __version__,
                    sampler: infer_ops.sampler_version(sampler),
                },
                'created': datetime.now(timezone.utc).isoformat(timespec='seconds'),  # noqa: UP017
            }
            job.check_result_dir(plan)
            job.write_plan(job_dir, plan)

        keys = ('sampler', 'recommended', 'reason', 'settings', 'seed', 'free_params')
        result = {'plan_id': name, **{k: plan[k] for k in keys}}
        result.update(
            {'init_values': init_values, 'loglike_ms': loglike_ms, 'savepath': plan['savepath']}
        )

        return self._envelope('plan_sampling', result, checks)

    def _check_plan_name(self, name):
        """Return the job directory for a new plan named ``name``.

        Raises:
            ValueError: If the name is taken by an object, a maximum-likelihood
                result, or a job that is running or done.
        """

        self._check_job_name(name)

        return job.job_dir_of(self._workdir, name)

    def _check_job_name(self, name):
        """Refuse a sampling-job name held by an object, a non-posterior result or a live job.

        Raises:
            ValueError: Naming what holds ``name``.
        """

        self._check_new_name(name, 'results')
        entry = self._spec['results'].get(name)
        if entry is not None and entry['kind'] != 'posterior':
            raise ValueError(
                f'name {name!r} is already used by a {entry["kind"]} result; choose another name'
            )

    def _maxlike_start(self, infer, free_params, bayes):
        """Return ``(init_values, checks)`` from the newest matching maxlike fit.

        The fit must belong to ``infer``, cover exactly ``free_params`` and lie
        inside the current priors of ``bayes`` (a fit made before a prior was
        narrowed may not); otherwise there is no start point and a
        ``heuristic:no_maxlike_prefit`` warning suggests running one.
        """

        for entry in reversed(list(self._spec['results'].values())):
            if entry['kind'] != 'maxlike' or entry['infer'] != infer:
                continue
            best = entry['summary']['best']
            if list(best) != free_params:
                continue
            if np.isfinite(bayes.calc_logprior([best[a] for a in free_params])):
                return dict(best), []

        message = (
            f'no maximum-likelihood fit of {infer!r} with the current free parameters inside '
            'their priors; run run_maxlike first to catch a bad data-model match in seconds '
            '(emcee would also start from its best fit)'
        )

        return None, [make_check('warn', 'heuristic:no_maxlike_prefit', message)]

    def start_sampling(self, plan_id, wait=False):
        """Start a planned sampling job in a detached worker.

        A plan that failed or was cancelled may be started again; samplers
        that support it resume from the files already in its result
        directory.

        Args:
            plan_id: The ``plan_id`` returned by ``plan_sampling``.
            wait: Wait up to 30 s for the job before returning, which is
                enough for small fits to finish.

        Returns:
            Envelope whose result is the job status (see ``check_job``).

        Raises:
            ValueError: If the session changed after the plan, another job is
                running, this job is running or done, or its name now
                belongs to an object or a maximum-likelihood result.
        """

        self._require_healthy()
        with self._mutex:
            job_dir = job.job_dir_of(self._workdir, plan_id)
            check_name(plan_id)
            plan = job.read_plan(job_dir)
            if plan['fit_hash'] != fit_hash(self._spec):
                raise ValueError(
                    f'the session changed after this plan ({plan_id!r}); run plan_sampling again'
                )
            for job_id, status in self._read_jobs().items():
                if status['state'] == 'running':
                    raise ValueError(
                        f'job {job_id!r} is running; wait for it or cancel it with cancel_job'
                    )
            if job.read_raw_status(job_dir)['state'] == 'done':
                raise ValueError(f'job {plan_id!r} is done; plan again under a new name')
            self._check_job_name(plan_id)
            job.check_result_dir(plan)
            job.write_run_marker(plan)
            job.spawn_worker(job_dir)
            self._log('start_sampling', {'plan_id': plan_id, 'wait': wait})

        if wait:
            deadline = time.monotonic() + self._START_WAIT_S
            while time.monotonic() < deadline:
                if job.read_status(job_dir)['state'] != 'running':
                    break
                time.sleep(0.5)

        return self._job_envelope('start_sampling', plan_id)

    def check_job(self, job_id):
        """Report a sampling job's progress; register it as a result when done.

        Returns:
            Envelope whose result is ``{'job_id', 'state', 'phase',
            'elapsed', 'log_tail', 'error', 'summary'}``; ``summary`` is set
            once the job is done.
        """

        check_name(job_id)
        if not os.path.exists(os.path.join(job.job_dir_of(self._workdir, job_id), 'plan.json')):
            raise ValueError(f'unknown sampling job {job_id!r}')

        return self._job_envelope('check_job', job_id)

    def list_jobs(self):
        """List sampling jobs with their state, registering finished ones."""

        rows, checks = [], []
        for job_id, status in self._read_jobs().items():
            if status['state'] == 'done':
                checks += self._register_job(job_id)
            plan = job.read_plan(job.job_dir_of(self._workdir, job_id))
            rows.append(
                {
                    'job_id': job_id,
                    'infer': plan['infer'],
                    'sampler': plan['sampler'],
                    'state': status['state'],
                    'elapsed': status.get('elapsed'),
                }
            )

        return self._envelope('list_jobs', rows, checks)

    def cancel_job(self, job_id):
        """Stop a running sampling job; its checkpoint files stay for a restart."""

        check_name(job_id)
        job_dir = job.job_dir_of(self._workdir, job_id)
        status = job.cancel(job_dir)
        self._log('cancel_job', {'job_id': job_id})

        return self._envelope('cancel_job', {'job_id': job_id, 'state': status['state']})

    def _read_jobs(self):
        """Return ``{job_id: status}`` for every job directory, oldest first."""

        root = os.path.join(self._workdir, 'jobs')
        if not os.path.isdir(root):
            return {}
        found = {}
        for job_id in sorted(os.listdir(root)):
            job_dir = os.path.join(root, job_id)
            if os.path.exists(os.path.join(job_dir, 'plan.json')):
                found[job_id] = job.read_status(job_dir)

        return found

    def _job_envelope(self, op, job_id):
        """Return the status envelope of one job, registering it when done.

        A done job registered as a posterior result carries that result's
        summary and its stored convergence and fit checks, on every call.
        """

        job_dir = job.job_dir_of(self._workdir, job_id)
        status = job.read_status(job_dir)
        checks = []
        if status['state'] == 'done':
            checks = self._register_job(job_id)
        elif status['state'] == 'failed':
            message = f'sampling job {job_id!r} failed: {status.get("error")}'
            checks = [make_check('warn', 'job_failed', message)]
        result = {
            'job_id': job_id,
            **{k: status.get(k) for k in ('state', 'phase', 'elapsed', 'log_tail', 'error')},
            'summary': None,
        }
        registered = status['state'] == 'done' and self._is_posterior(job_id)
        if registered:
            entry = self._spec['results'][job_id]
            result['summary'] = entry['summary']
            checks = checks + list(entry.get('checks', []))
        envelope = self._envelope(op, result, checks)
        if status['state'] == 'running':
            envelope['next'] = ['check_job']
        elif registered:
            envelope['next'] = ['summarize_posterior', 'plot', 'export_script']

        return envelope

    def _register_job(self, job_id):
        """Add a finished job to the snapshot's results, once.

        The entry records what the sample was drawn from: the sampler run
        and a fingerprint of each data unit as frozen in the plan.

        Returns:
            Checks: a warning when the job's inference no longer exists, or
            when an object took the job's name (the job files stay on disk).
        """

        with self._mutex:
            if self._is_posterior(job_id):
                return []
            taken = self._kind_of(job_id)
            if taken is not None:
                holder = taken
                if taken == 'results':
                    holder = f'a {self._spec["results"][job_id]["kind"]} result'
                message = (
                    f'sampling job {job_id!r} finished, but {holder} already holds the name '
                    f'{job_id!r}, so it is not kept as a result; its files stay in jobs/{job_id}'
                )
                return [make_check('warn', 'job_name_taken', message)]
            job_dir = job.job_dir_of(self._workdir, job_id)
            plan = job.read_plan(job_dir)
            infer = plan['infer']
            if infer not in self._spec['infers']:
                message = (
                    f'sampling job {job_id!r} finished, but inference {infer!r} was deleted, '
                    'so it is not kept as a result'
                )
                return [make_check('warn', 'job_orphaned', message)]

            frozen = plan['spec']
            units = [u for d, _ in frozen['infers'][infer]['pairs'] for u in frozen['data'][d]]
            fingerprint = {u: self._fingerprint_of(frozen['data_units'][u]) for u in units}
            report = job.read_json(os.path.join(job_dir, 'summary.json'))
            candidate = copy.deepcopy(self._spec)
            candidate['results'][job_id] = {
                'kind': 'posterior',
                'infer': infer,
                'sampler': plan['sampler'],
                'settings': plan['settings'],
                'seed': plan['seed'],
                'init_values': plan['init_values'],
                'savepath': plan['savepath'],
                'job': job_id,
                'summary': report['summary'],
                'checks': report['checks'],
                'versions': plan['versions'],
                'data_fingerprint': fingerprint,
            }
            self._commit('register_job', {'job_id': job_id}, candidate)

        return []

    @classmethod
    def _fingerprint_of(cls, entry):
        """Return the fields of a data-unit entry that decide what a posterior was fitted to.

        ``time`` (the tag time-dependent models read) and ``rows`` (the
        PHA II row or EXTVER of each typed file) join only when set, so
        results saved before they were tracked keep matching plain ones.
        File hashes alone cannot tell two rows of one PHA II file apart.
        """

        fingerprint = {k: entry.get(k) for k in cls._FINGERPRINT_KEYS}
        if entry.get('time') is not None:
            fingerprint['time'] = entry['time']
        rows = {}
        for key in _FILE_KEYS:
            if entry.get(key):
                row = split_row_suffix(entry[key])[1]
                if row is not None:
                    rows[key] = row
        if rows:
            fingerprint['rows'] = rows

        return fingerprint

    def summarize_posterior(self, name):
        """Summarise a posterior result, check it and draw its corner plot.

        The posterior is rebuilt from the snapshot frozen in its plan, so
        later edits to the session do not change it.

        Returns:
            Envelope whose result is ``{'name', 'summary', 'png'}`` (see
            ``result.summarize_posterior``), with the posterior checks and
            the corner plot files.
        """

        if not self._is_posterior(name):
            raise ValueError(f'{name!r} is not a posterior result; finished sampling jobs are')
        entry = self._spec['results'][name]
        held = self._posterior(name)
        summary, checks = result_ops.summarize_posterior(
            held['analyzer'], held['addresses'], entry['sampler'], entry['savepath']
        )
        corner = self.plot(name, kind='corner', style='default')
        result = {'name': name, 'summary': summary, 'png': corner['result']['png']}

        return self._envelope('summarize_posterior', result, checks, files=corner['files'])

    def compare_models(self, names, criterion='WAIC'):
        """Compare posterior results of the same data by every available criterion.

        Each posterior is rebuilt from its own frozen snapshot, and their
        frozen data fingerprints must match (same units, file hashes,
        ``notc``, ``grpg``, ``stat`` and ``weight``; provenance 1.1).

        Args:
            names: Two or more posterior result names.
            criterion: Criterion whose choice is reported as ``best_model``
                (``'lnZ'``, ``'BIC'``, ``'AIC'``, ``'AICc'``, ``'WAIC'``,
                ``'LOOIC'``).

        Returns:
            Envelope whose result is the comparison table (see
            ``result.compare_posteriors``).

        Raises:
            ValueError: If fewer than two distinct posterior results are
                given or their data differ.
        """

        if not isinstance(names, list) or len(set(names)) < 2 or len(set(names)) != len(names):
            raise ValueError(
                f'names should be a list of two or more distinct results, got {names!r}'
            )
        for name in names:
            if not self._is_posterior(name):
                raise ValueError(f'{name!r} is not a posterior result')
        # unit order matters: pointwise log-likelihoods are paired channel by channel
        reference = list(self._spec['results'][names[0]]['data_fingerprint'].items())
        for name in names[1:]:
            if list(self._spec['results'][name]['data_fingerprint'].items()) != reference:
                raise ValueError(
                    f'{names[0]!r} and {name!r} were not fitted to the same data (units in the '
                    'same order, files, notc, grpg, stat, weight and time must match); their '
                    'criteria cannot be compared'
                )
        posts = {name: self._posterior(name)['analyzer'] for name in names}
        result, checks = result_ops.compare_posteriors(posts, criterion)

        return self._envelope('compare_models', result, checks)

    def calc_flux(self, name, emin, emax, kind='erg', model=None, negrid=300, time=None):
        """Compute a posterior's flux between ``emin`` and ``emax`` keV.

        Uses the model of the posterior itself (rebuilt from its frozen
        snapshot), never the live session's model.

        Args:
            name: Posterior result name.
            emin: Lower energy, keV.
            emax: Upper energy, keV.
            kind: ``'erg'`` (erg cm^-2 s^-1) or ``'pht'`` (photons cm^-2 s^-1).
            model: Session model name; needed when the inference has several.
            negrid: Number of energy grid points (at least 2).
            time: Optional time (s), scalar or ``[t1, t2]``, for
                time-dependent models.

        Returns:
            Envelope whose result has ``median``, ``low`` and ``high`` (68.27%)
            and the ``unit``.
        """

        if kind not in self._FLUX_UNITS:
            raise ValueError(f'kind should be one of {tuple(self._FLUX_UNITS)}, got {kind!r}')
        if not self._is_posterior(name):
            raise ValueError(f'{name!r} is not a posterior result')
        for label, value in (('emin', emin), ('emax', emax)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
                raise ValueError(f'{label} should be a positive energy in keV, got {value!r}')
        if not emin < emax:
            raise ValueError(f'emin should be below emax, got {emin} and {emax}')
        if isinstance(negrid, bool) or not isinstance(negrid, int) or negrid < 2:
            raise ValueError(f'negrid should be an integer >= 2, got {negrid!r}')

        entry = self._spec['results'][name]
        plan = job.read_plan(job.job_dir_of(self._workdir, entry['job']))
        pairs = plan['spec']['infers'][entry['infer']]['pairs']
        models = list(dict.fromkeys(m for _, m in pairs))
        if model is None and len(models) > 1:
            raise ValueError(f'{name!r} has models {", ".join(models)}; pass model=')
        model = models[0] if model is None else model
        if model not in models:
            raise ValueError(f'model {model!r} is not in {name!r}; choose one of {models}')
        index = next(i for i, (_, m) in enumerate(pairs) if m == model)
        fitted = self._posterior(name)['analyzer'].Pair[index].model
        sample = getattr(fitted, f'{kind}flux_sample')(emin, emax, negrid, time=time)
        low, high = (float(v) for v in sample['Isigma'])
        result = {
            'name': name,
            'model': model,
            'kind': kind,
            'emin': emin,
            'emax': emax,
            'unit': self._FLUX_UNITS[kind],
            'median': float(sample['median']),
            'low': low,
            'high': high,
            'interval': result_ops.INTERVAL,
        }

        return self._envelope('calc_flux', result)

    def calc_upperlimit(self, unit, cl=0.9):
        """Return a data unit's net-count and net-rate upper limits at confidence ``cl``.

        Returns:
            Envelope whose result has ``net_counts`` (counts) and
            ``net_ctsrate`` (counts/s).
        """

        self._require_healthy()
        self._require('data_units', unit)
        data_unit = self._objects['data_units'][unit]
        result = {
            'unit': unit,
            'cl': cl,
            'net_counts': float(data_unit.net_counts_upperlimit(cl)),
            'net_ctsrate': float(data_unit.net_ctsrate_upperlimit(cl)),
        }

        return self._envelope('calc_upperlimit', result)

    def export_results(self, name, format='csv', path=None, overwrite=False):
        """Write a posterior's parameter table as CSV, JSON or a LaTeX row.

        Args:
            name: Posterior result name.
            format: ``'csv'``, ``'json'`` or ``'latex'``.
            path: Target file, default ``exports/<name>.<ext>`` in the workdir.
            overwrite: Replace an existing file outside the workdir.
        """

        if format not in self._EXPORT_FORMATS:
            raise ValueError(
                f'format should be one of {tuple(self._EXPORT_FORMATS)}, got {format!r}'
            )
        if not self._is_posterior(name):
            raise ValueError(f'{name!r} is not a posterior result')
        extension = self._EXPORT_FORMATS[format]
        target = self._export_target(path or f'exports/{name}{extension}', extension, overwrite)
        result_ops.write_result_table(name, self._spec['results'][name]['summary'], format, target)

        return self._envelope('export_results', {'path': target}, files=[target])

    def _is_posterior(self, name):
        """Return whether ``name`` is a posterior result of the snapshot."""

        entry = self._spec['results'].get(name)

        return entry is not None and entry['kind'] == 'posterior'

    def _posterior(self, name):
        """Return the cached ``{'analyzer', 'objects', 'addresses'}`` of a posterior result."""

        held = self._results.get(name)
        if held is None:
            entry = self._spec['results'][name]
            job_dir = job.job_dir_of(self._workdir, entry['job'])
            post, objects = result_ops.load_posterior(job_dir, entry)
            addresses = job.read_plan(job_dir)['free_params']
            held = {'analyzer': post, 'objects': objects, 'addresses': addresses}
            self._results[name] = held

        return held

    def _fit_target(self, target):
        """Return ``(infer_like, objects, infer_name)`` for an inference or a fit result.

        A fit result returns its analyzer, set to the best fit, with the
        private objects it was fitted on.
        """

        if self._is_posterior(target):
            held = self._posterior(target)
            post = held['analyzer']
            post.at_par(post.par_median)
            return post, held['objects'], self._spec['results'][target]['infer']
        if target in self._spec['results']:
            if target not in self._results:
                raise ValueError(
                    f'result {target!r} must be re-run after restart; its summary is kept '
                    'but its sample is not'
                )
            held = self._results[target]
            analyzer = held['analyzer']
            analyzer.at_par(analyzer.par_truth)
            return analyzer, held['objects'], self._spec['results'][target]['infer']
        self._require('infers', target)

        return self._infer(target), self._objects, target

    @staticmethod
    def _energy_grid(units):
        """Return a log grid (keV) over the noticed channels of ``DataUnit`` objects."""

        if not units:
            low, high = _BARE_MODEL_RANGE
        else:
            edges = np.concatenate([np.asarray(u.rsp_chbin).ravel() for u in units])
            low, high = float(np.min(edges)), float(np.max(edges))

        return np.logspace(np.log10(low), np.log10(high), 300)

    def _model_figure(self, target, style):
        """Return a ``build_figure(ploter)`` callable drawing the models of ``target``."""

        band = self._is_posterior(target)
        if target in self._spec['models']:
            entries = [(self._objects['models'][target], self._energy_grid([]))]
        elif band or target in self._spec['results']:
            # a fit result draws its own fitted copies (a maxlike analyzer is set to
            # the best fit by _fit_target); the session objects keep the start values
            analyzer = self._posterior(target)['analyzer'] if band else self._fit_target(target)[0]
            entries = [
                (pair.model, self._energy_grid(list(pair.data.data.values())))
                for pair in analyzer.Pair
            ]
        else:
            _, objects, infer = self._fit_target(target)
            entries = []
            for data_name, model_name in self._spec['infers'][infer]['pairs']:
                units = [objects['data_units'][u] for u in self._spec['data'][data_name]]
                entries.append((objects['models'][model_name], self._energy_grid(units)))

        def build_figure(ploter):

            builder = Plot.model(ploter=ploter, style=style, post=band)
            for model, grid in entries:
                builder.add_model(model, E=grid)

            return builder.get_fig()

        return build_figure

    def plot(self, target, kind='spectrum', style='CE'):
        """Draw a figure and save it as PDF, PNG, HTML and JSON under ``figures/``.

        Args:
            target: For ``kind='data'`` a data container or unit; for
                ``'spectrum'`` an inference (current values) or a fit result
                (maxlike: best fit; posterior: median); for ``'model'`` a
                model, an inference or a fit result (a posterior adds its
                1-sigma band); for ``'corner'`` a posterior result.
            kind: ``'data'``, ``'spectrum'``, ``'model'`` or ``'corner'``.
            style: ``data``: CC, CE; ``spectrum``: CC, CE, NE, Fv, ENE, vFv,
                EENE; ``model``: NE, Fv, ENE, vFv, EENE, NoU; ``corner``:
                default.

        Returns:
            Envelope whose result names the ``png``; ``files`` lists all four.
        """

        self._require_healthy()
        if kind not in _PLOT_STYLES:
            raise ValueError(f'kind should be one of {tuple(_PLOT_STYLES)}, got {kind!r}')
        if style not in _PLOT_STYLES[kind]:
            raise ValueError(f'style for kind {kind!r} should be one of {_PLOT_STYLES[kind]}')

        if kind == 'data':
            if target in self._spec['data_units']:
                obj = self._objects['data_units'][target]
            else:
                self._require('data', target)
                obj = self._objects['data'][target]
            draw = Plot.dataunit if isinstance(obj, DataUnit) else Plot.data

            def build_figure(ploter):

                return draw(obj, ploter=ploter, style=style)

        elif kind == 'spectrum':
            analyzer = self._fit_target(target)[0]
            at_par = 'median' if self._is_posterior(target) else None

            def build_figure(ploter):

                return Plot.infer(analyzer, ploter=ploter, style=style, at_par=at_par)

        elif kind == 'corner':
            if not self._is_posterior(target):
                raise ValueError(f'a corner plot needs a posterior result, got {target!r}')
            post = self._posterior(target)['analyzer']

            def build_figure(ploter):

                # Plot.post_corner has no 'matplotlib' backend; corner.py draws with matplotlib
                backend = 'cornerpy' if ploter == 'matplotlib' else 'plotly'
                return Plot.post_corner(post, ploter=backend)

        else:
            build_figure = self._model_figure(target, style)

        stem = os.path.join(self._workdir, 'figures', f'{target}_{kind}_{style}')
        files = render(build_figure, stem)

        return self._envelope('plot', {'png': stem + '.png'}, files=files)

    # ---- test and internal accessors ----

    def _infer(self, name):
        """Return a fresh ``Infer`` for the named inference."""

        self._require('infers', name)

        return Infer(self._objects['infers'][name])
