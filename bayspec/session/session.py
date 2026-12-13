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
import re
import threading
from types import MappingProxyType

from ..__info__ import __version__
from ..data import Data
from ..infer import Infer
from ..model.local import local_models
from .checks import check_data_unit, has_block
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
    list_prior_names,
)
from .spec import hash_file, new_spec, parse_address, validate_spec

_NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
_FILE_KEYS = ('src', 'bkg', 'rsp', 'rmf', 'arf')
_KIND_KEYS = ('data_units', 'data', 'models', 'infers')


class Session:
    """A fitting session bound to one working directory.

    Construct with :meth:`open`; call :meth:`close` to release the
    directory lock. Every public operation returns an envelope
    ``{'result', 'checks', 'next', 'files'}``: the operation's result, check
    records to relay (see :mod:`bayspec.session.checks`), suggested next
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
            'import_spec': ('get_session',),
        }
    )

    def __init__(self, workdir, root_dir, lock_fd):
        """Hold an opened, locked working directory; use :meth:`open` instead."""

        self._workdir = workdir
        self._root_dir = root_dir
        self._lock_fd = lock_fd
        self._mutex = threading.Lock()
        self._spec = new_spec()
        self._objects = self._build_objects(self._spec)
        self._results = {}

    @classmethod
    def open(cls, workdir, root_dir=None):
        """Open (or create) the session in ``workdir`` and lock it.

        Args:
            workdir: Working directory; created with ``figures/``,
                ``exports/`` and ``results/`` when missing.
            root_dir: Optional directory every data or export path must stay
                inside; ``None`` means no restriction.

        Returns:
            The opened :class:`Session`, rebuilt from ``session.json`` when
            the directory already holds one.

        Raises:
            ValueError: If another process holds the session, or the saved
                snapshot cannot be rebuilt (e.g. a data file changed).
        """

        workdir = os.path.abspath(os.path.expanduser(str(workdir)))
        for sub in ('', 'figures', 'exports', 'results'):
            os.makedirs(os.path.join(workdir, sub), exist_ok=True)
        root_dir = None if root_dir is None else os.path.realpath(os.path.expanduser(root_dir))

        lock_fd = os.open(os.path.join(workdir, '.lock'), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(lock_fd)
            raise ValueError(f'session is locked by another process: {workdir}') from None

        try:
            session = cls(workdir, root_dir, lock_fd)
            spec_path = os.path.join(workdir, 'session.json')
            if os.path.exists(spec_path):
                with open(spec_path) as f:
                    spec = json.load(f)
                validate_spec(spec)
                session._objects = session._build_objects(spec)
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

    # ---- rebuild ----

    def _verify_files(self, name, entry):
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

    def _build_objects(self, spec):
        """Rebuild every bayspec object a snapshot describes.

        Order: data units (files verified), data containers, models in
        insertion order (later expressions may name earlier models),
        configs, parameter links, parameter settings, inferences. Links go
        before settings so a setting made on any linked parameter applies
        to its whole group.
        """

        units = {}
        for name, entry in spec['data_units'].items():
            self._verify_files(name, entry)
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

    def _commit(self, op, args, candidate):
        """Rebuild from ``candidate``, then swap it in and persist it.

        Returns:
            The rebuilt objects (already live).
        """

        objects = self._build_objects(candidate)
        self._spec, self._objects = candidate, objects
        self._save()
        self._log(op, args)

        return objects

    def _save(self):
        """Write ``session.json`` atomically."""

        path = os.path.join(self._workdir, 'session.json')
        tmp = path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self._spec, f, indent=4)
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

        for kind in _KIND_KEYS:
            if name in self._spec[kind]:
                return kind

        return None

    def _check_new_name(self, name, kind):
        """Validate a new object name; replacing an object of the same kind is allowed."""

        if not isinstance(name, str) or not _NAME.match(name):
            raise ValueError(
                f'name {name!r} should be a letter or _ followed by letters, digits, _'
            )
        if name in local_models:
            raise ValueError(f'name {name!r} is a bayspec model kind; choose another name')
        existing = self._kind_of(name)
        if existing is not None and existing != kind:
            raise ValueError(f'name {name!r} is already used by an object in {existing}')

    def _require(self, kind, name):
        """Raise a readable error when ``name`` is not an object of ``kind``."""

        if name not in self._spec[kind]:
            known = ', '.join(self._spec[kind]) or 'none'
            raise ValueError(f'unknown {kind[:-1].replace("_", " ")} {name!r}; known: {known}')

    def _resolve_path(self, path, must_exist=True):
        """Resolve a user path against the workdir, keeping any ``:ii`` row suffix.

        Raises:
            FileNotFoundError: If ``must_exist`` and the file is missing.
            ValueError: If the path leaves the allowed root directory.
        """

        file_path, row = split_row_suffix(str(path))
        file_path = os.path.expanduser(file_path)
        if not os.path.isabs(file_path):
            file_path = os.path.join(self._workdir, file_path)
        file_path = os.path.abspath(file_path)

        if self._root_dir is not None:
            real = os.path.realpath(file_path)
            if real != self._root_dir and not real.startswith(self._root_dir + os.sep):
                raise ValueError(
                    f'path {file_path} is outside the allowed root {self._root_dir}; '
                    'start the server with a wider --root-dir'
                )
        if must_exist and not os.path.exists(file_path):
            raise FileNotFoundError(2, 'No such file or directory', file_path)

        return file_path if row is None else f'{file_path}:{row}'

    # ---- read-only operations ----

    @staticmethod
    def capabilities():
        """Report optional samplers and plotting backends available here.

        Returns:
            Dict with ``samplers`` (name -> installed), ``kaleido``,
            ``cpu_count`` and ``bayspec_version``.
        """

        samplers = {}
        for name in ('nautilus', 'ultranest', 'dynesty', 'emcee'):
            samplers[name] = importlib.util.find_spec(name) is not None
        try:
            import pymultinest  # noqa: F401

            samplers['pymultinest'] = True
        except (ImportError, OSError, SystemExit):
            samplers['pymultinest'] = False

        return {
            'samplers': samplers,
            'kaleido': importlib.util.find_spec('kaleido') is not None,
            'cpu_count': os.cpu_count() or 1,
            'bayspec_version': __version__,
        }

    def status(self):
        """Summarise the session: objects by kind, results and recent history."""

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
            'history': history,
        }

        return self._envelope('status', result)

    def inspect_files(self, path):
        """Describe spectral files at ``path`` and propose pairings (see ``data.inspect_files``)."""

        return self._envelope('inspect_files', inspect_files(self._resolve_path(path)))

    def describe_data(self, name):
        """Summarise a data container or a single data unit."""

        if name in self._spec['data_units']:
            units = [name]
        else:
            self._require('data', name)
            units = self._spec['data'][name]
        objects = self._objects['data_units']
        result = {u: describe_data_unit(objects[u]) for u in units}

        return self._envelope('describe_data', result)

    def list_models(self, kind=None, keyword=None):
        """List local model kinds (see ``model.list_local_models``)."""

        return self._envelope('list_models', list_local_models(kind, keyword))

    def list_priors(self):
        """List prior distribution names."""

        return self._envelope('list_priors', list_prior_names())

    def describe_model(self, name):
        """Describe a session model, or a fresh instance of a local model kind."""

        if name in self._objects['models']:
            model = self._objects['models'][name]
        elif name in local_models:
            model = local_models[name]()
        else:
            raise ValueError(f'unknown model {name!r}; not a session model nor a local model kind')

        return self._envelope('describe_model', describe_model(model))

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
            files = {'src': src, 'bkg': bkg, 'rsp': rsp, 'rmf': rmf, 'arf': arf}
            entry = {k: self._resolve_path(v) for k, v in files.items() if v is not None}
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
            objects = self._commit('add_data_unit', {'name': name, **files, **settings}, candidate)
            result = {'name': name, **describe_data_unit(objects['data_units'][name])}

        return self._envelope('add_data_unit', result, checks)

    def build_data(self, name, units):
        """Combine data units into a named data container.

        Args:
            name: Container name.
            units: Non-empty list of data-unit names.
        """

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

        with self._mutex:
            self._check_new_name(name, 'models')
            if name in self._spec['models']:
                raise ValueError(
                    f'model {name!r} already exists; delete it first or pick a new name'
                )
            candidate = copy.deepcopy(self._spec)
            candidate['models'][name] = {'expr': expr}
            objects = self._commit('build_model', {'name': name, 'expr': expr}, candidate)
            result = {'name': name, **describe_model(objects['models'][name])}

        return self._envelope('build_model', result)

    def update_params(self, changes, links=None):
        """Change parameter values, priors, frozen flags, configs and links.

        Args:
            changes: List of dicts with ``address`` and any of ``value``,
                ``prior`` (``{'name', 'args'}``), ``frozen`` and ``cfg``.
                Addresses: ``'<model>/<component>/<label>'`` or
                ``'<unit>/<label>'``; labels may be written loosely
                (``alpha``, ``logEp``).
            links: Optional list of address groups to link together.

        Returns:
            Envelope whose result lists the canonical addresses changed.
        """

        with self._mutex:
            links = list(links or [])
            trial = self._build_objects(self._spec)
            models, units = trial['models'], trial['data_units']
            checks = apply_changes(models, units, changes)
            apply_links(models, units, links)

            candidate = copy.deepcopy(self._spec)
            touched = []
            for change in changes:
                is_cfg = 'cfg' in change
                address = canonical_address(models, units, change['address'], cfg=is_cfg)
                touched.append(address)
                if is_cfg:
                    candidate['cfgs'][address] = change['cfg']
                else:
                    state = candidate['params'].setdefault(address, {})
                    state.update({k: v for k, v in change.items() if k != 'address'})
            for group in links:
                candidate['links'].append([canonical_address(models, units, a) for a in group])

            checks.extend(self._stale_result_checks(touched))
            self._commit('update_params', {'changes': changes, 'links': links}, candidate)

        return self._envelope('update_params', {'changed': touched, 'links': links}, checks)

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
        """Delete a data unit, data container, model or inference.

        Settings stored for the object (parameters, configs, links) go with
        it; an inference also takes its results.

        Raises:
            ValueError: If the name is unknown or another object uses it.
        """

        with self._mutex:
            kind = self._kind_of(name)
            if kind is None:
                raise ValueError(f'unknown object {name!r}')
            users = self._users_of(name, kind)
            if users:
                raise ValueError(f'{name!r} is used by {", ".join(users)}; delete those first')

            candidate = copy.deepcopy(self._spec)
            del candidate[kind][name]
            for section in ('params', 'cfgs'):
                for address in [a for a in candidate[section] if parse_address(a)[1] == name]:
                    del candidate[section][address]
            candidate['links'] = [
                g for g in candidate['links'] if all(parse_address(a)[1] != name for a in g)
            ]
            if kind == 'infers':
                for result in [r for r, e in candidate['results'].items() if e['infer'] == name]:
                    del candidate['results'][result]
                    self._results.pop(result, None)
            self._commit('delete_object', {'name': name}, candidate)

        return self._envelope('delete_object', {'deleted': name, 'kind': kind})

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

    def export_spec(self, path):
        """Write the current snapshot to ``path`` (relative paths: workdir)."""

        target = self._resolve_path(path, must_exist=False)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, 'w') as f:
            json.dump(self._spec, f, indent=4)

        return self._envelope('export_spec', {'path': target}, files=[target])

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
            self._commit('import_spec', {'path': source}, spec)
            self._results = {}

        return self._envelope('import_spec', self.status()['result']['objects'])

    # ---- test and internal accessors ----

    def _infer(self, name):
        """Return a fresh ``Infer`` for the named inference."""

        self._require('infers', name)

        return Infer(self._objects['infers'][name])
