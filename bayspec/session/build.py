"""Resolve user paths and rebuild bayspec objects from a session snapshot.

Shared by the session, the sampling worker and posterior loading, so all
three build the same objects from the same snapshot; this module imports
nothing from :mod:`bayspec.session.session`.
"""

import os

from ..data import Data
from .data import build_data_unit, split_row_suffix
from .model import apply_changes, apply_links, build_model_from_expr
from .snapshot import hash_file

# the file keys of a data-unit entry
FILE_KEYS = ('src', 'bkg', 'rsp', 'rmf', 'arf')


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
    """Check that every file of a data-unit entry exists and is unchanged.

    Raises:
        ValueError: If a referenced data file is missing or its hash changed.
    """

    for key in FILE_KEYS:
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
    apply_changes(models, units, par_changes, require_priors=False)

    infers = {
        name: [(data[d], models[m]) for d, m in entry['pairs']]
        for name, entry in spec['infers'].items()
    }

    return {'data_units': units, 'data': data, 'models': models, 'infers': infers}
