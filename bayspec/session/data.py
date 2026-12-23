"""Inspect spectral FITS files, pair them, and build data units.

Pairing follows OGIP header keywords (``BACKFILE``, ``RESPFILE``,
``ANCRFILE``) when they name existing files, and otherwise falls back to a
shared file stem in the same directory (``me.src`` / ``me.bkg`` /
``me.rsp``). Type II files (one spectrum per row) are paired with type II
files; the user then selects a row with bayspec's ``"path:ii"`` syntax.
"""

import os
import re

from astropy.io import fits
import numpy as np

from ..data import DataUnit

_ROW_SUFFIX = re.compile(r'^(.*):(\d+)$')
_NONE_VALUES = ('', 'none', 'NONE', 'None')
_BKG_EXTS = ('.bkg', '.bak', '.bkg2', '.bak2')
_RMF_EXTS = ('.rmf', '.rmf2')
_COMPRESSED_EXTS = ('.gz', '.z', '.bz2')
_MATRIX_EXTS = ('MATRIX', 'SPECRESP MATRIX', 'SPECRESP_MATRIX')
_RESPONSE_KEYS = ('rsp', 'rmf', 'arf')
_ENTRY_KEYS = ('src', 'bkg', 'rmf', 'arf', 'rsp', 'stat', 'notc', 'grpg', 'rebn', 'time', 'weight')
_MAX_ROW_PREVIEW = 20


def split_row_suffix(path):
    """Split bayspec's ``"path:ii"`` row suffix off a file path.

    Only the final path component is examined, so a colon inside a
    directory name is never taken for a row index.

    Args:
        path: File path, optionally ending in ``:<int>``.

    Returns:
        ``(file_path, ii)`` with ``ii`` an ``int`` or ``None``.
    """

    head, tail = os.path.split(path)
    match = _ROW_SUFFIX.match(tail)
    if match is None:
        return path, None

    return os.path.join(head, match.group(1)), int(match.group(2))


def read_poisserr(path):
    """Read the ``POISSERR`` keyword of a spectrum file.

    Args:
        path: Spectrum file, optionally with a ``":ii"`` row suffix.

    Returns:
        ``True`` or ``False`` as the SPECTRUM header states, ``None`` when
        the file has no SPECTRUM extension or no ``POISSERR`` keyword.
    """

    with fits.open(split_row_suffix(path)[0]) as hdul:
        if 'SPECTRUM' not in [hdu.name for hdu in hdul]:
            return None
        value = hdul['SPECTRUM'].header.get('POISSERR')

    return None if value is None else bool(value)


def split_fits_ext(path):
    """Return ``(root, ext)`` of a FITS path, looking through a compression suffix.

    ``ext`` is lowercase: ``'obs.bkg.gz'`` gives ``('obs', '.bkg')``.
    """

    root, ext = os.path.splitext(path)
    if ext.lower() in _COMPRESSED_EXTS:
        root, ext = os.path.splitext(root)

    return root, ext.lower()


def list_extvers(path, key):
    """Return each matrix or ``SPECRESP`` HDU's ``EXTVER`` value.

    Inspects matrix extensions for ``rsp``/``rmf`` and ``SPECRESP`` for ``arf``.
    """

    names = ('SPECRESP',) if key == 'arf' else _MATRIX_EXTS
    with fits.open(path) as hdul:
        return [int(hdu.ver) for hdu in hdul if hdu.name in names]


def check_extvers(entry):
    """Refuse a type II response suffix whose ``EXTVER`` does not exist.

    The ``:ii`` of a response is the 1-based ``EXTVER`` of its matrix,
    unlike the 0-based row of a type II spectrum.

    Raises:
        ValueError: Listing the ``EXTVER`` values the file has.
    """

    for key in _RESPONSE_KEYS:
        if not entry.get(key):
            continue
        path, extver = split_row_suffix(entry[key])
        if extver is None:
            continue
        available = list_extvers(path, key)
        if extver not in available:
            raise ValueError(
                f'{key} {path} has no matrix with EXTVER {extver}; available EXTVER values: '
                f'{available}. The ":ii" of a response is its 1-based EXTVER, not the 0-based '
                'row of a type II spectrum'
            )


def _read_header_value(hdul, key):
    """Return the first non-empty header value of ``key`` across all HDUs."""

    for hdu in hdul:
        value = hdu.header.get(key)
        if value not in (None, ''):
            return value

    return None


def _summarize_pha2_rows(hdu, column, values):
    """Return per-row ``{'row', 'exposure', 'counts'}`` preview for compact PHA II files."""

    nrows = int(values.shape[0])
    if nrows > _MAX_ROW_PREVIEW:
        return None
    data = hdu.data
    names = data.columns.names if data is not None else []
    exposures = data['EXPOSURE'] if 'EXPOSURE' in names else None
    header_exp = hdu.header.get('EXPOSURE')

    summary = []
    for i in range(nrows):
        raw_exp = exposures[i] if exposures is not None else header_exp
        exp = None if raw_exp is None or not np.isfinite(float(raw_exp)) else float(raw_exp)
        counts = None
        if column == 'COUNTS':
            total = float(np.nansum(values[i]))
            counts = total if np.isfinite(total) else None
        summary.append({'row': i, 'exposure': exp, 'counts': counts})

    return summary


def _describe_spectrum(path, hdu):
    """Return role-specific metadata of a SPECTRUM extension."""

    # some pipelines (HXMT/LE) mark background files TOTAL, so a background extension wins
    ext = split_fits_ext(path)[1]
    clas2 = str(hdu.header.get('HDUCLAS2', '')).upper()
    is_bkg = clas2 in ('BKG', 'BACKGROUND') or ext in _BKG_EXTS
    data = hdu.data
    names = data.columns.names if data is not None else []
    column = 'COUNTS' if 'COUNTS' in names else ('RATE' if 'RATE' in names else None)
    values = np.asarray(data[column]) if column else None
    is_type2 = values is not None and values.ndim == 2

    row = {
        'role': 'bkg' if is_bkg else 'src',
        'rows': int(values.shape[0]) if is_type2 else None,
        'channels': int(values.shape[1])
        if is_type2
        else (len(values) if values is not None else None),
        'exposure': None if is_type2 else hdu.header.get('EXPOSURE'),
        'counts': float(np.sum(values)) if column == 'COUNTS' and not is_type2 else None,
        'row_summary': _summarize_pha2_rows(hdu, column, values) if is_type2 else None,
    }

    return row


def _describe_file(path):
    """Return one metadata row for a FITS file, or ``None`` for non-FITS files."""

    try:
        hdul = fits.open(path)
    except (OSError, ValueError):
        return None

    with hdul:
        names = [hdu.name for hdu in hdul]
        row = {
            'path': path,
            'role': 'unknown',
            'telescope': _read_header_value(hdul, 'TELESCOP'),
            'instrument': _read_header_value(hdul, 'INSTRUME'),
            'exposure': None,
            'channels': None,
            'rows': None,
            'row_summary': None,
            'energy_range': None,
            'counts': None,
            'backfile': None,
            'respfile': None,
            'ancrfile': None,
            'matrices': None,
        }
        if 'SPECTRUM' in names:
            hdu = hdul['SPECTRUM']
            row.update(_describe_spectrum(path, hdu))
            for key in ('backfile', 'respfile', 'ancrfile'):
                value = hdu.header.get(key.upper())
                row[key] = None if value in _NONE_VALUES or value is None else str(value).strip()
        elif any(name in _MATRIX_EXTS for name in names):
            row['role'] = 'rmf' if split_fits_ext(path)[1] in _RMF_EXTS else 'rsp'
            row['matrices'] = sum(name in _MATRIX_EXTS for name in names)
        elif 'SPECRESP' in names:
            row['role'] = 'arf'
            row['matrices'] = names.count('SPECRESP')
        if row['role'] in ('rsp', 'rmf') and 'EBOUNDS' in names:
            ebounds = hdul['EBOUNDS'].data
            row['energy_range'] = [float(np.min(ebounds['E_MIN'])), float(np.max(ebounds['E_MAX']))]
            row['channels'] = len(ebounds)

    return row


def is_inside_root(path, root_dir):
    """Return whether ``path`` resolves inside ``root_dir``; always true when it is ``None``.

    Both sides go through ``realpath``: macOS reports ``/var`` as
    ``/private/var``, and symbolic links may lead out of the root.
    """

    if root_dir is None:
        return True
    real, real_root = os.path.realpath(path), os.path.realpath(root_dir)

    return os.path.commonpath([real, real_root]) == real_root


def _is_type2(row):
    """Return ``True`` for type II spectra and responses (by rows or a trailing '2')."""

    if row['rows'] is not None:
        return True

    return split_fits_ext(row['path'])[1].endswith('2')


def _extract_stem(path):

    return os.path.basename(split_fits_ext(path)[0])


def _resolve_linked_path(folder, name):
    """Return the normalized path an OGIP keyword names, keeping a ``:ii`` row suffix."""

    path, row = split_row_suffix(os.path.join(folder, name))
    path = os.path.normpath(path)

    return path if row is None else f'{path}:{row}'


def _identify_role(path, roles, root_dir=None):
    """Return the role of ``path``, inspecting the file when not cached.

    A file outside ``root_dir`` is never opened; its role is ``None``.
    """

    path = split_row_suffix(path)[0]
    if path in roles:
        return roles[path]
    readable = is_inside_root(path, root_dir) and os.path.isfile(path)
    row = _describe_file(path) if readable else None

    return None if row is None else row['role']


def _pair_group(src, rows, root_dir=None):
    """Build the pairing group for one source spectrum row.

    OGIP links (``BACKFILE``, ``RESPFILE``, ``ANCRFILE``) are followed only
    when every linked file exists inside ``root_dir``; a link that leaves
    the root is neither probed nor opened, and pairing falls back to stems.

    ``RESPFILE`` goes to ``rmf`` when the spectrum also names an
    ``ANCRFILE`` or the file is a redistribution matrix (``.rmf``); bayspec
    ignores ``arf`` next to ``rsp``, so pairing an RMF as ``rsp`` would
    silently drop the effective area.
    """

    group = {'src': src['path'], 'bkg': None, 'rsp': None, 'rmf': None, 'arf': None}
    group['pha2_rows'] = src['rows']
    folder = os.path.dirname(src['path'])

    roles = {row['path']: row['role'] for row in rows}
    response = _resolve_linked_path(folder, src['respfile']) if src['respfile'] else None
    is_rmf = src['ancrfile'] or (
        response is not None and _identify_role(response, roles, root_dir) == 'rmf'
    )
    linked = {'bkg': src['backfile'], 'arf': src['ancrfile']}
    linked['rmf' if is_rmf else 'rsp'] = src['respfile']
    linked = {k: _resolve_linked_path(folder, v) for k, v in linked.items() if v}
    linked_files = [split_row_suffix(v)[0] for v in linked.values()]
    if linked and all(
        is_inside_root(path, root_dir) and os.path.exists(path) for path in linked_files
    ):
        group.update(linked)
        group['basis'] = 'ogip'
        return group

    for row in rows:
        same_dir = os.path.dirname(row['path']) == folder
        if not same_dir or _extract_stem(row['path']) != _extract_stem(src['path']):
            continue
        if _is_type2(row) != _is_type2(src) or row['role'] not in ('bkg', 'rsp', 'rmf', 'arf'):
            continue
        if group[row['role']] is None:
            group[row['role']] = row['path']
    # bayspec takes either rsp or rmf + arf, never rsp with either of the others
    if group['rsp'] is not None:
        if group['rmf'] is not None and group['arf'] is not None:
            group['rsp'] = None
        else:
            group['rmf'] = group['arf'] = None
    group['basis'] = 'stem'

    return group


def inspect_files(path, root_dir=None):
    """Describe the spectral FITS files at ``path`` and propose pairings.

    Args:
        path: A FITS file or a directory (not searched recursively).
        root_dir: Folder no file may be read outside of, or ``None``. Files
            of a directory that link out of it are skipped, and OGIP links
            that leave it are not followed.

    Returns:
        ``{'files': [...], 'groups': [...]}``. Each file row has ``path``,
        ``role`` (``src``/``bkg``/``rsp``/``rmf``/``arf``/``unknown``),
        ``telescope``, ``instrument``, ``exposure`` (s), ``channels``,
        ``rows`` (type II row count or ``None``), ``energy_range`` (keV,
        responses), ``counts`` (type I spectra), ``matrices`` (number of
        response matrices or ARF extensions, each a 1-based ``EXTVER``) and
        the OGIP links. Each
        group has ``src``, ``bkg``, ``rsp``, ``rmf``, ``arf``,
        ``pha2_rows`` and ``basis`` (``'ogip'`` or ``'stem'``).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """

    path = os.path.abspath(os.path.expanduser(split_row_suffix(path)[0]))
    if not os.path.exists(path):
        raise FileNotFoundError(2, 'No such file or directory', path)

    if os.path.isdir(path):
        candidates = sorted(
            os.path.join(path, name) for name in os.listdir(path) if not name.startswith('.')
        )
        candidates = [c for c in candidates if os.path.isfile(c) and is_inside_root(c, root_dir)]
    else:
        candidates = [path]

    rows = [row for row in (_describe_file(c) for c in candidates) if row is not None]
    backfiles = {
        split_row_suffix(_resolve_linked_path(os.path.dirname(row['path']), row['backfile']))[0]
        for row in rows
        if row['role'] == 'src' and row['backfile']
    }
    for row in rows:
        if row['role'] == 'src' and row['path'] in backfiles:
            row['role'] = 'bkg'
    groups = [_pair_group(row, rows, root_dir) for row in rows if row['role'] == 'src']

    return {'files': rows, 'groups': groups}


def check_response_files(entry):
    """Check that a data unit names one usable response.

    bayspec takes either ``rsp`` (which already holds the effective area)
    or ``rmf`` together with ``arf``, from which it builds the response.

    Args:
        entry: Mapping with optional ``rsp``, ``rmf`` and ``arf`` paths.

    Raises:
        ValueError: If no response is given, ``rsp`` comes with ``rmf`` or
            ``arf``, or ``rmf`` and ``arf`` come without each other.
    """

    rsp, rmf, arf = (entry.get(key) is not None for key in ('rsp', 'rmf', 'arf'))
    if not (rsp or rmf):
        raise ValueError('a data unit needs a response: pass rsp or rmf (with arf)')
    if rsp and rmf:
        raise ValueError('pass either rsp or rmf, not both')
    if rsp and arf:
        raise ValueError(
            'rsp already includes the effective area, so bayspec would ignore arf; '
            'pass the matrix as rmf together with arf, or drop arf'
        )
    if rmf != arf:
        raise ValueError(
            'rmf and arf build the response together: pass both, or pass the full matrix as rsp'
        )


def build_data_unit(entry):
    """Build a ``DataUnit`` from a session ``data_units`` entry.

    Args:
        entry: Dict with ``src`` and optional ``bkg``, ``rmf``, ``arf``,
            ``rsp`` (paths, type II rows as ``"path:ii"``), ``stat``,
            ``notc`` (keV), ``grpg``, ``rebn``, ``time`` (scalar or
            ``[t1, t2]`` in s) and ``weight``. Other keys are ignored.

    Raises:
        ValueError: If the response files do not form one response (see
            :func:`check_response_files`), or a type II response row names
            no extension of its file.
    """

    check_response_files(entry)
    check_extvers(entry)
    kwargs = {key: entry[key] for key in _ENTRY_KEYS if entry.get(key) is not None}
    if isinstance(kwargs.get('time'), list):
        kwargs['time'] = tuple(kwargs['time'])

    return DataUnit(**kwargs)


def describe_data_unit(unit):
    """Return a JSON-ready summary of a data unit.

    Returns:
        Dict with ``stat``, ``notc``, ``channels_noticed``, ``exposure`` (s),
        ``src_counts`` and ``bkg_counts`` (noticed channels) and
        ``response_range`` (keV, full channel range of the response).
    """

    chbin = np.asarray(unit.rsp_ins.chbin)

    return {
        'stat': unit.stat,
        'notc': unit.notc,
        'channels_noticed': int(np.sum(unit.noticing)),
        'exposure': float(unit.src_ins.exposure),
        'src_counts': float(np.sum(unit.src_counts)),
        'bkg_counts': float(np.sum(unit.bkg_counts)),
        'response_range': [float(np.min(chbin)), float(np.max(chbin))],
    }
