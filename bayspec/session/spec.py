"""Declarative session snapshot (``SessionSpec``) and small shared helpers.

The snapshot is plain JSON. It records what the user built -- data units,
data containers, model expressions, parameter settings, inferences and fit
results -- so that :class:`~bayspec.session.session.Session` can rebuild
every bayspec object after a restart, hand the state to a worker process,
and translate it into a standalone script.

Parameters are addressed by stable strings instead of ``par#`` indices,
which bayspec renumbers when a ``Cfg`` rebuilds a parameter table:

- ``'<model>/<component>/<label>'`` for a model parameter or config, where
  ``component`` is bayspec's own component key (``cpl``, ``cpl_2``);
- ``'<unit>/<label>'`` for a data-side parameter (``sf``, ``bf``, ``rf``).
"""

import hashlib

from ..__info__ import __version__

SPEC_FORMAT = 'bayspec-session'
SPEC_VERSION = 1

_SPEC_KEYS = ('data_units', 'data', 'models', 'infers', 'params', 'cfgs', 'links', 'results')
_LABEL_DROP = str.maketrans('', '', '$\\{}_ ')


def new_spec():
    """Return an empty session snapshot for the current bayspec version.

    Returns:
        Dict with ``format``, ``version``, ``bayspec_version`` and one empty
        container per section: ``data_units``, ``data``, ``models``,
        ``infers``, ``params``, ``cfgs``, ``results`` (dicts, insertion
        ordered) and ``links`` (list of address lists).
    """

    spec = {'format': SPEC_FORMAT, 'version': SPEC_VERSION, 'bayspec_version': __version__}
    for key in _SPEC_KEYS:
        spec[key] = [] if key == 'links' else {}

    return spec


def validate_spec(spec):
    """Check that ``spec`` is a session snapshot this version can read.

    Args:
        spec: Dict loaded from ``session.json`` or an imported spec file.

    Raises:
        ValueError: If ``spec`` is not a dict, has a foreign ``format``, an
            unsupported ``version``, or misses a section.
    """

    if not isinstance(spec, dict):
        raise ValueError(f'session spec should be a dict, got {type(spec).__name__}')
    if spec.get('format') != SPEC_FORMAT:
        raise ValueError(f'not a {SPEC_FORMAT} file: format is {spec.get("format")!r}')
    if spec.get('version') != SPEC_VERSION:
        raise ValueError(
            f'unsupported session spec version {spec.get("version")!r}, expected {SPEC_VERSION}'
        )
    missing = [key for key in _SPEC_KEYS if key not in spec]
    if missing:
        raise ValueError(f'session spec misses sections: {", ".join(missing)}')


def hash_file(path):
    """Return the SHA-256 digest of a file as ``'sha256:<hex>'``.

    Args:
        path: Path of an existing file.
    """

    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)

    return 'sha256:' + digest.hexdigest()


def normalize_label(label):
    """Fold a LaTeX parameter label into a loose lookup key.

    Drops ``$``, ``\\``, braces, underscores and spaces, then casefolds, so
    ``'log$E_{p}$'`` becomes ``'logep'`` and ``'$\\alpha$'`` becomes
    ``'alpha'``.

    Args:
        label: Parameter or config label as bayspec writes it, or as typed
            by a user.
    """

    return str(label).translate(_LABEL_DROP).casefold()


def match_label(query, labels):
    """Return the one label in ``labels`` that ``query`` names.

    A label matches when it equals ``query`` exactly or their
    :func:`normalize_label` keys are equal.

    Args:
        query: Label typed by the user.
        labels: Candidate labels, e.g. the keys of a component's ``params``.

    Returns:
        The matching label exactly as it appears in ``labels``.

    Raises:
        ValueError: If no label or more than one label matches; the message
            lists every candidate.
    """

    labels = list(labels)
    if query in labels:
        return query

    key = normalize_label(query)
    hits = [label for label in labels if normalize_label(label) == key]
    if len(hits) == 1:
        return hits[0]

    reason = 'is ambiguous' if hits else 'matches no parameter'
    raise ValueError(f'label {query!r} {reason}; choose one of: {", ".join(labels)}')


def parse_address(address):
    """Split a parameter address into its parts.

    Args:
        address: ``'<model>/<component>/<label>'`` or ``'<unit>/<label>'``.

    Returns:
        ``('model', model, component, label)`` or
        ``('data', unit, None, label)``.

    Raises:
        ValueError: If ``address`` is not a string with two or three
            non-empty parts.
    """

    if not isinstance(address, str):
        raise ValueError(f'address should be a string, got {type(address).__name__}')

    parts = address.split('/')
    if any(not part for part in parts) or len(parts) not in (2, 3):
        raise ValueError(
            f'bad address {address!r}: expected "<model>/<component>/<label>" or "<unit>/<label>"'
        )
    if len(parts) == 3:
        return ('model', *parts)

    return ('data', parts[0], None, parts[1])
