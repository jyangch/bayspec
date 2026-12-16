"""Declarative session snapshot and small shared helpers.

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

import copy
import hashlib
import json
import keyword
import math
import re
from types import MappingProxyType

from ..__info__ import __version__
from ..model.local import local_models
from ..util.prior import all_priors
from .infer import MAXLIKE_METHODS, SAMPLERS, check_sampler_settings

SPEC_FORMAT = 'bayspec-session'
SPEC_VERSION = 1
FIT_SECTIONS = ('data_units', 'data', 'models', 'infers', 'params', 'cfgs', 'links')

_SPEC_KEYS = ('data_units', 'data', 'models', 'infers', 'params', 'cfgs', 'links', 'results')
_LABEL_DROP = str.maketrans('', '', '$\\{}_ ')
_NAMED_SECTIONS = ('data_units', 'data', 'models', 'infers', 'results')
NAME_PATTERN = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')

# what one object of each named section is called in messages
SECTION_LABELS = MappingProxyType(
    {
        'data_units': 'data unit',
        'data': 'data container',
        'models': 'model',
        'infers': 'inference',
        'results': 'result',
    }
)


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


def check_name(name):
    """Check that ``name`` can name a session object (and a script variable).

    Raises:
        ValueError: If ``name`` is not an identifier, is a Python keyword or
            is a bayspec local model.
    """

    if not isinstance(name, str) or not NAME_PATTERN.match(name) or keyword.iskeyword(name):
        raise ValueError(
            f'name {name!r} should be a letter or _ followed by letters, digits or _ '
            '(and not a Python keyword)'
        )
    if name in local_models:
        raise ValueError(f'name {name!r} is a bayspec local model; choose another name')


def is_real_number(value):
    """Return ``True`` for a finite int or float that is not a bool."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False

    return math.isfinite(value)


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
            non-empty parts, or holds a line break or other non-printable
            character (an address is written into comments of exported
            scripts, where a line break would start a line of code).
    """

    if not isinstance(address, str):
        raise ValueError(f'address should be a string, got {type(address).__name__}')
    if not address.isprintable():
        raise ValueError(f'bad address {address!r}: non-printable characters are not allowed')

    parts = address.split('/')
    if any(not part for part in parts) or len(parts) not in (2, 3):
        raise ValueError(
            f'bad address {address!r}: expected "<model>/<component>/<label>" or "<unit>/<label>"'
        )
    if len(parts) == 3:
        return ('model', *parts)

    return ('data', parts[0], None, parts[1])


def check_param_state(address, state):
    """Check one stored parameter setting (``value``, ``prior``, ``frozen``).

    Raises:
        ValueError: On unknown keys, a non-finite or non-numeric value, an
            unknown prior or non-numeric prior arguments, or a non-bool
            ``frozen``.
    """

    if not isinstance(state, dict):
        raise ValueError(f'setting of {address} should be a mapping')
    unknown = set(state) - {'value', 'prior', 'frozen'}
    if unknown:
        raise ValueError(f'setting of {address} has unknown keys: {", ".join(sorted(unknown))}')
    if 'value' in state and not is_real_number(state['value']):
        raise ValueError(f'value of {address} should be a finite number, got {state["value"]!r}')
    if 'frozen' in state and not isinstance(state['frozen'], bool):
        raise ValueError(f'frozen of {address} should be true or false')
    if 'prior' in state:
        prior = state['prior']
        if not isinstance(prior, dict) or prior.get('name') not in all_priors:
            raise ValueError(f'prior of {address} should name one of: {", ".join(all_priors)}')
        args = prior.get('args') or []
        if not isinstance(args, list) or not all(is_real_number(arg) for arg in args):
            raise ValueError(f'prior arguments of {address} should be finite numbers')


def _validate_names(spec):
    """Check every object name and that no name is used in two sections."""

    seen = {}
    for section in _NAMED_SECTIONS:
        if not isinstance(spec[section], dict):
            raise ValueError(f'session spec section {section!r} should be a mapping')
        for name in spec[section]:
            check_name(name)
            if name in seen:
                raise ValueError(f'name {name!r} is used in both {seen[name]} and {section}')
            seen[name] = section


def _validate_posterior_entry(name, entry):
    """Check the fields of a posterior result that reach the disk or a script.

    The job id names a folder the session may delete, and the sampler
    settings become keyword arguments of the exported script, so both are
    held to identifier rules; an imported snapshot must not reach outside
    the session nor inject code.

    Raises:
        ValueError: Naming the first field that is malformed.
    """

    where = f'result {name!r}'
    if entry.get('sampler') not in SAMPLERS:
        raise ValueError(f'{where} has unknown sampler {entry.get("sampler")!r}')
    if entry.get('job') != name:
        raise ValueError(f'{where} should name its own sampling job, got job {entry.get("job")!r}')
    if not isinstance(entry.get('savepath'), str):
        raise ValueError(f'{where} should record its sampler files as a savepath string')
    if not isinstance(entry.get('data_fingerprint'), dict):
        raise ValueError(f'{where} should record a data_fingerprint mapping')
    settings = entry.get('settings')
    if not isinstance(settings, dict):
        raise ValueError(f'{where} should record its sampler settings as name: value pairs')
    try:
        check_sampler_settings(entry['sampler'], settings)
    except ValueError as exc:
        raise ValueError(f'{where} has bad sampler settings: {exc}') from None
    seed = entry.get('seed')
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f'{where} should record an integer seed, got {seed!r}')
    init_values = entry.get('init_values')
    if init_values is None:
        return
    if not isinstance(init_values, dict):
        raise ValueError(f'{where} should record init_values as address: value pairs')
    for address, value in init_values.items():
        try:
            parse_address(address)
        except ValueError:
            raise ValueError(f'{where} has init_values for a bad address {address!r}') from None
        if not is_real_number(value):
            raise ValueError(f'{where} has a non-numeric init_values entry for {address}')


def _validate_maxlike_entry(name, entry):
    """Check the method and best fit of a maximum-likelihood result.

    Raises:
        ValueError: On an unknown method, or a best fit that is not a mapping
            of addresses to finite numbers (sampling plans start from it).
    """

    if entry.get('method') not in MAXLIKE_METHODS:
        raise ValueError(f'result {name!r} has unknown method {entry.get("method")!r}')
    summary = entry.get('summary')
    if not isinstance(summary, dict):
        return
    best = summary.get('best')
    if not isinstance(best, dict) or not all(is_real_number(v) for v in best.values()):
        raise ValueError(f'result {name!r} should record its best fit as address: number pairs')


def _validate_references(spec):
    """Check that every reference between sections points at an existing object."""

    def require_object(name, section, where):

        if name not in spec[section]:
            raise ValueError(f'{where} refers to unknown {SECTION_LABELS[section]} {name!r}')

    for name, entry in spec['data_units'].items():
        if not isinstance(entry, dict) or not isinstance(entry.get('src'), str):
            raise ValueError(f'data unit {name!r} should be a mapping with a src path')
        if not isinstance(entry.get('hashes', {}), dict):
            raise ValueError(f'data unit {name!r} should record file hashes as a mapping')
    for name, units in spec['data'].items():
        if not isinstance(units, list) or not units:
            raise ValueError(f'data {name!r} should list its data units')
        for unit in units:
            require_object(unit, 'data_units', f'data {name!r}')
    for name, entry in spec['models'].items():
        if not isinstance(entry, dict) or not isinstance(entry.get('expr'), str):
            raise ValueError(f'model {name!r} should be a mapping with an expr string')
    for name, entry in spec['infers'].items():
        pairs = entry.get('pairs') if isinstance(entry, dict) else None
        if not isinstance(pairs, list) or not pairs:
            raise ValueError(f'inference {name!r} should list its [data, model] pairs')
        for pair in pairs:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(f'inference {name!r} has a malformed pair {pair!r}')
            require_object(pair[0], 'data', f'inference {name!r}')
            require_object(pair[1], 'models', f'inference {name!r}')
    for name, entry in spec['results'].items():
        kind = entry.get('kind') if isinstance(entry, dict) else None
        if kind == 'maxlike':
            _validate_maxlike_entry(name, entry)
        elif kind == 'posterior':
            _validate_posterior_entry(name, entry)
        else:
            raise ValueError(f'result {name!r} should be a maxlike or posterior result')
        if not isinstance(entry.get('summary'), dict):
            raise ValueError(f'result {name!r} should record its summary as a mapping')
        require_object(entry.get('infer'), 'infers', f'result {name!r}')

    owners = {**spec['data_units'], **spec['models']}
    addresses = [*spec['params'], *spec['cfgs']]
    for entry in spec['results'].values():
        addresses += list(entry.get('init_values') or {})
    if not isinstance(spec['links'], list):
        raise ValueError('session spec links should be a list of address lists')
    for group in spec['links']:
        if not isinstance(group, list):
            raise ValueError(f'link group {group!r} should be a list of addresses')
        addresses += group
    for address in addresses:
        name = parse_address(address)[1]
        if name not in owners:
            raise ValueError(f'parameter address {address!r} refers to unknown object {name!r}')


def validate_spec(spec):
    """Check that ``spec`` is a session snapshot this version can read.

    Args:
        spec: Dict loaded from ``session.json`` or an imported spec file.

    Raises:
        ValueError: If ``spec`` is not a dict, has a foreign ``format``, an
            unsupported ``version``, misses a section, has a section or field
            of the wrong type, or holds a malformed name, reference, setting,
            sampler setting or result summary.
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
    for section in ('params', 'cfgs'):
        if not isinstance(spec[section], dict):
            raise ValueError(f'session spec section {section!r} should be a mapping')
    _validate_names(spec)
    _validate_references(spec)
    for address, state in spec['params'].items():
        check_param_state(address, state)


def fit_sections(spec):
    """Return a deep copy of the sections of ``spec`` that define a fit."""

    return copy.deepcopy({key: spec[key] for key in FIT_SECTIONS})


def fit_hash(spec):
    """Return the SHA-256 of the fit-defining sections of ``spec``.

    Results, history and versions are left out, so a plan stays valid while
    only results change.
    """

    text = json.dumps(fit_sections(spec), sort_keys=True)

    return 'sha256:' + hashlib.sha256(text.encode()).hexdigest()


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
