"""Model catalog, safe model expressions, ordered parameter changes and links.

Only ``bayspec.model.local`` models are available in v1. Expressions are
parsed with :mod:`ast` and restricted to names, numbers and the four
arithmetic operators, so no user string is ever executed.
"""

import ast
import math
import operator
import os

from ..model.local import local_models
from ..util.prior import all_priors
from .check import check_prior, has_block, make_check
from .snapshot import check_param_state, is_real_number, match_label, parse_address

_KINDS = ('add', 'mul', 'math')
_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_CHANGE_KEYS = ('address', 'value', 'prior', 'frozen', 'cfg')

# configs whose numeric value must stay above (or at) a physical bound
_CFG_BOUNDS = {'redshift': (0.0, True), 'pivot_energy': (0.0, False)}


def _has_model_assets(model):
    """Return ``False`` when a model declares external asset paths that are missing."""

    for attr in ('mo_dir', 'cfg_dir'):
        asset = getattr(model, attr, None)
        if isinstance(asset, str) and not os.path.exists(asset):
            return False

    return True


def list_local_models(kind=None, keyword=None):
    """List the available local models, optionally filtered.

    Models whose optional external binary/config assets are not installed
    (such as ``katu`` or ``zxhsync`` in a pure wheel install) are skipped.

    Args:
        kind: ``'add'``, ``'mul'``, ``'math'`` or ``None`` for all.
        keyword: Case-insensitive text matched against name and description.

    Returns:
        List of ``{'name', 'kind', 'description', 'params'}`` rows sorted by name.

    Raises:
        ValueError: If ``kind`` is unknown.
    """

    if kind is not None and kind not in _KINDS:
        raise ValueError(f'kind should be one of {_KINDS}, got {kind!r}')

    rows = []
    for name in sorted(local_models):
        try:
            model = local_models[name]()
        except FileNotFoundError:
            continue
        if not _has_model_assets(model):
            continue
        doc = (type(model).__doc__ or '').strip().splitlines()
        row = {
            'name': name,
            'kind': model.type,
            'description': doc[0] if doc else '',
            'params': [label for params in model.pdicts.values() for label in params],
        }
        if kind is not None and row['kind'] != kind:
            continue
        if (
            keyword is not None
            and keyword.casefold() not in (name + ' ' + row['description']).casefold()
        ):
            continue
        rows.append(row)

    return rows


def list_prior_names():
    """Return the sorted names of the available prior distributions."""

    return sorted(all_priors)


def prior_to_spec(prior):
    """Return ``{'name', 'args'}`` that rebuilds ``prior``, or ``None`` without one."""

    if prior is None:
        return None

    args = [arg.item() if hasattr(arg, 'item') else arg for arg in prior.args]

    return {'name': type(prior).__name__, 'args': args}


def build_prior(prior_spec):
    """Instantiate a prior from ``{'name': ..., 'args': [...]}``.

    Raises:
        ValueError: If the name is unknown or the arguments do not fit.
    """

    if not isinstance(prior_spec, dict) or 'name' not in prior_spec:
        raise ValueError(f'prior should be {{"name": ..., "args": [...]}}, got {prior_spec!r}')

    name, args = prior_spec['name'], list(prior_spec.get('args') or [])
    if name not in all_priors:
        raise ValueError(f'unknown prior {name!r}; choose one of: {", ".join(list_prior_names())}')
    try:
        return all_priors[name](*args)
    except TypeError as exc:
        raise ValueError(f'bad arguments {args} for prior {name}: {exc}') from exc


def describe_model(model, name=None):
    """Return a JSON-ready view of a model's components, parameters and configs.

    Args:
        model: A bayspec model.
        name: Session name of ``model``; when given, each parameter and config
            row also carries its full ``address`` (``name/component/label``).
    """

    components = {}
    for key, params in model.pdicts.items():
        rows = []
        for label, par in params.items():
            row = {'label': label, 'value': par.val, 'prior': par.prior_info, 'frozen': par.frozen}
            if name is not None:
                row['address'] = f'{name}/{key}/{label}'
            rows.append(row)
        cfg_rows = []
        for label, cfg in model.cdicts[key].items():
            row = {'label': label, 'value': cfg.val}
            if name is not None:
                row['address'] = f'{name}/{key}/{label}'
            cfg_rows.append(row)
        components[key] = {'params': rows, 'cfgs': cfg_rows}

    return {'expr': model.expr, 'components': components}


def is_local_model(name):
    """Return whether ``name`` names a bayspec local model."""

    return name in local_models


def describe_local_model(name):
    """Return a JSON-ready view of a fresh local model instance.

    Raises:
        ValueError: If ``name`` is not a local model.
    """

    if not is_local_model(name):
        raise ValueError(f'unknown model {name!r}; list local models with list_models')

    return describe_model(local_models[name]())


def _validate_expr_tree(tree, existing):
    """Reject any node outside the arithmetic whitelist and any unknown name."""

    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.Load, *_BINOPS)):
            continue
        if isinstance(node, ast.BinOp):
            if type(node.op) not in _BINOPS:
                raise ValueError(
                    f'unsupported operator {type(node.op).__name__} in model expression'
                )
            continue
        if isinstance(node, ast.Name):
            if node.id not in existing and node.id not in local_models:
                raise ValueError(
                    f'unknown model {node.id!r}; use a session model or one of: '
                    f'{", ".join(sorted(local_models))}'
                )
            continue
        is_number = isinstance(node, ast.Constant) and type(node.value) in (int, float)
        if not is_number:
            raise ValueError(
                f'unsupported expression element {type(node).__name__}; only model names, '
                'numbers and + - * / are allowed'
            )


def parse_model_expr(expr, existing):
    """Parse a model expression and check it against the arithmetic whitelist.

    Args:
        expr: Expression such as ``'tbabs*(cpl+bb)'``.
        existing: Session model names (a mapping or set) the expression may use.

    Returns:
        The ``ast.Expression`` tree.

    Raises:
        ValueError: If the expression is empty or malformed, uses anything but
            names, numbers and ``+ - * /``, or names an unknown model.
    """

    if not isinstance(expr, str) or not expr.strip():
        raise ValueError('model expression should be a non-empty string')
    try:
        tree = ast.parse(expr.strip(), mode='eval')
    except SyntaxError as exc:
        raise ValueError(f'cannot parse model expression {expr!r}: {exc.msg}') from exc
    _validate_expr_tree(tree, existing)

    return tree


def _eval_expr_node(node, existing):
    """Build the model for one validated AST node."""

    if isinstance(node, ast.Expression):
        return _eval_expr_node(node.body, existing)
    if isinstance(node, ast.Name):
        return existing[node.id] if node.id in existing else local_models[node.id]()
    if isinstance(node, ast.Constant):
        return node.value

    left = _eval_expr_node(node.left, existing)
    right = _eval_expr_node(node.right, existing)

    return _BINOPS[type(node.op)](left, right)


def build_model_from_expr(expr, existing):
    """Build a model from an arithmetic expression of model names.

    A name resolves first to ``existing`` (the same instance is shared),
    else to a new ``local_models[name]()`` per occurrence.

    bayspec renames the right-hand component in place when two operands
    carry the same component key but are different instances (``cpl`` ->
    ``cpl_2``). Renaming a component of an existing session model would
    break its stored addresses, so that case is undone and refused.

    Args:
        expr: Expression such as ``'tbabs*(cpl+bb)'``.
        existing: Mapping of session model names to Model objects.

    Returns:
        The built model (an existing instance when ``expr`` is one name).

    Raises:
        ValueError: If the expression is empty, malformed, uses anything but
            names, numbers and ``+ - * /``, names an unknown model, or would
            rename a component of an existing model.
    """

    tree = parse_model_expr(expr, existing)

    original = {
        id(comp): (comp, comp.expr) for model in existing.values() for comp in model.mdicts.values()
    }
    model = _eval_expr_node(tree, existing)
    renamed = [(comp, old) for comp, old in original.values() if comp.expr != old]
    if renamed:
        for comp, old in renamed:
            comp.expr = old
        names = ', '.join(old for _, old in renamed)
        raise ValueError(
            f'building {expr!r} would rename component(s) {names} of an existing model; '
            'put the existing model on the left or use distinct components'
        )
    if isinstance(model, (int, float)):
        raise ValueError(f'model expression {expr!r} contains no model')

    return model


def _resolve_component(models, name, component):
    """Return the component model named ``component`` inside ``models[name]``."""

    if name not in models:
        raise ValueError(f'unknown model {name!r}; known models: {", ".join(models) or "none"}')
    mdicts = models[name].mdicts
    if component not in mdicts:
        raise ValueError(
            f'model {name!r} has no component {component!r}; components: {", ".join(mdicts)}'
        )

    return mdicts[component]


def resolve_param(models, units, address):
    """Return the ``Par`` an address names.

    Args:
        models: Mapping of session model names to Model objects.
        units: Mapping of session data-unit names to DataUnit objects.
        address: ``'<model>/<component>/<label>'`` or ``'<unit>/<label>'``.

    Raises:
        ValueError: If any part of the address does not resolve.
    """

    kind, name, component, label = parse_address(address)
    if kind == 'data':
        if name not in units:
            raise ValueError(
                f'unknown data unit {name!r}; known units: {", ".join(units) or "none"}'
            )
        params = units[name].params
    else:
        params = _resolve_component(models, name, component).params

    return params[match_label(label, params)]


def resolve_cfg(models, address):
    """Return the ``Cfg`` a model address names (``'<model>/<component>/<label>'``).

    Raises:
        ValueError: If the address is not a model address or does not resolve.
    """

    kind, name, component, label = parse_address(address)
    if kind != 'model':
        raise ValueError(f'config address should be "<model>/<component>/<label>", got {address!r}')
    config = _resolve_component(models, name, component).config

    return config[match_label(label, config)]


def check_cfg_value(address, cfg, new_val):
    """Refuse a config value of the wrong type or outside its physical range.

    The current value sets the type: a flag takes only ``True`` or
    ``False``, a number only a finite real number (never a bool), a string
    only a string. ``redshift`` must be >= 0 and ``pivot_energy`` > 0.

    Raises:
        ValueError: Naming the config and the value expected.
    """

    current = cfg.val
    if isinstance(current, bool):
        if not isinstance(new_val, bool):
            raise ValueError(f'config {address} should be true or false, got {new_val!r}')
        return
    if isinstance(current, str):
        if not isinstance(new_val, str):
            raise ValueError(f'config {address} should be a string, got {new_val!r}')
        return
    if current is None and new_val is None:
        return
    if not is_real_number(new_val) or not math.isfinite(new_val):
        raise ValueError(f'config {address} should be a finite number, got {new_val!r}')
    label = address.rsplit('/', 1)[-1]
    if label in _CFG_BOUNDS:
        bound, inclusive = _CFG_BOUNDS[label]
        if new_val < bound or (new_val == bound and not inclusive):
            relation = '>=' if inclusive else '>'
            raise ValueError(f'config {address} should be {relation} {bound:g}, got {new_val!r}')


def _snapshot_par(par):

    return (par, par.val, par.prior, par.frozen)


def _restore(par_snaps, cfg_snaps):
    """Undo parameter edits, then config edits, each in reverse order."""

    for par, value, prior, frozen in reversed(par_snaps):
        par.frozen = False
        par.prior = prior
        par.val = value
        par.frozen = frozen
    for cfg, value in reversed(cfg_snaps):
        cfg.val = value


def _is_outside_prior(par):
    """Return ``True`` when the parameter's value has zero prior density."""

    if par.prior is None:
        return False

    return not math.isfinite(float(par.prior.logpdf(par.val)))


def _extract_label(models, units, address):
    """Return the exact bayspec label of the parameter at ``address``."""

    kind, name, component, label = parse_address(address)
    params = units[name].params if kind == 'data' else models[name].mdicts[component].params

    return match_label(label, params)


def apply_changes(models, units, changes, require_priors=True):
    """Apply parameter and config edits as one atomic batch.

    Order is fixed: every ``cfg`` first (a config such as ``vfv_peak`` can
    switch a component's parameter table), then ``prior``, ``value`` and
    ``frozen`` of each parameter. If anything fails -- an unknown address,
    a bad prior or config value, a blocking prior check, a rejected value,
    a parameter left free without a prior -- every edit made so far is
    undone and ``ValueError`` is raised.

    Args:
        models: Mapping of session model names to Model objects.
        units: Mapping of session data-unit names to DataUnit objects.
        changes: List of dicts with ``address`` and any of ``value``,
            ``prior`` (``{'name', 'args'}``), ``frozen`` (bool) and ``cfg``.
        require_priors: Refuse a changed parameter left free without a
            prior. Rebuilds of a stored snapshot pass ``False``, so such a
            session still opens; fits then refuse it.

    Returns:
        List of non-blocking check records (warnings to relay).

    Raises:
        ValueError: On any invalid change; nothing stays modified.
    """

    for change in changes:
        if not isinstance(change, dict) or 'address' not in change:
            raise ValueError(f'each change should be a dict with an "address", got {change!r}')
        unknown = set(change) - set(_CHANGE_KEYS)
        if unknown:
            raise ValueError(
                f'unknown change keys {sorted(unknown)}; allowed: {", ".join(_CHANGE_KEYS)}'
            )
        if len(change) == 1:
            raise ValueError(f'change for {change["address"]} sets nothing')
        if 'cfg' in change and len(change) > 2:
            raise ValueError(f'change for {change["address"]} mixes cfg with parameter settings')
        if 'cfg' not in change:
            settings = {k: v for k, v in change.items() if k != 'address'}
            check_param_state(change['address'], settings)

    priors = {i: build_prior(c['prior']) for i, c in enumerate(changes) if 'prior' in c}
    par_snaps, cfg_snaps, checks = [], [], []
    try:
        for change in changes:
            if 'cfg' in change:
                cfg = resolve_cfg(models, change['address'])
                check_cfg_value(change['address'], cfg, change['cfg'])
                cfg_snaps.append((cfg, cfg.val))
                cfg.val = change['cfg']

        for i, change in enumerate(changes):
            if 'cfg' in change:
                continue
            par = resolve_param(models, units, change['address'])
            label = change['address'].rsplit('/', 1)[-1]
            par_snaps.append(_snapshot_par(par))
            if 'prior' in change:
                found = check_prior(
                    _extract_label(models, units, change['address']), change['prior']
                )
                if has_block(found):
                    raise ValueError(
                        '; '.join(c['message'] for c in found if c['level'] == 'block')
                    )
                checks.extend(found)
                par.prior = priors[i]
            if 'value' in change:
                par.val = change['value']
            if 'frozen' in change:
                par.frozen = change['frozen']
            if ('value' in change or 'prior' in change) and _is_outside_prior(par):
                checks.append(
                    make_check(
                        'warn',
                        'value_outside_prior',
                        f'value {par.val:g} of {label} lies outside its prior {par.prior.info}; '
                        'fits start from an impossible point until one of them changes',
                    )
                )
        for change in changes if require_priors else ():
            if 'cfg' in change:
                continue
            par = resolve_param(models, units, change['address'])
            if not par.frozen and par.prior is None:
                raise ValueError(
                    f'{change["address"]} has no prior, so it cannot be free; give it a prior '
                    "in the same change, e.g. {'name': 'unif', 'args': [low, high]}"
                )
    except Exception as exc:
        _restore(par_snaps, cfg_snaps)
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f'cannot apply change: {exc}') from exc

    return checks


def apply_links(models, units, groups):
    """Link the parameters of each address group to the group's first entry.

    Args:
        models: Mapping of session model names to Model objects.
        units: Mapping of session data-unit names to DataUnit objects.
        groups: List of address lists, each with at least two addresses.

    Raises:
        ValueError: If a group is too short or an address does not resolve;
            all addresses are resolved before any link is made.
    """

    resolved = []
    for group in groups:
        if not isinstance(group, (list, tuple)) or len(group) < 2:
            raise ValueError(f'each link group needs at least two addresses, got {group!r}')
        resolved.append([resolve_param(models, units, address) for address in group])

    for pars in resolved:
        for other in pars[1:]:
            if other is not pars[0]:
                pars[0].link(other)


def read_param_state(par):
    """Return ``{'value', 'frozen', 'prior'}`` for a parameter's live state.

    The prior is written out even when it is the component's default, so
    a parameter that took another component's default through a link
    keeps it after the link is gone.
    """

    state = {'value': par.val, 'frozen': par.frozen}
    prior = prior_to_spec(par.prior)
    if prior is not None:
        state['prior'] = prior

    return state


def read_link_settings(models, units, groups):
    """Return ``{address: (value, prior, frozen)}`` for every member of ``groups``."""

    settings = {}
    for group in groups:
        for address in group:
            par = resolve_param(models, units, address)
            settings[address] = (par.val, par.prior_info, par.frozen)

    return settings


def check_replaced_links(before, models, units, groups):
    """Warn about link members whose value, prior or frozen flag the link replaced.

    ``Par.link`` gives a group its first member's value and prior, and
    freezes it if any member was frozen, so the other members' own
    settings are lost without this warning.

    Args:
        before: :func:`read_link_settings` of ``groups`` before linking.
        models: Mapping of session model names to Model objects.
        units: Mapping of session data-unit names to DataUnit objects.
        groups: The address groups just linked.
    """

    after = read_link_settings(models, units, groups)
    checks = []
    for group in groups:
        replaced = []
        for address in group:
            if before[address] == after[address]:
                continue
            fields = zip(('value', 'prior', 'frozen'), before[address], after[address], strict=True)
            changes = [f'{field} {old} -> {new}' for field, old, new in fields if old != new]
            replaced.append(f'{address} ({", ".join(changes)})')
        if replaced:
            message = f'the link group led by {group[0]} now shares one setting: ' + '; '.join(
                replaced
            )
            checks.append(make_check('warn', 'link_settings_replaced', message))

    return checks


def merge_link_groups(groups):
    """Merge address groups that share a member into disjoint groups.

    Linking is transitive (``Par.link`` joins whole groups), so two groups
    with a common address are one group. Order follows first appearance.

    Returns:
        List of address lists with at least two members each.
    """

    merged = []
    for group in groups:
        members = list(dict.fromkeys(group))
        overlapping = [g for g in merged if set(g) & set(members)]
        for other in overlapping:
            merged.remove(other)
        combined = [a for g in overlapping for a in g]
        merged.append(list(dict.fromkeys(combined + members)))

    return [g for g in merged if len(g) > 1]


def list_param_addresses(models, units, model_names=None, unit_names=None):
    """Map every reachable ``Par`` to its first canonical address.

    Args:
        models: Mapping of session model names to Model objects.
        units: Mapping of session data-unit names to DataUnit objects.
        model_names: Restrict to these models (default all).
        unit_names: Restrict to these units (default all).

    Returns:
        List of ``(address, Par)`` in model then unit order, one entry per
        distinct ``Par`` (shared or linked instances appear once).
    """

    seen, rows = set(), []
    for name in models if model_names is None else model_names:
        for component, params in models[name].pdicts.items():
            for label, par in params.items():
                if id(par) not in seen:
                    seen.add(id(par))
                    rows.append((f'{name}/{component}/{label}', par))
    for name in units if unit_names is None else unit_names:
        for label, par in units[name].params.items():
            if id(par) not in seen:
                seen.add(id(par))
                rows.append((f'{name}/{label}', par))

    return rows


def find_par_address(models, units, address):
    """Return the first address, in model then unit order, of the parameter ``address`` names.

    A component shared by several models reaches one ``Par`` under several
    addresses (``m1/cpl/alpha`` and ``m2/cpl/alpha`` for ``m2 = tbabs*m1``).
    Link groups store this one address per parameter, so two aliases can
    neither link a parameter to itself nor hide that two groups meet.

    Raises:
        ValueError: If the address does not resolve.
    """

    par = resolve_param(models, units, address)

    return next(a for a, candidate in list_param_addresses(models, units) if candidate is par)


def list_cfg_owners(models):
    """Map ``id(Cfg)`` to its first canonical address in model order.

    A component shared by several models holds one ``Cfg`` per config, so
    the session stores its value once, under this address.
    """

    owners = {}
    for name, model in models.items():
        for component, member in model.mdicts.items():
            for label, cfg in member.config.items():
                owners.setdefault(id(cfg), f'{name}/{component}/{label}')

    return owners


def list_object_users(models, units, targets):
    """Return the names of the models and data units that hold ``targets``.

    Args:
        models: Mapping of session model names to Model objects.
        units: Mapping of session data-unit names to DataUnit objects.
        targets: ``Par`` or ``Cfg`` objects; a ``Par`` counts with every
            parameter linked to it.

    Returns:
        Set of model and data-unit names.
    """

    ids, stack = set(), list(targets)
    while stack:
        member = stack.pop()
        if id(member) not in ids:
            ids.add(id(member))
            stack.extend(getattr(member, 'mates', ()))

    names = set()
    for name, model in models.items():
        for member in model.mdicts.values():
            held = [*member.params.values(), *member.config.values()]
            if any(id(obj) in ids for obj in held):
                names.add(name)
    for name, unit in units.items():
        if any(id(par) in ids for par in unit.params.values()):
            names.add(name)

    return names


def expr_names(expr):
    """Return the set of names used in a model expression."""

    return {
        node.id for node in ast.walk(ast.parse(expr, mode='eval')) if isinstance(node, ast.Name)
    }


def list_param_owners(models, units):
    """Map ``id(Par)`` to the owner address of the parameter's link group.

    A component shared by several models, or a group of linked parameters,
    is one setting with one owner: the first address, in model then unit
    order, of any member. The session stores each setting under its owner
    address, so a later edit through any alias replaces the earlier one.

    Args:
        models: Mapping of session model names to Model objects.
        units: Mapping of session data-unit names to DataUnit objects.
    """

    rows = list_param_addresses(models, units)
    position = {id(par): i for i, (_, par) in enumerate(rows)}
    owners = {}
    for _, par in rows:
        if id(par) in owners:
            continue
        group, stack = {}, [par]
        while stack:
            member = stack.pop()
            if id(member) not in group:
                group[id(member)] = member
                stack.extend(member.mates)
        first = min(position[i] for i in group if i in position)
        for i in group:
            owners[i] = rows[first][0]

    return owners
