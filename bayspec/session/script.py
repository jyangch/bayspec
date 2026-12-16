"""Export a session snapshot as a standalone bayspec script.

The script follows ``examples/quickstart.py``: data units, data
containers, models, then settings in the same order the session rebuilds
them (configs, links, then priors, values and frozen flags), then one fit
per saved result: a maximum-likelihood fit, or a sampling run with the
plan's sampler, settings, seed and start values. Fits move parameter
values, so with several results every fit starts again from the values the
settings left. Data paths are absolute, so the script runs from any
directory; results go under a relative ``savepath``.
"""

import ast
import keyword
import textwrap

from .snapshot import parse_address, validate_spec

SAVEPATH_TOKEN = './bayspec_results'
_UNIT_KEYS = ('src', 'bkg', 'rmf', 'arf', 'rsp', 'notc', 'stat', 'grpg', 'rebn', 'time')
_BASE_IMPORTS = ('BayesInfer', 'Data', 'DataUnit', 'MaxLikeFit')

# names the script itself binds or calls, which no session object may take
_SCRIPT_NAMES = ('savepath', 'start_values', 'par', 'value', 'print')


def _session_names(spec):
    """Return every object name of a snapshot, in snapshot order."""

    return [*spec['data_units'], *spec['data'], *spec['models'], *spec['results']]


def _model_kinds(spec):
    """Return the sorted local model kinds that model expressions instantiate."""

    kinds = set()
    for entry in spec['models'].values():
        names = {
            n.id for n in ast.walk(ast.parse(entry['expr'], mode='eval')) if isinstance(n, ast.Name)
        }
        kinds |= names - set(spec['models'])

    return sorted(kinds)


def _prior_names(spec):
    """Return the sorted prior names used by parameter settings."""

    return sorted({s['prior']['name'] for s in spec['params'].values() if 'prior' in s})


def _make_variables(spec, reserved):
    """Map each object name to a Python variable that shadows no import or keyword.

    A clashing name gets a trailing underscore (``unif`` -> ``unif_``), the
    usual way to avoid shadowing a class.
    """

    taken = set(reserved)
    variables = {}
    for name in _session_names(spec):
        var = name
        while var in taken or keyword.iskeyword(var):
            var += '_'
        taken.add(var)
        variables[name] = var

    return variables


class _ExprWriter(ast.NodeTransformer):
    """Rewrite a model expression: session models become variables, kinds become calls."""

    def __init__(self, variables, models):

        self._variables = variables
        self._models = models

    def visit_Name(self, node):

        if node.id in self._models:
            return ast.Name(id=self._variables[node.id], ctx=ast.Load())

        return ast.Call(func=ast.Name(id=node.id, ctx=ast.Load()), args=[], keywords=[])


def _par_ref(address, variables):
    """Return the Python expression that reaches the parameter at ``address``."""

    kind, name, component, label = parse_address(address)
    if kind == 'data':
        return f'{variables[name]}.params[{label!r}]'

    return f'{variables[name]}.pdicts[{component!r}][{label!r}]'


def _unit_lines(var, entry):

    lines = [f'{var} = DataUnit(']
    lines += [f'    {key}={entry[key]!r},' for key in _UNIT_KEYS if entry.get(key) is not None]
    if entry.get('weight', 1) != 1:
        lines.append(f'    weight={entry["weight"]!r},')
    lines.append(')')

    return lines


def _start_lines(spec, variables):
    """Return lines that record every parameter value once the settings are applied."""

    owners = [f'*{variables[name]}.pdicts.values()' for name in spec['models']]
    owners += [f'{variables[name]}.params' for name in spec['data_units']]

    return [
        'start_values = [',
        '    (par, par.val)',
        f'    for params in [{", ".join(owners)}]',
        '    for par in params.values()',
        ']',
    ]


def _fit_lines(name, entry, spec, variables, restore, addresses=None):
    """Return the lines of one saved result: a maxlike fit or a sampling run.

    A sampling run's start values for parameters not in ``addresses`` (a
    config change removed them) become comments instead of failing lines.
    """

    lines = ['for par, value in start_values:', '    par.val = value'] if restore else []
    pairs = spec['infers'][entry['infer']]['pairs']
    pair_text = ', '.join(f'({variables[d]}, {variables[m]})' for d, m in pairs)
    var, target = variables[name], f'savepath + {"/" + name!r}'
    if entry['kind'] == 'maxlike':
        lines.append(f'{var} = MaxLikeFit([{pair_text}]).{entry["method"]}(savepath={target})')
        lines.append(f'print({var})')
        return lines

    for address, value in (entry.get('init_values') or {}).items():
        if addresses is not None and address not in addresses:
            lines.append(f'# start value of {address} skipped: the parameter no longer exists')
            continue
        lines.append(f'{_par_ref(address, variables)}.val = {value!r}')
    lines.append(f'{var} = BayesInfer([{pair_text}]).{entry["sampler"]}(')
    lines += [f'    {key}={value!r},' for key, value in entry['settings'].items()]
    lines += [f'    savepath={target},', f'    random_seed={entry["seed"]!r},', ')']
    lines += [f'print({var})', f'{var}.save({target})']

    return lines


def _needs_main_guard(spec):
    """Return whether a sampling run uses worker processes, which need a main guard."""

    return any(
        (entry['settings'].get('n_workers') or 1) > 1
        for entry in spec['results'].values()
        if entry['kind'] == 'posterior'
    )


def _setting_lines(spec, variables):
    """Return config, link and parameter lines in the session's rebuild order."""

    lines = []
    for address, value in spec['cfgs'].items():
        _, name, component, label = parse_address(address)
        lines.append(f'{variables[name]}.mdicts[{component!r}].config[{label!r}].val = {value!r}')
    for group in spec['links']:
        first = _par_ref(group[0], variables)
        lines += [f'{first}.link({_par_ref(other, variables)})' for other in group[1:]]
    for address, state in spec['params'].items():
        ref = _par_ref(address, variables)
        if 'prior' in state:
            args = ', '.join(repr(a) for a in state['prior'].get('args') or [])
            lines.append(f'{ref}.prior = {state["prior"]["name"]}({args})')
        if 'value' in state:
            lines.append(f'{ref}.val = {state["value"]!r}')
        if 'frozen' in state:
            lines.append(f'{ref}.frozen = {state["frozen"]!r}')

    return lines


def spec_to_script(spec, savepath=SAVEPATH_TOKEN, addresses=None):
    """Return a runnable Python script that rebuilds a session snapshot.

    Args:
        spec: A validated session snapshot.
        savepath: Directory the script writes fit results to; each result
            goes to ``<savepath>/<result name>``.
        addresses: Optional set of every parameter address the snapshot
            builds; saved start values outside it are written as comments.

    Returns:
        The script source, ending with a newline.

    Raises:
        ValueError: If ``spec`` is not a valid snapshot; names and settings
            are checked before any of them is written as code.
    """

    validate_spec(spec)
    kinds, priors = _model_kinds(spec), _prior_names(spec)
    kinds_of_results = {entry['kind'] for entry in spec['results'].values()}
    needed = (
        'posterior' in kinds_of_results,
        spec['data'],
        spec['data_units'],
        'maxlike' in kinds_of_results,
    )
    used = [name for name, need in zip(_BASE_IMPORTS, needed, strict=True) if need]
    reserved = {*used, *kinds, *priors, *_SCRIPT_NAMES}
    variables = _make_variables(spec, reserved)

    blocks = []
    imports = [f'from bayspec import {", ".join(used)}'] if used else []
    if kinds:
        imports.append(f'from bayspec.model.local import {", ".join(kinds)}')
    if priors:
        imports.append(f'from bayspec.util.prior import {", ".join(priors)}')
    blocks.append(imports)
    if spec['results']:
        blocks.append([f'savepath = {savepath!r}'])

    blocks += [_unit_lines(variables[name], entry) for name, entry in spec['data_units'].items()]
    if spec['data']:
        blocks.append(
            [
                f'{variables[name]} = Data([{", ".join(f"({u!r}, {variables[u]})" for u in units)}])'
                for name, units in spec['data'].items()
            ]
        )
    if spec['models']:
        writer = _ExprWriter(variables, spec['models'])
        lines = []
        for name, entry in spec['models'].items():
            tree = writer.visit(ast.parse(entry['expr'], mode='eval'))
            lines.append(f'{variables[name]} = {ast.unparse(tree)}')
        blocks.append(lines)
    settings = _setting_lines(spec, variables)
    if settings:
        blocks.append(settings)

    several = len(spec['results']) > 1
    if several:
        blocks.append(_start_lines(spec, variables))
    for i, (name, entry) in enumerate(spec['results'].items()):
        restore = several and i > 0
        blocks.append(_fit_lines(name, entry, spec, variables, restore, addresses))

    text = [block for block in blocks if block]
    if not _needs_main_guard(spec):
        return '\n\n'.join('\n'.join(block) for block in text) + '\n'

    body = '\n\n'.join('\n'.join(block) for block in text[1:])
    head = '\n'.join(text[0])

    return f"{head}\n\n\nif __name__ == '__main__':\n{textwrap.indent(body, '    ')}\n"
