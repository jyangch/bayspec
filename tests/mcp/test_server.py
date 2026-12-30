"""Tests for the bayspec MCP server tools and multi-session isolation."""

import json
import os
import shutil
import sys

import pytest

pytest.importorskip('mcp.server.fastmcp')
pytest.importorskip('anyio')

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.memory import create_connected_server_and_client_session

from _test_support import REPO_ROOT, subprocess_env
from bayspec.mcp.server import _prefix_next, _SessionHolder, build_server
from bayspec.session import Session

pytestmark = [pytest.mark.mcp, pytest.mark.anyio]

SAMPLING_AND_ANALYSIS_TOOLS = {
    'bayspec_plan_sampling',
    'bayspec_start_sampling',
    'bayspec_check_job',
    'bayspec_list_jobs',
    'bayspec_cancel_job',
    'bayspec_summarize_posterior',
    'bayspec_compare_models',
    'bayspec_calc_flux',
    'bayspec_calc_upperlimit',
    'bayspec_export_results',
}
ENVELOPE_KEYS = {'result', 'checks', 'next', 'files'}


def _text(result):
    return result.content[0].text


def _is_case_insensitive(folder):
    upper = os.path.join(os.path.dirname(folder), os.path.basename(folder).upper())

    return os.path.exists(upper)


async def test_tool_list_prefixed_and_annotated():
    async with create_connected_server_and_client_session(build_server()) as client:
        tools = (await client.list_tools()).tools
    names = {t.name for t in tools}
    assert all(name.startswith('bayspec_') for name in names)
    by_name = {t.name: t for t in tools}
    assert by_name['bayspec_list_models'].annotations.readOnlyHint
    assert by_name['bayspec_delete_object'].annotations.destructiveHint
    assert by_name['bayspec_build_model'].annotations.destructiveHint is False
    assert {'bayspec_open_session', 'bayspec_run_maxlike', 'bayspec_export_script'} <= names


async def test_instructions_are_the_protocol():
    async with create_connected_server_and_client_session(build_server()) as client:
        init = await client.initialize()
    assert 'bayspec_export_script' in init.instructions


async def test_quickstart_flow_over_mcp(tmp_path, me_files, he_files):
    workdir = str(tmp_path / 'fit')
    async with create_connected_server_and_client_session(build_server()) as client:
        calls = [
            ('bayspec_open_session', {'workdir': workdir}),
            ('bayspec_add_data_unit', {'name': 'me', **me_files, 'notc': [8, 900]}),
            ('bayspec_add_data_unit', {'name': 'he', **he_files, 'notc': [300, 38000]}),
            ('bayspec_build_data', {'name': 'gecam', 'units': ['me', 'he']}),
            ('bayspec_build_model', {'name': 'm1', 'expr': 'cpl'}),
            ('bayspec_update_params', {'changes': [{'address': 'm1/cpl/alpha', 'value': -0.8}]}),
            ('bayspec_setup_infer', {'name': 'fit1', 'pairs': [['gecam', 'm1']]}),
            ('bayspec_preview_fit', {'infer': 'fit1'}),
            ('bayspec_run_maxlike', {'infer': 'fit1'}),
        ]
        for name, args in calls:
            result = await client.call_tool(name, args)
            assert not result.isError, (name, _text(result))
        plot = await client.call_tool(
            'bayspec_plot', {'target': 'fit1_maxlike', 'kind': 'spectrum', 'style': 'vFv'}
        )
        export = await client.call_tool('bayspec_export_script', {})
    assert [c.type for c in plot.content].count('image') == 1
    assert os.path.exists(os.path.join(workdir, 'exports', 'fit_script.py'))
    assert '"next"' in _text(export)


async def test_error_is_readable(tmp_path):
    async with create_connected_server_and_client_session(build_server()) as client:
        await client.call_tool('bayspec_open_session', {'workdir': str(tmp_path / 'fit')})
        args = {'name': 'x', 'src': '/nope.pha', 'rsp': '/nope.rsp'}
        result = await client.call_tool('bayspec_add_data_unit', args)
    assert result.isError
    assert '/nope.pha' in _text(result) and 'Traceback' not in _text(result)


class _FaultyModel:
    """Stand-in local model whose constructor fails with its own ValueError."""

    def __init__(self):
        raise ValueError('broken constructor')


async def test_describe_local_model_keeps_constructor_error(monkeypatch):
    from bayspec.model.local import local_models

    monkeypatch.setitem(local_models, 'faulty', _FaultyModel)
    async with create_connected_server_and_client_session(build_server()) as client:
        faulty = await client.call_tool('bayspec_describe_model', {'name': 'faulty'})
        unknown = await client.call_tool('bayspec_describe_model', {'name': 'nosuchmodel'})
    assert faulty.isError and 'broken constructor' in _text(faulty)
    assert unknown.isError and 'call bayspec_list_models' in _text(unknown)


async def test_requires_open_session():
    async with create_connected_server_and_client_session(build_server()) as client:
        result = await client.call_tool('bayspec_build_model', {'name': 'm', 'expr': 'cpl'})
        models = await client.call_tool('bayspec_list_models', {'kind': 'mul'})
    assert result.isError and 'bayspec_open_session' in _text(result)
    assert not models.isError


async def test_workdir_outside_root_is_refused(tmp_path):
    server = build_server(root_dir=str(tmp_path / 'allowed'))
    async with create_connected_server_and_client_session(server) as client:
        result = await client.call_tool('bayspec_open_session', {'workdir': str(tmp_path / 'x')})
    assert result.isError and 'outside' in _text(result)


async def test_cli_smoke(tmp_path):
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            '-m',
            'bayspec.mcp',
            '--workdir',
            str(tmp_path / 'fit'),
            '--root-dir',
            str(tmp_path),
        ],
        env=subprocess_env(),
    )
    with anyio.fail_after(60):
        async with (
            stdio_client(params) as (read, write),
            ClientSession(read, write) as client,
        ):
            await client.initialize()
            tools = (await client.list_tools()).tools
            status = await client.call_tool('bayspec_get_session', {})
    assert len(tools) >= 20 and not status.isError


async def test_next_steps_cover_the_fit_flow(tmp_path, me_files):
    async with create_connected_server_and_client_session(build_server()) as client:
        opened = await client.call_tool('bayspec_open_session', {'workdir': str(tmp_path / 'f')})
        await client.call_tool(
            'bayspec_add_data_unit', {'name': 'me', **me_files, 'notc': [8, 900]}
        )
        await client.call_tool('bayspec_build_data', {'name': 'd', 'units': ['me']})
        await client.call_tool('bayspec_build_model', {'name': 'm1', 'expr': 'cpl'})
        await client.call_tool('bayspec_setup_infer', {'name': 'fit1', 'pairs': [['d', 'm1']]})
        preview = await client.call_tool('bayspec_preview_fit', {'infer': 'fit1'})
        fitted = await client.call_tool('bayspec_run_maxlike', {'infer': 'fit1'})
    assert 'bayspec_inspect_files' in json.loads(_text(opened))['next']
    assert 'bayspec_run_maxlike' in json.loads(_text(preview))['next']
    assert 'bayspec_plot' in json.loads(_text(fitted))['next']


async def test_open_session_on_startup_workdir(tmp_path):
    workdir = str(tmp_path / 'fit')
    async with create_connected_server_and_client_session(build_server(workdir=workdir)) as client:
        again = await client.call_tool('bayspec_open_session', {'workdir': workdir})
        other = await client.call_tool('bayspec_open_session', {'workdir': str(tmp_path / 'b')})
        back = await client.call_tool('bayspec_open_session', {'workdir': workdir})
    assert not again.isError and not other.isError and not back.isError, _text(again)


async def test_startup_error_is_reported_not_raised(tmp_path):
    server = build_server(workdir=str(tmp_path / 'fit'), root_dir=str(tmp_path / 'allowed'))
    async with create_connected_server_and_client_session(server) as client:
        result = await client.call_tool('bayspec_get_session', {})
    assert result.isError and 'outside' in _text(result)


async def test_run_maxlike_tool_keeps_fit_when_plot_fails(tmp_path, me_files, monkeypatch):
    def broken_plot(self, *args, **kwargs):
        raise RuntimeError('kaleido exploded')

    monkeypatch.setattr(Session, 'plot', broken_plot)
    workdir = str(tmp_path / 'fit')
    async with create_connected_server_and_client_session(build_server()) as client:
        for name, args in [
            ('bayspec_open_session', {'workdir': workdir}),
            ('bayspec_add_data_unit', {'name': 'me', **me_files, 'notc': [8, 900]}),
            ('bayspec_build_data', {'name': 'd', 'units': ['me']}),
            ('bayspec_build_model', {'name': 'm1', 'expr': 'cpl'}),
            ('bayspec_setup_infer', {'name': 'fit1', 'pairs': [['d', 'm1']]}),
        ]:
            await client.call_tool(name, args)
        result = await client.call_tool('bayspec_run_maxlike', {'infer': 'fit1'})
    assert not result.isError
    payload = json.loads(_text(result))
    assert payload['result']['stat'] > 0
    assert [c['code'] for c in payload['checks']] == ['plot_failed']
    assert payload['files']
    assert all(os.path.isfile(f) for f in payload['files'])
    assert any(f.endswith('1-maxlike_res.json') for f in payload['files'])


async def test_inspect_without_session_resolves_relative_to_root():
    server = build_server(root_dir=REPO_ROOT)
    async with create_connected_server_and_client_session(server) as client:
        result = await client.call_tool(
            'bayspec_inspect_files', {'path': 'examples/data/quickstart'}
        )
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert not result.isError
    assert 'absolute' in tools['bayspec_inspect_files'].description


async def test_describe_data_tool_is_not_read_only():
    async with create_connected_server_and_client_session(build_server()) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert tools['bayspec_describe_data'].annotations.readOnlyHint is False


async def test_sampling_and_analysis_tools_listed_and_annotated():
    async with create_connected_server_and_client_session(build_server()) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert len(tools) == 31 and set(tools) >= SAMPLING_AND_ANALYSIS_TOOLS
    assert tools['bayspec_cancel_job'].annotations.destructiveHint
    for name in ('bayspec_compare_models', 'bayspec_calc_flux', 'bayspec_calc_upperlimit'):
        assert tools[name].annotations.readOnlyHint, name
    for name in ('bayspec_check_job', 'bayspec_list_jobs', 'bayspec_summarize_posterior'):
        assert tools[name].annotations.readOnlyHint is False, name
    start = tools['bayspec_start_sampling'].description
    assert 'yes' in start and 'each new plan' in start and 'keeps running' in start
    assert 'no need to rebuild' in tools['bayspec_add_data_unit'].description


async def test_sampling_flow_over_mcp(tmp_path, me_files):
    workdir = str(tmp_path / 'fit')
    emcee = {'nstep': 300, 'discard': 100}

    async def call(client, name, args):
        result = await client.call_tool(name, args)
        assert not result.isError, (name, _text(result))
        payload = json.loads(_text(result))
        assert set(payload) == ENVELOPE_KEYS, name

        return result, payload

    async with create_connected_server_and_client_session(build_server()) as client:
        for name, args in [
            ('bayspec_open_session', {'workdir': workdir}),
            ('bayspec_add_data_unit', {'name': 'me', **me_files, 'notc': [8, 900]}),
            ('bayspec_build_data', {'name': 'd', 'units': ['me']}),
            ('bayspec_build_model', {'name': 'm1', 'expr': 'cpl'}),
            ('bayspec_build_model', {'name': 'm2', 'expr': 'band'}),
            ('bayspec_setup_infer', {'name': 'fit1', 'pairs': [['d', 'm1']]}),
            ('bayspec_setup_infer', {'name': 'fit2', 'pairs': [['d', 'm2']]}),
        ]:
            await call(client, name, args)

        for infer, job in (('fit1', 'p1'), ('fit2', 'p2')):
            _, plan = await call(
                client,
                'bayspec_plan_sampling',
                {'infer': infer, 'sampler': 'emcee', 'settings': emcee, 'name': job},
            )
            assert plan['result']['plan_id'] == job
            assert plan['next'] == ['bayspec_start_sampling']
            _, started = await call(
                client, 'bayspec_start_sampling', {'plan_id': job, 'wait': True}
            )
            assert started['result']['state'] == 'done'

        checked, payload = await call(client, 'bayspec_check_job', {'job_id': 'p1'})
        assert payload['result']['state'] == 'done'
        assert checked.content[-1].type == 'image'
        _, listed = await call(client, 'bayspec_list_jobs', {})
        assert {row['job_id'] for row in listed['result']} == {'p1', 'p2'}

        summarized, payload = await call(client, 'bayspec_summarize_posterior', {'name': 'p1'})
        assert summarized.content[-1].type == 'image'
        assert 'm1/cpl/$\\alpha$' in payload['result']['summary']['params']

        _, compared = await call(client, 'bayspec_compare_models', {'names': ['p1', 'p2']})
        assert compared['result']['best_model'] in ('p1', 'p2')
        _, flux = await call(client, 'bayspec_calc_flux', {'name': 'p1', 'emin': 10, 'emax': 1000})
        assert flux['result']['median'] > 0
        _, limit = await call(client, 'bayspec_calc_upperlimit', {'unit': 'me', 'cl': 0.9})
        assert limit['result']['net_counts'] > 0
        _, exported = await call(client, 'bayspec_export_results', {'name': 'p1'})
        assert exported['files'][0].endswith('p1.csv')
        _, cancelled = await call(client, 'bayspec_cancel_job', {'job_id': 'p1'})
        assert cancelled['result']['state'] == 'done'
        plotted = await client.call_tool(
            'bayspec_plot', {'target': 'p1', 'kind': 'corner', 'style': 'default'}
        )
        assert not plotted.isError and plotted.content[-1].type == 'image'


async def test_skill_resource_matches_guide():
    from bayspec.session.skill import list_skill_topics, read_skill

    async with create_connected_server_and_client_session(build_server()) as client:
        templates = (await client.list_resource_templates()).resourceTemplates
        assert [t.uriTemplate for t in templates] == ['bayspec://skill/{topic}']
        for topic in list_skill_topics():
            contents = (await client.read_resource(f'bayspec://skill/{topic}')).contents
            assert contents[0].text == read_skill(topic)
        guide = await client.call_tool('bayspec_get_guide', {'topic': 'nosuch'})
    assert guide.isError and 'protocol' in _text(guide)


async def test_reopening_same_workdir_rechecks_moved_files(tmp_path, me_files):
    data = tmp_path / 'data'
    data.mkdir()
    for key in ('src', 'bkg', 'rsp'):
        shutil.copy(me_files[key], data)
    files = {k: str(data / os.path.basename(v)) for k, v in me_files.items()}
    workdir = str(tmp_path / 'fit')
    async with create_connected_server_and_client_session(build_server()) as client:
        await client.call_tool('bayspec_open_session', {'workdir': workdir})
        await client.call_tool('bayspec_add_data_unit', {'name': 'me', **files, 'notc': [8, 900]})
        os.rename(files['src'], files['src'] + '.moved')
        reopened = json.loads(
            _text(await client.call_tool('bayspec_open_session', {'workdir': workdir}))
        )
    assert [c['code'] for c in reopened['checks']] == ['data_file_problem']


async def test_tools_send_unstructured_content():
    """Verify every tool returns plain content so inline images avoid JSON output schemas."""

    server = build_server()
    async with create_connected_server_and_client_session(server) as client:
        tools = (await client.list_tools()).tools
    assert tools and all(t.outputSchema is None for t in tools)


async def test_update_params_tool_unlinks(tmp_path):
    async with create_connected_server_and_client_session(build_server()) as client:
        await client.call_tool('bayspec_open_session', {'workdir': str(tmp_path / 'u')})
        await client.call_tool('bayspec_build_model', {'name': 'm1', 'expr': 'cpl'})
        await client.call_tool('bayspec_build_model', {'name': 'm2', 'expr': 'cpl'})
        await client.call_tool(
            'bayspec_update_params', {'changes': [], 'links': [['m1/cpl/alpha', 'm2/cpl/alpha']]}
        )
        result = await client.call_tool(
            'bayspec_update_params', {'changes': [], 'unlinks': ['m2/cpl/alpha']}
        )
    assert not result.isError, _text(result)
    assert json.loads(_text(result))['result']['unlinked'] == ['m2/cpl/alpha']


def test_holder_reopens_a_differently_cased_workdir_as_the_same_session(tmp_path):
    workdir = tmp_path / 'fitdir'
    holder = _SessionHolder(None)
    first = holder.open(str(workdir))
    if not _is_case_insensitive(str(workdir)):
        first.close()
        pytest.skip('file system is case-sensitive')
    try:
        assert holder.open(str(tmp_path / 'FITDIR')) is first
    finally:
        first.close()


async def test_inspect_files_before_open_skips_links_out_of_the_root(tmp_path, me_files):
    root, outside = tmp_path / 'allowed', tmp_path / 'outside'
    (root / 'obs').mkdir(parents=True)
    outside.mkdir()
    shutil.copy(me_files['src'], outside / 'secret.src')
    os.symlink(outside / 'secret.src', root / 'obs' / 'leak.src')
    server = build_server(root_dir=str(root))
    async with create_connected_server_and_client_session(server) as client:
        result = await client.call_tool('bayspec_inspect_files', {'path': str(root / 'obs')})
    assert not result.isError
    assert json.loads(_text(result))['result']['files'] == []


async def test_concurrent_workdirs_stay_isolated_in_one_server(tmp_path, me_files, he_files):
    dir_a = str(tmp_path / 'session_a')
    dir_b = str(tmp_path / 'session_b')
    server = build_server()
    async with create_connected_server_and_client_session(server) as client:
        for name, args in [
            ('bayspec_open_session', {'workdir': dir_a}),
            ('bayspec_open_session', {'workdir': dir_b}),
            (
                'bayspec_add_data_unit',
                {'name': 'me', **me_files, 'notc': [8, 900], 'workdir': dir_a},
            ),
            (
                'bayspec_add_data_unit',
                {'name': 'he', **he_files, 'notc': [300, 38000], 'workdir': dir_b},
            ),
            ('bayspec_build_data', {'name': 'd_a', 'units': ['me'], 'workdir': dir_a}),
            ('bayspec_build_model', {'name': 'm_a', 'expr': 'cpl', 'workdir': dir_a}),
            ('bayspec_build_data', {'name': 'd_b', 'units': ['he'], 'workdir': dir_b}),
            ('bayspec_build_model', {'name': 'm_b', 'expr': 'pl', 'workdir': dir_b}),
            ('bayspec_setup_infer', {'name': 'fit_a', 'pairs': [['d_a', 'm_a']], 'workdir': dir_a}),
            ('bayspec_setup_infer', {'name': 'fit_b', 'pairs': [['d_b', 'm_b']], 'workdir': dir_b}),
        ]:
            res = await client.call_tool(name, args)
            assert not res.isError, (name, _text(res))

        status_a = json.loads(
            _text(await client.call_tool('bayspec_get_session', {'workdir': dir_a}))
        )['result']['objects']
        status_b = json.loads(
            _text(await client.call_tool('bayspec_get_session', {'workdir': dir_b}))
        )['result']['objects']
        unopened = await client.call_tool(
            'bayspec_get_session', {'workdir': str(tmp_path / 'never_opened')}
        )
    assert status_a['data_units'] == ['me'] and status_a['models'] == ['m_a']
    assert status_b['data_units'] == ['he'] and status_b['models'] == ['m_b']
    assert unopened.isError and 'bayspec_open_session' in _text(unopened)


def test_import_suggests_get_session(workdir, me_files, tmp_path):
    s = Session.open(str(workdir))
    try:
        s.add_data_unit('me', **me_files, notc=[8, 900])
        s.build_data('d', ['me'])
        s.build_model('m1', 'cpl')
        s.setup_infer('fit1', [['d', 'm1']])
        path = tmp_path / 'spec.json'
        path.write_text(json.dumps(s._spec))
        env = s.import_spec(str(path))
    finally:
        s.close()

    assert env['next'] == ['status']
    assert _prefix_next(env)['next'] == ['bayspec_get_session']
