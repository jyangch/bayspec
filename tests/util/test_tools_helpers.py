from io import BytesIO
import json
import warnings

import numpy as np
import pytest

from bayspec.util.info import Info
import bayspec.util.tools as tools_module
from bayspec.util.tools import (
    JsonEncoder,
    SuperDict,
    _parse_ic_float,
    dispatch_fits_loader,
    get_fingerprint,
    get_obj_name,
    json_dump,
    resolve_fits_input,
    validate_scalar,
)


def test_json_encoder_accepts_a_bytesio_without_name():
    assert json.loads(json.dumps({'src': BytesIO(b'x')}, cls=JsonEncoder)) == {'src': None}

    named = BytesIO(b'x')
    named.name = 'src.pha'
    assert json.dumps(named, cls=JsonEncoder) == '"src.pha"'


def test_superdict_positions_accept_numpy_integers_but_not_booleans():
    ordered = SuperDict([('a', 1), ('b', 2), (True, 3)])

    assert ordered[np.int64(2)] == 2
    assert ordered[True] == 3
    with pytest.raises(IndexError):
        ordered[np.int32(4)]


def test_superdict_rejects_unsigned_zero_without_overflow():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(IndexError):
            SuperDict(a=1)[np.uint8(0)]


def test_fingerprint_handles_sets_and_mixed_dict_keys():
    assert get_fingerprint({1: 'x', 'a': [1, 2]}) == get_fingerprint({'a': [1, 2], 1: 'x'})
    assert get_fingerprint({1, 'a'}) == get_fingerprint({'a', 1})
    assert get_fingerprint({1, 2}) != get_fingerprint(frozenset({1, 2}))
    hash(get_fingerprint({'a': {1, 'b'}, 2: np.arange(3)}))


def test_fingerprint_fast_path_matches_recursion_and_keeps_bool_tags():
    values = (np.float64(0.5), 1.5, 2, 'a', np.int64(3))

    assert get_fingerprint(values) == ('tuple', values)
    assert get_fingerprint(list(values)) == ('list', values)
    assert get_fingerprint((1.0, True)) == ('tuple', (1.0, ('bool', True)))
    assert get_fingerprint((1.0, True)) != get_fingerprint((1.0, 1))


@pytest.mark.parametrize(
    ('bounds', 'value', 'message'),
    [
        ({'gt': 0}, 0, "'x' must be > 0, got 0"),
        ({'ge': 1}, 0, "'x' must be >= 1, got 0"),
        ({'lt': 1.5}, 2, "'x' must be < 1.5, got 2"),
        ({'le': 1}, 2, "'x' must be <= 1, got 2"),
        ({'ge': np.nan}, 2, "bound 'ge' must be a finite real number, got nan"),
        ({'le': True}, 2, "bound 'le' must be a finite real number, got True"),
    ],
)
def test_validate_scalar_bound_messages(bounds, value, message):
    with pytest.raises(ValueError) as excinfo:
        validate_scalar('x', value, int, **bounds)
    assert str(excinfo.value) == message


def test_validate_scalar_checks_bounds_in_order_and_rejects_bool_bounds():
    assert validate_scalar('x', 3, int, gt=0, ge=1, lt=10, le=3) == 3
    with pytest.raises(ValueError) as excinfo:
        validate_scalar('x', 0, int, gt=0, le=-1)
    assert str(excinfo.value) == "'x' must be > 0, got 0"
    with pytest.raises(ValueError, match='numeric bounds are not supported when dtype is bool'):
        validate_scalar('x', True, bool, lt=1)


def test_info_row_helpers_read_rows_by_key_and_accept_empty_input():
    rows = [{'a': 1, 'b': 2}, {'b': 4, 'a': 3}]

    assert Info.list_dict_to_list(rows) == [['a', 'b'], [1, 2], [3, 4]]
    assert Info.list_dict_to_list([]) == []
    assert Info.list_dict_to_dict([]) == {}
    assert Info.list_to_list_dict([]) == []


def test_info_formats_float32_like_float64():
    info = Info({'v': [np.float32(1.23456), np.float64(1.23456)]})

    assert info.sanitized_data_dict['v'] == ['1.235', '1.235']


@pytest.mark.parametrize(
    ('file_obj', 'ii', 'expected'),
    [
        ('/data/src.pha:5', None, ('/data/src.pha', 5)),
        ('/data/12:00:00/src.pha', 2, ('/data/12:00:00/src.pha', 2)),
        ('/data/src.pha:5', 2, ('/data/src.pha:5', 2)),
        ('/data/12:00:00/src.pha:3', None, ('/data/12:00:00/src.pha', 3)),
    ],
)
def test_row_index_is_read_from_the_path_only_without_ii(file_obj, ii, expected):
    assert resolve_fits_input(file_obj, ii, indexed=True) == expected


def test_indexed_path_without_a_row_index_is_rejected():
    with pytest.raises(TypeError, match='ii should be int'):
        resolve_fits_input('/data/12:00:00/src.pha', indexed=True)


@pytest.mark.parametrize(
    ('file_obj', 'ii', 'expected'),
    [
        ('/data/src.pha', None, 'single'),
        ('/data/12:00:00/src.pha', None, 'single'),
        ('/data/src.pha:5', None, 'indexed'),
        ('/data/src.pha', 0, 'indexed'),
    ],
)
def test_dispatch_routes_only_integer_suffixes_to_the_indexed_loader(file_obj, ii, expected):
    assert (
        dispatch_fits_loader(file_obj, ii, lambda f: 'single', lambda f, i: 'indexed') == expected
    )


def test_parse_ic_float_rejects_booleans_with_the_given_message():
    with pytest.raises(ValueError, match=r'^bad value$'):
        _parse_ic_float(True, 'bad value')


def test_tools_no_longer_reexports_the_plot_helpers():
    assert not hasattr(tools_module, 'apply_plt_rcparams')
    assert not hasattr(tools_module, 'apply_plt_legend')


def test_json_dump_creates_parent_dirs_and_accepts_path_like(tmp_path, monkeypatch):
    nested = tmp_path / 'a' / 'b' / 'res.json'
    json_dump({'x': np.float64(1.5)}, nested)
    monkeypatch.chdir(tmp_path)
    json_dump({'y': 2}, 'bare.json')

    with open(nested, encoding='utf-8') as f:
        assert json.load(f) == {'x': 1.5}
    with open(tmp_path / 'bare.json', encoding='utf-8') as f:
        assert json.load(f) == {'y': 2}


def test_fingerprint_separates_bools_from_equal_numbers():

    assert get_fingerprint(True) != get_fingerprint(1)
    assert get_fingerprint((np.bool_(False),)) != get_fingerprint((0,))
    assert get_fingerprint(True) == get_fingerprint(np.bool_(True))


def test_fingerprint_handles_object_arrays_void_scalars_and_nan():

    arr1 = np.array(['hello_12345', 'world_67890'], dtype=object)
    arr2 = np.array([''.join(['hello_', '12345']), ''.join(['world_', '67890'])], dtype=object)
    assert get_fingerprint(arr1) == get_fingerprint(arr2)

    dt = np.dtype([('a', int), ('b', object)])
    sarr = np.array([(1, [1, 2]), (2, {'k': 3})], dtype=dt)
    assert isinstance(hash(get_fingerprint(sarr)), int)

    assert get_fingerprint(float('nan')) == get_fingerprint(np.nan)
    assert get_fingerprint([1.0, float('nan')]) == get_fingerprint([1.0, np.nan])


def test_fingerprint_distinguishes_structured_dtypes_with_same_itemsize():

    s1 = np.array([(1, 2.0)], dtype=[('a', '<i8'), ('b', '<f8')])
    s2 = np.array([(1, 2.0)], dtype=[('x', '<i8'), ('y', '<f8')])
    s3 = np.array([(1, 0x4000000000000000)], dtype=[('a', '<i8'), ('b', '<i8')])

    assert s1.dtype.str == s2.dtype.str == s3.dtype.str
    assert get_fingerprint(s1) != get_fingerprint(s2)
    assert get_fingerprint(s1) != get_fingerprint(s3)
    assert get_fingerprint(s1[0]) != get_fingerprint(s2[0])
    assert get_fingerprint(s1[0]) != get_fingerprint(s3[0])
    assert isinstance(hash(get_fingerprint(s1)), int)
    assert isinstance(hash(get_fingerprint(s1[0])), int)


def test_get_obj_name_skips_ipython_cache_and_uses_earliest_binding():

    # pre-seed _, __, ___ before data to mirror IPython user_ns key order
    _ = __ = ___ = None
    data = object()
    _ = __ = ___ = _4 = data
    alias = data

    def inner(md):
        return get_obj_name(md)

    assert inner(data) == 'data'
    assert alias is data and _ is data and __ is data and ___ is data and _4 is data

    _private = object()
    assert get_obj_name(_private) == '_private'

    assert get_obj_name(object()) is None


def test_validate_scalar_accepts_numpy_types_and_optional_none():

    assert validate_scalar('flag', np.bool_(True), bool) is True
    assert validate_scalar('n', np.int64(4), int, ge=4, le=8) == 4
    assert validate_scalar('x', 2, float, gt=0.0, lt=3.0) == 2.0
    assert validate_scalar('opt', None, float, allow_none=True, gt=0.0) is None
    for bad_call in (
        lambda: validate_scalar('x', 1.0, str),
        lambda: validate_scalar('flag', True, bool, ge=0),
        lambda: validate_scalar('n', True, int),
        lambda: validate_scalar('x', np.bool_(False), float),
        lambda: validate_scalar('x', np.nan, float),
        lambda: validate_scalar('x', None, float),
        lambda: validate_scalar('x', 1.0, float, gt=np.nan),
        lambda: validate_scalar('x', 3.0, float, lt=3.0),
    ):
        with pytest.raises(ValueError):
            bad_call()
