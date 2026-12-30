import shutil
import warnings

from astropy.io import fits
import numpy as np
import pytest

from _test_support import example_path
from bayspec.data.data import Data, DataUnit
from bayspec.model.local import cpl
from bayspec.model.model import Model
from bayspec.util.tools import parse_negrid, parse_ntgrid

ME_DIR = example_path('quickstart')
PHAII_DIR = example_path('phaii')


def _make_me_unit(**kwargs):

    defaults = dict(
        src=f'{ME_DIR}/me.src', bkg=f'{ME_DIR}/me.bkg', rsp=f'{ME_DIR}/me.rsp', notc=[8, 900]
    )
    defaults.update(kwargs)

    return DataUnit(**defaults)


def _count_setter(monkeypatch, cls, name, calls):

    orig = getattr(cls, name)

    def fset(self, value):

        calls.append(name)
        orig.fset(self, value)

    monkeypatch.setattr(cls, name, property(orig.fget, fset, doc=orig.__doc__))


def test_fit_with_and_fit_to_reject_invalid_values_without_mutation():

    data, model = Data([('me', _make_me_unit())]), cpl()

    with pytest.raises(TypeError, match='fit_with should be Model'):
        data.fit_with = object()
    with pytest.raises(TypeError, match='fit_to should be Data'):
        model.fit_to = object()
    with pytest.raises(AttributeError, match='no model fit with'):
        _ = data.fit_with
    with pytest.raises(AttributeError, match='no data fit to'):
        _ = model.fit_to

    data.fit_with = model
    with pytest.raises(TypeError):
        data.fit_with = 'cpl'
    with pytest.raises(TypeError):
        model.fit_to = 'data'
    assert data.fit_with is model
    assert model.fit_to is data


@pytest.mark.parametrize('side', ['data', 'model'])
def test_fit_binding_sets_back_reference_once(monkeypatch, side):

    data, model = Data([('me', _make_me_unit())]), cpl()
    calls = []
    _count_setter(monkeypatch, Data, 'fit_with', calls)
    _count_setter(monkeypatch, Model, 'fit_to', calls)

    if side == 'data':
        data.fit_with = model
        assert calls == ['fit_with', 'fit_to']
    else:
        model.fit_to = data
        assert calls == ['fit_to', 'fit_with']
    assert data.fit_with is model and model.fit_to is data

    calls.clear()
    data.fit_with = model
    model.fit_to = data
    assert calls == ['fit_with', 'fit_to']


def test_zero_background_shares_no_buffer_with_source():

    unit = _make_me_unit(bkg=None)
    src, bkg = unit.src_ins, unit.bkg_ins

    assert bkg.counts.dtype == float and not np.any(bkg.counts)
    assert bkg.errors.dtype == float and not np.any(bkg.errors)
    assert bkg.exposure == src.exposure and bkg.backscale == src.backscale
    assert np.array_equal(bkg.quality, src.quality) and bkg.quality is not src.quality
    assert np.array_equal(bkg.grouping, src.grouping) and bkg.grouping is not src.grouping
    assert not np.shares_memory(bkg.quality, src.quality)
    assert not np.shares_memory(bkg.grouping, src.grouping)


def test_meta_parsers_keep_types_and_bounds():

    assert parse_negrid(np.int64(2)) == 2 and type(parse_negrid(np.int64(2))) is int
    assert parse_ntgrid(1) == 1
    assert not hasattr(DataUnit, '_parse_negrid') and not hasattr(DataUnit, '_parse_ntgrid')
    assert type(DataUnit._parse_weight(np.int32(3))) is int
    assert type(DataUnit._parse_weight(np.float32(0.5))) is float
    zero = DataUnit._parse_weight(-0.0)
    assert zero == 0.0 and np.copysign(1.0, zero) == 1.0

    for bad in (1, 2.0, True, None, '5'):
        with pytest.raises(ValueError, match="'negrid'"):
            parse_negrid(bad)
    for bad in (0, 1.0, np.bool_(True)):
        with pytest.raises(ValueError, match="'ntgrid'"):
            parse_ntgrid(bad)
    for bad in (-1, -0.5, np.inf, np.nan, False, '1'):
        with pytest.raises(ValueError, match="'weight'"):
            DataUnit._parse_weight(bad)


def test_notice_unions_parsed_windows():

    chbin = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0]])

    assert DataUnit._notice(chbin) == [True] * 4
    assert DataUnit._notice(chbin, [[1, 2], [3, 5]]) == [True, False, True, True]
    assert DataUnit._notice(chbin, [[1.5, 3.5]]) == [False, True, False, False]


def test_setitem_and_delitem_release_units_no_longer_stored():

    old_u, new_u = _make_me_unit(), _make_me_unit()
    data = Data([('a', old_u), ('b', old_u)])

    data['a'] = new_u
    assert data in old_u._containers and data in new_u._containers
    del data['b']
    assert data not in old_u._containers
    data['a'] = new_u
    assert data in new_u._containers and data.names == ['a']


def test_write_grouping_adds_column_and_updates_type_ii_row(tmp_path):

    src_file = str(tmp_path / 'me.src')
    shutil.copy(f'{ME_DIR}/me.src', src_file)
    unit = _make_me_unit(src=src_file, grpg={'min_sigma': 3, 'max_bin': 10})
    unit.write_grouping()
    with fits.open(src_file) as hdul:
        spec = hdul['SPECTRUM']
        assert spec.columns.names == ['CHANNEL', 'COUNTS', 'STAT_ERR', 'GROUPING']
        assert np.array_equal(spec.data['GROUPING'], unit.grouping)

    src2_file = str(tmp_path / 'me.src2')
    shutil.copy(f'{PHAII_DIR}/me.src2', src2_file)
    with fits.open(src2_file) as hdul:
        names_before = hdul['SPECTRUM'].columns.names
        grouping_before = np.array(hdul['SPECTRUM'].data['GROUPING'])
    unit2 = DataUnit(
        src=f'{src2_file}:4',
        bkg=f'{PHAII_DIR}/me.bkg2:4',
        rsp=f'{PHAII_DIR}/me.rsp2',
        notc=[[15, 35], [42, 100]],
        grpg={'min_sigma': 3, 'max_bin': 10},
    )
    unit2.write_grouping()
    with fits.open(src2_file) as hdul:
        spec = hdul['SPECTRUM']
        assert spec.columns.names == names_before
        expected = grouping_before.copy()
        expected[4] = unit2.grouping
        assert np.array_equal(spec.data['GROUPING'], expected)


def test_write_grouping_rejects_bytesio_source():

    from io import BytesIO

    with open(f'{ME_DIR}/me.src', 'rb') as f:
        stream = BytesIO(f.read())
    stream.name = 'me.src'
    unit = _make_me_unit(src=stream)

    with pytest.raises(ValueError, match='src file path'):
        unit.write_grouping()


def test_data_rejects_non_units_and_incomplete_units_before_mutating():

    unit = _make_me_unit()
    data = Data([('me', unit)])

    with pytest.raises(TypeError, match=r"data entry 'bad' should be DataUnit, got int"):
        data['bad'] = 1
    with pytest.raises(TypeError, match=r"data entry 'bad' should be DataUnit, got object"):
        Data([('bad', object())])

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        incomplete = _make_me_unit(rsp=None)
    with pytest.raises(ValueError, match=r"DataUnit 'half' is incomplete"):
        data['half'] = incomplete
    assert list(data.data) == ['me']
    assert data not in incomplete._containers


def test_data_attach_and_detach_keep_subscriptions_symmetric():

    unit, other = _make_me_unit(), _make_me_unit()
    data = Data([('a', unit)])

    data['b'] = unit
    assert unit.name == 'b' and data in unit._containers
    del data['a']
    # still stored under 'b'
    assert data in unit._containers

    data['b'] = other
    assert data not in unit._containers
    assert other.name == 'b' and data in other._containers


def test_write_grouping_keeps_colon_directory_whole(tmp_path):

    colon_dir = tmp_path / 'run:12:00'
    colon_dir.mkdir()
    src_file = str(colon_dir / 'me.src')
    shutil.copy(f'{ME_DIR}/me.src', src_file)
    unit = _make_me_unit(src=src_file, grpg={'min_sigma': 3, 'max_bin': 10})
    unit.write_grouping()

    with fits.open(src_file) as hdul:
        assert np.array_equal(hdul['SPECTRUM'].data['GROUPING'], unit.grouping)


def test_write_grouping_keeps_vector_column_for_square_type_ii_file(tmp_path):

    from bayspec.data.response import Response

    nchan = 4
    path = str(tmp_path / 'square.pha2')
    spec = fits.BinTableHDU.from_columns(
        [
            fits.Column('SPEC_NUM', 'J', array=np.arange(1, nchan + 1)),
            fits.Column('COUNTS', f'{nchan}J', array=np.full((nchan, nchan), 50)),
            fits.Column('EXPOSURE', 'E', array=np.ones(nchan)),
        ],
        name='SPECTRUM',
    )
    fits.HDUList([fits.PrimaryHDU(), spec]).writeto(path)
    chbin = np.column_stack([np.arange(nchan) + 1.0, np.arange(nchan) + 2.0])
    unit = DataUnit(
        src=(path, 2),
        rsp=Response(chbin, chbin.copy(), np.eye(nchan)),
        stat='pstat',
        grpg={'min_evt': 100},
    )
    unit.write_grouping()

    with fits.open(path) as hdul:
        grouping = hdul['SPECTRUM'].data['GROUPING']
        assert grouping.shape == (nchan, nchan)
        assert np.array_equal(grouping[2], unit.grouping)
        assert np.array_equal(grouping[0], np.ones(nchan))


def test_bytesio_input_without_name_loads():

    from io import BytesIO

    with open(f'{ME_DIR}/me.src', 'rb') as f:
        stream = BytesIO(f.read())
    unit = _make_me_unit(src=stream)

    assert unit.src_name is None
    assert unit.npoint > 0


@pytest.mark.parametrize(
    ('src_counts', 'bkg_counts', 'expected'),
    [(0, 40, 2.302585), (100, 200, 4.512926), (100, 220, 4.161659), (100, 50, 64.074537)],
)
def test_net_counts_upperlimit_stays_finite_when_background_exceeds_counts(
    src_counts, bkg_counts, expected
):

    from types import SimpleNamespace

    unit = SimpleNamespace(
        src_counts=np.array([float(src_counts)]),
        bkg_counts=np.array([float(bkg_counts)]),
        corr_alpha=1.0,
        completeness=True,
    )

    assert DataUnit.net_counts_upperlimit(unit, 0.9) == pytest.approx(expected, rel=1e-6)


def test_empty_data_renders_text_and_html_tables():
    data = Data()

    text = str(data)
    html = data._repr_html_()

    assert '*** Data Parameters ***' in text
    assert 'Data Parameters' in html
    assert data.par_info.text_table == data.cfg_info.text_table


def _make_grouped_unit(grouping):

    from bayspec.data.response import Response
    from bayspec.data.spectrum import Source

    counts = np.array([30.0, 20.0, 10.0])
    src = Source(counts=counts, errors=np.sqrt(counts), exposure=10.0, grouping=np.array(grouping))
    rsp = Response(
        chbin=np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]),
        phbin=np.array([[1.0, 4.0]]),
        drm=np.ones((1, 3)),
    )

    return DataUnit(src=src, bkg=None, rsp=rsp, stat='cstat')


def test_all_zero_grouping_is_read_as_ungrouped():

    unit = _make_grouped_unit([0, 0, 0])

    assert list(unit.grouping) == [1, 1, 1]
    np.testing.assert_array_equal(unit.src_counts, [30.0, 20.0, 10.0])


def test_partial_zero_grouping_still_excludes_channels():

    unit = _make_grouped_unit([1, 0, 1])

    np.testing.assert_array_equal(unit.src_counts, [30.0, 10.0])


def test_grouping_without_any_valid_group_raises():

    with pytest.raises(ValueError, match='no group has all channels'):
        _make_grouped_unit([0, -1, -1])


def test_grouped_sums_ignore_nonfinite_or_huge_values_outside_and_before_slices():

    slices = np.array([[1, 3], [3, 4]])
    counts = np.array([np.nan, 10.0, 20.0, 5.0, np.inf])
    errors = np.array([1e9, 0.5, 0.5, 2.0, np.nan])
    drm = np.array([[np.nan, 1.0, 2.0, 3.0, np.inf], [1e30, 0.5, 0.5, 1.0, 0.0]])

    np.testing.assert_allclose(DataUnit._group_counts(counts, slices), [30.0, 5.0])
    np.testing.assert_allclose(DataUnit._group_errors(errors, slices), [np.sqrt(0.5), 2.0])
    np.testing.assert_allclose(DataUnit._group_drm(drm, slices), [[3.0, 3.0], [1.0, 1.0]])
    assert DataUnit._group_drm(drm, np.empty((0, 2), dtype=int)).shape == (2, 0)
