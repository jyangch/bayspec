"""Input validation and constructor guards for bayspec.data."""

from types import SimpleNamespace

from astropy.io import fits
import numpy as np
import pytest

from bayspec import Data
from bayspec.data import Auxiliary, Background, DataUnit, Response, Source
from bayspec.util.group import calculate_optimal_bin_widths


def _response(nchan=4, descending=False):
    chbin = np.column_stack([np.arange(1.0, nchan + 1), np.arange(2.0, nchan + 2)])
    if descending:
        chbin = chbin[::-1]
    return Response(chbin, chbin.copy(), np.eye(nchan))


def _source(nchan=4):
    counts = np.full(nchan, 10.0)
    return Source(counts, np.sqrt(counts), 1.0)


@pytest.mark.parametrize(
    ('grpg', 'match'),
    [
        ({'max_bin': 0}, "'max_bin' must be >= 1"),
        ({'max_bin': 1.5}, "'max_bin' must be an integer"),
        ({'min_evt': np.nan}, "'min_evt' must be a finite real number"),
        ({'min_sigma': 'x'}, "'min_sigma' must be a finite real number"),
        ({'method': 'unknown'}, 'unsupported grouping method'),
    ],
)
def test_grouping_rule_values_are_checked_before_reading_files(tmp_path, grpg, match):
    missing_src = str(tmp_path / 'nonexistent.src')
    with pytest.raises(ValueError, match=match):
        DataUnit(src=missing_src, grpg=grpg)


def test_optimal_widths_ignore_bad_fwhm_and_counts_in_excluded_channels():
    fwhm = np.array([0.0, 2.0, 2.0, np.nan])
    counts = np.array([np.nan, 10.0, 10.0, 5.0])
    valid = np.array([False, True, True, False])

    widths = calculate_optimal_bin_widths(fwhm, counts, valid=valid)

    assert widths[0] == 1 and widths[3] == 1


def test_arf_in_the_rsp_slot_raises_type_error():
    arf = Auxiliary(np.array([[1.0, 2.0], [2.0, 3.0]]), np.array([1.0, 1.0]))

    with pytest.raises(TypeError, match='should not be an Auxiliary'):
        DataUnit(src=_source(2), rsp=arf)


def test_from_rmf_arf_reads_public_attributes_of_duck_typed_inputs():
    bins = np.array([[1.0, 2.0], [2.0, 3.0]])
    rmf = SimpleNamespace(chbin=bins, phbin=bins, drm=np.eye(2))
    arf = SimpleNamespace(srp=np.array([2.0, 3.0]), phbin=bins)

    rsp = Response.from_rmf_arf(rmf, arf)

    np.testing.assert_array_equal(rsp.drm, np.diag([2.0, 3.0]))


def test_constructors_convert_lists_and_check_par_slots():
    src = Source([1, 2, 3], [1.0, 1.0, 1.0], 1.0)
    rsp = Response([[1.0, 2.0]], [[1.0, 2.0]], [[1.0]])

    assert isinstance(src.counts, np.ndarray) and isinstance(rsp.chbin, np.ndarray)
    with pytest.raises(TypeError, match='factor should be Par'):
        Source([1.0], [1.0], 1.0, factor=3)
    with pytest.raises(ValueError, match='2-column'):
        Auxiliary(np.ones((3, 3)), np.ones(3))


def test_arf_columns_are_read_by_name(tmp_path):
    cols = [
        fits.Column(name='SPECRESP', format='E', array=[5.0, 6.0]),
        fits.Column(name='ENERG_HI', format='E', array=[2.0, 3.0]),
        fits.Column(name='ENERG_LO', format='E', array=[1.0, 2.0]),
    ]
    hdu = fits.BinTableHDU.from_columns(cols, name='SPECRESP')
    path = str(tmp_path / 'swapped.arf')
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)

    arf = Auxiliary.from_arf(path)

    np.testing.assert_array_equal(arf.phbin, [[1.0, 2.0], [2.0, 3.0]])
    np.testing.assert_array_equal(arf.srp, [5.0, 6.0])


def test_flux_bands_use_channel_min_and_max_for_descending_rows():
    unit = DataUnit(src=_source(), rsp=_response(descending=True))

    assert Data([('u', unit)]).flux_bands == [[[1.0, 5.0]]]


def test_empty_data_has_an_empty_ebin():
    assert Data().ebin.shape == (0, 2)


@pytest.mark.parametrize('cl', [0.0, 1.0, 1.5, np.nan])
def test_upper_limit_rejects_confidence_outside_unit_interval(cl):
    unit = DataUnit(src=_source(), rsp=_response())

    with pytest.raises(ValueError, match="'cl' must be"):
        unit.net_counts_upperlimit(cl)


def test_limits_reject_an_incomplete_unit():
    with pytest.warns(UserWarning, match='response is missing'):
        unit = DataUnit(src=_source())

    with pytest.raises(ValueError, match='incomplete data unit'):
        unit.net_counts_upperlimit(0.9)
    with pytest.raises(ValueError, match='incomplete data unit'):
        unit.net_counts_significance_limit(3)


def test_write_grouping_keeps_other_rows_of_a_lowercase_pha2_column(tmp_path):
    counts = np.full((2, 3), 10.0)
    cols = [
        fits.Column(name='COUNTS', format='3E', array=counts),
        fits.Column(name='STAT_ERR', format='3E', array=np.sqrt(counts)),
        fits.Column(name='grouping', format='3J', array=np.array([[1, 1, 1], [1, -1, -1]])),
        fits.Column(name='EXPOSURE', format='E', array=[1.0, 1.0]),
    ]
    spec = fits.BinTableHDU.from_columns(cols, name='SPECTRUM')
    spec.header['POISSERR'] = False
    path = str(tmp_path / 'pha2.pha')
    fits.HDUList([fits.PrimaryHDU(), spec]).writeto(path)

    unit = DataUnit(src=(path, 0), rsp=_response(3), bkg=Background(np.zeros(3), np.ones(3), 1.0))
    unit.write_grouping()

    with fits.open(path) as hdu:
        np.testing.assert_array_equal(hdu['SPECTRUM'].data['GROUPING'][1], [1, -1, -1])


def test_arf_without_ogip_names_falls_back_to_column_positions(tmp_path):
    cols = [
        fits.Column(name='E_LO', format='E', array=[1.0, 2.0]),
        fits.Column(name='E_HI', format='E', array=[2.0, 3.0]),
        fits.Column(name='AREA', format='E', array=[5.0, 6.0]),
    ]
    hdu = fits.BinTableHDU.from_columns(cols, name='SPECRESP')
    path = str(tmp_path / 'legacy.arf')
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)

    arf = Auxiliary.from_arf(path)

    np.testing.assert_array_equal(arf.phbin, [[1.0, 2.0], [2.0, 3.0]])
    np.testing.assert_array_equal(arf.srp, [5.0, 6.0])
