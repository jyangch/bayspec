from io import BytesIO

import astropy.io.fits as fits
import numpy as np
import pytest

from bayspec.data.response import Auxiliary, BalrogResponse, Redistribution, Response
from bayspec.data.spectrum import Background, Source, Spectrum
from bayspec.util.param import Par


def _fits_bytes(*hdus):

    buffer = BytesIO()
    fits.HDUList([fits.PrimaryHDU(), *hdus]).writeto(buffer)
    buffer.seek(0)

    return buffer


def _rate_pha1():

    columns = [
        fits.Column(name='CHANNEL', format='J', array=np.arange(1, 4)),
        fits.Column(name='RATE', format='E', array=[1.0, 2.0, 4.0]),
        fits.Column(name='STAT_ERR', format='E', array=[0.5, 0.5, 1.0]),
        fits.Column(name='SYS_ERR', format='E', array=[0.1, 0.0, 0.0]),
    ]
    spec = fits.BinTableHDU.from_columns(columns, name='SPECTRUM')
    spec.header['EXPOSURE'] = 2.0
    spec.header['BACKSCAL'] = 3

    return _fits_bytes(spec)


def _counts_pha2():

    columns = [
        fits.Column(name='SPEC_NUM', format='J', array=[1, 2]),
        fits.Column(name='COUNTS', format='3J', array=[[1, 4, 9], [16, 25, 36]]),
        fits.Column(name='EXPOSURE', format='E', array=[10.0, 20.0]),
    ]
    spec = fits.BinTableHDU.from_columns(columns, name='SPECTRUM')
    spec.header['BACKSCAL'] = 2

    return _fits_bytes(spec)


def _toy_response():

    chbin = np.array([[0.0, 1.0], [1.0, 2.0]])
    phbin = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]])

    return Response(chbin, phbin, np.ones((3, 2)))


def test_rate_pha_is_converted_to_counts_with_quadrature_errors():
    buffer = _rate_pha1()

    src = Source.from_src(buffer)

    assert buffer.tell() == 0
    np.testing.assert_array_equal(src.counts, [2.0, 4.0, 8.0])
    np.testing.assert_allclose(src.errors, np.sqrt([1.0 + 0.2**2, 1.0, 4.0]))
    assert src.exposure == 2.0
    assert src.backscale == 3.0
    np.testing.assert_array_equal(src.quality, [0, 0, 0])
    np.testing.assert_array_equal(src.grouping, [1, 1, 1])


def test_pha2_row_reads_counts_and_float_header_backscale():
    src = Source.from_src2(_counts_pha2(), 1)
    bkg = Background.from_plain(_counts_pha2(), ii=0)

    np.testing.assert_array_equal(src.counts, [16.0, 25.0, 36.0])
    np.testing.assert_array_equal(src.errors, [4.0, 5.0, 6.0])
    assert src.exposure == 20.0
    assert isinstance(src.backscale, float) and src.backscale == 2.0
    np.testing.assert_array_equal(bkg.counts, [1.0, 4.0, 9.0])


@pytest.mark.parametrize(
    'loader',
    [
        Source.from_src2,
        Background.from_bkg2,
        Response.from_rsp2,
        Redistribution.from_rmf2,
        Auxiliary.from_arf2,
    ],
)
def test_indexed_loaders_without_row_index_raise_type_error(loader):
    with pytest.raises(TypeError, match='ii should be int'):
        loader(BytesIO(b''))

    with pytest.raises(TypeError, match='ii should be int'):
        loader('no_index.fits')


def test_spectrum_factor_rejects_non_par_and_keeps_old_value():
    spec = Spectrum(np.ones(3), np.ones(3), 1.0)
    old_factor = Par(2.0)
    spec.factor = old_factor

    with pytest.raises(TypeError, match='factor should be Par or None'):
        spec.factor = 3.0

    assert spec.factor is old_factor

    spec.factor = None
    assert spec.factor.val == 1 and spec.factor.frozen


@pytest.mark.parametrize('name', ['ra', 'dec', 'factor'])
def test_response_par_setters_reject_non_par_and_keep_old_value(name):
    rsp = _toy_response()
    old_par = getattr(rsp, name)

    with pytest.raises(TypeError, match=f'{name} should be Par or None'):
        setattr(rsp, name, 1.0)

    assert getattr(rsp, name) is old_par


def test_response_none_setters_install_documented_defaults():
    rsp = _toy_response()
    rsp.ra = None
    rsp.dec = None
    rsp.factor = None

    assert not rsp.ra.frozen and rsp.ra.prior is not None
    assert not rsp.dec.frozen and rsp.dec.prior is not None
    assert rsp.factor.val == 1 and rsp.factor.frozen


def test_rmf_and_arf_print_their_own_class_title():
    rsp = _toy_response()
    rmf = Redistribution(rsp.chbin, rsp.phbin, rsp.drm)
    arf = Auxiliary(rsp.phbin, np.ones(3))

    assert str(rsp).startswith('*** Response ***')
    assert str(rmf).startswith('*** Redistribution ***')
    assert str(arf).startswith('*** Auxiliary ***')


def test_balrog_drm_replaces_nan_with_zero():
    class FakeBalrog:
        ebounds = np.array([0.0, 1.0, 2.0])
        monte_carlo_energies = np.array([0.0, 1.0, 2.0, 3.0])
        matrix = np.array([[1.0, np.nan, 2.0], [np.nan, 3.0, 4.0]])

        def set_location(self, ra, dec):
            pass

    rsp = BalrogResponse(FakeBalrog())

    np.testing.assert_array_equal(rsp.drm, [[1.0, 0.0], [0.0, 3.0], [2.0, 4.0]])


def _plain_pha(**columns):

    nchan = 4
    cols = [
        fits.Column(name='CHANNEL', format='J', array=np.arange(1, nchan + 1)),
        fits.Column(name='COUNTS', format='J', array=np.full(nchan, 50)),
    ]
    cols += [fits.Column(name=k, format='E', array=v) for k, v in columns.items()]
    spec = fits.BinTableHDU.from_columns(cols, name='SPECTRUM')
    spec.header['EXPOSURE'] = 10.0

    return _fits_bytes(spec)


def test_backscal_column_collapses_to_one_value_and_rejects_variation():

    src = Source.from_src(_plain_pha(BACKSCAL=np.full(4, 2.5)))
    assert src.backscale == 2.5 and isinstance(src.backscale, float)

    with pytest.raises(ValueError, match='BACKSCAL varies'):
        Source.from_src(_plain_pha(BACKSCAL=np.array([1.0, 1.0, 2.0, 2.0])))


def test_pha2_reads_exposure_and_sys_err_from_header_keywords():

    spec = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='SPEC_NUM', format='J', array=[1, 2]),
            fits.Column(name='COUNTS', format='3J', array=[[1, 4, 9], [16, 25, 36]]),
        ],
        name='SPECTRUM',
    )
    spec.header['EXPOSURE'] = 5.0
    spec.header['SYS_ERR'] = 0.1

    src = Source.from_src2(_fits_bytes(spec), 1)

    assert src.exposure == 5.0
    np.testing.assert_allclose(
        src.errors, np.sqrt([16, 25, 36] + (0.1 * np.array([16, 25, 36])) ** 2)
    )


@pytest.mark.parametrize(
    ('int_format', 'mat_format', 'fixed'),
    [('PJ()', 'PE()', False), ('QJ()', 'QE()', False), ('2J', '4E', True)],
)
def test_rmf_reads_variable_and_fixed_vector_channel_columns(int_format, mat_format, fixed):

    nph, nchan = 3, 4
    fchan = [np.array([1, 3])] * nph
    nchan_rows = [np.array([1, 2])] * nph
    matrix = [np.array([0.1, 0.2, 0.3]), np.array([0.4, 0.5, 0.6]), np.array([0.7, 0.8, 0.9])]
    if fixed:
        fchan, nchan_rows = np.array(fchan), np.array(nchan_rows)
        matrix = np.array([np.r_[row, 0.0] for row in matrix])
    else:
        fchan, nchan_rows, matrix = (
            np.array(fchan, dtype=object),
            np.array(nchan_rows, dtype=object),
            np.array(matrix, dtype=object),
        )
    mat_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column('ENERG_LO', 'E', array=np.arange(nph) + 1.0),
            fits.Column('ENERG_HI', 'E', array=np.arange(nph) + 2.0),
            fits.Column('N_GRP', 'J', array=np.full(nph, 2)),
            fits.Column('F_CHAN', int_format, array=fchan),
            fits.Column('N_CHAN', int_format, array=nchan_rows),
            fits.Column('MATRIX', mat_format, array=matrix),
        ],
        name='MATRIX',
    )
    mat_hdu.header['TLMIN4'] = 1
    ebounds = fits.BinTableHDU.from_columns(
        [
            fits.Column('CHANNEL', 'J', array=np.arange(1, nchan + 1)),
            fits.Column('E_MIN', 'E', array=np.arange(nchan) + 1.0),
            fits.Column('E_MAX', 'E', array=np.arange(nchan) + 2.0),
        ],
        name='EBOUNDS',
    )

    rsp = Response.from_rsp(_fits_bytes(mat_hdu, ebounds))

    np.testing.assert_allclose(
        rsp.drm, [[0.1, 0, 0.2, 0.3], [0.4, 0, 0.5, 0.6], [0.7, 0, 0.8, 0.9]], rtol=1e-6
    )


@pytest.mark.parametrize(
    'cls, method',
    [(BalrogResponse, 'from_rsp'), (BalrogResponse, 'from_plain'), (Auxiliary, 'from_rsp2')],
)
def test_disabled_factory_methods_name_the_method_and_class(cls, method):
    with pytest.raises(AttributeError, match=f'^{method} is not supported by {cls.__name__}$'):
        getattr(cls, method)('response.rsp')


def _rmf_bytes(columns, tlmin_column=4):

    mat_hdu = fits.BinTableHDU.from_columns(columns, name='MATRIX')
    mat_hdu.header[f'TLMIN{tlmin_column}'] = 1
    ebounds = fits.BinTableHDU.from_columns(
        [
            fits.Column('CHANNEL', 'J', array=np.arange(1, 5)),
            fits.Column('E_MIN', 'E', array=np.arange(4) + 1.0),
            fits.Column('E_MAX', 'E', array=np.arange(4) + 2.0),
        ],
        name='EBOUNDS',
    )

    return _fits_bytes(mat_hdu, ebounds)


def test_rmf_ignores_fixed_length_slots_beyond_n_grp():

    columns = [
        fits.Column('ENERG_LO', 'E', array=[1.0, 2.0]),
        fits.Column('ENERG_HI', 'E', array=[2.0, 3.0]),
        fits.Column('N_GRP', 'J', array=[1, 0]),
        fits.Column('F_CHAN', '2J', array=[[1, 3], [3, 1]]),
        fits.Column('N_CHAN', '2J', array=[[2, 2], [2, 2]]),
        fits.Column('MATRIX', '4E', array=[[0.5, 0.5, 9.9, 9.9], [9.9, 9.9, 0.0, 0.0]]),
    ]

    rsp = Response.from_rsp(_rmf_bytes(columns))

    np.testing.assert_allclose(rsp.drm, [[0.5, 0.5, 0, 0], [0, 0, 0, 0]], rtol=1e-6)


def test_rmf_reads_columns_by_name_not_position():

    columns = [
        fits.Column('ENERG_LO', 'E', array=[1.0, 2.0]),
        fits.Column('ENERG_HI', 'E', array=[2.0, 3.0]),
        fits.Column('N_GRP', 'J', array=[1, 1]),
        fits.Column('N_CHAN', 'J', array=[2, 1]),
        fits.Column('F_CHAN', 'J', array=[1, 4]),
        fits.Column('MATRIX', 'PE()', array=np.array([[0.5, 0.5], [0.3]], dtype=object)),
    ]

    rsp = Response.from_rsp(_rmf_bytes(columns, tlmin_column=5))

    np.testing.assert_allclose(rsp.drm, [[0.5, 0.5, 0, 0], [0, 0, 0, 0.3]], rtol=1e-6)
