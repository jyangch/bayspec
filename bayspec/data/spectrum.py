"""OGIP-style spectrum containers for source and background observations."""

from collections import OrderedDict

import astropy.io.fits as fits
import numpy as np

from ..util.info import Info
from ..util.param import Par
from ..util.tools import dispatch_fits_loader, get_obj_name, resolve_fits_input


class Spectrum:
    """Channel-binned spectrum with exposure, quality, and scaling metadata.

    The object holds raw per-channel counts and errors, the observing
    exposure, optional quality and grouping flags, the backscale, and a
    multiplicative scaling parameter used during fitting.

    Attributes:
        counts: Per-channel counts.
        errors: Per-channel uncertainties.
        exposure: Observing exposure in seconds.
        quality: Per-channel quality flags; zero marks good channels.
        grouping: Per-channel OGIP grouping flags.
        backscale: Ratio of source-to-background extraction geometry.
        factor: ``Par`` scaling applied during model convolution.
    """

    def __init__(
        self,
        counts,
        errors,
        exposure,
        quality=None,
        grouping=None,
        backscale=1.0,
        factor=None,
    ):
        """Build a spectrum from raw channel arrays and metadata.

        Args:
            counts: 1D array of per-channel counts.
            errors: 1D array of per-channel errors; same shape as ``counts``.
            exposure: Observing exposure in seconds.
            quality: Optional quality flags; defaults to all-good zeros.
            grouping: Optional OGIP grouping flags; defaults to all-ones. An
                all-zero array means ungrouped and is read as all-ones.
            backscale: Source-to-background extraction ratio.
            factor: Multiplicative ``Par`` applied during fitting.

        Raises:
            ValueError: If ``counts``/``errors`` shapes disagree, either is
                not 1D, ``exposure`` is not numeric, or ``quality``/
                ``grouping`` shapes disagree with ``counts``.
            TypeError: If ``factor`` is neither a ``Par`` nor ``None``.
        """

        counts, errors = np.asarray(counts), np.asarray(errors)

        if not (np.ndim(counts) == np.ndim(errors) == 1):
            raise ValueError('counts and errors must be 1D arrays')

        if not (np.shape(counts) == np.shape(errors)):
            raise ValueError('counts and errors must have the same shape')

        if not isinstance(exposure, (int, float, np.integer, np.floating)):
            raise ValueError('exposure must be int or float')

        if quality is None:
            quality = np.zeros(len(counts)).astype(int)
        else:
            if not (np.shape(quality) == np.shape(counts)):
                raise ValueError('quality must have the same shape with counts')

        if grouping is None:
            grouping = np.ones(len(counts)).astype(int)
        else:
            if not (np.shape(grouping) == np.shape(counts)):
                raise ValueError('grouping must have the same shape with counts')
            # OGIP/92-007 (Table 1): GROUPING=0 means grouping is undefined for all channels
            if np.all(np.asarray(grouping) == 0):
                grouping = np.ones(len(counts)).astype(int)

        self._counts = counts
        self._errors = errors
        self._exposure = exposure
        self._quality = np.asarray(quality)
        self._grouping = np.asarray(grouping)
        self._backscale = backscale
        self.factor = factor

    @property
    def counts(self):

        return self._counts

    @property
    def errors(self):

        return self._errors

    @property
    def exposure(self):

        return self._exposure

    @property
    def quality(self):

        return self._quality

    @property
    def grouping(self):

        return self._grouping

    @property
    def backscale(self):

        return self._backscale

    @property
    def factor(self):

        return self._factor

    @factor.setter
    def factor(self, new_factor):
        """Set the multiplicative ``Par``; ``None`` resets to a frozen unit factor.

        Raises:
            TypeError: If ``new_factor`` is neither a ``Par`` nor ``None``.
        """

        self._factor = Par.resolve_par(new_factor, Par(1, frozen=True), 'factor')

    def set_zero(self):
        """Replace ``counts`` and ``errors`` with float zero arrays of the same shape.

        New arrays are bound to the instance; the old arrays are not
        overwritten, so references to them taken earlier keep their values.
        """

        self._counts = np.zeros_like(self._counts).astype(float)
        self._errors = np.zeros_like(self._errors).astype(float)

    @property
    def info(self):
        """Return a tabular :class:`Info` summary of name, channels, and counts."""

        num_channel = len(self.counts)
        num_counts = sum(self.counts)
        info_dict = OrderedDict(
            [
                ('Name', [self.name]),
                ('Channels', [num_channel]),
                ('Counts', [num_counts]),
                ('Exposure', [self.exposure]),
                ('Backscale', [self.backscale]),
            ]
        )

        return Info.from_dict(info_dict)

    @property
    def name(self):
        """Best-effort identifier for this spectrum inferred from caller scope."""

        return self.get_obj_name()

    def get_obj_name(self):
        """Return the outermost caller-scope variable name bound to ``self``."""

        return get_obj_name(self)

    def __str__(self):

        return f'*** Spectrum ***\n{self.info.text_table}'

    def __repr__(self):

        return self.__str__()

    def _repr_html_(self):

        return (
            f'{self.info.html_style}'
            f'<details open>'
            f'<summary style="margin-bottom: 10px;"><b>Spectrum</b></summary>'
            f'{self.info.html_table}'
            f'</details>'
        )

    @staticmethod
    def _read_pha(file_obj, ii=None):
        """Read one spectrum from an OGIP PHA file, or row ``ii`` of a PHA2 file.

        ``RATE`` columns are converted to counts by multiplying with the
        exposure, a missing ``STAT_ERR`` falls back to Poisson errors, and
        ``SYS_ERR`` is a fractional systematic added in quadrature.
        ``EXPOSURE``, ``BACKSCAL`` and ``SYS_ERR`` are read from their column
        when present, else from the header keyword (OGIP allows either). A
        ``BACKSCAL`` or ``EXPOSURE`` column must hold one value per spectrum.

        Args:
            file_obj: Resolved path or ``BytesIO`` (see ``resolve_fits_input``).
            ii: 0-based PHA2 row index, or ``None`` for a single-spectrum PHA file.

        Returns:
            ``(counts, errors, exposure, quality, grouping, backscale)``, with
            ``quality``/``grouping`` set to ``None`` when the column is absent.

        Raises:
            ValueError: If an ``EXPOSURE`` or ``BACKSCAL`` column varies across
                the channels of one spectrum.
        """

        with fits.open(file_obj, ignore_missing_simple=True) as hdu:
            spec_ext = hdu['SPECTRUM']
            data, header = spec_ext.data, spec_ext.header

            def read_column(name, dtype):
                values = data[name] if ii is None else data[name][ii]

                return values.astype(dtype)

            def read_optional_column(name, dtype, default=None):
                try:
                    return read_column(name, dtype)
                except KeyError:
                    return default

            def read_spectrum_value(name, default=None):
                values = read_optional_column(name, float)
                if values is None:
                    return float(header[name] if default is None else header.get(name, default))

                values = np.unique(values)
                if values.size != 1:
                    raise ValueError(f'{name} varies across channels, expected one value')

                return float(values[0])

            exposure = read_spectrum_value('EXPOSURE')

            counts = read_optional_column('COUNTS', float)
            is_rate = counts is None
            if is_rate:
                counts = read_column('RATE', float) * exposure

            stat_err = read_optional_column('STAT_ERR', float)
            if stat_err is None:
                stat_err = np.sqrt(counts)
            elif is_rate:
                stat_err = stat_err * exposure

            sys_err = read_optional_column('SYS_ERR', float, default=header.get('SYS_ERR', 0.0))
            errors = np.sqrt(stat_err**2 + (counts * sys_err) ** 2)

            quality = read_optional_column('QUALITY', int)
            grouping = read_optional_column('GROUPING', int)

            backscale = read_spectrum_value('BACKSCAL', default=1.0)

        return counts, errors, exposure, quality, grouping, backscale


class Source(Spectrum):
    """Source-region spectrum, constructed from OGIP FITS files."""

    @classmethod
    def from_src(cls, src_file):
        """Load a source spectrum from a single-row OGIP PHA file.

        Falls back to ``RATE`` if ``COUNTS`` is absent, and synthesizes
        Poisson errors if ``STAT_ERR`` is missing.

        Args:
            src_file: Path to the PHA file, or a ``BytesIO`` holding its bytes.

        Returns:
            A new ``Source`` instance.

        Raises:
            ValueError: If ``src_file`` is neither a string nor ``BytesIO``.
        """

        src_file, _ = resolve_fits_input(src_file, label='src_file')

        return cls(*cls._read_pha(src_file))

    @classmethod
    def from_src2(cls, src_file, ii=None):
        """Load row ``ii`` of a multi-row PHA2 source spectrum.

        The row index may be passed explicitly via ``ii`` or appended to
        the path as ``"file.pha2:ii"``.

        Args:
            src_file: Path or ``BytesIO`` to the PHA2 file.
            ii: 0-based row index within the ``SPECTRUM`` extension.

        Returns:
            A new ``Source`` instance for the selected row.

        Raises:
            ValueError: If ``src_file`` is neither a string nor ``BytesIO``.
            TypeError: If no integer row index is given.
        """

        src_file, ii = resolve_fits_input(src_file, ii, label='src_file', indexed=True)

        return cls(*cls._read_pha(src_file, ii))

    @classmethod
    def from_plain(cls, src_file, ii=None):
        """Dispatch to ``from_src`` or ``from_src2`` based on ``src_file`` form.

        Args:
            src_file: PHA/PHA2 path (optionally ``"path:ii"``) or ``BytesIO``.
            ii: 0-based PHA2 row index; when given, forces the PHA2 loader.

        Returns:
            A new ``Source`` instance.
        """

        return dispatch_fits_loader(src_file, ii, cls.from_src, cls.from_src2)


class Background(Spectrum):
    """Background-region spectrum, constructed from OGIP FITS files."""

    @classmethod
    def from_bkg(cls, bkg_file):
        """Load a background spectrum from a single-row OGIP PHA file.

        Mirrors :meth:`Source.from_src`; quality and grouping are not read.

        Args:
            bkg_file: Path to the PHA file, or a ``BytesIO``.

        Returns:
            A new ``Background`` instance.

        Raises:
            ValueError: If ``bkg_file`` is neither a string nor ``BytesIO``.
        """

        bkg_file, _ = resolve_fits_input(bkg_file, label='bkg_file')
        counts, errors, exposure, _, _, backscale = cls._read_pha(bkg_file)

        return cls(counts, errors, exposure, backscale=backscale)

    @classmethod
    def from_bkg2(cls, bkg_file, ii=None):
        """Load row ``ii`` of a multi-row PHA2 background spectrum.

        Mirrors :meth:`Source.from_src2`; quality and grouping are not read.

        Args:
            bkg_file: Path or ``BytesIO`` to the PHA2 file; may use the
                ``"path:ii"`` convention.
            ii: 0-based row index within the ``SPECTRUM`` extension.

        Returns:
            A new ``Background`` instance.

        Raises:
            ValueError: If ``bkg_file`` is neither a string nor ``BytesIO``.
            TypeError: If no integer row index is given.
        """

        bkg_file, ii = resolve_fits_input(bkg_file, ii, label='bkg_file', indexed=True)
        counts, errors, exposure, _, _, backscale = cls._read_pha(bkg_file, ii)

        return cls(counts, errors, exposure, backscale=backscale)

    @classmethod
    def from_plain(cls, bkg_file, ii=None):
        """Dispatch to ``from_bkg`` or ``from_bkg2`` based on ``bkg_file`` form.

        Args:
            bkg_file: PHA/PHA2 path (optionally ``"path:ii"``) or ``BytesIO``.
            ii: 0-based PHA2 row index; when given, forces the PHA2 loader.

        Returns:
            A new ``Background`` instance.
        """

        return dispatch_fits_loader(bkg_file, ii, cls.from_bkg, cls.from_bkg2)
