"""Detector response containers: full DRM, pure redistribution, and ARF.

Provides the base :class:`Response` (channel-by-photon redistribution
matrix), :class:`Redistribution` (RMF only), :class:`Auxiliary` (ARF
only), and the location-driven :class:`BalrogResponse` used for
Fermi/GBM localization-dependent responses. ``Redistribution * Auxiliary``
composes into a full :class:`Response`.
"""

from collections import OrderedDict

import astropy.io.fits as fits
import numpy as np

from ..util.group import estimate_channel_fwhm
from ..util.info import Info
from ..util.param import Par
from ..util.prior import unif
from ..util.tools import dispatch_fits_loader, get_obj_name, memoized_property, resolve_fits_input


class Response:
    """Full detector response: channel bins, photon bins, and DRM.

    Attributes:
        chbin: ``(nchan, 2)`` array of channel energy bin edges.
        phbin: ``(nphot, 2)`` array of photon energy bin edges.
        drm: ``(nphot, nchan)`` detector redistribution matrix.
        channel_fwhm: HEASP-compatible response FWHM for every detector
            channel, measured in channel units.
        ra: Optional right-ascension ``Par``.
        dec: Optional declination ``Par``.
        factor: Multiplicative ``Par`` applied during convolution.
    """

    _repr_title = 'Response'

    def __init__(
        self,
        chbin,
        phbin,
        drm,
        ra=None,
        dec=None,
        factor=None,
    ):
        """Build a response from channel/photon bins and the response matrix.

        Args:
            chbin: ``(nchan, 2)`` array of channel energy bin edges.
            phbin: ``(nphot, 2)`` array of photon energy bin edges.
            drm: ``(nphot, nchan)`` detector redistribution matrix.
            ra: Optional RA ``Par``.
            dec: Optional Dec ``Par``.
            factor: Multiplicative ``Par``.

        Raises:
            ValueError: If the shape invariants above are violated.
            TypeError: If ``ra``, ``dec`` or ``factor`` is neither a ``Par`` nor ``None``.
        """

        chbin, phbin, drm = np.asarray(chbin), np.asarray(phbin), np.asarray(drm)

        if not (np.ndim(chbin) == np.ndim(phbin) == np.ndim(drm) == 2):
            raise ValueError('chbin, phbin and drm must be 2D arrays')

        if not (chbin.shape[0] == drm.shape[1] and chbin.shape[1] == 2):
            raise ValueError('chbin is 2-col array with rows same with cols of drm')

        if not (phbin.shape[0] == drm.shape[0] and phbin.shape[1] == 2):
            raise ValueError('phbin is 2-col array with rows same with rows of drm')

        self._chbin = chbin
        self._phbin = phbin
        self._drm = drm
        self._ra = Par.resolve_par(ra, Par(0, frozen=True), 'ra')
        self._dec = Par.resolve_par(dec, Par(0, frozen=True), 'dec')
        self._factor = Par.resolve_par(factor, Par(1, frozen=True), 'factor')

    @staticmethod
    def _read_matrix(file_obj, ii=None):
        """Read channel bins, photon bins and the DRM from an OGIP RSP/RMF file.

        Columns are read by their OGIP names. ``F_CHAN`` and ``N_CHAN`` may be
        scalar, fixed-length vector or variable-length (``P``/``Q``) columns;
        only the first ``N_GRP`` groups of a row are used, so unused slots of a
        fixed-length row are ignored. Each ``MATRIX`` row is truncated to the
        channels its groups cover.

        Args:
            file_obj: Resolved path or ``BytesIO`` (see ``resolve_fits_input``).
            ii: Matrix ``EXTVER`` (1-based) for RSP2 files, or ``None``.

        Returns:
            ``(chbin, phbin, drm)`` with ``drm`` of shape ``(nphot, nchan)``.

        Raises:
            ValueError: If no matrix extension is found.
        """

        with fits.open(file_obj, ignore_missing_simple=True) as hdu:
            for key in ['SPECRESP MATRIX', 'MATRIX', 'SPECRESP_MATRIX']:
                if key in hdu:
                    mat_ext = hdu[key] if ii is None else hdu[key, ii]
                    break
            else:
                raise ValueError('no SPECRESP MATRIX, MATRIX, or SPECRESP_MATRIX extension found')

            ebou_ext = hdu['EBOUNDS']
            mat_header, mat_data = mat_ext.header, mat_ext.data
            ebou_data = ebou_ext.data

            chbin = np.column_stack((ebou_data['E_MIN'], ebou_data['E_MAX']))
            phbin = np.column_stack((mat_data['ENERG_LO'], mat_data['ENERG_HI']))

            fchan, nchan, matrix = mat_data['F_CHAN'], mat_data['N_CHAN'], mat_data['MATRIX']
            column_names = [name.upper() for name in mat_ext.columns.names]
            ngrp = mat_data['N_GRP'] if 'N_GRP' in column_names else None
            first_chan = int(mat_header.get(f'TLMIN{column_names.index("F_CHAN") + 1}', 1))

            drm = np.zeros([mat_header['NAXIS2'], ebou_ext.header['NAXIS2']])
            for i in range(len(drm)):
                row_fchan, row_nchan = np.atleast_1d(fchan[i]), np.atleast_1d(nchan[i])
                if ngrp is not None:
                    row_fchan, row_nchan = row_fchan[: int(ngrp[i])], row_nchan[: int(ngrp[i])]
                groups = [
                    np.arange(int(fc) - first_chan, int(fc) + int(nc) - first_chan)
                    for fc, nc in zip(row_fchan, row_nchan, strict=True)
                ]
                if groups:
                    channels = np.concatenate(groups)
                    drm[i, channels] = np.atleast_1d(matrix[i])[: len(channels)]

        return chbin, phbin, drm

    @classmethod
    def from_rsp(cls, rsp_file):
        """Load a single-extension OGIP RSP/RMF file.

        Supports both ``SPECRESP MATRIX`` and legacy ``MATRIX`` extension
        names. Handles both variable-length (``P``-form) and fixed-length
        ``FCHAN``/``NCHAN`` columns.

        Args:
            rsp_file: Path to the FITS file, or a ``BytesIO``.

        Returns:
            A new ``Response`` instance.

        Raises:
            ValueError: If ``rsp_file`` is neither a string nor ``BytesIO``,
                or no matrix extension is found.
        """

        rsp_file, _ = resolve_fits_input(rsp_file, label='rsp_file')

        return cls(*cls._read_matrix(rsp_file))

    @classmethod
    def from_rsp2(cls, rsp_file, ii=None):
        """Load extension ``ii`` of a multi-extension RSP2 file.

        Accepts the extension version via ``ii`` or via ``"path:ii"``.

        Args:
            rsp_file: Path or ``BytesIO`` to the RSP2 file.
            ii: ``EXTVER`` (1-based) of the ``SPECRESP MATRIX``/``MATRIX``
                extension, not a 0-based position.

        Returns:
            A new ``Response`` instance.

        Raises:
            ValueError: If ``rsp_file`` is neither a string nor ``BytesIO``,
                or no matrix extension is found.
            TypeError: If no integer extension index is given.
        """

        rsp_file, ii = resolve_fits_input(rsp_file, ii, label='rsp_file', indexed=True)

        return cls(*cls._read_matrix(rsp_file, ii))

    @classmethod
    def from_plain(cls, rsp_file, ii=None):
        """Dispatch to ``from_rsp`` or ``from_rsp2`` based on ``rsp_file`` form.

        Args:
            rsp_file: Path (optionally ``"path:ii"``) or ``BytesIO``.
            ii: Matrix ``EXTVER`` (1-based); forces the RSP2 loader when given.

        Returns:
            A new ``Response`` instance.
        """

        return dispatch_fits_loader(rsp_file, ii, cls.from_rsp, cls.from_rsp2)

    @classmethod
    def from_rmf_arf(cls, rmf, arf):
        """Compose a full response from a redistribution matrix and ARF.

        Args:
            rmf: A :class:`Redistribution`-like object carrying ``chbin``,
                ``phbin``, and ``drm``.
            arf: An :class:`Auxiliary`-like object carrying ``srp`` and
                optionally ``phbin``.

        Returns:
            A new ``Response`` whose DRM is ``rmf.drm * arf.srp``.

        Raises:
            ValueError: If the photon-bin dimensions or energy bounds disagree.
        """

        chbin, phbin, drm = np.asarray(rmf.chbin), np.asarray(rmf.phbin), np.asarray(rmf.drm)

        srp = np.asarray(arf.srp).reshape([-1, 1])

        if not (drm.shape[0] == srp.shape[0]):
            raise ValueError('drm and srp should have same rows')

        arf_phbin = getattr(arf, 'phbin', None)
        if arf_phbin is not None and (
            phbin.shape != arf_phbin.shape
            or not np.allclose(phbin, arf_phbin, rtol=1e-5, atol=1e-8)
        ):
            raise ValueError('rmf and arf photon energy bins do not match')

        drm = drm * srp

        return cls(chbin, phbin, drm)

    @property
    def chbin(self):

        return self._chbin

    @property
    def phbin(self):

        return self._phbin

    @property
    def drm(self):

        return self._drm

    @property
    def ra(self):

        return self._ra

    @ra.setter
    def ra(self, new_ra):
        """Set the RA ``Par``.

        ``None`` installs a free ``Par(0, unif(0, 360))``; note that
        ``Response.__init__`` instead defaults ``ra`` to a frozen zero.

        Raises:
            TypeError: If ``new_ra`` is neither a ``Par`` nor ``None``.
        """

        self._ra = Par.resolve_par(new_ra, Par(0, unif(0, 360)), 'ra')

    @property
    def dec(self):

        return self._dec

    @dec.setter
    def dec(self, new_dec):
        """Set the Dec ``Par``.

        ``None`` installs a free ``Par(0, unif(-90, 90))``; note that
        ``Response.__init__`` instead defaults ``dec`` to a frozen zero.

        Raises:
            TypeError: If ``new_dec`` is neither a ``Par`` nor ``None``.
        """

        self._dec = Par.resolve_par(new_dec, Par(0, unif(-90, 90)), 'dec')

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

    @property
    def chbin_mean(self):
        """Per-channel midpoint energy, computed from ``chbin``."""

        return np.mean(self.chbin, axis=1)

    @property
    def chbin_width(self):
        """Per-channel bin width, computed from ``chbin``."""

        return np.diff(self.chbin, axis=1).reshape(1, -1)[0]

    @property
    def channel_fwhm(self):
        """HEASP-compatible response FWHM per detector channel, in channel units."""

        return estimate_channel_fwhm(self.chbin, self.phbin, self.drm)

    @property
    def info(self):
        """Return a tabular :class:`Info` summary of bin counts."""

        num_chbin = len(self.chbin)
        num_phbin = len(self.phbin)
        info_dict = OrderedDict(
            [('Name', [self.name]), ('Channel bins', [num_chbin]), ('Photon bins', [num_phbin])]
        )

        return Info.from_dict(info_dict)

    @property
    def name(self):
        """Best-effort identifier inferred from the caller scope."""

        return self.get_obj_name()

    def get_obj_name(self):
        """Return the outermost caller-scope variable name bound to ``self``."""

        return get_obj_name(self)

    def __str__(self):

        return f'*** {self._repr_title} ***\n{self.info.text_table}'

    def __repr__(self):

        return self.__str__()

    def _repr_html_(self):

        return (
            f'{self.info.html_style}'
            f'<details open>'
            f'<summary style="margin-bottom: 10px;"><b>{self._repr_title}</b></summary>'
            f'{self.info.html_table}'
            f'</details>'
        )


class DisableMethodsMeta(type):
    """Metaclass that hides inherited methods listed in ``methods_to_disable``.

    Each named method is replaced by a shim that raises ``AttributeError``,
    so the class still advertises the inherited API surface but callers
    are told the method does not apply to this subclass.
    """

    def __new__(cls, name, bases, dct):
        """Replace every method in ``methods_to_disable`` with a disabling shim."""

        cls_to_create = super().__new__(cls, name, bases, dct)

        methods_to_disable = dct.get('methods_to_disable', [])

        for method in methods_to_disable:
            if hasattr(cls_to_create, method):
                setattr(cls_to_create, method, cls.disable_method(method, name))

        return cls_to_create

    @staticmethod
    def disable_method(method_name, class_name=None):
        """Return a function that raises ``AttributeError`` for ``method_name``.

        Args:
            method_name: Name of the disabled method, quoted in the message.
            class_name: Name of the owning class, quoted in the message.
                Defaults to a generic wording when ``None``.
        """

        owner = class_name if class_name is not None else 'this class'

        def method(*args, **kwargs):
            raise AttributeError(f'{method_name} is not supported by {owner}')

        return method


class BalrogResponse(Response, metaclass=DisableMethodsMeta):
    """Location-driven Fermi/GBM response backed by a balrog DRM.

    Recomputes the response matrix whenever ``ra`` or ``dec`` change. The
    file-based factory methods inherited from :class:`Response` are
    disabled since the DRM is produced by the balrog provider.
    """

    methods_to_disable = ('from_rsp', 'from_rsp2', 'from_plain', 'from_rmf_arf')

    def __init__(
        self,
        balrog_drm,
        ra=None,
        dec=None,
        factor=None,
    ):
        """Store the balrog provider and the sky location parameters.

        Args:
            balrog_drm: Balrog DRM provider exposing ``set_location``,
                ``matrix``, ``ebounds``, and ``monte_carlo_energies``.
            ra: RA ``Par``, by default uniform on ``[0, 360)``.
            dec: Dec ``Par``, by default uniform on ``[-90, 90]``.
            factor: Multiplicative ``Par``.
        """

        self._balrog_drm = balrog_drm
        self._ra = Par.resolve_par(ra, Par(0, unif(0, 360)), 'ra')
        self._dec = Par.resolve_par(dec, Par(0, unif(-90, 90)), 'dec')
        self._factor = Par.resolve_par(factor, Par(1, frozen=True), 'factor')

    @property
    def balrog_drm(self):

        return self._balrog_drm

    @memoized_property()
    def chbin(self):
        """Channel bins derived from the balrog ``ebounds`` array."""

        return np.vstack([self.balrog_drm.ebounds[:-1], self.balrog_drm.ebounds[1:]]).T

    @memoized_property()
    def phbin(self):
        """Photon bins derived from ``monte_carlo_energies``."""

        return np.vstack(
            [self.balrog_drm.monte_carlo_energies[:-1], self.balrog_drm.monte_carlo_energies[1:]]
        ).T

    @memoized_property(lambda self: (self.ra.value, self.dec.value))
    def drm(self):
        """Response matrix at the current ``(ra, dec)``; NaNs are coerced to 0.

        Works on a copy, so the provider's own matrix is left unchanged.
        """

        self.balrog_drm.set_location(self.ra.value, self.dec.value)

        matrix = np.asarray(self.balrog_drm.matrix, dtype=float)
        drm = np.where(np.isnan(matrix), 0.0, matrix)

        return drm.T


class Redistribution(Response, metaclass=DisableMethodsMeta):
    """Pure redistribution matrix (RMF); combines with :class:`Auxiliary` via ``*``."""

    methods_to_disable = ('from_rmf_arf',)
    _repr_title = 'Redistribution'

    def __init__(self, chbin, phbin, drm):
        """Build an RMF with the same shape invariants as :class:`Response`."""

        super().__init__(chbin, phbin, drm)

    @classmethod
    def from_rmf(cls, rmf_file):
        """Alias for :meth:`Response.from_rsp` that returns an RMF."""

        return cls.from_rsp(rmf_file)

    @classmethod
    def from_rmf2(cls, rmf_file, ii=None):
        """Alias for :meth:`Response.from_rsp2` that returns an RMF.

        ``ii`` is the matrix ``EXTVER`` (1-based), as in :meth:`Response.from_rsp2`.
        """

        return cls.from_rsp2(rmf_file, ii)

    @classmethod
    def from_plain(cls, rmf_file, ii=None):
        """Dispatch to ``from_rmf`` or ``from_rmf2`` based on ``rmf_file`` form.

        ``ii`` is the matrix ``EXTVER`` (1-based); it forces the RMF2 loader when given.
        """

        return dispatch_fits_loader(rmf_file, ii, cls.from_rmf, cls.from_rmf2)

    @property
    def info(self):
        """Return a tabular :class:`Info` summary labelled as a redistribution."""

        num_chbin = len(self.chbin)
        num_phbin = len(self.phbin)
        info_dict = OrderedDict(
            [
                ('redistribution', [self.name]),
                ('channel bins', [num_chbin]),
                ('photon bins', [num_phbin]),
            ]
        )

        return Info.from_dict(info_dict)

    def __mul__(self, arf):
        """Compose with an :class:`Auxiliary` to yield a full :class:`Response`."""

        if not isinstance(arf, Auxiliary):
            raise ValueError('it should be Redistribution * Auxiliary')
        return Response.from_rmf_arf(self, arf)

    def __rmul__(self, arf):
        """Right-side variant of :meth:`__mul__`."""

        return self.__mul__(arf)


class Auxiliary(Response, metaclass=DisableMethodsMeta):
    """Auxiliary response (ARF): effective area per photon bin.

    Attributes:
        phbin: ``(nphot, 2)`` array of photon energy bin edges.
        srp: 1D array of effective-area values aligned with ``phbin``.
    """

    methods_to_disable = ('from_rsp', 'from_rsp2', 'from_rmf_arf')
    _repr_title = 'Auxiliary'

    def __init__(self, phbin, srp):
        """Build an ARF from photon bins and the effective-area vector.

        Args:
            phbin: ``(nphot, 2)`` photon bin edges.
            srp: Effective area per photon bin.

        Raises:
            ValueError: If the shape invariants above are violated.
        """

        phbin, srp = np.asarray(phbin), np.asarray(srp)

        if not (phbin.ndim == 2 and phbin.shape[1] == 2):
            raise ValueError('phbin must be a 2-column 2D array')

        if not srp.ndim == 1:
            raise ValueError('srp must be 1D array')

        if not (phbin.shape[0] == srp.shape[0]):
            raise ValueError('phbin and srp should have same rows')

        self._phbin = phbin
        self._srp = srp

    @property
    def srp(self):

        return self._srp

    @staticmethod
    def _read_specresp(file_obj, ii=None):
        """Read photon bins and effective area from an OGIP ARF file.

        Args:
            file_obj: Resolved path or ``BytesIO`` (see ``resolve_fits_input``).
            ii: ``SPECRESP`` ``EXTVER`` (1-based) for ARF2 files, or ``None``.

        Returns:
            ``(phbin, srp)``, read from the OGIP columns ``ENERG_LO``,
            ``ENERG_HI`` and ``SPECRESP`` by name, or from the first three
            columns by position when a file lacks those names.
        """

        with fits.open(file_obj, ignore_missing_simple=True) as hdu:
            srp_data = (hdu['SPECRESP'] if ii is None else hdu['SPECRESP', ii]).data

            try:
                phbin = np.column_stack((srp_data['ENERG_LO'], srp_data['ENERG_HI']))
                srp = srp_data['SPECRESP'].astype(float)
            except KeyError:
                phbin = np.column_stack((srp_data.field(0), srp_data.field(1)))
                srp = srp_data.field(2).astype(float)

        return phbin, srp

    @classmethod
    def from_arf(cls, arf_file):
        """Load a single-extension OGIP ARF file.

        Args:
            arf_file: Path to the ARF FITS file, or a ``BytesIO``.

        Returns:
            A new ``Auxiliary`` instance.

        Raises:
            ValueError: If ``arf_file`` is neither a string nor ``BytesIO``.
        """

        arf_file, _ = resolve_fits_input(arf_file, label='arf_file')

        return cls(*cls._read_specresp(arf_file))

    @classmethod
    def from_arf2(cls, arf_file, ii=None):
        """Load extension ``ii`` of a multi-extension ARF2 file.

        Args:
            arf_file: Path or ``BytesIO`` to the ARF2 file; may use the
                ``"path:ii"`` convention.
            ii: ``EXTVER`` (1-based) of the ``SPECRESP`` extension, not a
                0-based position.

        Returns:
            A new ``Auxiliary`` instance.

        Raises:
            ValueError: If ``arf_file`` is neither a string nor ``BytesIO``.
            TypeError: If no integer extension index is given.
        """

        arf_file, ii = resolve_fits_input(arf_file, ii, label='arf_file', indexed=True)

        return cls(*cls._read_specresp(arf_file, ii))

    @classmethod
    def from_plain(cls, arf_file, ii=None):
        """Dispatch to ``from_arf`` or ``from_arf2`` based on ``arf_file`` form.

        ``ii`` is the ``SPECRESP`` ``EXTVER`` (1-based); it forces the ARF2 loader
        when given.
        """

        return dispatch_fits_loader(arf_file, ii, cls.from_arf, cls.from_arf2)

    @property
    def info(self):
        """Return a tabular :class:`Info` summary labelled as an auxiliary."""

        num_phbin = len(self.phbin)
        info_dict = OrderedDict([('auxiliary', [self.name]), ('photon bins', [num_phbin])])

        return Info.from_dict(info_dict)

    def __mul__(self, rmf):
        """Compose with a :class:`Redistribution` to yield a full :class:`Response`."""

        if not isinstance(rmf, Redistribution):
            raise ValueError('it should be Redistribution * Auxiliary')
        return Response.from_rmf_arf(rmf, self)

    def __rmul__(self, rmf):
        """Right-side variant of :meth:`__mul__`."""

        return self.__mul__(rmf)
