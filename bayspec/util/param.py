"""Parameter and configuration objects used to build models."""

from .post import Post
from .prior import Prior


class Par:
    """Model parameter carrying value, prior, posterior, and metadata.

    ``Par`` instances can be linked to share value, prior, and posterior
    across several models; setting any of those on one mate propagates the
    change to the others. A version counter is bumped on every value
    change so downstream caches can invalidate.

    Attributes:
        val: Current numerical value.
        prior: Optional prior distribution.
        post: Optional posterior sample container.
        comment: Free-form description.
        scale: ``'linear'`` or ``'log'`` -- determines how ``value`` is built.
        unit: Optional unit attached to ``val``.
        frozen: If ``True``, the parameter is held fixed during inference.
        mates: Set of other ``Par`` instances kept in sync via ``link``.
    """

    def __init__(
        self, val, prior=None, post=None, comment=None, scale='linear', unit=None, frozen=False
    ):
        """Create a parameter with the given value and metadata.

        Args:
            val: Initial numerical value.
            prior: Optional prior distribution.
            post: Optional posterior sample container.
            comment: Free-form description.
            scale: ``'linear'`` or ``'log'``.
            unit: Optional unit attached to ``val``.
            frozen: If ``True``, the parameter is fixed during inference.

        Raises:
            ValueError: If ``prior`` is not a ``Prior`` or ``post`` is not a
                ``Post`` (``None`` is accepted for both).
        """

        self._val = val
        self._prior = self._check_slot(prior, Prior, 'prior')
        self._post = self._check_slot(post, Post, 'post')
        self._version = 0
        self._struct_version = 0
        self._frozen = bool(frozen)

        self.comment = comment
        self.scale = scale
        self.unit = unit
        self.mates = set()

    def __setstate__(self, state):

        state = dict(state)
        if '_frozen' not in state:
            state['_frozen'] = bool(state.pop('frozen', isinstance(self, Cfg)))
        else:
            state.pop('frozen', None)
        state.setdefault('_struct_version', 0)
        self.__dict__.update(state)

    @staticmethod
    def _check_slot(value, slot_cls, name):
        """Return ``value`` if it is a ``slot_cls`` or ``None``; raise ``ValueError`` otherwise."""

        if not isinstance(value, (slot_cls, type(None))):
            raise ValueError(
                f'{name} should be {slot_cls.__name__} or None, got {type(value).__name__}'
            )

        return value

    @staticmethod
    def resolve_par(new_par, default, name='par'):
        """Return ``new_par`` if it is a ``Par``, or ``default`` if it is ``None``.

        Used by setters that accept an optional ``Par`` slot.

        Args:
            new_par: Candidate ``Par`` or ``None``.
            default: ``Par`` returned when ``new_par`` is ``None``.
            name: Slot name used in the error message.

        Returns:
            The validated ``Par``.

        Raises:
            TypeError: If ``new_par`` is neither a ``Par`` nor ``None``.
        """

        if new_par is None:
            return default

        if not isinstance(new_par, Par):
            raise TypeError(f'{name} should be Par or None, got {type(new_par).__name__}')

        return new_par

    def _bump_version(self):

        self._version += 1

    @property
    def val(self):

        return self._val

    @val.setter
    def val(self, new_val):
        """Set ``val`` and propagate it to every linked mate; bumps ``version``."""

        self._val = new_val
        cur_val = self.val

        for mate in self.mates:
            mate_val = mate.val
            if mate_val != cur_val and not (mate_val != mate_val and cur_val != cur_val):
                mate.val = cur_val

        self._bump_version()

    @property
    def version(self):
        """Monotonic counter bumped on every value change.

        Downstream code uses this as a cheap cache key.
        """

        return self._version

    def _bump_struct_version(self):

        self._struct_version += 1

    def _collect_linked(self, other=None):
        """Return every ``Par`` reachable through ``mates`` from ``self``/``other``."""

        visited = {}
        stack = [self] if other is None else [self, other]
        while stack:
            cur = stack.pop()
            if id(cur) in visited:
                continue
            visited[id(cur)] = cur
            stack.extend(cur.mates)

        return list(visited.values())

    def _has_linked_cfg(self, other=None):
        """Whether a ``Cfg`` is reachable from ``self``/``other``, itself included."""

        return any(isinstance(par, Cfg) for par in self._collect_linked(other))

    def _bump_linked_struct_version(self, other=None):
        """Bump ``struct_version`` on every ``Par`` reachable from ``self``/``other``."""

        for par in self._collect_linked(other):
            par._bump_struct_version()

    @property
    def struct_version(self):
        """Monotonic counter bumped when ``frozen`` or ``mates`` membership changes."""

        return self._struct_version

    @property
    def frozen(self):
        """Whether this parameter is held fixed during inference."""

        return self._frozen

    @frozen.setter
    def frozen(self, new_frozen):
        """Set the frozen state, propagate to linked mates, and bump ``struct_version``.

        Raises:
            ValueError: If unfreezing a group that holds a ``Cfg``.
        """

        new_flag = bool(new_frozen)
        if not new_flag and self._has_linked_cfg():
            raise ValueError('Cfg parameters cannot be unfrozen')
        if new_flag != self._frozen:
            self._frozen = new_flag
            self._bump_struct_version()

        for mate in self.mates:
            if mate.frozen != self._frozen:
                mate.frozen = self._frozen

    @property
    def prior(self):

        return self._prior

    @prior.setter
    def prior(self, new_prior):
        """Set ``prior`` and propagate it to every linked mate.

        Raises:
            ValueError: If ``new_prior`` is neither a ``Prior`` nor ``None``, or
                is a ``Prior`` for a group that holds a ``Cfg``.
        """

        if new_prior is not None and self._has_linked_cfg():
            raise ValueError('Cfg parameters cannot take a prior')
        self._check_slot(new_prior, Prior, 'prior')
        changed = self._prior != new_prior
        self._prior = new_prior
        if changed:
            self._bump_struct_version()

        for mate in self.mates:
            if mate.prior != self.prior:
                mate.prior = self.prior

    @property
    def prior_info(self):
        """Short description of the prior, or ``None`` when unset."""

        if isinstance(self.prior, Prior):
            return self.prior.info
        else:
            return None

    @property
    def post(self):

        return self._post

    @post.setter
    def post(self, new_post):
        """Set ``post`` and propagate it to every linked mate.

        Raises:
            ValueError: If ``new_post`` is neither a ``Post`` nor ``None``.
        """

        self._post = self._check_slot(new_post, Post, 'post')

        for mate in self.mates:
            if mate.post != self.post:
                mate.post = self.post

    @property
    def post_info(self):
        """Summary of the posterior, or ``None`` when unset."""

        if isinstance(self.post, Post):
            return self.post.info
        else:
            return None

    def link(self, other):
        """Link this parameter with ``other`` to keep them synchronized.

        After linking, setting ``val``/``frozen``/``prior``/``post`` on either
        side propagates to every mate in the group, taking the values of ``self``.
        If either side is already frozen, the entire linked component becomes
        frozen. Nothing changes when the link is rejected.

        Args:
            other: Another ``Par`` instance to link with.

        Raises:
            TypeError: If ``other`` is not a ``Par``.
            ValueError: If ``other`` is the same instance as ``self``, or ``self``
                has a prior and either group holds a ``Cfg``.
        """

        if not isinstance(other, Par):
            raise TypeError(f'other should be Par, got {type(other).__name__}')

        if self is other:
            raise ValueError('cannot link itself')

        if self._prior is not None and self._has_linked_cfg(other):
            raise ValueError('cannot link a Par with a prior to a Cfg; clear the prior first')

        changed = other not in self.mates or self not in other.mates
        self.mates.add(other)
        other.mates.add(self)
        if changed:
            self._bump_linked_struct_version(other)

        self.val = self._val
        if self._frozen or other._frozen:
            self.frozen = True
        self.prior = self._prior
        self.post = self._post

    def unlink(self, other):
        """Break the link between this parameter and ``other``.

        Raises:
            TypeError: If ``other`` is not a ``Par``.
        """

        if not isinstance(other, Par):
            raise TypeError(f'other should be Par, got {type(other).__name__}')

        changed = other in self.mates or self in other.mates
        self.mates.discard(other)
        other.mates.discard(self)
        if changed:
            self._bump_linked_struct_version(other)

    def frozen_at(self, new_val):
        """Set the value to ``new_val`` and freeze the parameter."""

        self.val = new_val
        self.frozen = True

    @property
    def value(self):
        """Physical value derived from ``val``, ``scale``, and ``unit``.

        For ``scale='linear'`` this returns ``val`` (optionally times the
        unit); for ``scale='log'`` it returns ``10 ** val``.

        Raises:
            ValueError: If ``scale`` is neither ``'linear'`` nor ``'log'``.
        """

        if self.scale == 'linear':
            value = self._val
        elif self.scale == 'log':
            value = 10**self._val
        else:
            raise ValueError(f"invalid parameter scale {self.scale!r}, expected 'linear' or 'log'")

        return value if self.unit is None else value * self.unit

    @property
    def range(self):
        """Plausible range for the parameter.

        Returns a collapsed point if the parameter is frozen, ``(-inf, inf)``
        if unfrozen without a prior, the full uniform support for uniform
        priors, or the central 95% interval otherwise.
        """

        if self.frozen:
            return (self.val,) * 2
        elif self.prior is None:
            return (float('-inf'), float('inf'))
        elif self.prior.expr == 'unif':
            return self.prior.interval(1.0)
        else:
            return self.prior.interval(0.95)

    def todict(self):
        """Serialize the parameter into a plain-dict representation."""

        return {
            'val': self.val,
            'prior': self.prior_info,
            'post': self.post,
            'comment': self.comment,
            'scale': self.scale,
            'unit': self.unit,
            'frozen': self.frozen,
        }

    @property
    def info(self):
        """Print each field of ``todict`` one per line and return an empty string.

        The empty return lets ``info`` be used transparently as a property
        in an interactive session where the print output is the point.
        """

        for key, value in self.todict().items():
            print(f'> {key}: {value}')

        return ''


class Cfg(Par):
    """Configuration parameter: a ``Par`` permanently frozen with no prior.

    ``Cfg`` represents values that configure a model (e.g. sample redshift
    or selected channel) rather than quantities that inference should
    estimate. They accept the same constructor signature as ``Par`` but
    ``prior`` and ``post`` are forced to ``None`` and ``frozen`` to
    ``True``. Setting a prior or unfreezing later raises ``ValueError``,
    also through a linked ``Par``.
    """

    def __init__(
        self, val, prior=None, post=None, comment=None, scale='linear', unit=None, frozen=False
    ):
        """Create a configuration parameter.

        Args:
            val: Configuration value.
            prior: Ignored; always forced to ``None``.
            post: Ignored; always forced to ``None``.
            comment: Free-form description.
            scale: ``'linear'`` or ``'log'``.
            unit: Optional unit.
            frozen: Ignored; always forced to ``True``.
        """

        super().__init__(val, None, None, comment, scale, unit, True)
