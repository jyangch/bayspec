"""Plotly corner plot of posterior samples, modelled on the corner.py package.

The diagonal shows the smoothed 1D marginal of each parameter, and the lower
triangle the smoothed 2D histogram of each pair with contours that enclose
the requested probability masses.
"""

import warnings

from matplotlib.colors import to_rgba
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.ndimage import gaussian_filter

from .tools import validate_scalar

SIGMA_LEVELS = tuple(1.0 - np.exp(-0.5 * np.array([1, 2]) ** 2))
_DEFAULT_COLOR = '#2166AC'


def _parse_input(xs):
    """Return samples as a 2D array of shape ``(nparam, nsample)``."""

    xs = np.atleast_1d(xs)
    if xs.ndim == 1:
        xs = xs[np.newaxis, :]
    elif xs.ndim == 2:
        xs = xs.T
    else:
        raise ValueError(f'samples must be a 1D or 2D array, got {xs.ndim}D')

    return xs


def _parse_levels(levels):
    """Return contour ``levels`` as a float array, defaulting to ``SIGMA_LEVELS``.

    Raises:
        ValueError: If ``levels`` is empty or any mass is outside ``(0, 1)``.
    """

    levels = np.atleast_1d(np.asarray(SIGMA_LEVELS if levels is None else levels, dtype=float))
    if levels.size == 0 or np.any(levels <= 0.0) or np.any(levels >= 1.0):
        raise ValueError(f'levels must be masses in (0, 1), got {levels.tolist()}')

    return levels


def _quantile(x, q, weights=None):
    """Return the (optionally weighted) quantiles ``q`` of ``x`` as a list.

    Args:
        x: 1D sample array.
        q: Quantile (float) or list of quantiles, each in ``[0, 1]``.
        weights: Optional 1D array of sample weights, same length as ``x``.

    Raises:
        ValueError: If any ``q`` is outside ``[0, 1]``, or ``weights`` and
            ``x`` differ in length.
    """

    x = np.atleast_1d(x)
    q = np.atleast_1d(q)

    if np.any(q < 0.0) or np.any(q > 1.0):
        raise ValueError(f'quantiles must be in [0, 1], got {q.tolist()}')

    if weights is None:
        return np.percentile(x, 100.0 * q).tolist()

    weights = np.atleast_1d(np.asarray(weights, dtype=float))
    if len(x) != len(weights):
        raise ValueError(f'weights should have length {len(x)}, got {len(weights)}')

    order = np.argsort(x)
    cdf = np.cumsum(weights[order])[:-1]
    cdf /= cdf[-1]
    cdf = np.insert(cdf, 0, 0.0)

    return np.interp(q, cdf, x[order]).tolist()


def _calc_padded_centers(edges):
    """Return bin centers of ``edges`` extended by two equal steps on each side."""

    centers = 0.5 * (edges[1:] + edges[:-1])

    return np.concatenate(
        [
            centers[0] + np.array([-2, -1]) * np.diff(centers[:2]),
            centers,
            centers[-1] + np.array([1, 2]) * np.diff(centers[-2:]),
        ]
    )


def _calc_contour_heights(hist, levels):
    """Return the ascending heights whose upper regions enclose ``levels`` of the mass.

    Tied heights, which a sparse histogram produces, are nudged apart with a
    warning so every level keeps its own contour.

    Args:
        hist: 2D histogram with a positive total.
        levels: Enclosed probability masses, each in ``(0, 1)``.

    Returns:
        One positive height per level, in ascending order.
    """

    sorted_hist = np.sort(hist.ravel())[::-1]
    cdf = np.cumsum(sorted_hist, dtype=float)
    cdf /= cdf[-1]

    idx = np.clip(np.searchsorted(cdf, levels, side='right') - 1, 0, len(sorted_hist) - 1)
    heights = np.sort(sorted_hist[idx])

    is_tied = np.diff(heights) == 0
    if np.any(is_tied):
        warnings.warn('too few points to create valid contours', UserWarning, stacklevel=4)
        while np.any(is_tied):
            heights[np.flatnonzero(is_tied)[0]] *= 1.0 - 1e-4
            is_tied = np.diff(heights) == 0

    return np.sort(heights)


def _add_hist1d(fig, index, x, edges, weights, smooth, quantiles, color, label):
    """Draw the smoothed 1D marginal of ``x`` and its quantile lines on the diagonal.

    Args:
        fig: Figure to draw on.
        index: Zero-based parameter index, the diagonal panel ``(index, index)``.
        x: 1D samples of the parameter.
        edges: Histogram bin edges.
        weights: Optional 1D sample weights.
        smooth: Gaussian smoothing sigma in bins, or ``None``.
        quantiles: Quantiles in ``[0, 1]`` to mark with dashed lines.
        color: Line color.
        label: Parameter label used to tag the traces.
    """

    density, _ = np.histogram(x, bins=edges, weights=weights, density=True)
    if smooth is not None:
        density = gaussian_filter(density, smooth)

    panel = dict(row=index + 1, col=index + 1)
    fig.add_trace(
        go.Scatter(
            x=np.repeat(edges, 2)[1:-1],
            y=np.repeat(density, 2),
            mode='lines',
            name=label,
            showlegend=False,
            line=dict(width=2, color=color),
        ),
        **panel,
    )

    for q in [] if quantiles is None else _quantile(x, quantiles, weights=weights):
        bin_idx = np.clip(np.searchsorted(edges, q, side='right') - 1, 0, len(density) - 1)
        fig.add_shape(
            type='line',
            x0=q,
            y0=0,
            x1=q,
            y1=density[bin_idx],
            name=label,
            showlegend=False,
            line=dict(color=color, dash='dash'),
            **panel,
        )


def _add_hist2d(fig, row, col, x, y, edges, weights, smooth, levels, color, labels):
    """Draw the smoothed 2D histogram of ``(x, y)`` as one filled contour per level.

    Each level is a constraint contour that shades the region above its
    height, so nested regions darken as in corner.py; Plotly shades the side
    that fails the constraint, hence ``operation='<'``. The histogram is
    padded by one edge row and one minimum row on every side so contours close.

    Args:
        fig: Figure to draw on.
        row: Zero-based panel row, the index of ``y``.
        col: Zero-based panel column, the index of ``x``.
        x: 1D horizontal samples.
        y: 1D vertical samples of the same length.
        edges: ``(x_edges, y_edges)`` histogram bin edges.
        weights: Optional 1D sample weights.
        smooth: Gaussian smoothing sigma in bins, or ``None``.
        levels: Enclosed probability masses, each in ``(0, 1)``.
        color: Line color; the fill uses it with transparency.
        labels: ``(xlabel, ylabel)`` used to tag the traces.
    """

    x_edges, y_edges = edges
    hist, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges], weights=weights)
    if smooth is not None:
        hist = gaussian_filter(hist, smooth)

    if not hist.sum() > 0:
        warnings.warn(
            f'no joint samples of {labels[0]} and {labels[1]} inside the plotting ranges; '
            'contours skipped',
            UserWarning,
            stacklevel=3,
        )
        return

    heights = _calc_contour_heights(hist, levels)
    padded_hist = np.pad(
        np.pad(hist, 1, mode='edge'), 1, mode='constant', constant_values=hist.min()
    )
    red, green, blue, _ = to_rgba(color)
    # cap innermost stacked opacity near 0.70 across level counts so crosshairs stay visible
    alpha = min(0.45, 1.0 - 0.30 ** (1.0 / len(heights)))
    fill = f'rgba({255 * red:.0f}, {255 * green:.0f}, {255 * blue:.0f}, {alpha:.3f})'

    for height in heights:
        fig.add_trace(
            go.Contour(
                z=padded_hist.T,
                x=_calc_padded_centers(x_edges),
                y=_calc_padded_centers(y_edges),
                name=f'{labels[0]}&{labels[1]}',
                showlegend=False,
                showscale=False,
                contours=dict(type='constraint', operation='<', value=height),
                fillcolor=fill,
                line=dict(width=2, color=color),
            ),
            row=row + 1,
            col=col + 1,
        )


def corner_plotly(
    xs,
    bins=30,
    ranges=None,
    weights=None,
    color=None,
    smooth1d=1.0,
    smooth=1.0,
    labels=None,
    quantiles=None,
    levels=None,
):
    """Render a Plotly corner plot of 1D marginals and 2D contours.

    Draws smoothed 1D histograms on the diagonal and filled 2D contours on
    the lower triangle, with optional quantile markers. Every panel of a
    column spans that parameter's range, and every 2D panel of a row the
    row parameter's range.

    Args:
        xs: 1D or 2D array-like of samples; a 2D array is treated as rows of
            observations, shape ``(nsample, nparam)``.
        bins: Number of bins (at least 2) used for both 1D and 2D histograms.
        ranges: Per-parameter ``(min, max)`` plotting ranges, or ``None`` for
            the full data range.
        weights: Optional 1D array of sample weights.
        color: Color of the 1D lines and the 2D contours; defaults to a dark blue.
        smooth1d: Gaussian smoothing sigma (float) for 1D histograms, or
            ``None`` for no smoothing.
        smooth: Gaussian smoothing sigma (float) for 2D histograms, or
            ``None`` for no smoothing.
        labels: Axis label strings, one per parameter.
        quantiles: List of quantiles in ``[0, 1]`` to mark on the 1D histograms.
        levels: Contour levels as enclosed probability masses in ``(0, 1)``;
            defaults to :data:`SIGMA_LEVELS`.

    Returns:
        The assembled ``plotly.graph_objects.Figure``.

    Raises:
        ValueError: If ``bins`` is not an integer of at least 2, a level is outside
            ``(0, 1)``, a quantile is outside ``[0, 1]``, or a range is empty
            or holds no samples.
    """

    xs = _parse_input(xs)
    nparam = xs.shape[0]
    bins = validate_scalar('bins', bins, int, ge=2)

    if ranges is None:
        ranges = [(np.min(x), np.max(x)) for x in xs]
    levels = _parse_levels(levels)
    if labels is None:
        labels = [f'label{i}' for i in range(nparam)]
    if color is None:
        color = _DEFAULT_COLOR

    for x, (low, upp), label in zip(xs, ranges, labels, strict=True):
        if not low < upp:
            raise ValueError(f'range of {label} should satisfy min < max, got {(low, upp)}')
        if not np.any((x >= low) & (x <= upp)):
            raise ValueError(f'no samples of {label} inside its range {(low, upp)}')

    edges = [np.linspace(low, upp, bins + 1) for low, upp in ranges]

    fig = make_subplots(
        rows=nparam,
        cols=nparam,
        vertical_spacing=0.02,
        horizontal_spacing=0.02,
        shared_xaxes=False,
        shared_yaxes=False,
    )

    for i, x in enumerate(xs):
        _add_hist1d(fig, i, x, edges[i], weights, smooth1d, quantiles, color, labels[i])
        for j, y in enumerate(xs[:i]):
            _add_hist2d(
                fig,
                i,
                j,
                y,
                x,
                (edges[j], edges[i]),
                weights,
                smooth,
                levels,
                color,
                (labels[j], labels[i]),
            )

    fig.update_layout(template='plotly_white', height=200 * nparam, width=200 * nparam)
    fig.update_xaxes(tickangle=-45, showticklabels=False)
    fig.update_yaxes(tickangle=-45, showticklabels=False)

    for i in range(nparam):
        fig.update_xaxes(range=list(ranges[i]), col=i + 1)
        fig.update_xaxes(title_text=labels[i], row=nparam, col=i + 1, showticklabels=True)
        for j in range(i):
            fig.update_yaxes(range=list(ranges[i]), row=i + 1, col=j + 1)
        if i > 0:
            fig.update_yaxes(title_text=labels[i], row=i + 1, col=1, showticklabels=True)

    return fig
