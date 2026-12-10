"""Plotly-based corner-plot renderer for posterior samples."""

import warnings

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.ndimage import gaussian_filter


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

    Draws smoothed 1D histograms on the diagonal and 2D contour plots on
    the lower triangle, with optional quantile markers.

    Args:
        xs: 1D or 2D array-like of samples; a 2D array is treated as rows of
            observations, shape ``(nsample, nparam)``.
        bins: Number of bins (int) used for both 1D and 2D histograms.
        ranges: Per-parameter ``(min, max)`` plotting ranges, or ``None`` for
            the full data range.
        weights: Optional 1D array of sample weights.
        color: Line color string for 1D histograms; defaults to a dark blue.
        smooth1d: Gaussian smoothing sigma (float) for 1D histograms, or
            ``None`` for no smoothing.
        smooth: Gaussian smoothing sigma (float) for 2D histograms, or
            ``None`` for no smoothing.
        labels: Axis label strings, one per parameter.
        quantiles: List of quantiles in ``[0, 1]`` to mark on the 1D histograms.
        levels: Contour levels as enclosed probability masses. Defaults to
            the one- and two-sigma enclosed masses.

    Returns:
        The assembled ``plotly.graph_objects.Figure``.
    """

    xs = _parse_input(xs)
    K = xs.shape[0]
    bins = int(bins)

    if ranges is None:
        ranges = [(np.min(x), np.max(x)) for x in xs]

    if levels is None:
        levels = 1.0 - np.exp(-0.5 * np.array([1, 2]) ** 2)

    if quantiles is None:
        quantiles = []

    if labels is None:
        labels = [f'label{i}' for i in range(K)]

    if color is None:
        color = '#08519c'

    fig = make_subplots(
        rows=K,
        cols=K,
        vertical_spacing=0.02,
        horizontal_spacing=0.02,
        shared_xaxes=False,
        shared_yaxes=False,
    )

    for i, x in enumerate(xs):
        bins_1d = np.linspace(ranges[i][0], ranges[i][1], bins + 1)

        n, _ = np.histogram(x, bins=bins_1d, weights=weights, density=True)

        if smooth1d is not None:
            n = gaussian_filter(n, smooth1d)

        x0 = np.repeat(bins_1d, 2)[1:-1]
        y0 = np.repeat(n, 2)

        # plot 1D histogram on the diagonal
        fig.add_trace(
            go.Scatter(
                x=x0,
                y=y0,
                mode='lines',
                name=labels[i],
                showlegend=False,
                line=dict(width=2, color=color),
            ),
            row=i + 1,
            col=i + 1,
        )

        # plot quantiles on the 1D histogram
        if quantiles:
            qvalues = quantile(x, quantiles, weights=weights)
            for q in qvalues:
                idx = np.argmin(np.abs(q - x0))
                yq = y0[idx]
                fig.add_shape(
                    go.layout.Shape(
                        type='line',
                        x0=q,
                        y0=0,
                        x1=q,
                        y1=yq,
                        name=labels[i],
                        showlegend=False,
                        line=dict(color=color, dash='dash'),
                    ),
                    row=i + 1,
                    col=i + 1,
                )

        # plot 2D histograms on the off-diagonals (lower triangle)
        for j, y in enumerate(xs[:i]):
            fig = plot_hist2d(
                y,
                x,
                bins=[bins, bins],
                ranges=[ranges[j], ranges[i]],
                weights=weights,
                smooth=smooth,
                labels=[labels[j], labels[i]],
                levels=levels,
                fig=fig,
                subfig_idx=(i, j),
            )

    fig.update_layout(template='plotly_white', height=200 * K, width=200 * K)

    # hide all tick labels by default, set angle
    fig.update_xaxes(tickangle=-45, showticklabels=False)
    fig.update_yaxes(tickangle=-45, showticklabels=False)

    # enable X tick labels for the bottom row, and set titles
    for i in range(K):
        fig.update_xaxes(title_text=labels[i], row=K, col=i + 1, showticklabels=True)

    # enable Y tick labels for the leftmost column (skipping the top-left diagonal plot), and set titles
    for i in range(1, K):
        fig.update_yaxes(title_text=labels[i], row=i + 1, col=1, showticklabels=True)

    return fig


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


def plot_hist2d(x, y, bins, ranges, weights, smooth, labels, levels, fig, subfig_idx):
    """Add a smoothed 2D histogram with contour levels to ``fig``.

    Contour levels are chosen so that each encloses a requested cumulative
    probability mass of the 2D histogram.

    Args:
        x: Horizontal samples, array.
        y: Vertical samples, array of the same length.
        bins: Integer bin counts ``[nx, ny]``.
        ranges: Axis ranges ``[(xmin, xmax), (ymin, ymax)]``.
        weights: Optional 1D array of sample weights, or ``None``.
        smooth: Gaussian smoothing sigma (float) for the 2D histogram, or
            ``None`` for no smoothing.
        labels: ``[xlabel, ylabel]`` strings used to tag the trace.
        levels: Array of enclosed probability masses for contour generation.
        fig: ``plotly.graph_objects.Figure`` to add the contour trace to.
        subfig_idx: ``(row, col)`` zero-based index of the target subplot.

    Returns:
        The modified ``plotly.graph_objects.Figure``.
    """

    i2, j2 = subfig_idx

    bins_x = np.linspace(ranges[0][0], ranges[0][1], bins[0] + 1)
    bins_y = np.linspace(ranges[1][0], ranges[1][1], bins[1] + 1)

    H, X, Y = np.histogram2d(x.flatten(), y.flatten(), bins=[bins_x, bins_y], weights=weights)

    if smooth is not None:
        H = gaussian_filter(H, smooth)

    # calculate contour levels using vectorized searchsorted
    Hflat = np.sort(H.flatten())[::-1]
    sm = np.cumsum(Hflat)
    sm /= sm[-1]

    # find indices where the CDF crosses the requested levels
    idx = np.searchsorted(sm, levels, side='right') - 1
    idx = np.clip(idx, 0, len(Hflat) - 1)
    V = Hflat[idx]
    V.sort()

    # handle edge case where contours might be identical
    m = np.diff(V) == 0
    if np.any(m):
        warnings.warn('Too few points to create valid contours.', UserWarning, stacklevel=2)
        while np.any(m):
            V[np.where(m)[0][0]] *= 1.0 - 1e-4
            m = np.diff(V) == 0
    V.sort()

    # pad H by one edge row/column and one row/column at its minimum, so contours close
    H_edge = np.pad(H, pad_width=1, mode='edge')
    H2 = np.pad(H_edge, pad_width=1, mode='constant', constant_values=H.min())
    X2, Y2 = _calc_padded_centers(X), _calc_padded_centers(Y)

    fig.add_trace(
        go.Contour(
            z=H2.T,
            x=X2,
            y=Y2,
            name=f'{labels[0]}&{labels[1]}',
            showlegend=False,
            contours=dict(start=min(V), end=max(V), size=max(V) - min(V) if max(V) > min(V) else 1),
            ncontours=len(V),
            colorscale='Blues',
            line=dict(width=2),
            showscale=False,
        ),
        row=i2 + 1,
        col=j2 + 1,
    )

    return fig


def quantile(x, q, weights=None):
    """Return (optionally weighted) quantiles of ``x``.

    Falls back to ``numpy.percentile`` when ``weights`` is ``None``.

    Args:
        x: 1D sample array.
        q: Quantile (float) or list of quantiles, each in ``[0, 1]``.
        weights: Optional 1D array of sample weights, same length as ``x``.

    Returns:
        The requested quantile values as a list.

    Raises:
        ValueError: If any ``q`` is outside ``[0, 1]``, or if ``weights``
            has a different length than ``x``.
    """

    x = np.atleast_1d(x)
    q = np.atleast_1d(q)

    if np.any(q < 0.0) or np.any(q > 1.0):
        raise ValueError('Quantiles must be strictly between 0 and 1.')

    if weights is None:
        return np.percentile(x, 100.0 * q).tolist()

    weights = np.atleast_1d(weights)
    if len(x) != len(weights):
        raise ValueError('Dimension mismatch: len(weights) must equal len(x).')

    idx = np.argsort(x)
    sw = weights[idx]
    cdf = np.cumsum(sw)[:-1]
    cdf /= cdf[-1]
    cdf = np.insert(cdf, 0, 0.0)

    return np.interp(q, cdf, x[idx]).tolist()


def _parse_input(xs):
    """Return samples as a 2D array of shape ``(nparam, nsample)``."""

    xs = np.atleast_1d(xs)
    if xs.ndim == 1:
        xs = xs[np.newaxis, :]
    elif xs.ndim == 2:
        xs = xs.T
    else:
        raise ValueError('The input sample array must be 1- or 2-D.')

    return xs
