"""High-level plotting helpers for spectra, responses, fits, and posteriors.

``Plot`` dispatches per-object figures (spectrum, response, dataunit, fit
comparison, corner), ``ModelPlot`` composes multi-model comparisons, and
``Figure`` wraps the returned figure with notebook display plus
filename-aware saving (HTML/PDF/JSON).

Every renderer accepts ``ploter='plotly'`` or ``ploter='matplotlib'`` and
returns a :class:`Figure`.
"""

from contextlib import nullcontext
import html
from itertools import chain
import os
import sys
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objs as go
from plotly.subplots import make_subplots

from ..data.data import Data, DataUnit
from ..data.response import Auxiliary, Response
from ..data.spectrum import Spectrum
from ..infer.analyzer import Bootstrap, Posterior
from ..infer.bayes import BayesInfer
from ..infer.infer import Infer
from ..infer.pair import Pair
from ..model.model import Model
from .corner import SIGMA_LEVELS, _parse_levels, corner_plotly
from .tools import json_dump

_DARK_COLORS = (
    '#2166AC',
    '#B2182B',
    '#147A6E',
    '#D4720C',
    '#762A83',
    '#238443',
    '#C51B7D',
    '#8C510A',
    '#253494',
    '#66A61E',
    '#C84B31',
    '#5E4FA2',
    '#0E7C9E',
    '#A6761D',
    '#9E1F63',
    '#4D4D4D',
    '#3B5B92',
    '#882255',
    '#1B7837',
    '#B35806',
    '#6A3D9A',
    '#7F7F26',
    '#A65628',
    '#737373',
)

_LIGHT_COLORS = (
    '#4393C3',
    '#D6604D',
    '#44AA99',
    '#F09436',
    '#9970AB',
    '#5AAE61',
    '#DE77AE',
    '#BF812D',
    '#5C78C4',
    '#91C73E',
    '#F46D43',
    '#8073AC',
    '#38A3C7',
    '#D4A64A',
    '#CC6677',
    '#7F7F7F',
    '#6BAED6',
    '#B85A88',
    '#41AB5D',
    '#E08214',
    '#9E7CC1',
    '#B5B552',
    '#CD8456',
    '#A6A6A6',
)

_PLT_RCPARAMS = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica'],
    'font.size': 7,
    'font.weight': 'normal',
    'text.color': '0.15',
    'text.usetex': False,
    'text.antialiased': True,
    'mathtext.fontset': 'stixsans',
    'figure.dpi': 300,
    'figure.facecolor': 'white',
    'figure.titlesize': 7,
    'figure.titleweight': 'normal',
    'axes.spines.top': True,
    'axes.spines.right': True,
    'axes.spines.bottom': True,
    'axes.spines.left': True,
    'axes.facecolor': 'white',
    'axes.edgecolor': '0.15',
    'axes.linewidth': 0.55,
    'axes.grid': False,
    'axes.axisbelow': True,
    'axes.labelcolor': '0.15',
    'axes.labelsize': 7,
    'axes.labelweight': 'normal',
    'axes.labelpad': 4,
    'axes.titlesize': 7,
    'axes.titleweight': 'normal',
    'axes.titlelocation': 'center',
    'axes.titlepad': 4,
    'axes.unicode_minus': True,
    'axes.formatter.use_mathtext': True,
    'axes.prop_cycle': mpl.cycler(color=_DARK_COLORS[:8]),
    'xtick.color': '0.15',
    'ytick.color': '0.15',
    'xtick.labelcolor': '0.15',
    'ytick.labelcolor': '0.15',
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    'xtick.minor.size': 1.5,
    'ytick.minor.size': 1.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.minor.width': 0.35,
    'ytick.minor.width': 0.35,
    'xtick.major.pad': 3,
    'ytick.major.pad': 3,
    'xtick.top': True,
    'ytick.right': True,
    'lines.linewidth': 0.5,
    'lines.markeredgewidth': 0.5,
    'lines.solid_capstyle': 'butt',
    'lines.antialiased': True,
    'errorbar.capsize': 0,
    'patch.linewidth': 0.5,
    'patch.antialiased': True,
    'legend.fontsize': 6.5,
    'legend.title_fontsize': 6.5,
    'legend.labelcolor': '0.15',
    'legend.frameon': False,
    'legend.handlelength': 1.5,
    'legend.handletextpad': 0.5,
    'legend.borderaxespad': 0.5,
    'legend.labelspacing': 0.36,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.dpi': 500,
    'savefig.facecolor': 'white',
    'savefig.transparent': False,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
}

_CORNERPY_RCPARAMS = {
    'font.size': 11,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'axes.linewidth': 0.85,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'xtick.major.size': 4.5,
    'ytick.major.size': 4.5,
    'xtick.minor.size': 2.2,
    'ytick.minor.size': 2.2,
    'xtick.major.width': 0.75,
    'ytick.major.width': 0.75,
    'lines.linewidth': 0.85,
}

_STYLE = {
    'CC': (
        'ctsrate',
        r'Counts s$^{-1}$ channel$^{-1}$',
        'Counts s<sup>-1</sup> channel<sup>-1</sup>',
    ),
    'CE': ('ctsspec', r'Counts s$^{-1}$ keV$^{-1}$', 'Counts s<sup>-1</sup> keV<sup>-1</sup>'),
    'NE': (
        'phtspec',
        r'Photons cm$^{-2}$ s$^{-1}$ keV$^{-1}$',
        'Photons cm<sup>-2</sup> s<sup>-1</sup> keV<sup>-1</sup>',
    ),
    'Fv': (
        'flxspec',
        r'erg cm$^{-2}$ s$^{-1}$ keV$^{-1}$',
        'erg cm<sup>-2</sup> s<sup>-1</sup> keV<sup>-1</sup>',
    ),
    'ENE': (
        'flxspec',
        r'erg cm$^{-2}$ s$^{-1}$ keV$^{-1}$',
        'erg cm<sup>-2</sup> s<sup>-1</sup> keV<sup>-1</sup>',
    ),
    'vFv': (
        'ergspec',
        r'$\nu F_\nu$ (erg cm$^{-2}$ s$^{-1}$)',
        '&nu;F<sub>&nu;</sub> (erg cm<sup>-2</sup> s<sup>-1</sup>)',
    ),
    'EENE': (
        'ergspec',
        r'$\nu F_\nu$ (erg cm$^{-2}$ s$^{-1}$)',
        '&nu;F<sub>&nu;</sub> (erg cm<sup>-2</sup> s<sup>-1</sup>)',
    ),
    'NoU': ('nouspec', 'Dimensionless', 'Dimensionless'),
}
_CTS_STYLES = ('CC', 'CE')
_ADD_STYLES = ('NE', 'Fv', 'ENE', 'vFv', 'EENE')
_FIT_STYLES = (*_CTS_STYLES, *_ADD_STYLES)
_MODEL_STYLES = (*_ADD_STYLES, 'NoU')

_UL_SNR_THRESHOLD = 1.0
_UL_SIGMA = 2.0
_UL_ARROW_FRAC = 0.38
_MAX_LOG_DECADES = 6.5
_GAP_REL_TOL = 1e-5

_AT_PAR = {
    'best': 'par_best',
    'best-ci': 'par_best_ci',
    'median': 'par_median',
    'mean': 'par_mean',
    'truth': 'par_truth',
}


def apply_plt_rcparams():
    """Apply the shared BaySpec paper matplotlib style (Arial sans-serif, PDF/PS-safe)."""

    mpl.rcParams.update(_PLT_RCPARAMS)


def apply_plt_legend(ax, inline_max=8, max_rows=40):
    """Keep the default in-axes legend when entries fit; once they exceed
    ``inline_max``, move the legend outside the right edge and wrap into
    extra columns (at most ``max_rows`` entries per column) so it never
    overflows onto the plot itself.
    """

    handles, labels = ax.get_legend_handles_labels()
    if not labels:
        return

    if len(labels) <= inline_max:
        ax.legend()
        return

    ncol = -(-len(labels) // max_rows)
    ax.legend(
        handles,
        labels,
        loc='upper left',
        bbox_to_anchor=(1.01, 1.0),
        ncol=ncol,
        fontsize='x-small',
        columnspacing=0.8,
        handletextpad=0.4,
        labelspacing=0.3,
        borderaxespad=0.0,
        frameon=False,
    )


def _color_to_rgba(color, opacity=1.0):
    """Convert a matplotlib color plus opacity into a Plotly ``rgba`` string."""

    rgba = mpl.colors.to_rgba(color)
    r, g, b = (int(x * 255) for x in rgba[:3])

    return f'rgba({r}, {g}, {b}, {opacity:f})'


def _check_ploter(ploter, supported=('plotly', 'matplotlib')):
    """Raise ``ValueError`` unless ``ploter`` is one of ``supported``."""

    if ploter not in supported:
        raise ValueError(f'unsupported ploter: {ploter}, expected one of {supported}')


def _get_style_entry(style, supported, ploter='matplotlib'):
    """Return ``(quantity, ylabel)`` for ``style`` formatted for ``ploter``."""

    if style not in supported:
        raise ValueError(f'unsupported style argument: {style}')

    quantity, mpl_label, plotly_label = _STYLE[style]

    return quantity, plotly_label if ploter == 'plotly' else mpl_label


def _split_upper_limits(y, y_e, snr_thresh=_UL_SNR_THRESHOLD, ul_sigma=_UL_SIGMA):
    """Split spectrum points into detections and approximate upper-limit bins.

    Bins with ``y_e > 0`` and ``y <= snr_thresh * y_e`` (whose symmetric
    lower error bar hits or crosses zero on a log axis) are marked as
    visual upper limits placed at ``max(y, 0) + ul_sigma * y_e``. Points
    with non-finite values or negative ``y_e`` are excluded from both masks.

    Returns:
        Tuple ``(det_mask, ul_mask, ul_top)`` of boolean masks and upper-limit
        ordinates (``NaN`` outside ``ul_mask``).
    """

    y_arr = np.asarray(y, dtype=float)
    ye_arr = np.asarray(y_e, dtype=float)
    valid = np.isfinite(y_arr) & np.isfinite(ye_arr) & (ye_arr >= 0)
    ul_mask = valid & (ye_arr > 0) & (y_arr <= snr_thresh * ye_arr)
    det_mask = valid & (y_arr > 0) & (~ul_mask)
    ul_top = np.full(y_arr.shape, np.nan, dtype=float)
    if np.any(ul_mask):
        ul_top[ul_mask] = np.maximum(y_arr[ul_mask], 0.0) + ul_sigma * ye_arr[ul_mask]

    return det_mask, ul_mask, ul_top


def _bound_log_yrange(low_val, high_val, low_mult, high_mult):
    """Clamp a positive ``(ymin, ymax)`` pair to finite log-safe bounds."""

    fmax = float(np.finfo(float).max)
    fmin = float(np.nextafter(0.0, 1.0))
    ymax = high_val * high_mult if high_val <= fmax / high_mult else fmax
    ymin = max(low_val * low_mult, ymax / (10.0**_MAX_LOG_DECADES), fmin)
    if not (np.isfinite(ymin) and np.isfinite(ymax) and 0.0 < ymin < ymax):
        return None

    return (ymin, ymax)


def _calc_log_yrange(y_list, y_e_list, mo_list=()):
    """Compute log-axis ``(ymin, ymax)`` anchored on detected bins.

    Uses finite bins with ``SNR > 1`` so low-significance tail noise does not
    collapse the y-axis; falls back to upper-limit bars, positive observations,
    or positive model values when no bin exceeds the detection threshold. All
    branches enforce ``_MAX_LOG_DECADES`` and finite positive float bounds.
    """

    det_low = []
    det_high = []
    ul_vals = []

    for y, y_e in zip(y_list, y_e_list, strict=True):
        y_arr = np.asarray(y, dtype=float)
        ye_arr = np.asarray(y_e, dtype=float)
        det_mask, ul_mask, ul_top = _split_upper_limits(y_arr, ye_arr)
        if np.any(det_mask):
            low = y_arr[det_mask] - np.minimum(ye_arr[det_mask], 0.5 * y_arr[det_mask])
            high = y_arr[det_mask] + ye_arr[det_mask]
            finite_det = np.isfinite(low) & (low > 0) & np.isfinite(high) & (high > 0)
            if np.any(finite_det):
                det_low.append(low[finite_det])
                det_high.append(high[finite_det])
        if np.any(ul_mask):
            ul_pos = ul_top[ul_mask]
            ul_pos = ul_pos[np.isfinite(ul_pos) & (ul_pos > 0)]
            if ul_pos.size:
                ul_vals.append(ul_pos)

    if det_low:
        return _bound_log_yrange(
            float(np.min(np.concatenate(det_low))),
            float(np.max(np.concatenate(det_high))),
            low_mult=0.25,
            high_mult=2.2,
        )

    for fallback in (ul_vals, y_list, mo_list):
        if not fallback:
            continue
        flat = np.array(list(chain.from_iterable(fallback)), dtype=float)
        pos = flat[np.isfinite(flat) & (flat > 0)]
        if pos.size:
            return _bound_log_yrange(
                float(np.min(pos)),
                float(np.max(pos)),
                low_mult=0.5,
                high_mult=2.0,
            )

    return None


def _clamp_log_x_edges(x_arr, le_arr, he_arr):
    """Return strictly positive ``(e_lo, e_hi)`` bin edges safe for log x-axes."""

    e_lo = x_arr - le_arr
    e_hi = x_arr + he_arr
    non_pos = (e_lo <= 0) & (e_hi > 0)
    if np.any(non_pos):
        e_lo = e_lo.copy()
        fallback = np.where(x_arr[non_pos] > 0, 0.5 * x_arr[non_pos], 0.5 * e_hi[non_pos])
        e_lo[non_pos] = np.minimum(fallback, 0.5 * e_hi[non_pos])

    return e_lo, e_hi


def _build_model_polyline(x, x_le, x_he, y, step=False, gap_tol=_GAP_REL_TOL):
    """Build model ``(mx, my)`` coordinates with ``NaN`` breaks across gaps.

    When ``step`` is ``True``, each bin spans its exact ``[e_lo, e_hi]`` edges
    as a horizontal step histogram (with ``e_lo <= 0`` clamped positive for log
    x-axes). Non-contiguous energy intervals are separated by ``NaN`` so
    neither backend draws across ignored bands. When ``step`` is ``False``,
    isolated single bins fall back to a horizontal bin-edge segment so they
    remain visible in line-only renderers.
    """

    x_arr = np.asarray(x, dtype=float)
    le_arr = np.asarray(x_le, dtype=float)
    he_arr = np.asarray(x_he, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n = len(x_arr)
    if n == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    e_lo, e_hi = _clamp_log_x_edges(x_arr, le_arr, he_arr)
    # raw edges for gap detection so clamping E_MIN=0 never creates a fake gap
    raw_lo = x_arr - le_arr
    raw_hi = x_arr + he_arr

    has_gap_before = np.zeros(n, dtype=bool)
    for k in range(1, n):
        if x_arr[k] >= x_arr[k - 1]:
            gap = raw_lo[k] - raw_hi[k - 1]
            scale = max(abs(raw_hi[k - 1]), 1e-12)
        else:
            gap = raw_lo[k - 1] - raw_hi[k]
            scale = max(abs(raw_lo[k - 1]), 1e-12)
        has_gap_before[k] = bool(gap > gap_tol * scale)

    finite_y = np.isfinite(y_arr) & (y_arr > 0)

    xs = []
    ys = []
    for k in range(n):
        if k > 0 and has_gap_before[k]:
            xs.append(np.nan)
            ys.append(np.nan)
        if step:
            xs.extend((e_lo[k], e_hi[k]))
            ys.extend((y_arr[k], y_arr[k]))
        else:
            left_isolated = k == 0 or has_gap_before[k] or not finite_y[k - 1]
            right_isolated = k == n - 1 or has_gap_before[k + 1] or not finite_y[k + 1]
            if left_isolated and right_isolated:
                xs.extend((e_lo[k], e_hi[k]))
                ys.extend((y_arr[k], y_arr[k]))
            else:
                xs.append(x_arr[k])
                ys.append(y_arr[k])

    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def _calc_residual_ylim(res_list):
    """Return symmetric residual y-limits, expanding past +/-3.5 for outliers."""

    finite_parts = [arr[np.isfinite(arr)] for arr in (np.asarray(r, dtype=float) for r in res_list)]
    non_empty = [part for part in finite_parts if part.size]
    peak = float(np.max(np.abs(np.concatenate(non_empty)))) if non_empty else 0.0
    if peak <= 3.0:
        return (-3.5, 3.5)

    fmax = float(np.finfo(float).max)
    scaled = peak * 1.15 if peak <= fmax / 1.15 else fmax
    padded = float(np.ceil(peak) + 0.5) if peak <= fmax - 2.0 else fmax
    lim = min(max(padded, scaled), fmax)

    return (-lim, lim)


def _visible_upper_limits(ul_mask, ul_top, y_range):
    """Return visible mask and arrow bottoms for upper limits within ``y_range``."""

    vis = np.isfinite(ul_top) & (ul_top > 0) & ul_mask
    y_min = None if y_range is None else y_range[0]
    y_max = None if y_range is None else y_range[1]
    if y_min is not None:
        vis &= ul_top > y_min * 1.35
    if y_max is not None:
        vis &= ul_top < y_max

    ul_bot = ul_top * (1.0 - _UL_ARROW_FRAC)
    if y_min is not None:
        ul_bot = np.maximum(ul_bot, y_min * 1.08)

    return vis, ul_bot


def _draw_mpl_obs(ax, x, x_le, x_he, y, y_e, color, y_range=None, label=None, alpha=0.82, zorder=2):
    """Draw observed spectrum points and capless 2-sigma upper limits on ``ax``."""

    x_arr = np.asarray(x, dtype=float)
    le_arr = np.asarray(x_le, dtype=float)
    he_arr = np.asarray(x_he, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    ye_arr = np.asarray(y_e, dtype=float)
    det_mask, ul_mask, ul_top = _split_upper_limits(y_arr, ye_arr)
    e_lo, e_hi = _clamp_log_x_edges(x_arr, le_arr, he_arr)
    le_safe = x_arr - e_lo

    used_label = False
    if np.any(det_mask):
        ax.errorbar(
            x_arr[det_mask],
            y_arr[det_mask],
            xerr=[le_safe[det_mask], he_arr[det_mask]],
            yerr=ye_arr[det_mask],
            fmt='o',
            ms=1.35,
            mew=0,
            color=color,
            ecolor=color,
            elinewidth=0.55,
            alpha=alpha,
            capsize=0,
            zorder=zorder,
            label=label,
        )
        used_label = True

    if np.any(ul_mask):
        vis, ul_bot = _visible_upper_limits(ul_mask, ul_top, y_range)
        if np.any(vis):
            ul_x = x_arr[vis]
            ul_y = ul_top[vis]
            ul_tip = ul_bot[vis]
            # draw bar, stem and downward tip separately to avoid any end-caps or top-caps
            ax.hlines(
                ul_y,
                e_lo[vis],
                e_hi[vis],
                colors=color,
                lw=0.55,
                alpha=alpha,
                zorder=zorder,
                label=None if used_label else label,
            )
            ax.vlines(
                ul_x,
                ul_tip,
                ul_y,
                colors=color,
                lw=0.55,
                alpha=alpha,
                zorder=zorder,
            )
            ax.plot(
                ul_x,
                ul_tip,
                linestyle='none',
                marker='v',
                ms=2.4,
                mew=0,
                color=color,
                alpha=alpha,
                zorder=zorder,
            )
            used_label = True

    if label is not None and not used_label:
        ax.errorbar(
            [],
            [],
            fmt='o',
            ms=1.35,
            mew=0,
            color=color,
            ecolor=color,
            elinewidth=0.55,
            alpha=alpha,
            capsize=0,
            label=label,
        )


def _add_plotly_obs(
    fig,
    x,
    x_le,
    x_he,
    y,
    y_e,
    color,
    name,
    y_range=None,
    showlegend=True,
    legend_group=None,
    row=None,
    col=None,
):
    """Add observed spectrum points and capless 2-sigma upper limits to ``fig``."""

    x_arr = np.asarray(x, dtype=float)
    le_arr = np.asarray(x_le, dtype=float)
    he_arr = np.asarray(x_he, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    ye_arr = np.asarray(y_e, dtype=float)
    det_mask, ul_mask, ul_top = _split_upper_limits(y_arr, ye_arr)
    e_lo, _ = _clamp_log_x_edges(x_arr, le_arr, he_arr)
    le_safe = x_arr - e_lo

    group = name if legend_group is None else legend_group
    safe_name = html.escape(str(name))
    trace_loc = {} if row is None else {'row': row, 'col': col}
    has_det = bool(np.any(det_mask))
    ul_vis, ul_bot = _visible_upper_limits(ul_mask, ul_top, y_range)
    has_ul = bool(np.any(ul_vis))

    if has_det or (showlegend and not has_ul):
        det_x = x_arr[det_mask] if has_det else np.array([], dtype=float)
        det_y = y_arr[det_mask] if has_det else np.array([], dtype=float)
        det_le = le_safe[det_mask] if has_det else np.array([], dtype=float)
        det_he = he_arr[det_mask] if has_det else np.array([], dtype=float)
        det_ye = ye_arr[det_mask] if has_det else np.array([], dtype=float)
        obs = go.Scatter(
            x=det_x,
            y=det_y,
            mode='markers',
            name=name,
            legendgroup=group,
            showlegend=showlegend,
            error_x=dict(
                type='data',
                symmetric=False,
                array=det_he,
                arrayminus=det_le,
                color=color,
                thickness=1.3,
                width=0,
            ),
            error_y=dict(
                type='data',
                array=det_ye,
                color=color,
                thickness=1.3,
                width=0,
            ),
            marker=dict(symbol='circle', size=3.5, color=color),
        )
        fig.add_trace(obs, **trace_loc)

    if has_ul:
        ul_x = x_arr[ul_vis]
        ul_y = ul_top[ul_vis]
        ul_tip_y = ul_bot[ul_vis]
        ul_bar = go.Scatter(
            x=ul_x,
            y=ul_y,
            mode='markers',
            name=name,
            legendgroup=group,
            showlegend=False,
            hovertemplate=f'E=%{{x:.4g}} keV<br>2&sigma; UL=%{{y:.3e}}<extra>{safe_name}</extra>',
            marker=dict(symbol='circle', size=0.1, color=color, opacity=0),
            error_x=dict(
                type='data',
                symmetric=False,
                array=he_arr[ul_vis],
                arrayminus=le_safe[ul_vis],
                color=color,
                thickness=1.3,
                width=0,
            ),
            error_y=dict(
                type='data',
                symmetric=False,
                array=np.zeros_like(ul_y),
                arrayminus=ul_y - ul_tip_y,
                color=color,
                thickness=1.3,
                width=0,
            ),
        )
        ul_tip = go.Scatter(
            x=ul_x,
            y=ul_tip_y,
            mode='markers',
            name=name,
            legendgroup=group,
            showlegend=showlegend and not has_det,
            hoverinfo='skip',
            marker=dict(symbol='triangle-down', size=5.5, color=color),
        )
        fig.add_trace(ul_bar, **trace_loc)
        fig.add_trace(ul_tip, **trace_loc)


def _find_range_index(mean, value_range):
    """Return indices of ``mean`` inside the closed ``value_range`` (all if ``None``)."""

    if value_range is None:
        return np.arange(len(mean))

    return np.where((mean >= value_range[0]) & (mean <= value_range[1]))[0]


def _create_mpl_axes():
    """Create a styled single-axis matplotlib figure and return ``(fig, ax)``."""

    apply_plt_rcparams()
    fig = plt.figure(figsize=(3.5, 3.0))
    gs = fig.add_gridspec(1, 1, wspace=0, hspace=0)

    return fig, fig.add_subplot(gs[0, 0])


def _apply_axes_ticks(ax, labelbottom=True):
    """Apply the shared inward, mirrored minor-tick style to ``ax``."""

    ax.minorticks_on()
    ax.xaxis.set_ticks_position('both')
    ax.yaxis.set_ticks_position('both')
    ax.tick_params(axis='x', which='both', direction='in', labeltop=False, labelbottom=labelbottom)
    ax.tick_params(axis='y', which='both', direction='in', labelleft=True, labelright=False)


def _apply_plotly_layout(fig, height=600):
    """Apply the shared white template, colorway, size and legend anchor to ``fig``."""

    fig.update_layout(
        template='plotly_white',
        colorway=list(_LIGHT_COLORS),
        height=height,
        width=600,
        legend=dict(x=1, y=1, xanchor='right', yanchor='bottom'),
    )


class Plot:
    """Static factory for single-object figures over bayspec data types.

    Every method takes a concrete bayspec object (``Spectrum``,
    ``Response``, ``DataUnit``, ``Data``, ``Pair``, ``Infer``,
    ``Posterior``/``Bootstrap``) and returns a :class:`Figure`. Plotly is
    the default backend; ``matplotlib`` is available for static output.
    """

    dark_colors = _DARK_COLORS
    light_colors = _LIGHT_COLORS

    @staticmethod
    def get_rgb(color, opacity=1.0):
        """Convert a matplotlib color plus opacity into a Plotly ``rgba`` string."""

        return _color_to_rgba(color, opacity)

    @staticmethod
    def spectrum(cls, ploter='plotly'):
        """Plot counts vs. channel for a ``Spectrum``.

        Args:
            cls: ``Spectrum`` whose counts and errors are drawn.
            ploter: Backend -- ``'plotly'`` or ``'matplotlib'``.

        Returns:
            A :class:`Figure` wrapping the plot.

        Raises:
            TypeError: If ``cls`` is not a ``Spectrum``.
            ValueError: If ``ploter`` is not supported.
        """

        if not isinstance(cls, Spectrum):
            raise TypeError('cls is not Spectrum type, cannot call spectrum method')
        _check_ploter(ploter)

        x = np.arange(len(cls.counts))
        y = cls.counts.astype(float)
        y_e = cls.errors.astype(float)

        if ploter == 'plotly':
            color = Plot.light_colors[0]
            fig = go.Figure()
            spec = go.Scatter(
                x=x,
                y=y,
                mode='lines',
                showlegend=False,
                line=dict(color=color),
                error_y=dict(type='data', array=y_e, color=color, thickness=1.5, width=0),
            )
            fig.add_trace(spec)

            fig.update_xaxes(title_text='Channel')
            fig.update_yaxes(title_text='Counts', type='log')
            _apply_plotly_layout(fig)

        elif ploter == 'matplotlib':
            fig, ax = _create_mpl_axes()
            ax.errorbar(
                x,
                y,
                yerr=y_e,
                fmt='-',
                lw=0.75,
                color=Plot.dark_colors[0],
                elinewidth=0.6,
                capsize=0,
            )
            ax.set_yscale('log')
            ax.set_xlabel('Channel')
            ax.set_ylabel('Counts')
            _apply_axes_ticks(ax)

        fig_data = {'spec': {'x': x, 'y': y, 'y_e': y_e}}

        return Figure(fig, fig_data, ploter)

    @staticmethod
    def response(cls, ploter='plotly', ch_range=None, ph_range=None):
        """Plot the 2D detector response matrix as a contour.

        Args:
            cls: ``Response`` (non-``Auxiliary``) to visualize.
            ploter: Backend -- ``'plotly'`` or ``'matplotlib'``.
            ch_range: Optional ``(min, max)`` channel-energy window.
            ph_range: Optional ``(min, max)`` photon-energy window.

        Returns:
            A :class:`Figure` wrapping the plot.

        Raises:
            TypeError: If ``cls`` is not a ``Response`` or is ``Auxiliary``.
            ValueError: If ``ploter`` is not supported.
        """

        if not isinstance(cls, Response):
            raise TypeError('cls is not Response type, cannot call response method')

        if isinstance(cls, Auxiliary):
            raise TypeError('cls is Auxiliary type, cannot call response method')
        _check_ploter(ploter)

        ch_mean = np.mean(cls.chbin, axis=1)
        ph_mean = np.mean(cls.phbin, axis=1)
        ch_idx = _find_range_index(ch_mean, ch_range)
        ph_idx = _find_range_index(ph_mean, ph_range)

        x = ch_mean[ch_idx].astype(float)
        y = ph_mean[ph_idx].astype(float)
        z = cls.drm[ph_idx, :][:, ch_idx].astype(float)

        if ploter == 'plotly':
            fig = go.Figure()
            resp = go.Contour(z=z, x=x, y=y, colorscale='Jet')
            fig.add_trace(resp)

            fig.update_xaxes(title_text='Channel energy (keV)', type='log')
            fig.update_yaxes(title_text='Photon energy (keV)', type='log')
            _apply_plotly_layout(fig)

        elif ploter == 'matplotlib':
            fig, ax = _create_mpl_axes()
            contour = ax.contourf(*np.meshgrid(x, y), z, cmap='jet')
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('Channel energy (keV)')
            ax.set_ylabel('Photon energy (keV)')
            fig.colorbar(contour, orientation='vertical')
            _apply_axes_ticks(ax)

        fig_data = {'resp': {'x': x, 'y': y, 'z': z}}

        return Figure(fig, fig_data, ploter)

    @staticmethod
    def response_photon(cls, ploter='plotly', ph_range=None):
        """Plot effective area vs. photon energy.

        Args:
            cls: ``Response`` or ``Auxiliary``.
            ploter: Backend -- ``'plotly'`` or ``'matplotlib'``.
            ph_range: Optional ``(min, max)`` photon-energy window.

        Returns:
            A :class:`Figure` wrapping the plot.

        Raises:
            TypeError: If ``cls`` is not a ``Response``.
            ValueError: If ``ploter`` is not supported.
        """

        if not isinstance(cls, Response):
            raise TypeError('cls is not Response type, cannot call response_photon method')
        _check_ploter(ploter)

        ph_mean = np.mean(cls.phbin, axis=1)
        ph_idx = _find_range_index(ph_mean, ph_range)

        x = ph_mean[ph_idx].astype(float)

        if isinstance(cls, Auxiliary):
            y = cls.srp[ph_idx].astype(float)
        else:
            y = np.sum(cls.drm[ph_idx, :], axis=1).astype(float)

        if ploter == 'plotly':
            fig = go.Figure()
            resp = go.Scatter(
                x=x, y=y, mode='lines', showlegend=False, line=dict(color=Plot.light_colors[0])
            )
            fig.add_trace(resp)

            fig.update_xaxes(title_text='Photon energy (keV)', type='log')
            fig.update_yaxes(type='log')
            _apply_plotly_layout(fig)

        elif ploter == 'matplotlib':
            fig, ax = _create_mpl_axes()
            ax.plot(x, y, lw=0.8, color=Plot.dark_colors[0])
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('Photon energy (keV)')
            _apply_axes_ticks(ax)

        fig_data = {'resp': {'x': x, 'y': y}}

        return Figure(fig, fig_data, ploter)

    @staticmethod
    def response_channel(cls, ploter='plotly', ch_range=None):
        """Plot the channel-summed response vs. channel energy.

        Args:
            cls: ``Response`` (non-``Auxiliary``).
            ploter: Backend -- ``'plotly'`` or ``'matplotlib'``.
            ch_range: Optional ``(min, max)`` channel-energy window.

        Returns:
            A :class:`Figure` wrapping the plot.

        Raises:
            TypeError: If ``cls`` is not a ``Response`` or is ``Auxiliary``.
            ValueError: If ``ploter`` is not supported.
        """

        if not isinstance(cls, Response):
            raise TypeError('cls is not Response type, cannot call response_channel method')

        if isinstance(cls, Auxiliary):
            raise TypeError('cls is Auxiliary type, cannot call response_channel method')
        _check_ploter(ploter)

        ch_mean = np.mean(cls.chbin, axis=1)
        ch_idx = _find_range_index(ch_mean, ch_range)

        x = ch_mean[ch_idx].astype(float)
        y = np.sum(cls.drm[:, ch_idx], axis=0).astype(float)

        if ploter == 'plotly':
            fig = go.Figure()
            obs = go.Scatter(
                x=x, y=y, mode='lines', showlegend=False, line=dict(color=Plot.light_colors[0])
            )
            fig.add_trace(obs)

            fig.update_xaxes(title_text='Channel energy (keV)', type='log')
            fig.update_yaxes(type='log')
            _apply_plotly_layout(fig)

        elif ploter == 'matplotlib':
            fig, ax = _create_mpl_axes()
            ax.plot(x, y, lw=0.8, color=Plot.dark_colors[0])
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('Channel energy (keV)')
            _apply_axes_ticks(ax)

        fig_data = {'resp': {'x': x, 'y': y}}

        return Figure(fig, fig_data, ploter)

    @staticmethod
    def dataunit(cls, ploter='plotly', style='CE'):
        """Plot a single ``DataUnit``'s observed spectrum.

        Bins with ``SNR <= 1`` (``y <= y_e``) are shown as approximate
        2-sigma Gaussian upper limits at ``max(y, 0) + 2 * y_e`` for display;
        use ``DataUnit.net_ctsrate_upperlimit`` (with ``Pair.conv_rate_to_flux``)
        for formal flux upper limits.

        Args:
            cls: ``DataUnit`` to plot; must be complete.
            ploter: Backend -- ``'plotly'`` or ``'matplotlib'``.
            style: Display style -- ``'CC'`` counts/s/channel or ``'CE'``
                counts/s/keV.

        Returns:
            A :class:`Figure` wrapping the plot.

        Raises:
            TypeError: If ``cls`` is not a ``DataUnit``.
            ValueError: If ``ploter`` or ``style`` is not supported.
            AttributeError: If the ``DataUnit`` fails its completeness check.
        """

        if not isinstance(cls, DataUnit):
            raise TypeError('cls is not DataUnit type, cannot call dataunit method')
        _check_ploter(ploter)
        quantity, ylabel = _get_style_entry(style, _CTS_STYLES, ploter=ploter)

        if not cls.completeness:
            raise AttributeError('failed for completeness check')

        x = cls.rsp_chbin_mean.astype(float)
        x_le = cls.rsp_chbin_width.astype(float) / 2
        x_he = cls.rsp_chbin_width.astype(float) / 2

        parts = (('Source', 'src'), ('Background', 'bkg'), ('Net', 'net'))
        fig_data = {
            part: {
                'x': x,
                'y': getattr(cls, f'{part}_{quantity}').astype(float),
                'x_le': x_le,
                'x_he': x_he,
                'y_e': getattr(cls, f'{part}_{quantity}_error').astype(float),
            }
            for _, part in parts
        }
        y_range = _calc_log_yrange(
            [fig_data[part]['y'] for _, part in parts],
            [fig_data[part]['y_e'] for _, part in parts],
        )

        if ploter == 'plotly':
            fig = go.Figure()
            for i, (label, part) in enumerate(parts):
                _add_plotly_obs(
                    fig,
                    x,
                    x_le,
                    x_he,
                    fig_data[part]['y'],
                    fig_data[part]['y_e'],
                    Plot.light_colors[i],
                    label,
                    y_range=y_range,
                    showlegend=True,
                    legend_group=f'{label}_{i}',
                )

            fig.update_xaxes(title_text='Energy (keV)', type='log')
            fig.update_yaxes(
                title_text=ylabel,
                type='log',
                range=None if y_range is None else list(np.log10(y_range)),
            )
            _apply_plotly_layout(fig)

        elif ploter == 'matplotlib':
            fig, ax = _create_mpl_axes()
            for i, (label, part) in enumerate(parts):
                _draw_mpl_obs(
                    ax,
                    x,
                    x_le,
                    x_he,
                    fig_data[part]['y'],
                    fig_data[part]['y_e'],
                    Plot.dark_colors[i],
                    y_range=y_range,
                    label=label,
                )
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('Energy (keV)')
            ax.set_ylabel(ylabel)
            if y_range is not None:
                ax.set_ylim(y_range)
            _apply_axes_ticks(ax)
            apply_plt_legend(ax)

        return Figure(fig, fig_data, ploter)

    @staticmethod
    def data(cls, ploter='plotly', style='CE'):
        """Plot every ``DataUnit`` in a ``Data`` container on one figure.

        Bins with ``SNR <= 1`` (``y <= y_e``) are shown as approximate
        2-sigma Gaussian upper limits at ``max(y, 0) + 2 * y_e`` for display;
        use ``Data.net_ctsrate_upperlimit`` (with ``Pair.conv_rate_to_flux``)
        for formal flux upper limits.

        Args:
            cls: ``Data`` whose units are drawn together.
            ploter: Backend -- ``'plotly'`` or ``'matplotlib'``.
            style: Display style (see :meth:`dataunit`).

        Returns:
            A :class:`Figure` wrapping the plot.

        Raises:
            TypeError: If ``cls`` is not a ``Data``.
            ValueError: If ``ploter`` or ``style`` is not supported.
        """

        if not isinstance(cls, Data):
            raise TypeError('cls is not Data type, cannot call data method')
        _check_ploter(ploter)
        quantity, ylabel = _get_style_entry(style, _CTS_STYLES, ploter=ploter)

        x = cls.rsp_chbin_mean
        x_le = [chw / 2 for chw in cls.rsp_chbin_width]
        x_he = [chw / 2 for chw in cls.rsp_chbin_width]
        y = getattr(cls, f'net_{quantity}')
        y_e = getattr(cls, f'net_{quantity}_error')

        y_range = _calc_log_yrange(y, y_e)

        if ploter == 'plotly':
            fig = go.Figure()

        elif ploter == 'matplotlib':
            fig, ax = _create_mpl_axes()

        fig_data = {}
        palette = Plot.light_colors if ploter == 'plotly' else Plot.dark_colors

        for i, name in enumerate(cls.names):
            color = palette[i % len(palette)]

            if ploter == 'plotly':
                _add_plotly_obs(
                    fig,
                    x[i],
                    x_le[i],
                    x_he[i],
                    y[i],
                    y_e[i],
                    color,
                    f'{name}',
                    y_range=y_range,
                    showlegend=True,
                    legend_group=f'{name}_{i}',
                )

            elif ploter == 'matplotlib':
                _draw_mpl_obs(
                    ax,
                    x[i],
                    x_le[i],
                    x_he[i],
                    y[i],
                    y_e[i],
                    color,
                    y_range=y_range,
                    label=name,
                )

            fig_data[name] = {
                'obs': {'x': x[i], 'y': y[i], 'x_le': x_le[i], 'x_he': x_he[i], 'y_e': y_e[i]}
            }

        if ploter == 'plotly':
            fig.update_xaxes(title_text='Energy (keV)', type='log')
            fig.update_yaxes(
                title_text=ylabel,
                type='log',
                range=None if y_range is None else list(np.log10(y_range)),
            )
            _apply_plotly_layout(fig)

        elif ploter == 'matplotlib':
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('Energy (keV)')
            ax.set_ylabel(ylabel)
            if y_range is not None:
                ax.set_ylim(y_range)
            _apply_axes_ticks(ax)
            apply_plt_legend(ax)

        return Figure(fig, fig_data, ploter)

    @staticmethod
    def model(ploter='plotly', style='NE', post=False, yrange=None):
        """Create an empty :class:`ModelPlot` for accumulating model traces.

        Args:
            ploter: Backend -- ``'plotly'`` or ``'matplotlib'``.
            style: Spectrum style -- ``'NE'``/``'Fv'``/``'ENE'``/``'vFv'``/
                ``'EENE'`` for additive models, ``'NoU'`` for
                multiplicative/mathematical models.
            post: If ``True``, also draw the posterior credible band.
            yrange: Optional ``(ymin, ymax)`` tuple for the y-axis. If
                omitted, retain backend autoscaling unless the positive finite
                spectrum/credible-band values span more than six decades; then
                show six decades below the peak, with a factor-two headroom.

        Returns:
            A fresh :class:`ModelPlot` ready for ``add_model`` calls.

        Raises:
            ValueError: If ``ploter`` or ``style`` is not supported.
        """

        modelplot = ModelPlot(ploter=ploter, style=style, post=post, yrange=yrange)

        return modelplot

    @staticmethod
    def _build_fit_figure(
        names,
        x,
        x_le,
        x_he,
        y,
        y_e,
        mo_y,
        res_y,
        ylabel,
        ploter,
        step=True,
        mo_x=None,
        mo_x_le=None,
        mo_x_he=None,
        mo_curve_y=None,
    ):
        """Draw data, model and sigma residuals per data unit on a two-panel figure.

        Data points use ``light_colors`` with approximate 2-sigma Gaussian
        upper limits for ``SNR <= 1`` bins (``max(y, 0) + 2 * y_e``), while
        models use matching ``dark_colors`` (step histograms for folded count
        spectra, smooth curves on fine channels for deconvolved spectra, with
        ``NaN`` breaks across non-contiguous ``notc`` intervals).

        Args:
            names: Data-unit names, used as legend labels and ``fig_data`` keys.
            x: Per-unit channel-energy centres (keV).
            x_le: Per-unit lower half-widths of the channels (keV).
            x_he: Per-unit upper half-widths of the channels (keV).
            y: Per-unit observed spectra.
            y_e: Per-unit observed spectrum errors.
            mo_y: Per-unit model spectra on ``x`` (saved to ``fig_data``).
            res_y: Per-unit residuals in units of sigma.
            ylabel: Label of the top-panel y-axis.
            ploter: Backend -- ``'plotly'`` or ``'matplotlib'`` (already validated).
            step: Draw model as exact bin-edge step histogram when ``True``.
            mo_x: Optional finer energy centres for drawing smooth model curves.
            mo_x_le: Optional lower half-widths matching ``mo_x``.
            mo_x_he: Optional upper half-widths matching ``mo_x``.
            mo_curve_y: Optional model values matching ``mo_x``.

        Returns:
            A :class:`Figure` wrapping the plot.
        """

        curve_x = x if mo_x is None else mo_x
        curve_x_le = x_le if mo_x_le is None else mo_x_le
        curve_x_he = x_he if mo_x_he is None else mo_x_he
        curve_y = mo_y if mo_curve_y is None else mo_curve_y

        y_range = _calc_log_yrange(y, y_e, mo_list=curve_y)
        res_ylim = _calc_residual_ylim(res_y)

        if ploter == 'plotly':
            fig = make_subplots(
                rows=2,
                cols=1,
                row_heights=[0.75, 0.25],
                shared_xaxes=True,
                horizontal_spacing=0,
                vertical_spacing=0.02,
            )

        elif ploter == 'matplotlib':
            apply_plt_rcparams()
            fig = plt.figure(figsize=(3.5, 4.0))
            gs = fig.add_gridspec(4, 1, wspace=0, hspace=0)
            ax1 = fig.add_subplot(gs[0:3, 0])
            ax2 = fig.add_subplot(gs[3, 0], sharex=ax1)

        fig_data = {}

        for i, name in enumerate(names):
            light = Plot.light_colors[i % len(Plot.light_colors)]
            dark = Plot.dark_colors[i % len(Plot.dark_colors)]
            mx, my = _build_model_polyline(
                curve_x[i], curve_x_le[i], curve_x_he[i], curve_y[i], step=step
            )

            if ploter == 'plotly':
                legend_group = f'{name}_{i}'
                _add_plotly_obs(
                    fig,
                    x[i],
                    x_le[i],
                    x_he[i],
                    y[i],
                    y_e[i],
                    light,
                    name,
                    y_range=y_range,
                    showlegend=False,
                    legend_group=legend_group,
                    row=1,
                    col=1,
                )
                mo = go.Scatter(
                    x=mx,
                    y=my,
                    name=name,
                    legendgroup=legend_group,
                    showlegend=True,
                    mode='lines',
                    line=dict(width=2.2, color=dark),
                )
                rx = np.asarray(x[i], dtype=float)
                rle_safe = (
                    rx
                    - _clamp_log_x_edges(
                        rx, np.asarray(x_le[i], dtype=float), np.asarray(x_he[i], dtype=float)
                    )[0]
                )
                res = go.Scatter(
                    x=rx,
                    y=np.asarray(res_y[i], dtype=float),
                    name=name,
                    legendgroup=legend_group,
                    showlegend=False,
                    mode='markers',
                    error_x=dict(
                        type='data',
                        symmetric=False,
                        array=np.asarray(x_he[i], dtype=float),
                        arrayminus=rle_safe,
                        color=light,
                        thickness=1.3,
                        width=0,
                    ),
                    marker=dict(symbol='circle', size=4.5, color=dark),
                )

                fig.add_trace(mo, row=1, col=1)
                fig.add_trace(res, row=2, col=1)

            elif ploter == 'matplotlib':
                _draw_mpl_obs(
                    ax1,
                    x[i],
                    x_le[i],
                    x_he[i],
                    y[i],
                    y_e[i],
                    light,
                    y_range=y_range,
                    alpha=0.82,
                    zorder=2,
                )
                ax1.plot(mx, my, color=dark, lw=0.85, zorder=4, label=name)
                rx = np.asarray(x[i], dtype=float)
                rle_safe = (
                    rx
                    - _clamp_log_x_edges(
                        rx, np.asarray(x_le[i], dtype=float), np.asarray(x_he[i], dtype=float)
                    )[0]
                )
                ax2.errorbar(
                    rx,
                    res_y[i],
                    xerr=[rle_safe, x_he[i]],
                    fmt='o',
                    color=dark,
                    ecolor=light,
                    ms=1.45,
                    mew=0,
                    elinewidth=0.55,
                    alpha=0.85,
                    capsize=0,
                    zorder=3,
                )

            fig_data[name] = {
                'obs': {'x': x[i], 'y': y[i], 'x_le': x_le[i], 'x_he': x_he[i], 'y_e': y_e[i]},
                'mo': {'x': x[i], 'y': mo_y[i]},
                'res': {'x': x[i], 'y': res_y[i]},
            }

        if ploter == 'plotly':
            fig.add_hrect(
                y0=-1.0,
                y1=1.0,
                row=2,
                col=1,
                fillcolor='rgba(180, 180, 180, 0.22)',
                line_width=0,
                layer='below',
            )
            fig.add_hline(
                y=0.0,
                row=2,
                col=1,
                line=dict(color='rgba(90, 90, 90, 0.75)', width=1, dash='dash'),
            )
            fig.update_xaxes(title_text='', row=1, col=1, type='log')
            fig.update_xaxes(title_text='Energy (keV)', row=2, col=1, type='log')
            fig.update_yaxes(
                title_text=ylabel,
                row=1,
                col=1,
                type='log',
                range=None if y_range is None else list(np.log10(y_range)),
            )
            fig.update_yaxes(
                title_text='Residuals (&sigma;)',
                showgrid=False,
                range=list(res_ylim),
                row=2,
                col=1,
            )
            _apply_plotly_layout(fig, height=700)

        elif ploter == 'matplotlib':
            ax1.set_xscale('log')
            ax1.set_yscale('log')
            ax1.set_ylabel(ylabel)
            if y_range is not None:
                ax1.set_ylim(y_range)
            _apply_axes_ticks(ax1, labelbottom=False)
            apply_plt_legend(ax1)
            ax2.axhspan(-1.0, 1.0, color='0.86', alpha=0.40, lw=0, zorder=0)
            ax2.axhline(0, c='0.35', lw=0.6, ls='--', zorder=1)
            ax2.set_xlabel('Energy (keV)')
            ax2.set_ylabel(r'Residuals ($\sigma$)')
            ax2.set_ylim(res_ylim)
            if res_ylim[1] <= 3.6:
                ax2.set_yticks([-2, 0, 2])
            else:
                ax2.yaxis.set_major_locator(
                    mpl.ticker.MaxNLocator(nbins=4, symmetric=True, prune='upper')
                )
            _apply_axes_ticks(ax2)

        return Figure(fig, fig_data, ploter)

    @staticmethod
    def pair(cls, ploter='plotly', style='CE'):
        """Plot data and model together for a ``Pair``, with residual panel.

        The top panel shows observed and model spectra for every data unit;
        the bottom panel shows residuals in units of sigma. Bins with
        ``SNR <= 1`` are drawn as approximate 2-sigma Gaussian upper limits
        at ``max(y, 0) + 2 * y_e``; use ``Data.net_ctsrate_upperlimit`` with
        ``Pair.conv_rate_to_flux`` for formal flux upper limits.

        Args:
            cls: ``Pair`` whose data and model are drawn.
            ploter: Backend -- ``'plotly'`` or ``'matplotlib'``.
            style: Display style -- ``'CC'``, ``'CE'``, ``'NE'``, ``'Fv'``/
                ``'ENE'``, or ``'vFv'``/``'EENE'``.

        Returns:
            A :class:`Figure` wrapping the plot.

        Raises:
            TypeError: If ``cls`` is not a ``Pair``.
            ValueError: If ``ploter`` or ``style`` is not supported.
        """

        if not isinstance(cls, Pair):
            raise TypeError('cls is not Pair type, cannot call pair method')
        _check_ploter(ploter)
        quantity, ylabel = _get_style_entry(style, _FIT_STYLES, ploter=ploter)

        x = cls.data.rsp_chbin_mean
        x_le = [chw / 2 for chw in cls.data.rsp_chbin_width]
        x_he = [chw / 2 for chw in cls.data.rsp_chbin_width]

        step = style in _CTS_STYLES
        if step:
            y = getattr(cls.data, f'net_{quantity}')
            y_e = getattr(cls.data, f'net_{quantity}_error')
            mo_y = getattr(cls, f'conv_{quantity}')
        else:
            y = getattr(cls, f'deconv_{quantity}')
            y_e = getattr(cls, f'deconv_{quantity}_error')
            mo_y = getattr(cls, f'{quantity}_at_rsp')
        res_y = [(oi - mi) / si for oi, mi, si in zip(y, mo_y, y_e, strict=True)]

        return Plot._build_fit_figure(
            cls.data.names, x, x_le, x_he, y, y_e, mo_y, res_y, ylabel, ploter, step=step
        )

    @staticmethod
    def emcee_walker(cls):
        """Plot per-parameter emcee walker trajectories.

        Args:
            cls: ``BayesInfer`` or ``Posterior`` exposing
                ``mcmc_chain`` with shape ``(nstep, nwalkers, nparams)``.

        Returns:
            A :class:`Figure` wrapping the matplotlib walker plot.

        Raises:
            TypeError: If ``cls`` is not a ``BayesInfer`` or ``Posterior``.
            AttributeError: If ``mcmc_chain`` is missing.
            ValueError: If ``mcmc_chain`` is not 3D.
        """

        if not isinstance(cls, (BayesInfer, Posterior)):
            raise TypeError(
                'cls is not BayesInfer or Posterior type, cannot call emcee_walker method'
            )

        params_sample = getattr(cls, 'mcmc_chain', None)
        if params_sample is None:
            raise AttributeError(
                'mcmc_chain is missing; emcee_walker needs the unflattened chain '
                '(nstep, nwalkers, nparams). Re-run infer.emcee(...) after the library update.'
            )
        params_sample = np.asarray(params_sample)
        if params_sample.ndim != 3:
            raise ValueError(
                f'mcmc_chain must be 3D (nstep, nwalkers, nparams), got shape {params_sample.shape}'
            )

        nparams = params_sample.shape[2]
        apply_plt_rcparams()
        fig, axes = plt.subplots(nparams, figsize=(5.0, 1.1 * nparams), sharex='all')
        if nparams == 1:
            axes = [axes]
        for i in range(nparams):
            ax = axes[i]
            ax.plot(params_sample[:, :, i], 'k', alpha=0.3)
            ax.set_xlim(0, params_sample.shape[0])
            ax.set_ylabel(cls.free_plabels[i])
            ax.yaxis.set_label_coords(-0.1, 0.5)
            _apply_axes_ticks(ax)
        axes[-1].set_xlabel('step number')

        fig_data = None

        return Figure(fig, fig_data, 'matplotlib')

    @staticmethod
    def _resolve_at_par_theta(cls, at_par):
        """Return the parameter point named by ``at_par`` from an analyzer.

        Args:
            cls: ``Posterior`` or ``Bootstrap``.
            at_par: ``'best'``, ``'best-ci'``, ``'median'``, ``'mean'``,
                ``'truth'``, or ``None`` for ``'truth'`` on ``Bootstrap``
                and ``'best'`` otherwise.

        Returns:
            The parameter values at that point.

        Raises:
            ValueError: If ``at_par`` is not supported, or if
                ``at_par='truth'`` but some parameters lack a truth value.
        """

        if at_par is None:
            at_par = 'truth' if isinstance(cls, Bootstrap) else 'best'

        if at_par not in _AT_PAR:
            raise ValueError(f'unsupported at_par argument: {at_par}')

        theta = getattr(cls, _AT_PAR[at_par])
        if at_par == 'truth' and None in theta:
            raise ValueError('no truth value for some parameters')

        return theta

    @staticmethod
    def infer(cls, ploter='plotly', style='CE', rebin=True, at_par=None):
        """Plot data vs. inferred model (with residuals) from an ``Infer``.

        Bins with ``SNR <= 1`` (``y <= y_e``) are drawn as approximate
        2-sigma Gaussian upper limits at ``max(y, 0) + 2 * y_e``; use
        ``Data.net_ctsrate_upperlimit`` (with ``Pair.conv_rate_to_flux``)
        for formal flux upper limits. Folded count styles (``'CC'``, ``'CE'``)
        draw step-histogram models on the plotted bins; deconvolved styles
        (``'NE'``, ``'Fv'``/``'ENE'``, ``'vFv'``/``'EENE'``) draw smooth
        curves on the un-rebinned (fit-grouped) channels when finer.

        Args:
            cls: ``Infer`` or one of its subclasses (``Posterior``,
                ``Bootstrap``) to visualize.
            ploter: Backend -- ``'plotly'`` or ``'matplotlib'``.
            style: Display style (see :meth:`pair`).
            rebin: Draw with re-binned channels when ``True``.
            at_par: Which parameter point to evaluate the model at --
                ``'best'``, ``'best-ci'``, ``'median'``, ``'mean'``, or
                ``'truth'``. Defaults to ``'best'`` for ``Posterior`` and
                ``'truth'`` for ``Bootstrap``.

        Returns:
            A :class:`Figure` wrapping the plot.

        Raises:
            TypeError: If ``cls`` is not an ``Infer``.
            ValueError: If ``ploter``, ``style`` or ``at_par`` is not
                supported, or if ``at_par='truth'`` but some parameters lack
                a truth value.
        """

        if not isinstance(cls, Infer):
            raise TypeError('cls is not Infer type, cannot call infer method')
        _check_ploter(ploter)
        quantity, ylabel = _get_style_entry(style, _FIT_STYLES, ploter=ploter)

        replay_ctx = nullcontext()
        if isinstance(cls, (Posterior, Bootstrap)):
            replay_ctx = cls._replay_state(Plot._resolve_at_par_theta(cls, at_par))

        re_prefix = 're_' if rebin else ''
        step = style in _CTS_STYLES
        with replay_ctx:
            x = getattr(cls, f'data_{re_prefix}chbin_mean')
            x_le = [chw / 2 for chw in getattr(cls, f'data_{re_prefix}chbin_width')]
            x_he = [chw / 2 for chw in getattr(cls, f'data_{re_prefix}chbin_width')]
            y = getattr(cls, f'data_{re_prefix}{quantity}')
            y_e = getattr(cls, f'data_{re_prefix}{quantity}_error')
            mo_y = getattr(cls, f'model_{re_prefix}{quantity}')
            res_y = getattr(cls, f'{re_prefix}residual')
            mo_x = mo_x_le = mo_x_he = mo_curve_y = None
            if rebin and not step:
                fine_x = cls.data_chbin_mean
                if any(len(fx) > len(rx) for fx, rx in zip(fine_x, x, strict=True)):
                    fine_half = [chw / 2 for chw in cls.data_chbin_width]
                    fine_y = getattr(cls, f'model_{quantity}')
                    mo_x, mo_x_le, mo_x_he, mo_curve_y = [], [], [], []
                    for i in range(len(x)):
                        if len(fine_x[i]) > len(x[i]):
                            mo_x.append(fine_x[i])
                            mo_x_le.append(fine_half[i])
                            mo_x_he.append(fine_half[i])
                            mo_curve_y.append(fine_y[i])
                        else:
                            mo_x.append(x[i])
                            mo_x_le.append(x_le[i])
                            mo_x_he.append(x_he[i])
                            mo_curve_y.append(mo_y[i])

        return Plot._build_fit_figure(
            cls.data_names,
            x,
            x_le,
            x_he,
            y,
            y_e,
            mo_y,
            res_y,
            ylabel,
            ploter,
            step=step,
            mo_x=mo_x,
            mo_x_le=mo_x_le,
            mo_x_he=mo_x_he,
            mo_curve_y=mo_curve_y,
        )

    @staticmethod
    def _overlay_mpl(axes, median, error, truth, y_mark, lw, size, zorder=None):
        """Overlay median +/- error and the reference point on matplotlib corner axes.

        Args:
            axes: Square ``(ndim, ndim)`` array of axes; only the diagonal and
                lower triangle are used.
            median: Posterior medians, one per parameter.
            error: ``(low, high)`` errors about ``median``, one per parameter.
            truth: Reference point drawn as lines and a marker.
            y_mark: Height of the median marker on the diagonal panels.
            lw: Width of the error bars and reference lines.
            size: Area of the reference-point marker (points^2).
            zorder: If given, z-order of the reference marker and the ticks,
                to keep both above the filled contours.
        """

        ndim = len(median)
        title_fmt = '$%.2f_{-%.2f}^{+%.2f}~(%.2f)$'
        accent = Plot.dark_colors[1]
        marker_size = float(np.sqrt(size))
        # pass zorder only when given: zorder=None would demote the marker below the default
        lift = {} if zorder is None else {'zorder': zorder}

        for i in range(ndim):
            ax = axes[i, i]
            ax.set_title(title_fmt % (median[i], error[i][0], error[i][1], truth[i]))
            ax.errorbar(
                median[i],
                y_mark,
                xerr=[[error[i][0]], [error[i][1]]],
                fmt='o',
                color=accent,
                ms=marker_size,
                mew=0,
                ecolor=accent,
                elinewidth=lw,
            )

        for yi in range(ndim):
            for xi in range(yi):
                ax = axes[yi, xi]
                ax.axvline(truth[xi], color=accent, lw=lw, ls='-')
                ax.axhline(truth[yi], color=accent, lw=lw, ls='-')
                ax.scatter(
                    truth[xi], truth[yi], marker='s', color=accent, s=size, linewidths=0, **lift
                )

        if lift:
            for ax in axes[np.tril_indices(ndim)]:
                ax.tick_params(axis='both', which='both', **lift)

    @staticmethod
    def post_corner(cls, ploter='plotly', at_par=None, levels=None):
        """Corner plot of a ``Posterior`` or ``Bootstrap`` sample.

        Args:
            cls: ``Posterior`` or ``Bootstrap`` whose parameter samples are
                visualized.
            ploter: Backend -- ``'plotly'``, ``'getdist'``, or ``'cornerpy'``.
            at_par: Reference point overlaid on the plot -- ``'best'``,
                ``'best-ci'``, ``'median'``, ``'mean'``, or ``'truth'``.
                Defaults to ``'best'`` for ``Posterior`` and ``'truth'``
                for ``Bootstrap``.
            levels: Probability masses enclosed by the 2D contours, each in
                ``(0, 1)``, applied to every backend. Defaults to
                ``SIGMA_LEVELS`` (the 2D 1- and 2-sigma masses) for
                ``'plotly'`` and ``'cornerpy'``, and to 0.6827 and 0.9545 for
                ``'getdist'``.

        Returns:
            A :class:`Figure` wrapping the plot.

        Raises:
            TypeError: If ``cls`` is not a ``Posterior`` or ``Bootstrap``.
            ValueError: If ``at_par`` is not recognized, if
                ``at_par='truth'`` but some parameters lack a truth value,
                if ``ploter`` is not one of the supported backends, or if
                ``levels`` holds a mass outside ``(0, 1)``.
        """

        if not isinstance(cls, (Posterior, Bootstrap)):
            raise TypeError(
                'cls is not Posterior or Bootstrap type, cannot call post_corner method'
            )
        _check_ploter(ploter, ('plotly', 'getdist', 'cornerpy'))
        if levels is not None:
            levels = _parse_levels(levels)

        data = cls.param_sample
        weights = np.ones(data.shape[0], dtype=float) / data.shape[0]

        # corner/getdist require nsample > ndim and non-zero span; return a placeholder instead of crashing
        nsample, ndim = data.shape
        if nsample <= ndim or np.any(np.ptp(data, axis=0) == 0):
            warnings.warn(
                f'Posterior too degenerate to corner-plot ({nsample} samples for '
                f'{ndim} parameters); the run likely did not converge. Returning a '
                f'placeholder figure.',
                stacklevel=2,
            )
            fig = plt.figure(figsize=(3.5, 3.5))
            fig.text(0.5, 0.5, 'degenerate posterior\nno corner plot', ha='center', va='center')
            # tag as matplotlib so Figure.save uses savefig on this plain placeholder figure
            return Figure(fig, None, 'matplotlib')

        plabels = cls.free_indexed_plabels
        truth = Plot._resolve_at_par_theta(cls, at_par)

        median = cls.par_median
        error = cls.par_error(median)

        if ploter == 'plotly':
            accent = Plot.dark_colors[1]
            fig = corner_plotly(
                data,
                bins=30,
                weights=weights,
                color=Plot.dark_colors[0],
                smooth1d=2,
                smooth=2,
                labels=plabels,
                levels=levels,
            )

            for i in range(cls.free_nparams):
                fig.add_trace(
                    go.Scatter(
                        x=[median[i]],
                        y=[0.01],
                        mode='markers',
                        name=plabels[i],
                        showlegend=False,
                        error_x=dict(
                            type='data',
                            symmetric=False,
                            array=[error[i][1]],
                            arrayminus=[error[i][0]],
                            color=accent,
                            thickness=1,
                            width=0,
                        ),
                        marker=dict(symbol='circle', size=5, color=accent),
                    ),
                    row=i + 1,
                    col=i + 1,
                )

            for yi in range(cls.free_nparams):
                for xi in range(yi):
                    fig.add_vline(
                        truth[xi], line_width=1, line_color=accent, row=yi + 1, col=xi + 1
                    )
                    fig.add_hline(
                        truth[yi], line_width=1, line_color=accent, row=yi + 1, col=xi + 1
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=[truth[xi]],
                            y=[truth[yi]],
                            mode='markers',
                            name=f'{plabels[xi]}&{plabels[yi]}',
                            showlegend=False,
                            marker=dict(symbol='square', size=5, color=accent),
                        ),
                        row=yi + 1,
                        col=xi + 1,
                    )

        elif ploter == 'getdist':
            from getdist import MCSamples, plots

            fig = plots.get_subplot_plotter()
            fig.settings.num_plot_contours = 2 if levels is None else len(levels)
            fig.settings.num_shades = 30
            fig.settings.title_limit_fontsize = 10

            sampler_type = getattr(cls, 'sampler_type', 'mcmc')
            mcsample = MCSamples(samples=data, names=plabels, sampler=sampler_type)
            contours = [0.6827, 0.9545, 0.9973] if levels is None else levels.tolist()
            mcsample.updateSettings({'contours': contours})

            fig.triangle_plot(
                mcsample,
                plabels,
                shaded=True,
                contour_colors=[Plot.dark_colors[0]],
                line_args=[{'color': Plot.dark_colors[0]}],
            )
            Plot._overlay_mpl(
                fig.subplots, median, error, truth, y_mark=0.05, lw=0.7, size=10, zorder=10
            )

        elif ploter == 'cornerpy':
            import corner

            apply_plt_rcparams()
            with mpl.rc_context(_CORNERPY_RCPARAMS):
                fig = corner.corner(
                    data,
                    bins=30,
                    color=Plot.dark_colors[0],
                    weights=weights,
                    labels=plabels,
                    show_titles=True,
                    use_math_text=True,
                    smooth1d=2,
                    smooth=2,
                    levels=SIGMA_LEVELS if levels is None else levels,
                    plot_datapoints=True,
                    plot_density=True,
                    plot_contours=True,
                    fill_contours=False,
                    no_fill_contours=False,
                )

                axes = np.array(fig.axes).reshape((cls.free_nparams, cls.free_nparams))
                Plot._overlay_mpl(axes, median, error, truth, y_mark=0.005, lw=0.85, size=14)

        fig_data = None

        return Figure(fig, fig_data, ploter)


class ModelPlot:
    """Accumulating figure that overlays multiple ``Model`` spectra.

    Build one via :meth:`Plot.model`, then call :meth:`add_model` for each
    model to compare, and finish with :meth:`get_fig`. The y-axis label
    and which model spectra are valid depend on ``style``.

    Attributes:
        ploter: Active backend (``'plotly'`` or ``'matplotlib'``).
        style: Spectrum style (see :meth:`Plot.model`).
        post: Whether posterior credible bands are drawn alongside lines.
        yrange: Optional y-axis range.
        fig: Underlying figure object from the chosen backend.
        fig_data: Raw plotted arrays keyed by model expression.
        model_index: Running count of models added; used for color cycling.
    """

    dark_colors = _DARK_COLORS
    light_colors = _LIGHT_COLORS

    def __init__(self, ploter='plotly', style='NE', post=False, yrange=None):
        """Initialize the figure for the requested backend and style.

        Args:
            ploter: ``'plotly'`` or ``'matplotlib'``.
            style: Spectrum style -- ``'NE'``/``'Fv'``/``'ENE'``/``'vFv'``/
                ``'EENE'`` for additive models, ``'NoU'`` for
                multiplicative/mathematical models.
            post: If ``True``, draw posterior credible bands.
            yrange: Optional ``(ymin, ymax)`` tuple. If omitted, retain backend
                autoscaling unless the positive finite spectrum/credible-band
                values span more than six decades; then show six decades below
                the peak, with a factor-two headroom.

        Raises:
            ValueError: If ``ploter`` or ``style`` is not supported, or
                ``yrange`` is not a finite ``(ymin, ymax)`` with ``0 < ymin < ymax``
                (the y-axis is logarithmic).
        """

        _check_ploter(ploter)
        _, ylabel = _get_style_entry(style, _MODEL_STYLES, ploter=ploter)
        if yrange is not None:
            ymin, ymax = (float(value) for value in yrange)
            if not (np.isfinite(ymax) and 0 < ymin < ymax):
                raise ValueError(
                    f'yrange should satisfy 0 < ymin < ymax on the log axis, got {yrange}'
                )

        self.ploter = ploter
        self.style = style
        self.post = post
        self.yrange = yrange
        self.ymax = None
        self.ymin = None

        if self.ploter == 'plotly':
            self.fig = go.Figure()

            self.fig.update_xaxes(title_text='Energy (keV)', type='log')
            self.fig.update_yaxes(title_text=ylabel, type='log')
            if yrange is not None:
                self.fig.update_yaxes(range=[np.log10(yrange[0]), np.log10(yrange[1])])
            _apply_plotly_layout(self.fig)

        elif self.ploter == 'matplotlib':
            self.fig, self.ax = _create_mpl_axes()
            self.ax.set_xscale('log')
            self.ax.set_yscale('log')
            self.ax.set_xlabel('Energy (keV)')
            self.ax.set_ylabel(ylabel)
            if yrange is not None:
                self.ax.set_ylim(yrange)
            _apply_axes_ticks(self.ax)

        self.fig_data = {}

        self.model_index = -1

    @staticmethod
    def get_rgb(color, opacity=1.0):
        """Convert a matplotlib color plus opacity into a Plotly ``rgba`` string."""

        return _color_to_rgba(color, opacity)

    def add_model(self, model, E, T=None, post=None, at_par=None):
        """Draw ``model`` at energies ``E`` onto the accumulating figure.

        The required model spectrum method is selected from ``style`` and
        ``at_par``. When ``post`` is ``True`` the one-sigma credible band
        is added alongside the point estimate.

        Args:
            model: ``Model`` instance compatible with the current ``style``.
            E: Energy grid (keV) at which to evaluate the model.
            T: Optional time argument forwarded to time-dependent models.
            post: Overrides the instance-level ``post`` flag for this call.
            at_par: Which parameter point to evaluate at when ``post`` is
                ``True`` -- ``'best'``, ``'best-ci'``, ``'median'``,
                ``'mean'``, or ``'truth'``. Defaults to ``'median'``; ignored
                when ``post`` is ``False``.

        Raises:
            TypeError: If ``model`` is not a ``Model``.
            AttributeError: If the model type is incompatible with ``style``.
            ValueError: If ``at_par`` is not supported, or if
                ``at_par='truth'`` but some parameters lack a truth value.
        """

        if not isinstance(model, Model):
            raise TypeError('model is not Model type, cannot call add_model method')

        if post is None:
            post = self.post

        if post and at_par is None:
            at_par = 'median'

        model_types = ('mul', 'math') if self.style == 'NoU' else ('add',)
        if model.type not in model_types:
            raise AttributeError(f'{self.style} is invalid for {model.type} type model')

        if post and at_par not in _AT_PAR:
            raise ValueError(f'unsupported at_par argument: {at_par}')

        quantity = _STYLE[self.style][0]
        args = (E, T)

        x = np.array(E).astype(float)
        if post:
            point = at_par.replace('-', '_')
            y = getattr(model, f'{point}_{quantity}')(*args).astype(float)
            y_ci = getattr(model, f'{quantity}_sample')(*args)['Isigma'].astype(float)
        else:
            y = getattr(model, quantity)(*args).astype(float)

        self.model_index += 1
        palette = ModelPlot.light_colors if self.ploter == 'plotly' else ModelPlot.dark_colors
        color = palette[self.model_index % len(palette)]

        if self.ploter == 'plotly':
            legend_group = f'{model.expr}_{self.model_index}'
            mo = go.Scatter(
                x=x,
                y=y,
                mode='lines',
                name=model.expr,
                legendgroup=legend_group,
                showlegend=True,
                line=dict(width=2, color=color),
            )
            self.fig.add_trace(mo)

            if post:
                low = go.Scatter(
                    x=x,
                    y=y_ci[0],
                    mode='lines',
                    name=f'{model.expr} lower',
                    legendgroup=legend_group,
                    fill=None,
                    line_color='rgba(0,0,0,0)',
                    showlegend=False,
                )
                self.fig.add_trace(low)

                upp = go.Scatter(
                    x=x,
                    y=y_ci[1],
                    mode='lines',
                    name=f'{model.expr} CI',
                    legendgroup=legend_group,
                    fill='tonexty',
                    line_color='rgba(0,0,0,0)',
                    fillcolor=_color_to_rgba(color, 0.5),
                    showlegend=False,
                )
                self.fig.add_trace(upp)

        elif self.ploter == 'matplotlib':
            self.ax.plot(x, y, lw=0.8, color=color, label=model.expr)
            if post:
                self.ax.fill_between(
                    x,
                    y_ci[0],
                    y_ci[1],
                    fc=color,
                    ec='none',
                    alpha=0.5,
                )
            apply_plt_legend(self.ax)

        if post:
            self.fig_data[model.expr] = {'x': x, 'y': y, 'y_ci': y_ci}
        else:
            self.fig_data[model.expr] = {'x': x, 'y': y}

        if self.yrange is None:
            y_arrays = (y, y_ci[0], y_ci[1]) if post else (y,)
            for y_values in y_arrays:
                y_positive = y_values[np.isfinite(y_values) & (y_values > 0)]
                if y_positive.size:
                    ymax = float(np.max(y_positive))
                    self.ymax = ymax if self.ymax is None else max(self.ymax, ymax)
                    ymin = float(np.min(y_positive))
                    self.ymin = ymin if self.ymin is None else min(self.ymin, ymin)

            if self.ymax is not None and self.ymax * 1e-6 > self.ymin:
                yaxis_min = max(self.ymax * 1e-6, np.nextafter(0.0, 1.0))
                yaxis_max = (
                    self.ymax * 2 if self.ymax <= np.finfo(float).max / 2 else np.finfo(float).max
                )
                if self.ploter == 'plotly':
                    self.fig.update_yaxes(
                        range=[np.log10(yaxis_min), np.log10(yaxis_max)], autorange=False
                    )
                elif self.ploter == 'matplotlib':
                    self.ax.set_ylim(yaxis_min, yaxis_max)

    def get_fig(self):
        """Wrap the accumulated plot in a :class:`Figure` for display or saving."""

        return Figure(self.fig, self.fig_data, self.ploter)


class Figure:
    """Backend-agnostic figure wrapper with notebook auto-display and saving.

    Shows plotly figures immediately when running in an IPython kernel and
    supports saving to HTML, PDF, or JSON depending on the backend.

    Attributes:
        fig: Underlying figure object.
        fig_data: Raw plotted arrays, saved alongside the figure as JSON.
        plotter: Backend tag -- ``'plotly'``, ``'matplotlib'``,
            ``'cornerpy'``, or ``'getdist'``.
    """

    def __init__(self, fig, fig_data, plotter):
        """Store the figure and auto-display it when running in a notebook.

        Args:
            fig: Backend-specific figure object.
            fig_data: Raw plotted arrays, or ``None`` if not exported.
            plotter: Backend tag.
        """

        self.fig = fig
        self.fig_data = fig_data
        self.plotter = plotter

        if self.is_notebook() and self.plotter == 'plotly':
            self.fig.show()

    @staticmethod
    def is_notebook():
        """Return ``True`` when running inside an IPython kernel."""

        return 'ipykernel' in sys.modules

    def save(self, fname):
        """Persist the figure (plus raw data) to disk using ``fname`` as stem.

        The extension is picked per backend: ``.html`` for plotly, ``.pdf``
        for matplotlib and cornerpy, and a getdist-native export otherwise.
        Raw ``fig_data`` is additionally dumped as ``<fname>.json``.

        Args:
            fname: Target file path without extension.

        Raises:
            ValueError: If ``plotter`` is not recognized.
        """

        os.makedirs(os.path.dirname(fname) or '.', exist_ok=True)

        if self.fig_data is not None:
            json_dump(self.fig_data, f'{fname}.json')

        if self.plotter == 'plotly':
            self.fig.write_html(f'{fname}.html', include_plotlyjs='cdn')
        elif self.plotter == 'matplotlib' or self.plotter == 'cornerpy':
            self.fig.savefig(f'{fname}.pdf', bbox_inches='tight', pad_inches=0.1)
            plt.close(self.fig)
        elif self.plotter == 'getdist':
            self.fig.export(f'{fname}.pdf')
        else:
            raise ValueError(f'unsupported plotter: {self.plotter}')
