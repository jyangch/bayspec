"""High-level plotting helpers for spectra, responses, fits, and posteriors.

``Plot`` dispatches per-object figures (spectrum, response, dataunit, fit
comparison, corner), ``ModelPlot`` composes multi-model comparisons, and
``Figure`` wraps the returned figure with notebook display plus
filename-aware saving (HTML/PDF/JSON).

Every renderer accepts ``ploter='plotly'`` or ``ploter='matplotlib'`` and
returns a :class:`Figure`.
"""

from contextlib import nullcontext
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

_PLT_COLORS = (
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

_PLOTLY_COLORS = (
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
    'text.color': '0.20',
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
    'axes.labelcolor': '0.30',
    'axes.labelsize': 7,
    'axes.labelweight': 'normal',
    'axes.labelpad': 4,
    'axes.titlesize': 7,
    'axes.titleweight': 'normal',
    'axes.titlelocation': 'center',
    'axes.titlepad': 4,
    'axes.unicode_minus': True,
    'axes.formatter.use_mathtext': True,
    'axes.prop_cycle': mpl.cycler(color=_PLT_COLORS[:8]),
    'xtick.color': '0.15',
    'ytick.color': '0.15',
    'xtick.labelcolor': '0.30',
    'ytick.labelcolor': '0.30',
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
    'legend.labelcolor': '0.30',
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
    'CC': ('ctsrate', 'Counts/s/channel'),
    'CE': ('ctsspec', 'Counts/s/keV'),
    'NE': ('phtspec', 'Photons/cm2/s/keV'),
    'Fv': ('flxspec', 'erg/cm2/s/keV'),
    'ENE': ('flxspec', 'erg/cm2/s/keV'),
    'vFv': ('ergspec', 'erg/cm2/s'),
    'EENE': ('ergspec', 'erg/cm2/s'),
    'NoU': ('nouspec', 'Dimensionless'),
}
_CTS_STYLES = ('CC', 'CE')
_ADD_STYLES = ('NE', 'Fv', 'ENE', 'vFv', 'EENE')
_FIT_STYLES = (*_CTS_STYLES, *_ADD_STYLES)
_MODEL_STYLES = (*_ADD_STYLES, 'NoU')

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


def _get_style_entry(style, supported):
    """Return ``(quantity, ylabel)`` for ``style``, which must be in ``supported``."""

    if style not in supported:
        raise ValueError(f'unsupported style argument: {style}')

    return _STYLE[style]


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
        colorway=list(_PLOTLY_COLORS),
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

    plt_colors = _PLT_COLORS
    plotly_colors = _PLOTLY_COLORS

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
            color = Plot.plotly_colors[0]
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
                color=Plot.plt_colors[0],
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
                x=x, y=y, mode='lines', showlegend=False, line=dict(color=Plot.plotly_colors[0])
            )
            fig.add_trace(resp)

            fig.update_xaxes(title_text='Photon energy (keV)', type='log')
            fig.update_yaxes(type='log')
            _apply_plotly_layout(fig)

        elif ploter == 'matplotlib':
            fig, ax = _create_mpl_axes()
            ax.plot(x, y, lw=0.8, color=Plot.plt_colors[0])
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
                x=x, y=y, mode='lines', showlegend=False, line=dict(color=Plot.plotly_colors[0])
            )
            fig.add_trace(obs)

            fig.update_xaxes(title_text='Channel energy (keV)', type='log')
            fig.update_yaxes(type='log')
            _apply_plotly_layout(fig)

        elif ploter == 'matplotlib':
            fig, ax = _create_mpl_axes()
            ax.plot(x, y, lw=0.8, color=Plot.plt_colors[0])
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('Channel energy (keV)')
            _apply_axes_ticks(ax)

        fig_data = {'resp': {'x': x, 'y': y}}

        return Figure(fig, fig_data, ploter)

    @staticmethod
    def dataunit(cls, ploter='plotly', style='CE'):
        """Plot a single ``DataUnit``'s observed spectrum.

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
        quantity, ylabel = _get_style_entry(style, _CTS_STYLES)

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

        if ploter == 'plotly':
            fig = go.Figure()
            for i, (label, part) in enumerate(parts):
                color = Plot.plotly_colors[i]
                trace = go.Scatter(
                    x=x,
                    y=fig_data[part]['y'],
                    mode='markers',
                    name=label,
                    showlegend=True,
                    error_x=dict(
                        type='data',
                        symmetric=False,
                        array=x_he,
                        arrayminus=x_le,
                        color=color,
                        thickness=1.5,
                        width=0,
                    ),
                    error_y=dict(
                        type='data',
                        array=fig_data[part]['y_e'],
                        color=color,
                        thickness=1.5,
                        width=0,
                    ),
                    marker=dict(symbol='circle', size=3, color=color),
                )
                fig.add_trace(trace)

            fig.update_xaxes(title_text='Energy (keV)', type='log')
            fig.update_yaxes(title_text=ylabel, type='log')
            _apply_plotly_layout(fig)

        elif ploter == 'matplotlib':
            fig, ax = _create_mpl_axes()
            for i, (label, part) in enumerate(parts):
                ax.errorbar(
                    x,
                    fig_data[part]['y'],
                    xerr=[x_le, x_he],
                    yerr=fig_data[part]['y_e'],
                    fmt='none',
                    ecolor=Plot.plt_colors[i],
                    elinewidth=0.6,
                    capsize=0,
                    label=label,
                )
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('Energy (keV)')
            ax.set_ylabel(ylabel)
            _apply_axes_ticks(ax)
            apply_plt_legend(ax)

        return Figure(fig, fig_data, ploter)

    @staticmethod
    def data(cls, ploter='plotly', style='CE'):
        """Plot every ``DataUnit`` in a ``Data`` container on one figure.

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
        quantity, ylabel = _get_style_entry(style, _CTS_STYLES)

        x = cls.rsp_chbin_mean
        x_le = [chw / 2 for chw in cls.rsp_chbin_width]
        x_he = [chw / 2 for chw in cls.rsp_chbin_width]
        y = getattr(cls, f'net_{quantity}')
        y_e = getattr(cls, f'net_{quantity}_error')

        if ploter == 'plotly':
            fig = go.Figure()

        elif ploter == 'matplotlib':
            fig, ax = _create_mpl_axes()

        fig_data = {}
        palette = Plot.plotly_colors if ploter == 'plotly' else Plot.plt_colors

        for i, name in enumerate(cls.names):
            color = palette[i % len(palette)]

            if ploter == 'plotly':
                obs = go.Scatter(
                    x=x[i].astype(float),
                    y=y[i].astype(float),
                    mode='markers',
                    name=f'{name}',
                    showlegend=True,
                    error_x=dict(
                        type='data',
                        symmetric=False,
                        array=x_he[i].astype(float),
                        arrayminus=x_le[i].astype(float),
                        color=color,
                        thickness=1.5,
                        width=0,
                    ),
                    error_y=dict(
                        type='data',
                        array=y_e[i].astype(float),
                        color=color,
                        thickness=1.5,
                        width=0,
                    ),
                    marker=dict(symbol='circle', size=3, color=color),
                )
                fig.add_trace(obs)

            elif ploter == 'matplotlib':
                ax.errorbar(
                    x[i],
                    y[i],
                    xerr=[x_le[i], x_he[i]],
                    yerr=y_e[i],
                    fmt='none',
                    ecolor=color,
                    elinewidth=0.6,
                    capsize=0,
                    capthick=0,
                    label=name,
                )

            fig_data[name] = {
                'obs': {'x': x[i], 'y': y[i], 'x_le': x_le[i], 'x_he': x_he[i], 'y_e': y_e[i]}
            }

        if ploter == 'plotly':
            fig.update_xaxes(title_text='Energy (keV)', type='log')
            fig.update_yaxes(title_text=ylabel, type='log')
            _apply_plotly_layout(fig)

        elif ploter == 'matplotlib':
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('Energy (keV)')
            ax.set_ylabel(ylabel)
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
    def _build_fit_figure(names, x, x_le, x_he, y, y_e, mo_y, res_y, ylabel, ploter):
        """Draw data, model and sigma residuals per data unit on a two-panel figure.

        The top panel spans the finite positive observed values, or the model
        values when no observed value is positive (e.g. background-dominated
        net spectra); with neither, the backend chooses the range.

        Args:
            names: Data-unit names, used as legend labels and ``fig_data`` keys.
            x: Per-unit channel-energy centres (keV).
            x_le: Per-unit lower half-widths of the channels (keV).
            x_he: Per-unit upper half-widths of the channels (keV).
            y: Per-unit observed spectra.
            y_e: Per-unit observed spectrum errors.
            mo_y: Per-unit model spectra on the same channels.
            res_y: Per-unit residuals in units of sigma.
            ylabel: Label of the top-panel y-axis.
            ploter: Backend -- ``'plotly'`` or ``'matplotlib'`` (already validated).

        Returns:
            A :class:`Figure` wrapping the plot.
        """

        y_range = None
        for spectra in (y, mo_y):
            y_flat = np.array(list(chain.from_iterable(spectra)), dtype=float)
            y_positive = y_flat[np.isfinite(y_flat) & (y_flat > 0)]
            if y_positive.size:
                y_range = (0.5 * np.min(y_positive), 2 * np.max(y_positive))
                break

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
        palette = Plot.plotly_colors if ploter == 'plotly' else Plot.plt_colors

        for i, name in enumerate(names):
            color = palette[i % len(palette)]

            if ploter == 'plotly':
                obs = go.Scatter(
                    x=x[i].astype(float),
                    y=y[i].astype(float),
                    mode='markers',
                    name=name,
                    showlegend=False,
                    error_x=dict(
                        type='data',
                        symmetric=False,
                        array=x_he[i].astype(float),
                        arrayminus=x_le[i].astype(float),
                        color=color,
                        thickness=1.5,
                        width=0,
                    ),
                    error_y=dict(
                        type='data', array=y_e[i].astype(float), color=color, thickness=1.5, width=0
                    ),
                    marker=dict(symbol='cross-thin', size=0, color=color),
                )
                mo = go.Scatter(
                    x=x[i].astype(float),
                    y=mo_y[i].astype(float),
                    name=name,
                    showlegend=True,
                    mode='lines',
                    line=dict(width=2, color=color),
                )
                res = go.Scatter(
                    x=x[i].astype(float),
                    y=res_y[i].astype(float),
                    name=name,
                    showlegend=False,
                    mode='markers',
                    marker=dict(
                        symbol='cross-thin', size=10, color=color, line=dict(width=1.5, color=color)
                    ),
                )

                fig.add_trace(obs, row=1, col=1)
                fig.add_trace(mo, row=1, col=1)
                fig.add_trace(res, row=2, col=1)

            elif ploter == 'matplotlib':
                ax1.errorbar(
                    x[i],
                    y[i],
                    xerr=[x_le[i], x_he[i]],
                    yerr=y_e[i],
                    fmt='none',
                    ecolor=color,
                    elinewidth=0.6,
                    capsize=0,
                    capthick=0,
                    label=name,
                )
                ax1.plot(x[i], mo_y[i], color=color, lw=0.75)
                ax2.scatter(x[i], res_y[i], marker='+', color=color, s=12, linewidths=0.6)

            fig_data[name] = {
                'obs': {'x': x[i], 'y': y[i], 'x_le': x_le[i], 'x_he': x_he[i], 'y_e': y_e[i]},
                'mo': {'x': x[i], 'y': mo_y[i]},
                'res': {'x': x[i], 'y': res_y[i]},
            }

        if ploter == 'plotly':
            fig.update_xaxes(title_text='', row=1, col=1, type='log')
            fig.update_xaxes(title_text='Energy (keV)', row=2, col=1, type='log')
            fig.update_yaxes(
                title_text=ylabel,
                row=1,
                col=1,
                type='log',
                range=None if y_range is None else list(np.log10(y_range)),
            )
            fig.update_yaxes(title_text='Sigma', showgrid=False, range=[-3.5, 3.5], row=2, col=1)
            _apply_plotly_layout(fig, height=700)

        elif ploter == 'matplotlib':
            ax1.set_xscale('log')
            ax1.set_yscale('log')
            ax1.set_ylabel(ylabel)
            if y_range is not None:
                ax1.set_ylim(y_range)
            _apply_axes_ticks(ax1, labelbottom=False)
            apply_plt_legend(ax1)
            ax2.axhline(0, c='grey', lw=0.6, ls='--')
            ax2.set_xlabel('Energy (keV)')
            ax2.set_ylabel('Sigma')
            ax2.set_ylim([-3.49, 3.49])
            _apply_axes_ticks(ax2)

        return Figure(fig, fig_data, ploter)

    @staticmethod
    def pair(cls, ploter='plotly', style='CE'):
        """Plot data and model together for a ``Pair``, with residual panel.

        The top panel shows observed and model spectra for every data unit;
        the bottom panel shows residuals in units of sigma.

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
        quantity, ylabel = _get_style_entry(style, _FIT_STYLES)

        x = cls.data.rsp_chbin_mean
        x_le = [chw / 2 for chw in cls.data.rsp_chbin_width]
        x_he = [chw / 2 for chw in cls.data.rsp_chbin_width]

        if style in _CTS_STYLES:
            y = getattr(cls.data, f'net_{quantity}')
            y_e = getattr(cls.data, f'net_{quantity}_error')
            mo_y = getattr(cls, f'conv_{quantity}')
        else:
            y = getattr(cls, f'deconv_{quantity}')
            y_e = getattr(cls, f'deconv_{quantity}_error')
            mo_y = getattr(cls, f'{quantity}_at_rsp')
        res_y = [(oi - mi) / si for oi, mi, si in zip(y, mo_y, y_e, strict=True)]

        return Plot._build_fit_figure(
            cls.data.names, x, x_le, x_he, y, y_e, mo_y, res_y, ylabel, ploter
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
        quantity, ylabel = _get_style_entry(style, _FIT_STYLES)

        replay_ctx = nullcontext()
        if isinstance(cls, (Posterior, Bootstrap)):
            replay_ctx = cls._replay_state(Plot._resolve_at_par_theta(cls, at_par))

        re_prefix = 're_' if rebin else ''
        with replay_ctx:
            x = getattr(cls, f'data_{re_prefix}chbin_mean')
            x_le = [chw / 2 for chw in getattr(cls, f'data_{re_prefix}chbin_width')]
            x_he = [chw / 2 for chw in getattr(cls, f'data_{re_prefix}chbin_width')]
            y = getattr(cls, f'data_{re_prefix}{quantity}')
            y_e = getattr(cls, f'data_{re_prefix}{quantity}_error')
            mo_y = getattr(cls, f'model_{re_prefix}{quantity}')
            res_y = getattr(cls, f'{re_prefix}residual')

        return Plot._build_fit_figure(
            cls.data_names, x, x_le, x_he, y, y_e, mo_y, res_y, ylabel, ploter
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
        accent = Plot.plt_colors[1]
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
            accent = Plot.plt_colors[1]
            fig = corner_plotly(
                data,
                bins=30,
                weights=weights,
                color=Plot.plt_colors[0],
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
                contour_colors=[Plot.plt_colors[0]],
                line_args=[{'color': Plot.plt_colors[0]}],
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
                    color=Plot.plt_colors[0],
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

    plt_colors = _PLT_COLORS
    plotly_colors = _PLOTLY_COLORS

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
        _, ylabel = _get_style_entry(style, _MODEL_STYLES)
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
        palette = ModelPlot.plotly_colors if self.ploter == 'plotly' else ModelPlot.plt_colors
        color = palette[self.model_index % len(palette)]

        if self.ploter == 'plotly':
            mo = go.Scatter(
                x=x,
                y=y,
                mode='lines',
                name=model.expr,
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
                    fill='tonexty',
                    line_color='rgba(0,0,0,0)',
                    fillcolor=_color_to_rgba(color, 0.5),
                    showlegend=True,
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
                    alpha=0.5,
                    label=f'{model.expr} CI',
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
