"""Render bayspec figures to files: PDF and PNG (matplotlib), HTML and JSON (plotly).

matplotlib's pyplot state is process-global and not thread-safe, so every
render runs under :data:`PLOT_LOCK`. The matplotlib backend is the entry
point's choice: the MCP server selects ``Agg`` before importing bayspec.
Plotly figures are written as HTML and JSON only; ``Figure.save`` is not
used because its plotly path needs kaleido.
"""

import threading

import matplotlib.pyplot as plt

from ..util.tools import json_dump

PLOT_LOCK = threading.Lock()
PNG_DPI = 150


def render(build_figure, stem):
    """Draw a figure with both backends and write it under ``stem``.

    Args:
        build_figure: Callable taking ``ploter`` (``'matplotlib'`` or
            ``'plotly'``) and returning a bayspec ``Figure``.
        stem: Output path without extension.

    Returns:
        Written paths: ``stem.pdf``, ``stem.png``, ``stem.html``, ``stem.json``;
        only the first two when the plotly figure fell back to matplotlib
        (as a corner plot of a degenerate posterior does).
    """

    with PLOT_LOCK:
        figure = build_figure('matplotlib')
        try:
            figure.fig.savefig(stem + '.pdf', bbox_inches='tight', pad_inches=0.1)
            figure.fig.savefig(stem + '.png', bbox_inches='tight', pad_inches=0.1, dpi=PNG_DPI)
        finally:
            plt.close(figure.fig)

        figure = build_figure('plotly')
        if figure.plotter != 'plotly':
            plt.close(getattr(figure.fig, 'fig', figure.fig))
            return [stem + '.pdf', stem + '.png']
        figure.fig.write_html(stem + '.html', include_plotlyjs='cdn')
        json_dump(figure.fig_data, stem + '.json')

    return [stem + ext for ext in ('.pdf', '.png', '.html', '.json')]
