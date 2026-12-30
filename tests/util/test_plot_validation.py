import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from bayspec import Data, DataUnit, Pair
from bayspec.data.response import Response
from bayspec.data.spectrum import Background, Source
from bayspec.infer.analyzer import Posterior
from bayspec.infer.infer import BayesInfer
from bayspec.model.local import pl, tbabs
from bayspec.util.plot import (
    _DARK_COLORS,
    _LIGHT_COLORS,
    _PLT_RCPARAMS,
    Figure,
    ModelPlot,
    Plot,
    _build_model_polyline,
    _calc_log_yrange,
    _calc_residual_ylim,
    _split_upper_limits,
    apply_plt_rcparams,
)


@pytest.fixture(autouse=True)
def _isolate_matplotlib_state():
    with matplotlib.rc_context():
        try:
            yield
        finally:
            plt.close('all')


@pytest.fixture(scope='module')
def toy():
    counts = np.array([120.0, 100.0, 90.0, 70.0])
    bins = np.column_stack((np.arange(1.0, 5.0), np.arange(2.0, 6.0)))
    unit = DataUnit(
        Source(counts, np.sqrt(counts), 10.0),
        rsp=Response(bins, bins, np.eye(4) * 10.0),
        stat='pstat',
    )
    data = Data([('toy', unit)])
    model = pl()
    infer = BayesInfer([(data, model)])
    rng = np.random.default_rng(42)
    infer.posterior_sample = np.column_stack(
        (rng.normal(-1.0, 0.1, 200), rng.normal(0.5, 0.1, 200))
    )

    return {
        'unit': unit,
        'data': data,
        'pair': Pair(data, pl()),
        'post': Posterior(infer),
        'model': model,
    }


CALLS = {
    'spectrum': lambda toy, **kw: Plot.spectrum(toy['unit'].src_ins, **kw),
    'response': lambda toy, **kw: Plot.response(toy['unit'].rsp_ins, **kw),
    'response_photon': lambda toy, **kw: Plot.response_photon(toy['unit'].rsp_ins, **kw),
    'response_channel': lambda toy, **kw: Plot.response_channel(toy['unit'].rsp_ins, **kw),
    'dataunit': lambda toy, **kw: Plot.dataunit(toy['unit'], **kw),
    'data': lambda toy, **kw: Plot.data(toy['data'], **kw),
    'pair': lambda toy, **kw: Plot.pair(toy['pair'], **kw),
    'infer': lambda toy, **kw: Plot.infer(toy['post'], **kw),
    'post_corner': lambda toy, **kw: Plot.post_corner(toy['post'], **kw),
    'model': lambda toy, **kw: Plot.model(**kw),
}


@pytest.mark.parametrize('method', sorted(CALLS))
def test_unknown_ploter_raises_before_drawing(toy, method):
    plt.close('all')
    with pytest.raises(ValueError, match='unsupported ploter: bokeh'):
        CALLS[method](toy, ploter='bokeh')
    assert plt.get_fignums() == []


@pytest.mark.parametrize('method', ['dataunit', 'data', 'pair', 'infer', 'model'])
def test_unknown_style_raises_before_drawing(toy, method):
    plt.close('all')
    with pytest.raises(ValueError, match='unsupported style argument: XX'):
        CALLS[method](toy, ploter='matplotlib', style='XX')
    assert plt.get_fignums() == []


def test_dataunit_rejects_photon_style(toy):
    with pytest.raises(ValueError, match='unsupported style argument: NE'):
        Plot.dataunit(toy['unit'], style='NE')


def test_infer_rejects_unknown_at_par(toy):
    with pytest.raises(ValueError, match='unsupported at_par argument: peak'):
        Plot.infer(toy['post'], at_par='peak')


@pytest.mark.parametrize('ploter, zorder', [('getdist', 10), ('cornerpy', 1)])
def test_post_corner_overlays_reference_point(toy, ploter, zorder):
    fig = Plot.post_corner(toy['post'], ploter=ploter, at_par='median')
    axes = fig.fig.subplots if ploter == 'getdist' else np.array(fig.fig.axes).reshape(2, 2)
    fig_mpl = fig.fig.fig if ploter == 'getdist' else fig.fig
    marker = axes[1, 0].collections[-1]
    np.testing.assert_allclose(marker.get_offsets()[0], toy['post'].par_median)
    assert marker.get_zorder() == zorder
    # 1D error bar and marker match the 2D crosshair width and square marker size
    eb_line = axes[0, 0].collections[-1]
    eb_marker = axes[0, 0].lines[-1]
    crosshair = axes[1, 0].lines[-1]
    assert eb_line.get_linewidths()[0] == pytest.approx(crosshair.get_linewidth())
    assert eb_marker.get_markersize() == pytest.approx(np.sqrt(marker.get_sizes()[0]))
    assert eb_marker.get_markeredgewidth() == 0
    plt.close(fig_mpl)


def test_post_corner_levels_set_the_contours_of_every_backend(toy):
    levels = [0.3, 0.6, 0.9]

    def count_contours(fig):
        return sum(trace.type == 'contour' for trace in fig.fig.data)

    assert count_contours(Plot.post_corner(toy['post'])) == 2
    assert count_contours(Plot.post_corner(toy['post'], levels=levels)) == 3

    fig = Plot.post_corner(toy['post'], ploter='getdist', levels=levels)
    assert fig.fig.settings.num_plot_contours == 3
    plt.close(fig.fig.fig)

    fig_cp = Plot.post_corner(toy['post'], ploter='cornerpy', levels=levels)
    axes_cp = np.array(fig_cp.fig.axes).reshape(2, 2)
    assert len(axes_cp[1, 0].collections) >= 3
    plt.close(fig_cp.fig)


@pytest.mark.parametrize('ploter', ['plotly', 'getdist', 'cornerpy'])
def test_post_corner_rejects_invalid_levels_before_drawing(toy, ploter):
    plt.close('all')
    with pytest.raises(ValueError, match=r'levels must be masses in \(0, 1\)'):
        Plot.post_corner(toy['post'], ploter=ploter, levels=[0.5, 1.0])
    assert plt.get_fignums() == []


@pytest.mark.parametrize(
    'style, mpl_label, plotly_label',
    [
        ('CC', r'Counts s$^{-1}$ channel$^{-1}$', 'Counts s<sup>-1</sup> channel<sup>-1</sup>'),
        (
            'NE',
            r'Photons cm$^{-2}$ s$^{-1}$ keV$^{-1}$',
            'Photons cm<sup>-2</sup> s<sup>-1</sup> keV<sup>-1</sup>',
        ),
        (
            'vFv',
            r'$\nu F_\nu$ (erg cm$^{-2}$ s$^{-1}$)',
            '&nu;F<sub>&nu;</sub> (erg cm<sup>-2</sup> s<sup>-1</sup>)',
        ),
    ],
)
def test_pair_and_infer_backends_share_fig_data(toy, style, mpl_label, plotly_label):
    for method in ('pair', 'infer'):
        fig_plotly = CALLS[method](toy, ploter='plotly', style=style)
        fig_mpl = CALLS[method](toy, ploter='matplotlib', style=style)
        assert fig_mpl.fig.axes[0].get_ylabel() == mpl_label
        assert fig_plotly.fig.layout.yaxis.title.text == plotly_label
        assert fig_mpl.fig.axes[1].get_ylabel() == r'Residuals ($\sigma$)'
        assert fig_plotly.fig.layout.yaxis2.title.text == 'Residuals (&sigma;)'
        for name, traces in fig_plotly.fig_data.items():
            for kind, values in traces.items():
                for key, value in values.items():
                    np.testing.assert_array_equal(fig_mpl.fig_data[name][kind][key], value)
        plt.close(fig_mpl.fig)


def test_get_rgb_delegates_share_one_palette():
    assert Plot.dark_colors is ModelPlot.dark_colors
    assert Plot.light_colors is ModelPlot.light_colors
    assert (
        Plot.get_rgb('#ff0000', 0.5)
        == ModelPlot.get_rgb('#ff0000', 0.5)
        == 'rgba(255, 0, 0, 0.500000)'
    )


def test_add_model_rejects_unknown_at_par_and_missing_truth(toy):
    plot = Plot.model(style='NE', post=True)
    with pytest.raises(ValueError, match='unsupported at_par argument: peak'):
        plot.add_model(toy['model'], [1.0, 10.0], at_par='peak')
    with pytest.raises(ValueError, match='no truth value for some parameters'):
        plot.add_model(toy['model'], [1.0, 10.0], at_par='truth')
    assert plot.model_index == -1


def test_failed_add_model_keeps_color_sequence(toy):
    plot = Plot.model(style='NE')
    with pytest.raises(AttributeError, match='NE is invalid for mul type model'):
        plot.add_model(tbabs(), [1.0, 10.0])
    plot.add_model(toy['model'], [1.0, 10.0])
    assert plot.model_index == 0
    assert plot.fig.data[0].line.color == ModelPlot.light_colors[0]


@pytest.mark.parametrize('ploter', ['matplotlib', 'plotly'])
def test_fit_figure_without_positive_data_falls_back_to_model_range(ploter):
    x = [np.array([1.0, 2.0, 3.0])]
    half = [np.full(3, 0.5)]
    zeros = [np.zeros(3)]
    names = ['bkg_dominated']

    fig = Plot._build_fit_figure(
        names,
        x,
        half,
        half,
        [np.array([-1.0, 0.0, -2.0])],
        zeros,
        [np.full(3, 4.0)],
        zeros,
        'counts',
        ploter,
    )
    if ploter == 'matplotlib':
        assert fig.fig.axes[0].get_ylim() == pytest.approx((2.0, 8.0))
    else:
        assert np.power(10.0, fig.fig.layout.yaxis.range) == pytest.approx([2.0, 8.0])

    fig_zero = Plot._build_fit_figure(
        names, x, half, half, zeros, zeros, zeros, zeros, 'counts', ploter
    )
    assert fig_zero.fig is not None


def test_data_plot_cycles_colors_beyond_the_palette():
    plt.close('all')
    counts = np.array([120.0, 100.0, 90.0, 70.0])
    bins = np.column_stack((np.arange(1.0, 5.0), np.arange(2.0, 6.0)))
    rsp = Response(bins, bins, np.eye(4) * 10.0)
    nunit = len(Plot.dark_colors) + 1
    data = Data(
        [
            (f'u{i}', DataUnit(Source(counts, np.sqrt(counts), 10.0), rsp=rsp, stat='pstat'))
            for i in range(nunit)
        ]
    )

    fig = Plot.data(data, ploter='plotly')

    assert fig.fig.data[-1].marker.color == Plot.light_colors[0]


def test_nou_model_plot_passes_time_to_the_model():
    plt.close('all')
    seen = []

    class TimedFactor(tbabs):
        def func(self, E, T=None, O=None):  # noqa: E741
            seen.append(T)
            return np.ones_like(np.asarray(E, dtype=float))

    plot = Plot.model(ploter='matplotlib', style='NoU')
    plot.add_model(TimedFactor(), E=np.geomspace(1.0, 10.0, 5), T=5.0)

    assert seen and all(time == 5.0 for time in seen)
    plt.close('all')


def test_figure_save_creates_missing_directories_without_fig_data(tmp_path):

    fig, _ = plt.subplots()
    target = tmp_path / 'new' / 'nested' / 'fig'

    Figure(fig, None, 'matplotlib').save(str(target))

    assert (tmp_path / 'new' / 'nested' / 'fig.pdf').exists()


def test_plotly_figure_save_writes_html_and_json_without_kaleido(tmp_path):

    class _FakePlotlyFigure:
        def write_html(self, path, **kwargs):
            with open(path, 'w') as f:
                f.write('<html></html>')

        def write_image(self, *args, **kwargs):
            raise AssertionError('plotly Figure.save must not call write_image/kaleido')

    target = tmp_path / 'sub' / 'spec'
    Figure(_FakePlotlyFigure(), {'x': [1.0]}, 'plotly').save(str(target))

    assert (tmp_path / 'sub' / 'spec.html').exists()
    assert (tmp_path / 'sub' / 'spec.json').exists()
    assert not (tmp_path / 'sub' / 'spec.pdf').exists()


def test_apply_plt_rcparams_uses_paper_style():

    apply_plt_rcparams()

    assert matplotlib.rcParams['font.family'] == ['sans-serif']
    assert matplotlib.rcParams['font.sans-serif'] == ['Arial', 'Helvetica']
    assert matplotlib.rcParams['font.size'] == 7.0
    assert matplotlib.rcParams['text.color'] == '0.15'
    assert matplotlib.rcParams['axes.labelcolor'] == '0.15'
    assert matplotlib.rcParams['xtick.labelcolor'] == '0.15'
    assert matplotlib.rcParams['ytick.labelcolor'] == '0.15'
    assert matplotlib.rcParams['legend.labelcolor'] == '0.15'
    assert matplotlib.rcParams['mathtext.fontset'] == 'stixsans'
    assert matplotlib.rcParams['axes.linewidth'] == 0.55
    assert matplotlib.rcParams['axes.prop_cycle'].by_key()['color'] == list(_DARK_COLORS[:8])
    assert matplotlib.rcParams['xtick.direction'] == 'in'
    assert matplotlib.rcParams['xtick.top'] is True
    assert matplotlib.rcParams['ytick.right'] is True
    assert matplotlib.rcParams['legend.frameon'] is False
    assert matplotlib.rcParams['pdf.fonttype'] == 42
    assert matplotlib.rcParams['savefig.dpi'] == 500.0
    assert {'font.family', 'mathtext.fontset', 'pdf.fonttype', 'savefig.dpi'} <= set(_PLT_RCPARAMS)


def test_default_palette_is_immutable_unique_and_valid():

    for palette in (_DARK_COLORS, _LIGHT_COLORS):
        assert isinstance(palette, tuple)
        assert len(palette) == 24
        assert len({c.upper() for c in palette}) == len(palette)
        for color in palette:
            rgba = matplotlib.colors.to_rgba(color)
            assert len(rgba) == 4


def test_matplotlib_single_column_sizes_and_corner_palette(toy):

    fig_data = Plot.data(toy['data'], ploter='matplotlib')
    np.testing.assert_allclose(fig_data.fig.get_size_inches(), [3.5, 3.0])

    fig_infer = Plot.infer(toy['post'], ploter='matplotlib')
    np.testing.assert_allclose(fig_infer.fig.get_size_inches(), [3.5, 4.0])

    fig_corner_plotly = Plot.post_corner(toy['post'], ploter='plotly')
    assert {t.line.color for t in fig_corner_plotly.fig.data if t.type == 'contour'} == {
        _DARK_COLORS[0]
    }
    assert {
        t.marker.color
        for t in fig_corner_plotly.fig.data
        if t.type == 'scatter' and t.mode == 'markers'
    } == {_DARK_COLORS[1]}

    fig_corner_mpl = Plot.post_corner(toy['post'], ploter='cornerpy')
    assert fig_corner_mpl.fig.axes[0].get_title() != ''
    assert matplotlib.rcParams['font.size'] == 7.0


def test_plotly_single_object_plots_use_default_palette(toy):

    fig_du = Plot.dataunit(toy['unit'], ploter='plotly')
    assert tuple(fig_du.fig.layout.colorway) == _LIGHT_COLORS
    assert len(fig_du.fig.data) == 3
    for i, trace in enumerate(fig_du.fig.data):
        assert trace.marker.color == _LIGHT_COLORS[i]
        assert trace.error_x.color == _LIGHT_COLORS[i]
        assert trace.error_y.color == _LIGHT_COLORS[i]

    fig_spec = Plot.spectrum(toy['unit'].src_ins, ploter='plotly')
    assert tuple(fig_spec.fig.layout.colorway) == _LIGHT_COLORS
    assert fig_spec.fig.data[0].line.color == _LIGHT_COLORS[0]
    assert fig_spec.fig.data[0].error_y.color == _LIGHT_COLORS[0]

    for method in (Plot.response_photon, Plot.response_channel):
        fig_rsp = method(toy['unit'].rsp_ins, ploter='plotly')
        assert tuple(fig_rsp.fig.layout.colorway) == _LIGHT_COLORS
        assert fig_rsp.fig.data[0].line.color == _LIGHT_COLORS[0]


def test_model_polyline_steps_and_breaks_noncontiguous_gaps():

    x = np.array([15.0, 25.0, 45.0, 55.0])
    half = np.array([5.0, 5.0, 5.0, 5.0])
    y = np.array([10.0, 8.0, 4.0, 2.0])

    sx, sy = _build_model_polyline(x, half, half, y, step=True)
    np.testing.assert_allclose(sx[:4], [10.0, 20.0, 20.0, 30.0])
    assert np.isnan(sx[4]) and np.isnan(sy[4])
    np.testing.assert_allclose(sx[5:], [40.0, 50.0, 50.0, 60.0])
    np.testing.assert_allclose(sy[5:], [4.0, 4.0, 2.0, 2.0])

    cx, cy = _build_model_polyline(x, half, half, y, step=False)
    np.testing.assert_allclose(cx[:2], [15.0, 25.0])
    assert np.isnan(cx[2]) and np.isnan(cy[2])
    np.testing.assert_allclose(cx[3:], [45.0, 55.0])

    # sub-keV optical/UV bins use relative energy tolerance rather than a 1 keV floor
    x_opt = np.array([0.0020, 0.0025, 0.0040, 0.0045])
    hw_opt = np.full(4, 0.00025)
    ox, oy = _build_model_polyline(x_opt, hw_opt, hw_opt, np.ones(4), step=True)
    assert np.isnan(ox[4]) and np.isnan(oy[4])

    # isolated / single bins in step=False fall back to horizontal bin-edge segments
    iso_x, iso_y = _build_model_polyline(
        np.array([10.0]), np.array([2.0]), np.array([2.0]), np.array([5.0]), step=False
    )
    np.testing.assert_allclose(iso_x, [8.0, 12.0])
    np.testing.assert_allclose(iso_y, [5.0, 5.0])

    # E_MIN=0 channel is clamped strictly positive for log x-axes
    zx, _ = _build_model_polyline(
        np.array([0.005, 0.015]),
        np.array([0.005, 0.005]),
        np.array([0.005, 0.005]),
        np.array([1.0, 2.0]),
        step=True,
    )
    assert np.all(zx > 0)
    assert not np.any(np.isnan(zx))

    # single bad channel gap (dE/E ~ 5e-4) is detected with tight _GAP_REL_TOL
    gx, _ = _build_model_polyline(
        np.array([1.0000, 1.0010]),
        np.array([0.0002, 0.0002]),
        np.array([0.0002, 0.0002]),
        np.array([1.0, 1.0]),
        step=True,
    )
    assert np.any(np.isnan(gx))


def test_upper_limits_and_log_yrange_helpers():
    y = np.array([10.0, 1.0, -0.5, 0.05])
    y_e = np.array([1.0, 0.2, 0.6, 0.2])
    det, ul, ul_top = _split_upper_limits(y, y_e)
    np.testing.assert_array_equal(det, [True, True, False, False])
    np.testing.assert_array_equal(ul, [False, False, True, True])
    np.testing.assert_allclose(ul_top[ul], [1.2, 0.45])

    yr = _calc_log_yrange([y], [y_e])
    assert yr[0] == pytest.approx(0.25 * (1.0 - 0.2))
    assert yr[1] == pytest.approx(2.2 * (10.0 + 1.0))

    # extreme faint deconvolution tail is capped at _MAX_LOG_DECADES below peak
    yr_capped = _calc_log_yrange([np.array([100.0, 1e-12])], [np.array([5.0, 1e-13])])
    assert yr_capped[0] == pytest.approx(yr_capped[1] / (10.0**6.5))

    # overflow, subnormal, negative error, and fallback dynamic range stay finite and log-safe
    yr_over = _calc_log_yrange([np.array([1e308])], [np.array([0.5e308])])
    assert yr_over is not None and np.all(np.isfinite(yr_over)) and 0 < yr_over[0] < yr_over[1]
    yr_sub = _calc_log_yrange([np.array([1e-323])], [np.array([0.0])])
    assert yr_sub is not None and 0 < yr_sub[0] < yr_sub[1]
    det_neg, ul_neg, _ = _split_upper_limits(np.array([1.0]), np.array([-2.0]))
    assert not np.any(det_neg) and not np.any(ul_neg)
    yr_fb = _calc_log_yrange(
        [np.array([-1.0, -1.0])], [np.array([0.0, 0.0])], mo_list=[np.array([10.0, 1e-30])]
    )
    assert yr_fb[0] == pytest.approx(yr_fb[1] / (10.0**6.5))


def test_residual_ylim_scales_dynamically():
    assert _calc_residual_ylim([np.array([-2.1, 1.5, 2.9])]) == (-3.5, 3.5)
    assert _calc_residual_ylim([np.array([-1.0, 3.2])]) == (-4.5, 4.5)
    assert _calc_residual_ylim([np.array([-1.0, 5.2])]) == (-6.5, 6.5)


def test_fit_figure_dual_tone_and_html_escaping_on_both_backends():
    y = np.array([10.0, 1.0, -0.5, 0.05])
    y_e = np.array([1.0, 0.2, 0.6, 0.2])
    x = [np.array([10.0, 20.0, 30.0, 40.0])]
    half = [np.full(4, 5.0)]
    mo = [np.array([10.0, 1.0, 0.05, 0.01])]
    res = [np.array([0.0, 0.0, -0.9, 5.2])]

    fig_pl = Plot._build_fit_figure(
        ['U<1>&A'], x, half, half, [y], [y_e], mo, res, 'ylabel', 'plotly', step=True
    )
    assert fig_pl.fig.layout.yaxis2.range == (-6.5, 6.5)
    traces = fig_pl.fig.data
    assert any(t.mode == 'lines' and t.line.color == _DARK_COLORS[0] for t in traces)
    assert any(
        t.hovertemplate and '&lt;1&gt;&amp;A' in t.hovertemplate
        for t in traces
        if t.hovertemplate is not None
    )
    assert any(
        t.mode == 'markers'
        and t.marker.symbol == 'triangle-down'
        and t.marker.color == _LIGHT_COLORS[0]
        for t in traces
    )
    assert any(
        t.mode == 'markers'
        and t.marker.color == _DARK_COLORS[0]
        and t.error_x.color == _LIGHT_COLORS[0]
        for t in traces
    )

    # duplicate unit names get distinct legend groups so toggling one does not hide the other
    fig_dup = Plot._build_fit_figure(
        ['ME', 'ME'], x * 2, half * 2, half * 2, [y, y], [y_e, y_e], mo * 2, res * 2, 'y', 'plotly'
    )
    assert [t.legendgroup for t in fig_dup.fig.data if t.showlegend] == ['ME_0', 'ME_1']

    fig_mpl = Plot._build_fit_figure(
        ['U1'], x, half, half, [y], [y_e], mo, res, 'ylabel', 'matplotlib', step=True
    )
    ax1, ax2 = fig_mpl.fig.axes
    assert ax2.get_ylim() == pytest.approx((-6.5, 6.5))
    assert any(line.get_color() == _DARK_COLORS[0] for line in ax1.lines)
    # upper-limit bar, stem, and downward triangle are drawn separately with zero end/top caps
    assert any(
        line.get_marker() == 'v' and line.get_color() == _LIGHT_COLORS[0] for line in ax1.lines
    )
    assert len(ax1.collections) >= 4


def test_upper_limit_legend_marker_and_top_clipping():
    # all-UL Plotly dataset puts visible triangle-down legend marker on ul_tip, not invisible ul_bar
    bins = np.column_stack((np.arange(1.0, 5.0), np.arange(2.0, 6.0)))
    u_ul = DataUnit(
        Source(np.full(4, 10.0), np.sqrt(np.full(4, 10.0)), 10.0),
        bkg=Background(np.full(4, 10.0), np.sqrt(np.full(4, 10.0)), 10.0),
        rsp=Response(bins, bins, np.eye(4) * 10.0),
        stat='pgstat',
    )
    fig_ul = Plot.data(Data([('faint', u_ul)]), ploter='plotly')
    shown = [t for t in fig_ul.fig.data if t.showlegend]
    assert len(shown) == 1
    assert shown[0].marker.symbol == 'triangle-down'
    assert shown[0].marker.opacity is None

    # upper limits above ymax are suppressed (no headless top-border arrows)
    fig_top = Plot._build_fit_figure(
        ['U1'],
        [np.array([10.0, 20.0])],
        [np.array([2.0, 2.0])],
        [np.array([2.0, 2.0])],
        [np.array([1.0, 0.1])],
        [np.array([0.2, 1.5])],
        [np.array([1.0, 0.5])],
        [np.array([0.0, -0.3])],
        'ylabel',
        'plotly',
    )
    assert not any(t.marker and t.marker.symbol == 'triangle-down' for t in fig_top.fig.data)


def test_infer_deconvolved_uses_unrebinned_model_curve_and_preserves_fig_data():
    counts = np.array([120.0, 100.0, 90.0, 70.0, 40.0, 25.0, 15.0, 10.0])
    bins = np.column_stack((np.arange(1.0, 9.0), np.arange(2.0, 10.0)))
    unit = DataUnit(
        Source(counts, np.sqrt(counts), 10.0),
        rsp=Response(bins, bins, np.eye(8) * 10.0),
        stat='pstat',
        rebn={'min_evt': 180},
    )
    data = Data([('toy', unit)])
    model = pl()
    infer = BayesInfer([(data, model)])
    rng = np.random.default_rng(7)
    infer.posterior_sample = np.column_stack((rng.normal(-1.0, 0.1, 50), rng.normal(0.5, 0.1, 50)))
    post = Posterior(infer)
    assert len(post.data_chbin_mean[0]) > len(post.data_re_chbin_mean[0])

    fig = Plot.infer(post, ploter='plotly', style='vFv', rebin=True)
    mo_trace = next(t for t in fig.fig.data if t.mode == 'lines')
    assert len(mo_trace.x) == len(post.data_chbin_mean[0])
    assert len(fig.fig_data['toy']['mo']['x']) == len(post.data_re_chbin_mean[0])


def test_model_plot_omits_ci_legend_entries_on_both_backends(toy):
    earr = np.geomspace(1.0, 5.0, 10)

    mp_pl = Plot.model(ploter='plotly', style='vFv', post=True)
    mp_pl.add_model(toy['model'], E=earr)
    assert len(mp_pl.fig.data) == 3
    shown = [t for t in mp_pl.fig.data if t.showlegend]
    assert [t.name for t in shown] == [toy['model'].expr]
    assert len({t.legendgroup for t in mp_pl.fig.data}) == 1

    mp_mpl = Plot.model(ploter='matplotlib', style='vFv', post=True)
    mp_mpl.add_model(toy['model'], E=earr)
    _, labels = mp_mpl.ax.get_legend_handles_labels()
    assert labels == [toy['model'].expr]
    assert len(mp_mpl.ax.collections) == 1
