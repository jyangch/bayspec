import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from bayspec.model.model import Model
from bayspec.util.plot import ModelPlot, Plot


@pytest.fixture(autouse=True)
def _isolate_matplotlib_state():
    with matplotlib.rc_context():
        try:
            yield
        finally:
            plt.close('all')


class SpectrumModel(Model):
    type = 'add'

    def __init__(self, name, values, upper):
        self.expr = name
        self.values = np.asarray(values, dtype=float)
        self.upper = np.asarray(upper, dtype=float)

    def ergspec(self, E, T=None):
        return self.values

    def median_ergspec(self, E, T=None):
        return self.values

    def ergspec_sample(self, E, T=None):
        return {'Isigma': np.array([np.full(len(E), 1e-300), self.upper])}


def limits(plot):
    if plot.ploter == 'matplotlib':
        return plot.ax.get_ylim()
    return np.power(10.0, plot.fig.layout.yaxis.range)


@pytest.mark.parametrize('backend', ['matplotlib', 'plotly'])
@pytest.mark.parametrize('post', [False, True])
def test_auto_range_tracks_all_model_peaks(backend, post):
    plot = Plot.model(ploter=backend, style='vFv', post=post)
    first = SpectrumModel('first', [1e-8, 1e-300], [3e-8, 1e-9])
    plot.add_model(first, [1, 10])
    peak = 3e-8 if post else 1e-8
    np.testing.assert_allclose(limits(plot), [peak * 1e-6, peak * 2], rtol=1e-12, atol=0)
    second = SpectrumModel('second', [1e-6, 1e-9], [4e-6, 1e-8])
    plot.add_model(second, [1, 10])
    peak = 4e-6 if post else 1e-6
    np.testing.assert_allclose(limits(plot), [peak * 1e-6, peak * 2], rtol=1e-12, atol=0)
    plot.add_model(SpectrumModel('weak', [1e-10, 1e-12], [1e-9, 1e-11]), [1, 10])
    np.testing.assert_allclose(limits(plot), [peak * 1e-6, peak * 2], rtol=1e-12, atol=0)
    np.testing.assert_array_equal(plot.fig_data['first']['y'], first.values)
    plt.close('all')


@pytest.mark.parametrize('backend', ['matplotlib', 'plotly'])
def test_explicit_range_is_preserved(backend):
    plot = Plot.model(ploter=backend, style='vFv', post=True, yrange=(1e-12, 1e-5))
    plot.add_model(SpectrumModel('model', [1e-8, 1e-300], [1e-2, 1e-9]), [1, 10])
    np.testing.assert_allclose(limits(plot), [1e-12, 1e-5], rtol=1e-12, atol=0)
    plt.close('all')


@pytest.mark.parametrize('backend', ['matplotlib', 'plotly'])
def test_auto_range_ignores_nonpositive_and_nonfinite_values(backend):
    plot = Plot.model(ploter=backend, style='vFv')
    plot.add_model(
        SpectrumModel('model', [np.nan, np.inf, -1, 0, 1e-8, 1e-300], []), np.arange(1, 7)
    )
    np.testing.assert_allclose(limits(plot), [1e-14, 2e-8], rtol=1e-12, atol=0)
    plt.close('all')


@pytest.mark.parametrize('backend', ['matplotlib', 'plotly'])
def test_invalid_model_does_not_reset_previous_range(backend):
    plot = Plot.model(ploter=backend, style='vFv')
    plot.add_model(SpectrumModel('valid', [1e-8, 1e-300], []), [1, 10])
    plot.add_model(SpectrumModel('invalid', [np.nan, np.inf], []), [1, 10])
    np.testing.assert_allclose(limits(plot), [1e-14, 2e-8], rtol=1e-12, atol=0)
    plt.close('all')


@pytest.mark.parametrize('backend', ['matplotlib', 'plotly'])
@pytest.mark.parametrize('minimum', [1e-9, 1e-14])
def test_range_within_six_decades_keeps_backend_autoscaling(backend, minimum):
    plot = Plot.model(ploter=backend, style='vFv')
    plot.add_model(SpectrumModel('model', [1e-8, minimum], []), [1, 10])
    if backend == 'matplotlib':
        assert plot.ax.get_autoscaley_on()
        low, high = limits(plot)
        assert low < minimum
        assert high > 1e-8
    else:
        assert plot.fig.layout.yaxis.range is None
        assert plot.fig.layout.yaxis.autorange is not False
    plt.close('all')


@pytest.mark.parametrize('backend', ['matplotlib', 'plotly'])
def test_credible_lower_bound_can_trigger_limit(backend):
    plot = Plot.model(ploter=backend, style='vFv', post=True)
    plot.add_model(SpectrumModel('model', [1e-8, 1e-9], [2e-8, 2e-9]), [1, 10])
    np.testing.assert_allclose(limits(plot), [2e-14, 4e-8], rtol=1e-12, atol=0)
    plt.close('all')


@pytest.mark.parametrize('backend', ['matplotlib', 'plotly'])
def test_range_just_above_six_decades_is_limited(backend):
    plot = Plot.model(ploter=backend, style='vFv')
    ymax = np.nextafter(1e-8, np.inf)
    plot.add_model(SpectrumModel('model', [ymax, 1e-14], []), [1, 10])
    np.testing.assert_allclose(limits(plot), [ymax * 1e-6, ymax * 2], rtol=1e-12, atol=0)
    if backend == 'matplotlib':
        assert not plot.ax.get_autoscaley_on()


@pytest.mark.parametrize('yrange', [(0.0, 10.0), (10.0, 1.0), (1.0, np.inf)])
def test_model_plot_rejects_yrange_invalid_on_log_axis(yrange):
    with pytest.raises(ValueError, match='yrange should satisfy'):
        ModelPlot(yrange=yrange)
