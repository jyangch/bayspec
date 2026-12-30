import warnings

import numpy as np
import pytest

from bayspec.util.corner import SIGMA_LEVELS, corner_plotly


def test_corner_plotly_warns_with_user_warning_on_degenerate_contours():
    samples = np.zeros((100, 2))

    with pytest.warns(UserWarning, match='too few points to create valid contours'):
        fig = corner_plotly(samples, bins=10, ranges=[(-1.0, 1.0), (-1.0, 1.0)], smooth=None)

    contour = fig.data[-1]
    assert contour.type == 'contour'
    np.testing.assert_allclose(contour.x, np.linspace(-1.3, 1.3, 14))


def test_corner_plotly_stays_quiet_on_regular_samples():
    samples = np.random.default_rng(42).normal(size=(2000, 2))

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fig = corner_plotly(samples, bins=20)

    assert [trace.type for trace in fig.data] == ['scatter', 'scatter', 'contour', 'contour']


def contour_values(fig):

    return [trace.contours.value for trace in fig.data if trace.type == 'contour']


def test_corner_plotly_draws_one_contour_per_level_even_when_unevenly_spaced():
    samples = np.random.default_rng(42).normal(size=(4000, 2))
    levels = 1.0 - np.exp(-0.5 * np.array([1.0, 2.0, 3.0]) ** 2)

    values = contour_values(corner_plotly(samples, levels=levels))

    assert len(values) == 3
    assert values == sorted(values)
    assert len(set(values)) == 3


def test_corner_plotly_rejects_ranges_that_hold_no_samples_instead_of_hanging():
    samples = np.random.default_rng(42).normal(size=(500, 2))

    with pytest.raises(ValueError, match='no samples'):
        corner_plotly(samples, ranges=[(10.0, 11.0), (10.0, 11.0)])


def test_corner_plotly_skips_contours_of_a_pair_with_no_joint_samples():
    samples = np.array([[0.5, 5.0], [0.6, 5.0], [5.0, 0.5], [5.0, 0.6]])

    with pytest.warns(UserWarning, match='no joint samples'):
        fig = corner_plotly(samples, bins=5, ranges=[(0.0, 1.0), (0.0, 1.0)], smooth=None)

    assert contour_values(fig) == []


def test_corner_plotly_contours_follow_color_and_panels_share_column_ranges():
    samples = np.random.default_rng(42).normal(size=(2000, 3))
    ranges = [(-3.0, 3.0), (-2.5, 2.5), (-4.0, 4.0)]

    fig = corner_plotly(samples, bins=20, ranges=ranges, color='#ff0000')

    assert {trace.line.color for trace in fig.data if trace.type == 'contour'} == {'#ff0000'}
    for row in range(3):
        for col in range(row + 1):
            xaxis = fig.get_subplot(row + 1, col + 1).xaxis
            assert tuple(xaxis.range) == ranges[col]
            if col < row:
                assert tuple(fig.get_subplot(row + 1, col + 1).yaxis.range) == ranges[row]


def test_corner_plotly_quantile_line_reaches_the_bin_that_holds_it():
    samples = np.random.default_rng(42).normal(size=(2000, 1))

    fig = corner_plotly(samples, bins=10, ranges=[(-3.0, 3.0)], smooth1d=None, quantiles=[0.5])

    density, _ = np.histogram(samples[:, 0], bins=np.linspace(-3.0, 3.0, 11), density=True)
    median = np.median(samples)
    assert (
        fig.layout.shapes[0].y1 == density[np.searchsorted(np.linspace(-3.0, 3.0, 11), median) - 1]
    )


def test_corner_plotly_rejects_invalid_bins_levels_and_quantiles():
    samples = np.random.default_rng(42).normal(size=(200, 2))

    with pytest.raises(ValueError, match='bins'):
        corner_plotly(samples, bins=30.7)
    with pytest.raises(ValueError, match='levels'):
        corner_plotly(samples, levels=[0.5, 1.0])
    with pytest.raises(ValueError, match=r'quantiles must be in \[0, 1\]'):
        corner_plotly(samples, quantiles=[1.5])


def test_sigma_levels_match_the_two_dimensional_gaussian_masses():

    np.testing.assert_allclose(SIGMA_LEVELS, [0.39346934, 0.86466472], rtol=1e-8)


def test_corner_plotly_accepts_array_quantiles_and_integer_weights():
    rng = np.random.default_rng(42)
    samples = rng.normal(size=(200, 2))

    fig_q = corner_plotly(samples, quantiles=np.array([0.16, 0.5, 0.84]))
    assert fig_q is not None
    assert len(fig_q.layout.shapes) == 6

    fig_unweighted = corner_plotly(samples, quantiles=[0.5])
    weights = np.where(samples[:, 0] > 0.0, 10, 1)
    fig_weighted = corner_plotly(samples, weights=weights, quantiles=[0.5])
    assert fig_weighted is not None
    assert len(fig_weighted.layout.shapes) == 2
    assert fig_weighted.layout.shapes[0].x0 > fig_unweighted.layout.shapes[0].x0


def test_corner_plotly_rejects_a_single_bin():
    sample = np.random.default_rng(42).normal(size=(50, 2))

    with pytest.raises(ValueError, match="'bins' must be >= 2"):
        corner_plotly(sample, bins=1)


def test_corner_plotly_default_color_and_adaptive_fill_opacity():
    samples = np.random.default_rng(42).normal(size=(1000, 2))

    fig2 = corner_plotly(samples, bins=20)
    contours2 = [trace for trace in fig2.data if trace.type == 'contour']
    assert {trace.line.color for trace in contours2} == {'#2166AC'}
    assert all(trace.fillcolor.endswith(', 0.450)') for trace in contours2)

    fig3 = corner_plotly(samples, bins=20, levels=[0.3, 0.6, 0.9])
    contours3 = [trace for trace in fig3.data if trace.type == 'contour']
    assert len(contours3) == 3
    assert all(trace.fillcolor.endswith(', 0.331)') for trace in contours3)
