import warnings

import numpy as np
import pytest

from bayspec.data.data import DataUnit
import bayspec.util.group as group_module
from bayspec.util.group import (
    _calc_grouping_significance,
    build_grouping,
    build_optimal_grouping,
    build_optimal_threshold_grouping,
    build_threshold_grouping,
)
from bayspec.util.significance import pgsig


@pytest.mark.parametrize('stat', ['Xppstat', 'Xcstat', 'Xpgstat'])
def test_grouping_significance_rejects_x_prefixed_statistics(stat):
    with pytest.raises(ValueError, match=rf'unsupported stat: {stat}'):
        _calc_grouping_significance(
            src=10.0,
            bkg=2.0,
            bkg_err=1.0,
            alpha=1.0,
            stat=stat,
        )


@pytest.mark.parametrize(
    ('valid', 'expected'),
    [
        (None, [1, -1, -1, 1, -1, 1, 1, -1, -1, 1, -1, -1]),
        ([1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0], [1, -1, -1, 1, 0, 1, -1, 1, -1, -1, 1, 0]),
    ],
)
def test_optimal_grouping_equals_threshold_free_optimal_threshold_grouping(valid, expected):
    fwhm = np.array([3, 3, 3, 3, 2, 2, 4, 4, 4, 4, 4, 1.0])
    counts = np.array([1, 2, 0, 3, 5, 1, 0, 2, 1, 1, 0, 9.0])
    background = np.full(len(counts), 4.0)

    grouping = build_optimal_grouping(fwhm, counts, valid=valid)
    threshold_free = build_optimal_threshold_grouping(
        fwhm, counts, background, np.sqrt(background), 10.0, 20.0, 1.0, 1.0, valid=valid
    )

    assert grouping.tolist() == expected
    np.testing.assert_array_equal(threshold_free, grouping)


def _build_counts_only(src_cts, **kwargs):
    zeros = np.zeros(len(src_cts))
    return build_threshold_grouping(src_cts, zeros, zeros, 1.0, 1.0, 1.0, 1.0, **kwargs)


def test_threshold_grouping_keeps_the_unfinished_bin_after_an_excluded_gap():
    valid = [1, 1, 1, 0, 1, 1]

    grouping = _build_counts_only([5.0, 5.0, 5.0, 5.0, 1.0, 1.0], min_evt=5, valid=valid)

    assert grouping.tolist() == [1, 1, 1, 0, 1, -1]
    slices = DataUnit._get_grouping_slice([1] * 6, valid, grouping)
    assert slices.tolist() == [[0, 1], [1, 2], [2, 3], [4, 6]]


def test_threshold_grouping_merges_the_tail_only_within_its_run():
    grouping = _build_counts_only(
        [5.0, 0.0, 1.0, 0.0, 5.0, 1.0, 0.0, 0.0], min_evt=5, valid=[1, 0, 1, 0, 1, 1, 1, 1]
    )

    assert grouping.tolist() == [1, 0, 1, 0, 1, -1, -1, -1]


def test_threshold_grouping_tail_merge_respects_max_bin():
    grouping = _build_counts_only(np.ones(5), min_evt=3, max_bin=3)

    assert grouping.tolist() == [1, -1, -1, 1, -1]


@pytest.mark.parametrize(
    ('src', 'bkg', 'expected'),
    [
        (50.0, 10.0, 'pgsig_limit'),
        (10.0, 10.0, 0.0),
        (0.0, 10.0, -np.sqrt(20.0)),
        (3.0, 0.0, np.inf),
        (0.0, 0.0, 0.0),
        (0.0, -1.0, np.inf),
    ],
)
def test_pgstat_without_background_error_uses_the_known_background_limit(src, bkg, expected):
    if expected == 'pgsig_limit':
        expected = float(pgsig(src, bkg, 1e-8))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        sigma = _calc_grouping_significance(src, bkg, 0.0, 1.0, 'pgstat')

    assert sigma == pytest.approx(expected, rel=1e-6)


def test_pgstat_is_continuous_at_zero_source_counts():
    at_zero = _calc_grouping_significance(0.0, 4.0, 1.0, 1.0, 'pgstat')
    near_zero = _calc_grouping_significance(1e-9, 4.0, 1.0, 1.0, 'pgstat')

    assert at_zero < 0.0
    assert at_zero == pytest.approx(near_zero, rel=1e-7)


@pytest.mark.parametrize('stat', ['gstat', 'chi2'])
def test_gaussian_stats_use_the_net_signal_to_noise(stat):
    sigma = _calc_grouping_significance(100.0, 20.0, 4.0, 0.5, stat, src_err=10.0)

    assert sigma == pytest.approx((100.0 - 0.5 * 20.0) / np.sqrt(100.0 + 4.0))
    assert _calc_grouping_significance(5.0, 0.0, 0.0, 1.0, stat, src_err=0.0) == 0.0


@pytest.mark.parametrize('stat', ['gstat', 'chi2'])
def test_gaussian_min_sigma_requires_source_errors(stat):
    with pytest.raises(ValueError, match=f'src_err is required for min_sigma with stat={stat}'):
        _build_counts_only(np.full(4, 100.0), min_sigma=3, stat=stat)


def test_chi2_grouping_reaches_min_sigma_without_background():
    counts = np.array([120.0, 100.0, 90.0, 70.0])
    zeros = np.zeros(4)

    grouping = build_grouping(
        counts, zeros, zeros, 1.0, 1.0, 1.0, 1.0, min_sigma=3, stat='chi2', src_err=np.sqrt(counts)
    )

    assert grouping.tolist() == [1, 1, 1, 1]


@pytest.mark.parametrize('method', ['threshold', 'optimal'])
def test_grouping_rejects_unknown_stat_without_min_sigma(method):
    with pytest.raises(ValueError, match='unsupported stat: Xpgstat'):
        build_grouping(
            np.ones(3),
            np.zeros(3),
            np.zeros(3),
            1.0,
            1.0,
            1.0,
            1.0,
            method=method,
            rsp_fwhm=np.ones(3),
            stat='Xpgstat',
        )


def test_threshold_grouping_skips_significance_without_min_sigma(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError('significance computed without min_sigma')

    monkeypatch.setattr(group_module, '_calc_grouping_significance', fail)

    assert _build_counts_only(np.ones(4), min_evt=2).tolist() == [1, -1, 1, -1]
