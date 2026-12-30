import numpy as np
import pytest

from bayspec.util.group import build_grouping, calculate_optimal_bin_widths


@pytest.mark.parametrize('threshold', [None, 0, 12])
def test_excluded_counts_cannot_change_grouping(threshold):
    valid = np.zeros(50, dtype=bool)
    valid[10:35] = True
    valid[21:24] = False
    counts = np.ones(50)
    changed = counts.copy()
    changed[~valid] = 1e8

    def group(source):
        return build_grouping(
            source,
            np.zeros(50),
            np.zeros(50),
            1,
            1,
            1,
            1,
            method='optimal',
            rsp_fwhm=np.full(50, 10.0),
            valid=valid,
            min_evt=threshold,
        )

    np.testing.assert_array_equal(group(counts), group(changed))
    flags = group(counts)
    np.testing.assert_array_equal(flags != 0, valid)
    starts = np.flatnonzero(valid & ~np.r_[False, valid[:-1]])
    np.testing.assert_array_equal(flags[starts], 1)


def test_local_count_window_does_not_cross_gap():
    valid = np.ones(20, dtype=bool)
    valid[10] = False
    counts = np.ones(20)
    changed = counts.copy()
    changed[11:] = 1e8
    fwhm = np.full(20, 10.0)
    first = calculate_optimal_bin_widths(fwhm, counts, valid=valid)
    second = calculate_optimal_bin_widths(fwhm, changed, valid=valid)
    np.testing.assert_array_equal(first[:10], second[:10])


def test_disjoint_intervals_share_selected_resolution_count():
    # twenty isolated valid channels with FWHM=10 give R=3. each local
    # window contains six counts: the formula gives width 9 (R=1.1 gives 10).
    valid = np.arange(40) % 2 == 0
    widths = calculate_optimal_bin_widths(np.full(40, 10.0), np.full(40, 6), valid)
    np.testing.assert_array_equal(widths[valid], 9)
    np.testing.assert_array_equal(widths[~valid], 1)


def test_excluded_response_widths_do_not_enter_resolution_count():
    valid = np.arange(40) % 2 == 0
    fwhm = np.full(40, 10.0)
    before = calculate_optimal_bin_widths(fwhm, np.full(40, 6), valid)
    fwhm[~valid] = 0.001
    np.testing.assert_array_equal(
        calculate_optimal_bin_widths(fwhm, np.full(40, 6), valid),
        before,
    )


def test_all_valid_mask_preserves_widths():
    rng = np.random.default_rng(910)
    counts = rng.uniform(0, 1000, 100)
    fwhm = rng.uniform(1, 30, 100)
    np.testing.assert_array_equal(
        calculate_optimal_bin_widths(fwhm, counts),
        calculate_optimal_bin_widths(fwhm, counts, np.ones(100, dtype=bool)),
    )


def test_empty_selection_has_neutral_widths():
    np.testing.assert_array_equal(
        calculate_optimal_bin_widths([10, 10], [1, 1], [False, False]),
        [1, 1],
    )


def test_mask_length_must_match_channels():
    with pytest.raises(ValueError, match='same length'):
        calculate_optimal_bin_widths([10, 10], [1, 1], [True])
