import numpy as np

from factor_compute.factors._panel_ops import (
    rolling_sum_2d,
    rolling_sum_partial_2d,
    shift_2d,
)


def test_previous_outlier_must_not_erase_a_later_window():
    x = np.array([[1e16], [1.0], [1.0], [1.0]])
    for op in (rolling_sum_2d, rolling_sum_partial_2d):
        np.testing.assert_allclose(op(x, 2)[2:, 0], [2, 2])


def test_shift_and_partial_window_boundaries():
    x = np.array([[1.0], [np.nan], [2.0], [3.0]])
    np.testing.assert_allclose(rolling_sum_partial_2d(x, 2)[:, 0], [1, 1, 2, 5])
    np.testing.assert_allclose(rolling_sum_2d(x, 2)[:, 0], [np.nan, np.nan, np.nan, 5])
    np.testing.assert_allclose(shift_2d(x, 1)[:, 0], [np.nan, 1, np.nan, 2])
    assert np.isnan(shift_2d(x, 4)).all()
    assert not np.shares_memory(shift_2d(x, 0), x)
