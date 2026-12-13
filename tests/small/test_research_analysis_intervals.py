"""Small tests for research_analysis.intervals — Student t confidence intervals."""

import numpy as np
import pytest
from research_analysis.intervals import student_t_ci
from scipy import stats


class TestStudentTCI:
    def test_one_dimensional_bounds_match_scipy_t_interval(self) -> None:
        """
        Verify 1-D input yields scalar float bounds equal to scipy's t interval for the mean.
        """
        data = np.random.default_rng(0).normal(size=12)
        result = student_t_ci(data, confidence=0.9)

        sem = data.std(ddof=1) / np.sqrt(data.size)
        expected_low, expected_high = stats.t.interval(0.9, data.size - 1, loc=data.mean(), scale=sem)
        assert isinstance(result.mean, np.float64)
        assert isinstance(result.ci_low, np.float64)
        assert isinstance(result.ci_high, np.float64)
        assert np.allclose([result.ci_low, result.ci_high], [expected_low, expected_high])

    def test_two_dimensional_columns_match_one_dimensional_calls(self) -> None:
        """
        Verify each column of 2-D input gets the same interval as a 1-D call on that column.
        """
        data = np.random.default_rng(1).normal(size=(8, 5))
        result = student_t_ci(data)

        assert result.ci_low.shape == (5,)
        assert result.ci_high.shape == (5,)
        for column in range(data.shape[1]):
            single = student_t_ci(data[:, column])
            assert np.allclose(np.asarray(result.ci_low)[column], single.ci_low)
            assert np.allclose(np.asarray(result.ci_high)[column], single.ci_high)

    def test_higher_confidence_gives_strictly_wider_interval(self) -> None:
        """
        Verify raising the confidence level widens the interval on the same data.
        """
        data = np.random.default_rng(2).normal(size=10)
        narrow = student_t_ci(data, confidence=0.9)
        wide = student_t_ci(data, confidence=0.99)

        assert wide.ci_high - wide.ci_low > narrow.ci_high - narrow.ci_low

    def test_constant_data_gives_zero_width_interval_at_the_mean(self) -> None:
        """
        Verify constant samples collapse the interval onto the shared value.
        """
        result = student_t_ci(np.full(5, 2.0))

        assert result.ci_low == result.ci_high == result.mean == 2.0

    @pytest.mark.parametrize("confidence", [0.0, 1.0])
    def test_rejects_confidence_outside_open_unit_interval(self, confidence: float) -> None:
        """
        Verify confidence levels at or beyond the (0, 1) bounds are rejected.
        """
        with pytest.raises(ValueError):
            student_t_ci(np.arange(5.0), confidence=confidence)

    def test_rejects_fewer_than_two_samples(self) -> None:
        """
        Verify a single sample is rejected because the sample standard deviation is undefined.
        """
        with pytest.raises(ValueError):
            student_t_ci(np.array([1.0]))

    def test_rejects_non_finite_values(self) -> None:
        """
        Verify NaN values are rejected rather than silently dropped.
        """
        with pytest.raises(ValueError):
            student_t_ci(np.array([1.0, np.nan, 3.0]))
