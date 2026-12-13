"""Small tests for research_analysis.intervals — non-bootstrap confidence intervals for the mean."""

import warnings

import numpy as np
import pytest
from research_analysis.intervals import betting_ci, empirical_bernstein_ci, student_t_ci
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


class TestEmpiricalBernsteinCI:
    def test_bounds_match_closed_form_and_return_scalars(self) -> None:
        """
        Verify 1-D input matches the Maurer & Pontil closed form, unclipped, and returns scalar floats.
        """
        sample = np.random.default_rng(0).beta(2, 5, size=50)
        result = empirical_bernstein_ci(sample, lower=0.0, upper=1.0, confidence=0.9)

        log_term = np.log(4.0 / 0.1)
        half_width = np.sqrt(2.0 * sample.var(ddof=1) * log_term / 50) + 7.0 * log_term / (3.0 * 49)
        expected = [sample.mean() - half_width, sample.mean() + half_width]
        assert 0.0 < expected[0] and expected[1] < 1.0
        assert isinstance(result.mean, np.float64)
        assert isinstance(result.ci_low, np.float64)
        assert isinstance(result.ci_high, np.float64)
        assert np.allclose([result.ci_low, result.ci_high], expected)

    def test_two_dimensional_columns_match_one_dimensional_calls(self) -> None:
        """
        Verify 2-D input yields per-column bounds of shape (n_steps,) equal to 1-D calls on each column.
        """
        data = np.random.default_rng(1).beta(2, 5, size=(50, 3))
        result = empirical_bernstein_ci(data, lower=0.0, upper=1.0)

        assert np.asarray(result.ci_low).shape == (3,)
        assert np.asarray(result.ci_high).shape == (3,)
        for column in range(data.shape[1]):
            single = empirical_bernstein_ci(data[:, column], lower=0.0, upper=1.0)
            assert np.allclose(np.asarray(result.ci_low)[column], single.ci_low)
            assert np.allclose(np.asarray(result.ci_high)[column], single.ci_high)

    def test_interval_is_clipped_to_the_declared_bounds(self) -> None:
        """
        Verify a tiny sample whose half-width exceeds the range returns exactly the declared bounds.
        """
        result = empirical_bernstein_ci(np.array([0.1, 0.9]), lower=0.0, upper=1.0)

        assert result.ci_low == 0.0
        assert result.ci_high == 1.0

    def test_rescaling_the_data_and_bounds_scales_the_interval(self) -> None:
        """
        Verify data on [0, 10] gives exactly ten times the interval of the same data on [0, 1].
        """
        sample = np.random.default_rng(2).beta(2, 5, size=50)
        unit = empirical_bernstein_ci(sample, lower=0.0, upper=1.0)
        scaled = empirical_bernstein_ci(10.0 * sample, lower=0.0, upper=10.0)

        assert np.allclose(scaled.ci_low, 10.0 * unit.ci_low)
        assert np.allclose(scaled.ci_high, 10.0 * unit.ci_high)

    def test_intervals_cover_the_true_mean_in_repeated_samples(self) -> None:
        """
        Verify at least 95% of intervals over 300 seeded replicates of Beta(2, 5) contain the true mean 2/7.
        """
        samples = np.random.default_rng(3).beta(2, 5, size=(20, 300))
        result = empirical_bernstein_ci(samples, lower=0.0, upper=1.0)
        low = np.asarray(result.ci_low)
        high = np.asarray(result.ci_high)
        true_mean = 2.0 / 7.0

        coverage = np.mean((low <= true_mean) & (true_mean <= high))
        assert coverage >= 0.95

    @pytest.mark.parametrize(("lower", "upper"), [(1.0, 1.0), (1.0, 0.0)])
    def test_rejects_an_empty_or_inverted_range(self, lower: float, upper: float) -> None:
        """
        Verify bounds with lower at or above upper are rejected.
        """
        with pytest.raises(ValueError):
            empirical_bernstein_ci(np.array([0.2, 0.4, 0.6]), lower=lower, upper=upper)

    def test_rejects_values_outside_the_declared_bounds(self) -> None:
        """
        Verify a sample value outside [lower, upper] is rejected rather than clipped.
        """
        with pytest.raises(ValueError):
            empirical_bernstein_ci(np.array([0.2, 1.5, 0.4]), lower=0.0, upper=1.0)

    def test_rejects_fewer_than_two_samples(self) -> None:
        """
        Verify a single sample is rejected because the sample variance is undefined.
        """
        with pytest.raises(ValueError):
            empirical_bernstein_ci(np.array([0.5]), lower=0.0, upper=1.0)


class TestBettingCI:
    def test_one_dimensional_returns_scalars_containing_the_sample_mean(self) -> None:
        """
        Verify 1-D input returns scalar float bounds that contain the sample mean.
        """
        sample = np.random.default_rng(0).beta(2, 5, size=20)
        result = betting_ci(sample, lower=0.0, upper=1.0)

        assert isinstance(result.mean, np.float64)
        assert isinstance(result.ci_low, np.float64)
        assert isinstance(result.ci_high, np.float64)
        assert result.ci_low <= result.mean <= result.ci_high

    def test_two_dimensional_columns_match_one_dimensional_calls(self) -> None:
        """
        Verify 2-D input yields per-column bounds of shape (n_steps,) equal to 1-D calls on each column.
        """
        data = np.random.default_rng(1).beta(2, 5, size=(30, 3))
        result = betting_ci(data, lower=0.0, upper=1.0)

        assert np.asarray(result.ci_low).shape == (3,)
        assert np.asarray(result.ci_high).shape == (3,)
        for column in range(data.shape[1]):
            single = betting_ci(data[:, column], lower=0.0, upper=1.0)
            assert np.allclose(np.asarray(result.ci_low)[column], single.ci_low)
            assert np.allclose(np.asarray(result.ci_high)[column], single.ci_high)

    def test_intervals_cover_the_true_mean_in_repeated_samples(self) -> None:
        """
        Verify at least 95% of intervals over 300 seeded replicates of Beta(2, 5) contain the true mean 2/7.
        """
        samples = np.random.default_rng(3).beta(2, 5, size=(20, 300))
        result = betting_ci(samples, lower=0.0, upper=1.0)
        low = np.asarray(result.ci_low)
        high = np.asarray(result.ci_high)
        true_mean = 2.0 / 7.0

        coverage = np.mean((low <= true_mean) & (true_mean <= high))
        assert coverage >= 0.95

    def test_narrower_than_empirical_bernstein_on_low_variance_data(self) -> None:
        """
        Verify betting gives a narrower interval than empirical Bernstein on Beta(10, 30) samples of size 100.
        """
        sample = np.random.default_rng(4).beta(10, 30, size=100)
        betting = betting_ci(sample, lower=0.0, upper=1.0)
        bernstein = empirical_bernstein_ci(sample, lower=0.0, upper=1.0)

        assert betting.ci_high - betting.ci_low < bernstein.ci_high - bernstein.ci_low

    def test_interval_stays_in_bounds_and_scales_with_the_data(self) -> None:
        """
        Verify the interval stays inside [lower, upper] and data on [0, 10] gives ten times the [0, 1] interval.
        """
        sample = np.random.default_rng(5).beta(2, 5, size=30)
        unit = betting_ci(sample, lower=0.0, upper=1.0)
        scaled = betting_ci(10.0 * sample, lower=0.0, upper=10.0)

        assert np.all(np.asarray(unit.ci_low) >= 0.0)
        assert np.all(np.asarray(unit.ci_high) <= 1.0)
        assert np.allclose(scaled.ci_low, 10.0 * unit.ci_low)
        assert np.allclose(scaled.ci_high, 10.0 * unit.ci_high)

    def test_constant_data_gives_a_finite_interval_containing_the_value(self) -> None:
        """
        Verify constant samples give a finite interval containing the value, with no warning escaping the call.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = betting_ci(np.full(20, 0.3), lower=0.0, upper=1.0)

        assert np.isfinite(result.ci_low)
        assert np.isfinite(result.ci_high)
        assert result.ci_low <= 0.3 <= result.ci_high

    @pytest.mark.parametrize("grid_size", [0, 1])
    def test_rejects_a_grid_with_fewer_than_two_points(self, grid_size: int) -> None:
        """
        Verify a grid size below two is rejected because the candidate means need two endpoints.
        """
        with pytest.raises(ValueError):
            betting_ci(np.array([0.2, 0.4, 0.6]), lower=0.0, upper=1.0, grid_size=grid_size)

    @pytest.mark.parametrize(("lower", "upper"), [(1.0, 1.0), (1.0, 0.0)])
    def test_rejects_an_empty_or_inverted_range(self, lower: float, upper: float) -> None:
        """
        Verify bounds with lower at or above upper are rejected.
        """
        with pytest.raises(ValueError):
            betting_ci(np.array([0.2, 0.4, 0.6]), lower=lower, upper=upper)

    def test_rejects_values_outside_the_declared_bounds(self) -> None:
        """
        Verify a sample value outside [lower, upper] is rejected rather than clipped.
        """
        with pytest.raises(ValueError):
            betting_ci(np.array([0.2, 1.5, 0.4]), lower=0.0, upper=1.0)
