import jax.numpy as jnp
import pytest
from process_control.sensors.analyzer_range import AnalyzerRange


class TestReading:
    def test_values_outside_the_range_read_as_its_ends(self):
        """An analyzer reports its end value for anything beyond its range."""
        analyzer = AnalyzerRange(0.0, 20.0)
        assert jnp.allclose(analyzer.read(jnp.array([-1.0, 5.0, 35.0])), jnp.array([0.0, 5.0, 20.0]))


class TestCensoring:
    def test_only_readings_at_an_end_are_censored(self):
        """Readings at either end bound the true value; interior readings measure it."""
        analyzer = AnalyzerRange(0.0, 20.0)
        assert analyzer.censored(jnp.array([0.0, 0.1, 19.9, 20.0])).tolist() == [True, False, False, True]

    def test_end_tolerance_catches_averaged_clipped_readings(self):
        """A logged average of a mostly clipped signal sits just inside the end and still counts as censored."""
        analyzer = AnalyzerRange(0.0, 20.0, end_tolerance=0.005)
        assert analyzer.censored(jnp.array([0.05, 0.2, 19.8, 19.95])).tolist() == [True, False, False, True]

    def test_low_end_can_read_a_genuine_zero(self):
        """An analyzer whose floor is a true zero censors only readings at its upper end."""
        analyzer = AnalyzerRange(0.0, 20.0, end_tolerance=0.005, censors_low=False)
        assert analyzer.censored(jnp.array([0.0, 0.05, 10.0, 19.95])).tolist() == [False, False, False, True]

    @pytest.mark.parametrize(("low", "high", "tolerance"), [(1.0, 1.0, 0.0), (0.0, float("inf"), 0.0), (0.0, 1.0, 0.5)])
    def test_invalid_ranges_are_rejected(self, low: float, high: float, tolerance: float):
        """An empty or unbounded range, or a tolerance covering the whole span, cannot classify readings."""
        with pytest.raises(ValueError):
            AnalyzerRange(low, high, tolerance)
