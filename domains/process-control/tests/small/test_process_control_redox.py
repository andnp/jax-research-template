"""Nernst redox potential of a couple and its calibrated electrode reading."""

import jax.numpy as jnp
import pytest
from process_control.chemistry.redox import (
    HYPOCHLOROUS_CHLORIDE,
    ElectrodeCalibration,
    electrode_potential_mv,
    nernst_potential_v,
)

T25 = 298.15
NERNST_25C_V = 0.059159  # RT ln10 / F at 25 C


class TestNernstPotential:
    def test_equal_activities_at_ph_zero_give_the_standard_potential(self):
        """With Ox = Red and pH 0 every logarithmic term vanishes."""
        assert float(nernst_potential_v(HYPOCHLOROUS_CHLORIDE, 1.0, 1.0, 0.0, T25)) == pytest.approx(1.482)

    def test_tenfold_oxidant_raises_potential_by_the_two_electron_slope(self):
        """A decade of HOCl over Cl- adds 59.16/2 mV at 25 C."""
        low = nernst_potential_v(HYPOCHLOROUS_CHLORIDE, 1.0, 1.0, 9.0, T25)
        high = nernst_potential_v(HYPOCHLOROUS_CHLORIDE, 10.0, 1.0, 9.0, T25)
        assert float(high - low) == pytest.approx(NERNST_25C_V / 2.0, rel=1e-4)

    def test_one_proton_per_two_electrons_lowers_potential_half_a_slope_per_ph(self):
        """HOCl + H+ + 2e-: each pH unit costs 59.16/2 mV at fixed concentrations."""
        drop = nernst_potential_v(HYPOCHLOROUS_CHLORIDE, 1.0, 1.0, 9.0, T25) - nernst_potential_v(HYPOCHLOROUS_CHLORIDE, 1.0, 1.0, 10.0, T25)
        assert float(drop) == pytest.approx(NERNST_25C_V / 2.0, rel=1e-4)

    def test_absent_oxidant_drives_the_potential_to_minus_infinity(self):
        """No oxidized form means no finite potential for this couple."""
        assert float(nernst_potential_v(HYPOCHLOROUS_CHLORIDE, 0.0, 1.0, 9.0, T25)) == -jnp.inf


class TestElectrodeCalibration:
    def test_default_calibration_reads_the_ideal_potential_in_mv(self):
        """Zero offset and unit slope report 1000 x the SHE potential."""
        ideal = nernst_potential_v(HYPOCHLOROUS_CHLORIDE, 0.01, 50.0, 9.8, T25)
        reading = electrode_potential_mv(HYPOCHLOROUS_CHLORIDE, 0.01, 50.0, 9.8, T25, ElectrodeCalibration())
        assert float(reading) == pytest.approx(1000.0 * float(ideal))

    def test_new_reduced_sulfur_defaults_leave_the_reading_unchanged(self):
        """Fields added for reduced sulfur default to no effect, so a two-field calibration reads as before."""
        ideal = float(nernst_potential_v(HYPOCHLOROUS_CHLORIDE, 0.01, 50.0, 9.8, T25))
        reading = electrode_potential_mv(HYPOCHLOROUS_CHLORIDE, 0.01, 50.0, 9.8, T25, ElectrodeCalibration(-404.2, 1.022))
        assert float(reading) == pytest.approx(-404.2 + 1482.0 + 1.022 * 1000.0 * (ideal - 1.482))

    def test_offset_shifts_and_slope_factor_scales_only_the_nernst_term(self):
        """E0 is not scaled: the reading is offset + E0 + s (E - E0)."""
        ideal = float(nernst_potential_v(HYPOCHLOROUS_CHLORIDE, 0.01, 50.0, 9.8, T25))
        reading = electrode_potential_mv(HYPOCHLOROUS_CHLORIDE, 0.01, 50.0, 9.8, T25, ElectrodeCalibration(-200.0, 1.5))
        assert float(reading) == pytest.approx(-200.0 + 1482.0 + 1.5 * 1000.0 * (ideal - 1.482))
