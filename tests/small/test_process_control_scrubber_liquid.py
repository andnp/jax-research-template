"""Scrubber liquor chemistry: basis, dosing stocks, fast sulfide oxidation, pH and ORP."""

import jax
import jax.numpy as jnp
import pytest
from process_control.chemistry.redox import ElectrodeCalibration
from process_control.units.scrubber_liquid import (
    LIQUID_SCHEMA,
    caustic_stock,
    hypochlorite_stock,
    orp_mv,
    oxidation,
    speciate,
)

T25 = 298.15


def _liquor(**values: float):
    return jnp.array([values.get(name, 0.0) for name in LIQUID_SCHEMA.names])


def _named(values: jax.Array):
    return {name: float(v) for name, v in zip(LIQUID_SCHEMA.names, values, strict=True)}


class TestStocks:
    def test_fifty_percent_caustic_carries_its_sodium_hydroxide_as_sodium(self):
        """1.515 kg/L at w = 0.5 is 18.94 mol/L NaOH, and nothing else."""
        stock = _named(caustic_stock(0.5, 1.515, T25).components(LIQUID_SCHEMA))
        assert stock["sodium"] == pytest.approx(18_937.5)
        assert sum(v for k, v in stock.items() if k != "sodium") == 0.0

    def test_hypochlorite_assay_counts_free_chlorine_as_cl2_equivalent(self):
        """150 g/L available Cl2 is 2.116 mol/L free chlorine with as much chloride and twice the sodium."""
        stock = _named(hypochlorite_stock(150.0, 1.2, T25).components(LIQUID_SCHEMA))
        assert stock["free_chlorine"] == pytest.approx(150_000.0 / 70.90)
        assert stock["chloride"] == pytest.approx(stock["free_chlorine"])
        assert stock["sodium"] == pytest.approx(2.0 * stock["free_chlorine"])


class TestFastOxidation:
    def test_one_sulfide_consumes_four_free_chlorine_into_one_sulfate(self):
        """Excess chlorine relaxes sulfide to zero with 4:1:4 chlorine:sulfate:chloride stoichiometry."""
        relaxed, extent = oxidation(1.0).transform_amounts(_liquor(total_sulfide=1.0, free_chlorine=10.0, sodium=20.0))
        after = _named(relaxed)
        assert float(extent) == pytest.approx(1.0)
        assert after["total_sulfide"] == 0.0
        assert after["free_chlorine"] == pytest.approx(6.0)
        assert after["total_sulfate"] == pytest.approx(1.0)
        assert after["chloride"] == pytest.approx(4.0)

    def test_limiting_chlorine_leaves_the_sulfide_excess(self):
        """With 2 mol chlorine only half a mol sulfide is oxidised."""
        after = _named(oxidation(1.0).transform_amounts(_liquor(total_sulfide=1.0, free_chlorine=2.0))[0])
        assert after["free_chlorine"] == 0.0
        assert after["total_sulfide"] == pytest.approx(0.5)


class TestPhAndOrp:
    def test_sodium_hydroxide_solution_has_the_ph_of_its_hydroxide(self):
        """1 mol/m3 NaOH in pure water is pH 11 at 25 C."""
        result = speciate(_liquor(sodium=1.0), T25)
        assert bool(result.converged)
        assert float(result.ph) == pytest.approx(11.0, abs=0.01)

    def test_orp_falls_when_free_chlorine_gives_way_to_sulfide(self):
        """An oxidising liquor reads far above the same liquor holding sulfide instead of chlorine."""
        calibration = ElectrodeCalibration()
        readings = []
        for liquor in (_liquor(sodium=50.0, chloride=40.0, free_chlorine=1.0), _liquor(sodium=50.0, chloride=40.0, total_sulfide=1.0)):
            result = speciate(liquor, T25)
            readings.append(float(orp_mv(liquor, result.ph, result.forms_mol_per_m3, T25, calibration)))
        assert readings[0] > readings[1] + 300.0
