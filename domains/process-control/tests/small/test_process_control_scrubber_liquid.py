"""Scrubber liquor chemistry: basis, dosing stocks, fast sulfide oxidation, pH and ORP."""

import jax
import jax.numpy as jnp
import pytest
from process_control.chemistry.redox import HYPOCHLOROUS_CHLORIDE, ElectrodeCalibration, electrode_potential_mv
from process_control.units.h2s_scrubber.bulk_chlorine_decay import BulkChlorineDecay, BulkChlorineDecayParams
from process_control.units.h2s_scrubber.chlorine_demand import FreeChlorineDemand, FreeChlorineDemandParams
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.orp import liquor_readings, orp_mv
from process_control.units.h2s_scrubber.speciation import form, speciate
from process_control.units.h2s_scrubber.stocks import caustic_stock, hypochlorite_stock
from process_control.units.h2s_scrubber.sulfide_oxidation import oxidation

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

    def test_exhausted_liquor_reads_the_chlorine_couple_at_its_low_signal_floor(self):
        """Sulfide with no chlorine stays on the HOCl/Cl- couple with HOCl at the calibrated low-signal value, so the reading never switches couples."""
        calibration = ElectrodeCalibration()
        liquor = _liquor(sodium=50.0, chloride=40.0, total_sulfide=1.0)
        result = speciate(liquor, T25)
        expected = electrode_potential_mv(HYPOCHLOROUS_CHLORIDE, calibration.low_signal_hocl_mol_per_m3, 40.0, result.ph, T25, calibration)
        reading = orp_mv(liquor, result.ph, result.forms_mol_per_m3, T25, calibration)
        assert float(reading) == pytest.approx(float(expected))

    def test_orp_above_the_hypochlorous_pka_falls_two_protons_per_two_electrons_per_ph(self):
        """At fixed free chlorine the reading follows the couple's own proton and the HOCl share that falls tenfold per pH."""
        calibration = ElectrodeCalibration()
        phs, readings = [], []
        for sodium in (41.1, 50.0):
            liquor = _liquor(sodium=sodium, chloride=40.0, free_chlorine=1.0)
            result = speciate(liquor, T25)
            phs.append(float(result.ph))
            readings.append(float(orp_mv(liquor, result.ph, result.forms_mol_per_m3, T25, calibration)))
        assert phs[0] > 8.5
        assert (readings[1] - readings[0]) / (phs[1] - phs[0]) == pytest.approx(-59.16, abs=0.5)

    def test_oxidising_liquor_reads_the_hocl_chloride_couple_alone(self):
        """With chlorine in excess the reading is the HOCl/Cl- electrode potential, with no sulfide branch."""
        calibration = ElectrodeCalibration()
        liquor = _liquor(sodium=50.0, chloride=40.0, free_chlorine=1.0)
        result = speciate(liquor, T25)
        expected = electrode_potential_mv(
            HYPOCHLOROUS_CHLORIDE, form(result.forms_mol_per_m3, "HOCl"), 40.0, result.ph, T25, calibration
        )
        reading = orp_mv(liquor, result.ph, result.forms_mol_per_m3, T25, calibration)
        assert float(reading) == pytest.approx(float(expected))

    def test_oxidising_liquor_is_in_domain_and_exhausted_liquor_is_not(self):
        """HOCl above the low-signal value flags the reading valid; sulfide with no chlorine leaves HOCl at zero and flags it out of domain."""
        calibration = ElectrodeCalibration()
        _, _, _, oxidising_in_domain = liquor_readings(_liquor(sodium=50.0, chloride=40.0, free_chlorine=1.0), jnp.asarray(25.0), calibration)
        _, _, _, exhausted_in_domain = liquor_readings(_liquor(sodium=50.0, chloride=40.0, total_sulfide=1.0), jnp.asarray(25.0), calibration)
        assert bool(oxidising_in_domain)
        assert not bool(exhausted_in_domain)

    def test_reduced_sulfur_lowers_the_reading_by_bs_per_decade_of_one_plus_concentration(self):
        """Going from 0 to 9 mol/m3 sulfide is one decade of (1 + C/C_scale) at C_scale = 1, so a 20 mV/decade slope lowers the reading by 20 mV."""
        base = _liquor(sodium=50.0, chloride=40.0, free_chlorine=1.0)
        sulfidic = _liquor(sodium=50.0, chloride=40.0, free_chlorine=1.0, total_sulfide=9.0)
        result = speciate(base, T25)
        calibration = ElectrodeCalibration(reduced_sulfur_mv_per_decade=20.0, reduced_sulfur_scale_mol_per_m3=1.0)
        clean = orp_mv(base, result.ph, result.forms_mol_per_m3, T25, calibration)
        dirty = orp_mv(sulfidic, result.ph, result.forms_mol_per_m3, T25, calibration)
        assert float(clean - dirty) == pytest.approx(20.0, rel=1e-6)

    def test_zero_reduced_sulfur_slope_leaves_the_reading_unchanged(self):
        """With bS = 0 the sulfide in the liquor does not move the reading."""
        base = _liquor(sodium=50.0, chloride=40.0, free_chlorine=1.0)
        sulfidic = _liquor(sodium=50.0, chloride=40.0, free_chlorine=1.0, total_sulfide=9.0)
        result = speciate(base, T25)
        calibration = ElectrodeCalibration()
        clean = orp_mv(base, result.ph, result.forms_mol_per_m3, T25, calibration)
        dirty = orp_mv(sulfidic, result.ph, result.forms_mol_per_m3, T25, calibration)
        assert float(dirty) == pytest.approx(float(clean))


class TestBulkChlorineDecay:
    def _rates(self, params: BulkChlorineDecayParams, temperature_k: float):
        liquor = _liquor(sodium=40.0, chloride=30.0, free_chlorine=8.0)
        return _named(
            BulkChlorineDecay().add_to(
                jnp.zeros_like(liquor), liquor, params.signals(), jnp.asarray(temperature_k), jnp.asarray(0.0), jnp.asarray(1.0)
            )
        )

    def test_free_chlorine_decays_first_order_into_chloride(self):
        """At 20 C the loss is k times the free chlorine, all of it reappearing as chloride; sodium is untouched."""
        rates = self._rates(BulkChlorineDecayParams(rate_per_h=0.05, activation_temperature_k=9_000.0), 293.15)
        assert rates["free_chlorine"] == pytest.approx(-0.4)
        assert rates["chloride"] == pytest.approx(0.4)
        assert rates["sodium"] == 0.0

    @pytest.mark.parametrize(("activation_k", "expected_ratio"), [(0.0, 1.0), (9_000.0, 2.753)])
    def test_activation_temperature_sets_the_warming_speedup(self, activation_k: float, expected_ratio: float):
        """Ten kelvin of warming multiplies the rate by exp(Ea/R (1/293.15 - 1/303.15)), or leaves it with no activation."""
        params = BulkChlorineDecayParams(rate_per_h=0.05, activation_temperature_k=activation_k)
        ratio = self._rates(params, 303.15)["free_chlorine"] / self._rates(params, 293.15)["free_chlorine"]
        assert ratio == pytest.approx(expected_ratio, rel=1e-3)

    def test_no_rate_leaves_the_liquor_unchanged(self):
        """The default parameters carry no decay."""
        assert all(v == 0.0 for v in self._rates(BulkChlorineDecayParams(), 293.15).values())


class TestFreeChlorineDemand:
    def _rates(self, free_chlorine: float | jax.Array, half_saturation: float = 0.5):
        liquor = _liquor(sodium=40.0, chloride=30.0) + jnp.asarray(free_chlorine) * _liquor(free_chlorine=1.0)
        signals = FreeChlorineDemandParams(0.3, half_saturation).signals()
        return FreeChlorineDemand().add_to(
            jnp.zeros_like(liquor), liquor, signals, jnp.asarray(T25), jnp.asarray(0.0), jnp.asarray(1.0)
        )

    def test_oxidising_liquor_meets_the_demand_as_chloride(self):
        """With free chlorine well above the saturation constant, the full prescribed demand turns chlorine into chloride."""
        rates = _named(self._rates(300.0))
        assert rates["free_chlorine"] == pytest.approx(-0.3, rel=1e-2)
        assert rates["chloride"] == pytest.approx(-rates["free_chlorine"])

    def test_exhausted_liquor_has_no_demand(self):
        """No free chlorine, nothing consumed."""
        assert _named(self._rates(0.0))["free_chlorine"] == 0.0

    def test_demand_halves_at_the_half_saturation_constant(self):
        """At free chlorine equal to the half-saturation constant, half the prescribed demand is met."""
        assert _named(self._rates(0.5))["free_chlorine"] == pytest.approx(-0.15, rel=1e-6)

    def test_demand_weakens_smoothly_as_free_chlorine_runs_out(self):
        """Near exhaustion the demand is first order in free chlorine, with the finite rate constant D/K."""
        index = LIQUID_SCHEMA.index("free_chlorine")

        def consumption(free_chlorine: jax.Array):
            return self._rates(free_chlorine)[index]

        slope = jax.grad(consumption)(jnp.asarray(1e-9))
        assert slope == pytest.approx(-0.3 / 0.5, rel=1e-6)
