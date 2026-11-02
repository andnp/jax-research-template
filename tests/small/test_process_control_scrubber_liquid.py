"""Scrubber liquor chemistry: basis, dosing stocks, fast sulfide oxidation, pH and ORP."""

import jax
import jax.numpy as jnp
import pytest
from process_control.chemistry.redox import ElectrodeCalibration
from process_control.units.scrubber_liquid import (
    LIQUID_SCHEMA,
    ElementalSulfurOxidation,
    ElementalSulfurOxidationParams,
    FreeChlorineDemand,
    FreeChlorineDemandParams,
    HypochloriteDecay,
    HypochloriteDecayParams,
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

    def test_orp_above_the_hypochlorous_pka_falls_one_proton_per_two_electrons_per_ph(self):
        """At fixed free chlorine the reading follows the couple's own proton, not the HOCl share that also falls tenfold per pH."""
        calibration = ElectrodeCalibration()
        phs, readings = [], []
        for sodium in (41.1, 50.0):
            liquor = _liquor(sodium=sodium, chloride=40.0, free_chlorine=1.0)
            result = speciate(liquor, T25)
            phs.append(float(result.ph))
            readings.append(float(orp_mv(liquor, result.ph, result.forms_mol_per_m3, T25, calibration)))
        assert phs[0] > 8.5
        assert (readings[1] - readings[0]) / (phs[1] - phs[0]) == pytest.approx(-29.58, abs=0.1)


class TestHypochloriteDecay:
    def _rates(self, params: HypochloriteDecayParams, temperature_k: float):
        liquor = _liquor(sodium=40.0, chloride=30.0, free_chlorine=8.0)
        return _named(HypochloriteDecay().add_to(jnp.zeros_like(liquor), liquor, params.signals(), jnp.asarray(temperature_k)))

    def test_free_chlorine_decays_first_order_into_chloride(self):
        """At 20 C the loss is k times the free chlorine, all of it reappearing as chloride; sodium is untouched."""
        rates = self._rates(HypochloriteDecayParams(rate_per_h=0.05, activation_temperature_k=9_000.0), 293.15)
        assert rates["free_chlorine"] == pytest.approx(-0.4)
        assert rates["chloride"] == pytest.approx(0.4)
        assert rates["sodium"] == 0.0

    @pytest.mark.parametrize(("activation_k", "expected_ratio"), [(0.0, 1.0), (9_000.0, 2.753)])
    def test_activation_temperature_sets_the_warming_speedup(self, activation_k: float, expected_ratio: float):
        """Ten kelvin of warming multiplies the rate by exp(Ea/R (1/293.15 - 1/303.15)), or leaves it with no activation."""
        params = HypochloriteDecayParams(rate_per_h=0.05, activation_temperature_k=activation_k)
        ratio = self._rates(params, 303.15)["free_chlorine"] / self._rates(params, 293.15)["free_chlorine"]
        assert ratio == pytest.approx(expected_ratio, rel=1e-3)

    def test_no_rate_leaves_the_liquor_unchanged(self):
        """The default parameters carry no decay."""
        assert all(v == 0.0 for v in self._rates(HypochloriteDecayParams(), 293.15).values())


class TestFreeChlorineDemand:
    def _rates(self, free_chlorine: float | jax.Array, half_saturation: float = 0.5):
        liquor = _liquor(sodium=40.0, chloride=30.0) + jnp.asarray(free_chlorine) * _liquor(free_chlorine=1.0)
        signals = FreeChlorineDemandParams(0.3, half_saturation).signals()
        return FreeChlorineDemand().add_to(jnp.zeros_like(liquor), liquor, signals, jnp.asarray(T25))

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


class TestElementalSulfurOxidation:
    def _rates(self, sulfur: float | jax.Array, free_chlorine: float | jax.Array):
        liquor = _liquor(sodium=40.0, chloride=30.0) + jnp.asarray(sulfur) * _liquor(elemental_sulfur=1.0) + jnp.asarray(free_chlorine) * _liquor(free_chlorine=1.0)
        signals = ElementalSulfurOxidationParams(0.05).signals()
        return ElementalSulfurOxidation().add_to(jnp.zeros_like(liquor), liquor, signals, jnp.asarray(T25))

    def test_each_sulfur_takes_three_chlorine_to_one_sulfate(self):
        """At k S C the sulfur becomes sulfate, three free chlorine per sulfur becoming chloride."""
        rates = _named(self._rates(2.0, 4.0))
        assert rates["elemental_sulfur"] == pytest.approx(-0.4)
        assert rates["total_sulfate"] == pytest.approx(0.4)
        assert rates["free_chlorine"] == pytest.approx(-1.2)
        assert rates["chloride"] == pytest.approx(1.2)
        assert rates["sodium"] == 0.0

    @pytest.mark.parametrize(("sulfur", "free_chlorine"), [(0.0, 4.0), (2.0, 0.0)])
    def test_no_sulfur_or_no_chlorine_consumes_nothing(self, sulfur: float, free_chlorine: float):
        """The rate vanishes with either reagent, so neither inventory is driven negative."""
        assert all(v == 0.0 for v in _named(self._rates(sulfur, free_chlorine)).values())

    def test_chlorine_consumption_is_proportional_to_free_chlorine(self):
        """The sink's slope in free chlorine is 3 k S, finite at exhaustion."""
        index = LIQUID_SCHEMA.index("free_chlorine")

        def consumption(free_chlorine: jax.Array):
            return self._rates(2.0, free_chlorine)[index]

        slope = jax.grad(consumption)(jnp.asarray(1e-9))
        assert slope == pytest.approx(-3.0 * 0.05 * 2.0, rel=1e-6)
