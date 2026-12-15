"""Contract tests for routed ferric dose in an ASM2d reactive CSTR."""

import jax
import jax.numpy as jnp
from process_control.chemistry.precipitation import PrecipitationParams
from process_control.units.asm2d_kinetics import ASM2D_SCHEMA
from process_control.units.iron_phosphate import INFLUENT_FLOW, IRON_DOSE, IronPhosphateSource


def _state() -> jax.Array:
    return (
        jnp.zeros((len(ASM2D_SCHEMA.names),))
        .at[ASM2D_SCHEMA.index("s_po4")]
        .set(5.0)
        .at[ASM2D_SCHEMA.index("s_alk")]
        .set(5.0)
    )


def _rates(
    dose: float,
    flow: float,
    volume: float,
    phosphate: float = 5.0,
    precipitation_time_h: float = 0.02,
) -> jax.Array:
    source = IronPhosphateSource.bind(ASM2D_SCHEMA, precipitation_time_h=precipitation_time_h)
    state = _state().at[ASM2D_SCHEMA.index("s_po4")].set(phosphate)
    signals = {IRON_DOSE: jnp.asarray(dose), INFLUENT_FLOW: jnp.asarray(flow)}
    return source.add_to(jnp.zeros_like(state), state, signals, jnp.asarray(288.15), jnp.asarray(1.0), jnp.asarray(volume))


def _phosphate_rate(dose: float, phosphate: float, precipitation_time_h: float) -> jax.Array:
    source = IronPhosphateSource.bind(ASM2D_SCHEMA, precipitation_time_h=precipitation_time_h)
    state = _state().at[ASM2D_SCHEMA.index("s_po4")].set(phosphate)
    signals = {IRON_DOSE: jnp.asarray(dose), INFLUENT_FLOW: jnp.asarray(500.0)}
    rates = source.add_to(
        jnp.zeros_like(state), state, signals, jnp.asarray(288.15), jnp.asarray(1.0), jnp.asarray(2000.0)
    )
    return rates[ASM2D_SCHEMA.index("s_po4")]


class TestIronPhosphateSource:
    def test_zero_dose_leaves_phosphate_and_alkalinity_unchanged(self) -> None:
        """Zero ferric dose contributes no reaction or alkalinity rate.

        Both bound component rates remain unchanged without an iron input.
        """
        rates = _rates(0.0, 500.0, 2000.0)

        assert float(rates[ASM2D_SCHEMA.index("s_po4")]) == 0.0
        assert float(rates[ASM2D_SCHEMA.index("s_alk")]) == 0.0

    def test_dose_removes_phosphate_and_consumes_alkalinity(self) -> None:
        """Ferric input lowers phosphate and consumes alkalinity.

        The two reaction products follow the configured dose rate.
        """
        rates = jax.jit(lambda: _rates(20.0, 500.0, 2000.0))()

        assert float(rates[ASM2D_SCHEMA.index("s_po4")]) < 0.0
        assert bool(jnp.isclose(rates[ASM2D_SCHEMA.index("s_alk")], -3.0 * 5.0 / PrecipitationParams().mw_fe))

    def test_dose_rate_scales_with_influent_flow_and_reactor_volume(self) -> None:
        """Dose mass follows influent flow and reactor volume.

        Mixed CSTR flow does not multiply the influent-proportional dose.
        """
        baseline = _rates(20.0, 500.0, 2000.0)
        double_flow = _rates(20.0, 1000.0, 2000.0)
        double_volume = _rates(20.0, 500.0, 4000.0)

        assert jnp.allclose(double_flow, 2.0 * baseline)
        assert jnp.allclose(double_volume, 0.5 * baseline, atol=1e-4)

    def test_precipitation_time_preserves_dose_rate_units(self) -> None:
        """Contact time preserves dose-rate units at both precipitation limits.

        Dose-limited rates stay constant while cap-limited removal reaches the floor.
        """
        short_time = 0.01
        long_time = 0.04
        capacity_limited_short = _phosphate_rate(20.0, 0.1, short_time)
        capacity_limited_long = _phosphate_rate(20.0, 0.1, long_time)
        concentration_capped_short = _phosphate_rate(1000.0, 0.1, short_time)
        concentration_capped_long = _phosphate_rate(1000.0, 0.1, long_time)

        assert jnp.isclose(capacity_limited_short, capacity_limited_long)
        assert jnp.isclose(concentration_capped_short * short_time, concentration_capped_long * long_time)
        assert jnp.isclose(0.1 + concentration_capped_short * short_time, PrecipitationParams().p_min, atol=1e-6)

        excess_dose = _rates(1000.0, 500.0, 2000.0, phosphate=0.1, precipitation_time_h=short_time)
        assert jnp.isclose(
            excess_dose[ASM2D_SCHEMA.index("s_alk")], -3.0 * 250.0 / PrecipitationParams().mw_fe
        )
