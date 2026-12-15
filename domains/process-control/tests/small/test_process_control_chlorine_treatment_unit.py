import jax
import jax.numpy as jnp
from process_control.fields import Phase, PrescribedContext
from process_control.streams import Stream
from process_control.units.chlorine_demand import CHLORINE_BULK_DECAY_RATE
from process_control.units.chlorine_treatment import (
    CHLORINE_DOSE_INPUT,
    ChlorineBulkDecaySource,
    ChlorineDoseTreatment,
    ChlorineDoseTreatmentParams,
)
from process_control.units.coagulation import drinking_water_schema
from process_control.units.contract import unit_outlets


def _feed() -> tuple[ChlorineDoseTreatment, ChlorineDoseTreatmentParams, Stream]:
    schema = drinking_water_schema()
    unit = ChlorineDoseTreatment(schema, PrescribedContext(pressure_pa=101_325.0))
    feed = Stream(
        flow=jnp.asarray(200.0),
        components=jnp.asarray([0.1, 3.0, 0.0]),
        temperature_k=jnp.asarray(293.15),
        pressure_pa=jnp.asarray(101_325.0),
        schema=schema,
        phase=Phase.LIQUID,
    )
    return unit, ChlorineDoseTreatmentParams(), feed


def test_dose_applies_instantaneous_permeate_demand() -> None:
    """The dose-point residual is chlorine dose less TSS and DOC demand."""
    unit, params, feed = _feed()
    out = unit_outlets(
        unit,
        None,
        {"feed": feed},
        {CHLORINE_DOSE_INPUT: jnp.asarray(2.0), "temperature_k": feed.temperature_k},
        params,
    )["out"]

    assert jnp.allclose(out.components[2], 2.0 - (0.1 * 0.02 + 3.0 * 0.4))


def test_dose_floors_negative_residual_and_preserves_stream_context() -> None:
    """Demand above the applied dose leaves zero residual without changing flow."""
    unit, params, feed = _feed()
    out = unit_outlets(
        unit,
        None,
        {"feed": feed},
        {CHLORINE_DOSE_INPUT: jnp.asarray(0.5), "temperature_k": feed.temperature_k},
        params,
    )["out"]

    assert jnp.allclose(out.components[2], 0.0)
    assert jnp.allclose(out.flow, feed.flow)
    assert jnp.allclose(out.temperature_k, feed.temperature_k)
    assert jnp.allclose(out.pressure_pa, feed.pressure_pa)


def test_dose_unit_is_jit_compatible() -> None:
    """The stateless dose stage evaluates in a compiled Flowsheet call."""
    unit, params, feed = _feed()

    def run(dose: jax.Array) -> jax.Array:
        return unit_outlets(
            unit,
            None,
            {"feed": feed},
            {CHLORINE_DOSE_INPUT: dose, "temperature_k": feed.temperature_k},
            params,
        )["out"].components

    assert jnp.all(jnp.isfinite(jax.jit(run)(jnp.asarray(2.0))))


def test_contact_basin_source_applies_only_bulk_decay() -> None:
    """The basin source has only the configured first-order chlorine loss."""
    source = ChlorineBulkDecaySource(drinking_water_schema())
    state = jnp.asarray([0.0, 0.0, 1.5])
    total = jnp.zeros_like(state)
    result = source.add_to(
        total,
        state,
        {CHLORINE_BULK_DECAY_RATE: jnp.asarray(0.3)},
        jnp.asarray(293.15),
        jnp.asarray(200.0),
        jnp.asarray(200.0),
    )

    assert jnp.allclose(result, jnp.asarray([0.0, 0.0, -0.45]))
