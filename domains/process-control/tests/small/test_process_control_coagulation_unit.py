import jax
import jax.numpy as jnp
from process_control.fields import Phase, PrescribedContext
from process_control.streams import Stream
from process_control.units.coagulation import CoagulationUnit, CoagulationUnitParams, drinking_water_schema
from process_control.units.contract import unit_outlets


def _feed() -> tuple[CoagulationUnit, CoagulationUnitParams, Stream]:
    schema = drinking_water_schema()
    unit = CoagulationUnit(schema, PrescribedContext(pressure_pa=101_325.0))
    feed = Stream(
        flow=jnp.asarray(200.0),
        components=jnp.asarray([25.0, 4.0, 0.0]),
        temperature_k=jnp.asarray(293.15),
        pressure_pa=jnp.asarray(101_325.0),
        schema=schema,
        phase=Phase.LIQUID,
    )
    return unit, CoagulationUnitParams(), feed


def test_coagulation_reduces_tss_and_doc() -> None:
    """The shared response removes particulate TSS and soluble DOC at dose."""
    unit, params, feed = _feed()
    out = unit_outlets(
        unit,
        None,
        {"feed": feed},
        {"turbidity": jnp.asarray(10.0), "coagulant_dose": jnp.asarray(30.0), "temperature_k": feed.temperature_k},
        params,
    )["out"]

    assert float(out.components[0]) < float(feed.components[0])
    assert float(out.components[1]) < float(feed.components[1])


def test_coagulation_preserves_flow_and_context() -> None:
    """Coagulation changes composition while preserving hydraulic flow and boundary conditions."""
    unit, params, feed = _feed()
    out = unit_outlets(
        unit,
        None,
        {"feed": feed},
        {"turbidity": jnp.asarray(10.0), "coagulant_dose": jnp.asarray(30.0), "temperature_k": feed.temperature_k},
        params,
    )["out"]

    assert jnp.allclose(out.flow, feed.flow)
    assert jnp.allclose(out.temperature_k, feed.temperature_k)
    assert jnp.allclose(out.pressure_pa, feed.pressure_pa)


def test_coagulation_outlets_are_jit_compatible() -> None:
    """The stateless unit evaluates through the shared outlet helper under JIT."""
    unit, params, feed = _feed()

    def run(turbidity: jax.Array, dose: jax.Array) -> jax.Array:
        out = unit_outlets(
            unit,
            None,
            {"feed": feed},
            {"turbidity": turbidity, "coagulant_dose": dose, "temperature_k": feed.temperature_k},
            params,
        )["out"]
        return out.components

    result = jax.jit(run)(jnp.asarray(10.0), jnp.asarray(30.0))
    assert jnp.all(jnp.isfinite(result))
