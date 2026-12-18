import jax
import jax.numpy as jnp
from process_control.disturbances.generator import DisturbanceState
from process_control_benchmarks.chlorine.composition import DIURNAL_TEMPERATURE_C, ChlorineInfluentState
from process_control_benchmarks.chlorine.config import ChlorineBenchmarkConfig
from process_control_benchmarks.chlorine.scenario import advance_scenario, default_scenario_params, initial_exogenous
from process_control_benchmarks.chlorine.schema import chlorine_schema


def test_chlorine_scenario_emits_one_influent_stream_truth() -> None:
    """
    Emit flow and water constituents together in the canonical influent stream.
    The dose path will use that same stream flow at the first contact segment.
    """
    config = ChlorineBenchmarkConfig()
    params = default_scenario_params(config)
    initial = initial_exogenous(params)["influent"]
    result = advance_scenario(
        config,
        params,
        ChlorineInfluentState.create(),
        DisturbanceState.create(config.disturbance_specs, jax.random.key(0), config.disturbance_slot_count),
        jnp.asarray(0, dtype=jnp.int32),
        jax.random.PRNGKey(17),
    )

    assert set(result.exogenous) == {"influent"}
    assert set(result.exogenous["influent"]) == {"flow", "components", "temperature_k", "pressure_pa"}
    assert initial["components"].shape == (len(chlorine_schema().names),)
    assert initial["temperature_k"] == DIURNAL_TEMPERATURE_C + 273.15
    assert result.exogenous["influent"]["temperature_k"] == initial["temperature_k"]
