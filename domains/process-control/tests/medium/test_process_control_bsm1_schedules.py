from collections.abc import Mapping

import jax
import jax.numpy as jnp
from process_control.benchmarks.bsm1 import BSM1Config, SeasonalTemperature, bsm1_action_space, default_bsm1_drives, make_bsm1_benchmark
from process_control.control_slots.sources import Schedule


def _temperature_based_wastage(time: jax.Array, context: Mapping[str, jax.Array]) -> jax.Array:
    del time
    return context["temperature"] / 2.0


def test_wastage_schedule_receives_plant_temperature() -> None:
    """A scheduled wastage command reads the same wastewater temperature as the plant."""
    drives = default_bsm1_drives()
    drives["q_w"] = Schedule(_temperature_based_wastage)
    config = BSM1Config(
        drives=drives,
        temperature=SeasonalTemperature(mean=18.0, amplitude=0.0),
        control_interval=1.0 / 180.0,
        intervals_per_step=1,
        substeps=1,
    )

    with jax.enable_x64(True):
        action_space = bsm1_action_space(config)
        reset, step = make_bsm1_benchmark(config)
        state, _ = reset(jax.random.key(1))
        action = (action_space.low + action_space.high) / 2.0
        state, _, _, _, first_info = step(state, action, jax.random.key(2))
        _, _, _, _, info = step(state, action, jax.random.key(3))

    assert jnp.isclose(first_info["q_w"], 9.0)
    assert jnp.isclose(info["q_w"], 9.0)
