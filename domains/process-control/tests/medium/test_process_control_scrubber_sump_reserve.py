"""Contracts for the scrubber sump's stagnant reserve on the benchmark plant."""

from dataclasses import replace

import jax
import jax.numpy as jnp
from process_control.controllers.loop_mode import LoopModeCodes
from process_control_benchmarks.h2s_scrubber.config import H2SScrubberConfig
from process_control_benchmarks.h2s_scrubber.environment import make_h2s_scrubber_environment
from process_control_benchmarks.h2s_scrubber.scenario import initial_exogenous

PRE_RESERVE_SENSORS = {
    "bleach_flow": "0x1.051eb80000000p+3",
    "bleach_pump": "0x1.4000000000000p+2",
    "bleach_volume_total": "0x1.051ebc0000000p+1",
    "caustic_flow": "0x1.85ae580000000p-1",
    "caustic_pump": "0x1.82969c0000000p-1",
    "caustic_volume_total": "0x1.9a02dc0000000p-3",
    "energy_total": "0x1.ae06e00000000p-3",
    "gas_flow": "0x1.f400000000000p+8",
    "inlet_h2s": "0x1.9000000000000p+5",
    "level": "0x1.2ff7840000000p-1",
    "makeup_flow": "0x1.4aaab40000000p+4",
    "makeup_volume_total": "0x1.2980020000000p+8",
    "orp": "0x1.4738580000000p+9",
    "outlet_h2s": "0x1.9000000000000p-9",
    "ph": "0x1.4ce8fe0000000p+3",
    "removal": "0x1.fff8000000000p-1",
    "sump_temperature": "0x1.9000000000000p+4",
    "time_fraction": "0x0.0p+0",
    "true_orp": "0x1.3a2f740000000p+9",
    "true_ph": "0x1.5f36820000000p+3",
}


def _run_three_steps() -> dict[str, jax.Array]:
    base = H2SScrubberConfig(loop_modes=LoopModeCodes(remote=32, local=16, manual=(8, 4, 2, 0)))
    config = replace(base, bleach=replace(base.bleach, stop_rpm=1.0))
    environment = make_h2s_scrubber_environment(config)
    params = environment.default_params()
    model = environment.model
    step = jax.jit(model.step)
    exogenous = initial_exogenous(config) | {
        "bleach_mode": jnp.asarray(config.loop_modes.manual[0]),
        "bleach_manual_output": jnp.asarray(5.0),
    }
    key = jax.random.key(41)
    handle, _, _ = model.init(key, params.model_params, exogenous)
    sensors: dict[str, jax.Array] = {}
    for index in range(3):
        handle, sensors, _ = step(
            handle,
            {
                "ph_setpoint": jnp.asarray(config.caustic.setpoint.default),
                "orp_setpoint": jnp.asarray(config.bleach.setpoint.default),
                "makeup_setpoint": jnp.asarray(config.makeup.setpoint.default),
            },
            exogenous,
            jax.random.fold_in(key, index + 1),
            params.model_params,
        )
    return sensors


class TestZeroReserveFraction:
    def test_zero_reserve_reproduces_pre_reserve_trajectory_bitwise(self) -> None:
        """A zero reserve fraction leaves every benchmark sensor bitwise equal to the trajectory recorded before the reserve existed."""
        sensors = _run_three_steps()
        for name, expected in PRE_RESERVE_SENSORS.items():
            assert float(sensors[name]) == float.fromhex(expected), name
