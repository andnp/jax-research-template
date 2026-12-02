"""Benchmark pump and air-scour energy equations using stated assumptions."""

import jax


def membrane_energy(
    tmp: jax.Array,
    permeate_flow: jax.Array,
    dt: float,
    pump_efficiency: float,
    scour_kw_per_m2: float,
    area: float,
    air_scour: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    pump_kwh = tmp * permeate_flow * dt / pump_efficiency / 3.6e6
    scour_kwh = scour_kw_per_m2 * area * air_scour * dt
    return pump_kwh, scour_kwh
