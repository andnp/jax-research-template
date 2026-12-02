import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass


@jax_dataclass
class DewateringTankState:
    volume: jax.Array
    solids: jax.Array


@jax_dataclass
class DewateringTankMix:
    state: DewateringTankState
    tss: jax.Array


@jax_dataclass
class DewateringTankResult:
    state: DewateringTankState
    overflow_volume: jax.Array
    overflow_solids: jax.Array


def add_inflow(
    state: DewateringTankState,
    inflow_tss: jax.Array,
    inflow: jax.Array,
    dt: jax.Array,
) -> DewateringTankMix:
    volume = state.volume + inflow * dt
    solids = state.solids + inflow_tss * inflow * dt / 1e3
    tss = 1e3 * solids / volume
    return DewateringTankMix(DewateringTankState(volume, solids), tss)


def remove_throughput(
    mixed: DewateringTankMix,
    throughput: jax.Array,
    max_volume: jax.Array,
    dt: jax.Array,
) -> DewateringTankResult:
    volume = mixed.state.volume - throughput * dt
    solids = mixed.state.solids - mixed.tss * throughput * dt / 1e3
    overflow_volume = jnp.maximum(volume - max_volume, 0.0)
    overflow_solids = mixed.tss * overflow_volume / 1e3
    final = DewateringTankState(volume - overflow_volume, solids - overflow_solids)
    return DewateringTankResult(final, overflow_volume, overflow_solids)
