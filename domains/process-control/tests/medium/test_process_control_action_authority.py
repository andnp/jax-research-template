import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_control_benchmarks.environment import Environment
from process_control_benchmarks.registry import create_environment, get_benchmark_entry


@pytest.mark.parametrize(
    ("name", "channel", "delivery", "response", "direction"),
    [
        ("equalization_tank", 0, "outlet_volume", "true_level", -1),
        ("ph_neutralization", 0, "realized_dose", "reference_ph_1", 1),
        ("dewatering", 1, "throughput", "tank_level", -1),
    ],
)
def test_action_changes_delivery_and_plant(name: str, channel: int, delivery: str, response: str, direction: int):
    """Branch identical trajectories after one shared interval.

    Paired keys isolate the command from disturbances and instrument noise.
    """
    entry = get_benchmark_entry(name)
    with jax.enable_x64(entry.requires_x64):
        env = create_environment(entry, {})
        assert isinstance(env, Environment)
        params = env.default_params()
        _, initial = env.reset(jax.random.key(11), params)
        low, high = jnp.asarray(env.action_space.low), jnp.asarray(env.action_space.high)
        baseline = jnp.tile((low + high) / 2, (6, 1))
        keys = jax.random.split(jax.random.key(12), len(baseline))

        def run(actions: jax.Array):
            def step(state: object, pair: tuple[jax.Array, jax.Array]):
                key, action = pair
                _, following, _, done, info = env.step(key, state, action, params)
                healthy = (
                    info["plant_valid"] & info["sensors_valid"] & info["exogenous_valid"]
                    & ~info["held_last_good"] & (info["integration_status"] == 0) & ~done
                )
                return following, (info[delivery].sum(), info[response], healthy)

            return jax.lax.scan(step, initial, (keys, actions))[1]

        branches = jnp.stack([baseline.at[1:, channel].set(value) for value in (low[channel], high[channel])])
        delivered, measured, healthy = jax.jit(jax.vmap(run))(branches)

    assert np.all(healthy)
    np.testing.assert_allclose(delivered[0, 0], delivered[1, 0])
    np.testing.assert_allclose(measured[0, 0], measured[1, 0])
    assert np.any(delivered[1, 1:] > delivered[0, 1:])
    assert np.any(direction * (measured[1, 1:] - measured[0, 1:]) > 0)
