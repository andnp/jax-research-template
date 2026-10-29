import jax
import jax.numpy as jnp
from process_control.controllers.cascade_selector import select_cascade_setpoint


def test_cascade_selector_chooses_the_setpoint_for_each_mode() -> None:
    """Operator and agent modes select their corresponding setpoint under JIT."""
    select = jax.jit(select_cascade_setpoint, static_argnums=(3, 4))

    operator_value = select(jnp.array(9.8), jnp.array(9.5), jnp.array(16), 16, 32)
    agent_value = select(jnp.array(9.8), jnp.array(9.5), jnp.array(32), 16, 32)

    assert jnp.allclose(operator_value, 9.8)
    assert jnp.allclose(agent_value, 9.5)


def test_cascade_selector_rejects_unmapped_modes() -> None:
    """An unmapped selector code produces an invalid signal instead of a guessed source."""
    actual = select_cascade_setpoint(
        jnp.array(9.8), jnp.array(9.5), jnp.array(8), 16, 32
    )

    assert jnp.isnan(actual)
