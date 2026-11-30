import jax
import jax.numpy as jnp
from process_control.scenarios.diurnal_phase import diurnal_phase


def test_diurnal_phase_wraps_at_period() -> None:
    """A cycle starts at zero and wraps to zero at its discrete period."""
    steps = jnp.array([0, 3, 7, 8, 11], dtype=jnp.int32)

    phase = diurnal_phase(steps, 8, 8)

    assert jnp.array_equal(phase, jnp.array([0.0, 3 / 8, 7 / 8, 0.0, 3 / 8]))


def test_diurnal_phase_preserves_separate_division_dtype_under_jit() -> None:
    """Modulo uses integer steps while a caller may retain a float32 divisor."""
    step = jnp.array(287, dtype=jnp.int32)
    divisor = jnp.array(288, dtype=jnp.float32)
    expected = (step % 288) / divisor

    phase = jax.jit(diurnal_phase)(step, 288, divisor)

    assert jnp.array_equal(phase, expected)
