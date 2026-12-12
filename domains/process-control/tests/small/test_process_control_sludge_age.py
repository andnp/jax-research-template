import jax
import jax.numpy as jnp
import pytest
from process_control.controllers.sludge_age import dwa_a131_aerobic_sludge_age_days, dwa_a131_wastage_schedule


def test_dwa_a131_temperature_law_matches_published_values() -> None:
    """The 15 °C value and cold multiplier follow KA 2016 Sec. 4 and Kayser 1997, pp. 4-10–4-11."""
    age_15 = dwa_a131_aerobic_sludge_age_days(15.0, 1.7)
    age_14 = dwa_a131_aerobic_sludge_age_days(14.0, 1.7)

    assert age_15 == pytest.approx(1.7 * 1.6 / 0.47)
    assert age_14 / age_15 == pytest.approx(1.103)


def test_wastage_is_inverse_to_target_sludge_age() -> None:
    """Doubling the DWA target age halves the scheduled hourly wastage flow."""
    parameters = (1.7, 385.0 / 24.0, 7.3155, 2.0 / 3.0, 0.0, 1844.6 / 24.0)
    ordinary = dwa_a131_wastage_schedule(*parameters)
    doubled_age = dwa_a131_wastage_schedule(3.4, *parameters[1:])
    context = {"temperature": jnp.asarray(15.0)}

    ordinary_q_w = ordinary.function(jnp.asarray(0.0), context)
    doubled_q_w = doubled_age.function(jnp.asarray(0.0), context)

    assert doubled_q_w == pytest.approx(ordinary_q_w / 2.0)


def test_wastage_schedule_clips_to_handle_limits() -> None:
    """The schedule respects physical q_w limits in both clipping directions."""
    cold_target = dwa_a131_wastage_schedule(100.0, 385.0 / 24.0, 7.3155, 2.0 / 3.0, 1.0, 10.0)
    warm_target = dwa_a131_wastage_schedule(0.1, 385.0 / 24.0, 7.3155, 2.0 / 3.0, 1.0, 10.0)
    context = {"temperature": jnp.asarray(15.0)}

    assert cold_target.function(jnp.asarray(0.0), context) == pytest.approx(1.0)
    assert warm_target.function(jnp.asarray(0.0), context) == pytest.approx(10.0)


def test_wastage_schedule_is_jittable() -> None:
    """The temperature schedule remains a traced JAX computation."""
    schedule = dwa_a131_wastage_schedule(1.7, 385.0 / 24.0, 7.3155, 2.0 / 3.0, 0.0, 1844.6 / 24.0)

    def apply_schedule(temperature: jax.Array) -> jax.Array:
        return jnp.asarray(schedule.function(jnp.asarray(0.0), {"temperature": temperature}))

    result = jax.jit(apply_schedule)(jnp.asarray(15.0))

    assert jnp.isfinite(result)
