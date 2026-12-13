from dataclasses import replace

import jax
import jax.numpy as jnp
from process_control.instrumentation import ResponseAnalyzerInstrument, ResponseAnalyzerParams
from process_control_benchmarks.ph_neutralization.instruments import (
    PumpInstrumentParams,
    MeteringPumpInstrument,
    _ph_analyzer,
    _ph_read,
)
from process_control_benchmarks.ph_neutralization.config import PhNeutralizationConfig


def test_pump_adapter_delays_the_delivered_rate() -> None:
    """
    The pump adapter separates commanded output from the dose delivered through its line delay.
    """
    adapter = MeteringPumpInstrument(dt=1.0, max_delay=0.75)
    params = PumpInstrumentParams(jnp.asarray(2.1), jnp.asarray(1000.0), jnp.asarray(0.75))
    state = adapter.reset(jnp.asarray(0.0), params)
    state, first = adapter.apply(state, jnp.asarray(0.8), params, jnp.asarray(1.0))
    state, second = adapter.apply(state, jnp.asarray(0.8), params, jnp.asarray(1.0))

    assert jnp.allclose(first, 12.0)
    assert jnp.allclose(second, 48.0)
    assert jnp.allclose(adapter.output(state), 48.0)


def test_pump_adapter_rejects_delays_above_its_static_history_limit() -> None:
    """
    A delay within the reserved history changes delivery timing; an excessive delay is non-finite.
    """
    adapter = MeteringPumpInstrument(dt=1.0, max_delay=0.75)
    initial = jnp.asarray(0.0)
    command = jnp.asarray(0.8)
    nominal = PumpInstrumentParams(jnp.asarray(2.1), jnp.asarray(1000.0), jnp.asarray(0.75))
    shorter = replace(nominal, delay=jnp.asarray(0.25))
    excessive = replace(nominal, delay=jnp.asarray(1.0))
    state = adapter.reset(initial, nominal)

    _, nominal_delivery = adapter.apply(state, command, nominal, jnp.asarray(1.0))
    _, shorter_delivery = adapter.apply(state, command, shorter, jnp.asarray(1.0))
    _, excessive_delivery = adapter.apply(state, command, excessive, jnp.asarray(1.0))

    assert jnp.allclose(nominal_delivery, 12.0)
    assert jnp.allclose(shorter_delivery, 36.0)
    assert not jnp.isfinite(excessive_delivery)


def test_ph_adapter_reset_applies_range_and_noise_uses_the_sample_key() -> None:
    """
    Reset clips a pH reading to range and sampled noise is reproducible from its key.
    """
    adapter = ResponseAnalyzerInstrument(order=0, noise_period_h=0.25)
    params = ResponseAnalyzerParams(jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(14.0), jnp.asarray(0.5), jnp.asarray(0.0))
    first_state = adapter.reset(jnp.asarray(7.0), jax.random.key(1), params)
    assert adapter.reading(first_state) == 7.0
    _, ranged = adapter.sample(
        first_state, jnp.asarray(15.0), params, jnp.asarray(0.25), jax.random.key(5)
    )
    assert ranged == 14.0

    reset_state = adapter.reset(jnp.asarray(7.0), jax.random.key(2), params)
    first, first_reading = adapter.sample(
        reset_state, jnp.asarray(7.0), params, jnp.asarray(0.25), jax.random.key(3)
    )
    repeated_state = adapter.reset(jnp.asarray(7.0), jax.random.key(2), params)
    repeated, repeated_reading = adapter.sample(
        repeated_state, jnp.asarray(7.0), params, jnp.asarray(0.25), jax.random.key(3)
    )
    _, distinct_reading = adapter.sample(
        reset_state, jnp.asarray(7.0), params, jnp.asarray(0.25), jax.random.key(4)
    )

    assert jnp.array_equal(first.reading, repeated.reading)
    assert jnp.array_equal(first_reading, repeated_reading)
    assert not jnp.array_equal(first_reading, distinct_reading)
    assert jnp.all((first_reading >= 0.0) & (first_reading <= 14.0))


def test_ph_reset_clips_out_of_range_truth() -> None:
    """
    Sensor reset applies the same measuring range as later samples.
    """
    adapter = ResponseAnalyzerInstrument()
    params = ResponseAnalyzerParams(jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(14.0), jnp.asarray(0.0), jnp.asarray(0.0))

    state = adapter.reset(jnp.asarray(15.0), jax.random.PRNGKey(9), params)

    assert adapter.reading(state) == 14.0


def test_invalid_carbonate_speciation_produces_invalid_sensor_reading() -> None:
    """
    A failed carbonate solve cannot masquerade as a valid pH measurement.
    """
    read = _ph_read(_ph_analyzer(PhNeutralizationConfig()), "stage_1")
    invalid_invariants = jnp.asarray((1.0, -1.0))

    result = read(
        {"stage_1": invalid_invariants},
        {},
        {"temperature_c": jnp.asarray(25.0)},
        None,
    )

    assert not jnp.isfinite(result)
