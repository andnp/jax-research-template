from dataclasses import replace
from datetime import UTC, datetime, timedelta

import jax
import jax.numpy as jnp
import polars as pl
import pytest
from process_control.historian import HistorianMap, MaskPredicate, TagBinding, load_historian
from process_control.model import Handle, StepStatus
from process_control.sysid.calibration_residuals import replay_rmse_sum
from process_control.sysid.resampling import ResamplingMethod
from process_control.sysid.runner import replay_bound_model
from process_control.sysid.trace import SamplingKind
from process_control_benchmarks.equalization_tank import EqualizationTankConfig, make_equalization_environment


def test_historian_round_trip_matches_bound_model_scan() -> None:
    """Replay irregular historian rows exactly as a direct bound-model scan.

    A gap, out-of-range flow, bucket-last integer modes, and JIT execution stay aligned.
    """
    start = datetime(2024, 1, 1, tzinfo=UTC)
    frame = pl.DataFrame(
        {
            "time": [start, start + timedelta(minutes=7, seconds=30), start + timedelta(minutes=30)],
            "inlet_flow": [50.0, 75.0, 250.0],
            "components": [1.0, 1.0, 1.0],
            "inlet_temperature": [293.15, 293.15, 293.15],
            "inlet_pressure": [101_325.0, 101_325.0, 101_325.0],
            "temperature": [293.15, 293.15, 293.15],
            "outlet": [50.0, 75.0, 100.0],
            "recorded_level": [2.5, 2.6, 2.7],
            "mode_a": [1, 4, 2],
            "mode_b": [1, 0, 3],
        }
    )
    mapping = HistorianMap(
        "time",
        900.0,
        (
            TagBinding("inlet_flow", "m3/h", "exogenous.inlet.flow", "m3/h"),
            TagBinding(
                "components", "kg/m3", "exogenous.inlet.components", "kg/m3", element_index=(0,)
            ),
            TagBinding("inlet_temperature", "K", "exogenous.inlet.temperature_k", "K"),
            TagBinding("inlet_pressure", "Pa", "exogenous.inlet.pressure_pa", "Pa"),
            TagBinding("temperature", "K", "exogenous.temperature", "K"),
            TagBinding("outlet", "m3/h", "action.outlet", "m3/h"),
            TagBinding("recorded_level", "m", "sensor.level", "m"),
            TagBinding("mode_a", "integer mode", mode=True, aggregation=ResamplingMethod.BUCKET_LAST),
            TagBinding("mode_b", "integer mode", mode=True, aggregation=ResamplingMethod.BUCKET_LAST),
        ),
    )
    predicates = (
        MaskPredicate("mode_a_shutdown", "in", "mode_a", values=(4, 2, 0)),
        MaskPredicate("mode_b_idle", "in", "mode_b", values=(0, 2)),
    )
    environment = make_equalization_environment(EqualizationTankConfig(level_noise_std=0.0))
    model = environment.model
    trace = load_historian(frame, mapping, model.specs, predicates)
    params = model.default_params()
    key = jax.random.key(19)

    mismatch_model = replace(model, control_period=2.0 / 60.0)
    mismatch_trace = load_historian(
        frame,
        replace(mapping, sample_period=2.0),
        model.specs,
        predicates,
    )
    with pytest.raises(ValueError, match=r"sample_period.*2 s.*control_period.*0\.0333333 h"):
        replay_bound_model(mismatch_model, params, mismatch_trace, key)

    assert trace.n_steps == 3
    assert jnp.array_equal(trace.arrays.masks["observed:inlet_flow"], jnp.array([True, False, True]))
    assert jnp.array_equal(trace.channels["mode_a"], jnp.array([4.0, 4.0, 2.0]))
    assert jnp.array_equal(trace.arrays.masks["mode_a_shutdown"], jnp.array([True, False, True]))
    assert jnp.array_equal(trace.arrays.masks["mode_b_idle"], jnp.array([True, False, False]))
    inlet = trace.arrays.exogenous["inlet"]
    assert isinstance(inlet, dict)
    assert jnp.array_equal(inlet["flow"], jnp.array([62.5, 62.5, 250.0]))
    signal_specs = trace.schema.controls + trace.schema.disturbances + trace.schema.measurements + trace.schema.actuators
    flow_column = next(index for index, spec in enumerate(signal_specs) if spec.name == "inlet_flow")
    assert not trace.arrays.in_bounds[2, flow_column]

    def direct_scan():
        def first_sample(value: jax.Array) -> jax.Array:
            return value[0]

        first = jax.tree.map(first_sample, trace.arrays.exogenous)
        handle, _, _ = model.init(jax.random.fold_in(key, 0), params, first)
        indices = jnp.arange(trace.n_steps, dtype=jnp.int32)

        def step(
            carry: Handle,
            row: tuple[jax.Array, dict[str, object], dict[str, jax.Array]],
        ) -> tuple[Handle, tuple[dict[str, jax.Array], StepStatus]]:
            index, exogenous, actions = row
            next_handle, sensors, status = model.step(
                carry,
                actions,
                exogenous,
                jax.random.fold_in(key, index + 1),
                params,
            )
            return next_handle, (sensors, status)

        return jax.lax.scan(
            step,
            handle,
            (indices, trace.arrays.exogenous, trace.arrays.actions),
        )

    result = replay_bound_model(model, params, trace, key)
    level = result.arrays.predicted_sensors["level"]
    assert result.arrays.failure_count == 0
    assert not jnp.any(result.arrays.status.held_last_good)
    assert not bool(result.arrays.status.exogenous_in_range[2])
    assert jnp.all(jnp.isfinite(level))
    assert jnp.isfinite(
        replay_rmse_sum(
            level[:, None],
            jnp.ones((level.shape[0], 1), dtype=bool),
            failure_count=result.arrays.failure_count,
        )
    )
    assert result.arrays.status.substep_sensors == {}
    _, (expected_sensors, expected_status) = direct_scan()
    for actual, expected in zip(
        jax.tree.leaves(result.arrays.predicted_sensors),
        jax.tree.leaves(expected_sensors),
        strict=True,
    ):
        assert jnp.array_equal(actual, expected)
    for actual, expected in zip(
        jax.tree.leaves(result.arrays.status),
        jax.tree.leaves(expected_status),
        strict=True,
    ):
        assert jnp.array_equal(actual, expected)

    bucket_mapping = replace(
        mapping,
        bindings=tuple(
            replace(binding, sampling_kind=SamplingKind.BUCKET)
            if binding.target == "sensor.level"
            else binding
            for binding in mapping.bindings
        ),
    )
    bucket_trace = load_historian(frame, bucket_mapping, model.specs, predicates)
    bucket_result = replay_bound_model(model, params, bucket_trace, key)
    assert bucket_result.arrays.status.substep_sensors["level"].shape == (
        bucket_trace.n_steps,
        model.substeps,
    )

    compiled_result = jax.jit(
        lambda: replay_bound_model(model, params, trace, key).arrays
    )()
    _, (compiled_sensors, compiled_status) = jax.jit(direct_scan)()
    for actual, expected in zip(
        jax.tree.leaves(compiled_result.predicted_sensors),
        jax.tree.leaves(compiled_sensors),
        strict=True,
    ):
        assert jnp.array_equal(actual, expected)
    for actual, expected in zip(
        jax.tree.leaves(compiled_result.status),
        jax.tree.leaves(compiled_status),
        strict=True,
    ):
        assert jnp.array_equal(actual, expected)
