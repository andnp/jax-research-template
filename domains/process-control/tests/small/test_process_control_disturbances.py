from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.disturbances.events import add_event, apply_active, create_empty
from process_control.disturbances.types import (
    DISTURBANCE_DEMAND_SLUG,
    DISTURBANCE_NONE,
    DISTURBANCE_RAIN_STORM,
    apply_disturbance_type,
    demand_slug,
    rain_storm,
)
from process_control.scenarios.pulse_train import PulseTrainParams
from process_control.transport import Transport
from process_control_benchmarks.equalization_tank import EqualizationTankConfig, make_equalization_environment
from process_control_benchmarks.ph_neutralization.config import PhNeutralizationConfig
from process_control_benchmarks.ph_neutralization.environment import make_ph_neutralization_environment


class TestDisturbanceTypes:
    def test_demand_slug_adds_to_demand(self) -> None:
        transport = Transport.create(flow=50.0, chlorine_residual=1.0, demand=0.5)
        result = demand_slug(transport, jnp.array(2.0))

        assert jnp.allclose(result.composition.ammonia, jnp.array(0.2))
        assert jnp.allclose(result.composition.turbidity, jnp.array(4.0))
        assert jnp.allclose(result.composition.organics, jnp.array(1.0))
        assert float(result.composition.demand) > float(transport.composition.demand)
        assert jnp.allclose(result.hydraulics.flow, transport.hydraulics.flow)
        assert jnp.allclose(result.composition.chlorine_residual, transport.composition.chlorine_residual)

    def test_rain_storm_increases_flow_and_demand(self) -> None:
        transport = Transport.create(flow=50.0, chlorine_residual=1.0, demand=0.5)
        result = rain_storm(transport, jnp.array(3.0))

        assert jnp.allclose(result.hydraulics.flow, jnp.array(80.0))
        assert jnp.allclose(result.composition.turbidity, jnp.array(45.0))

    def test_rain_storm_dilutes_residual(self) -> None:
        transport = Transport.create(flow=50.0, chlorine_residual=2.0, demand=0.5)
        result = rain_storm(transport, jnp.array(5.0))

        expected_residual = 2.0 * (50.0 / (50.0 + 50.0))
        assert jnp.allclose(result.composition.chlorine_residual, jnp.array(expected_residual))
        assert float(result.composition.chlorine_residual) < float(transport.composition.chlorine_residual)

    def test_zero_magnitude_at_zero_flow_is_finite_no_op(self) -> None:
        transport = Transport.create(
            flow=0.0,
            chlorine_residual=2.0,
            demand=0.5,
            ammonia=0.4,
            turbidity=1.0,
            organics=0.8,
        )

        result = rain_storm(transport, jnp.array(0.0))

        assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(result))
        assert jnp.allclose(result.hydraulics.flow, transport.hydraulics.flow)
        assert jnp.allclose(result.composition.chlorine_residual, transport.composition.chlorine_residual)
        assert jnp.allclose(result.composition.ammonia, transport.composition.ammonia)
        assert jnp.allclose(result.composition.turbidity, transport.composition.turbidity)
        assert jnp.allclose(result.composition.organics, transport.composition.organics)

    def test_storm_at_zero_and_near_zero_flow_is_finite_under_jit(self) -> None:
        jit_rain_storm = jax.jit(rain_storm)

        for flow, magnitude in ((0.0, 1.0), (1e-12, 0.0), (1e-12, 1e-12)):
            transport = Transport.create(flow=flow, chlorine_residual=2.0, demand=0.5)
            result = jit_rain_storm(transport, jnp.array(magnitude))

            assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(result))

    def test_apply_disturbance_type_dispatches_correctly(self) -> None:
        transport = Transport.create(flow=60.0, chlorine_residual=1.5, demand=0.3)
        mag = jnp.array(1.0)

        none_result = apply_disturbance_type(transport, jnp.array(DISTURBANCE_NONE), mag)
        assert jnp.allclose(none_result.composition.demand, transport.composition.demand)
        assert jnp.allclose(none_result.hydraulics.flow, transport.hydraulics.flow)

        slug_result = apply_disturbance_type(transport, jnp.array(DISTURBANCE_DEMAND_SLUG), mag)
        expected_slug = demand_slug(transport, mag)
        assert jnp.allclose(slug_result.composition.ammonia, expected_slug.composition.ammonia)

        storm_result = apply_disturbance_type(transport, jnp.array(DISTURBANCE_RAIN_STORM), mag)
        expected_storm = rain_storm(transport, mag)
        assert jnp.allclose(storm_result.hydraulics.flow, expected_storm.hydraulics.flow)
        assert jnp.allclose(storm_result.composition.turbidity, expected_storm.composition.turbidity)


class TestDisturbanceSchedule:
    def test_create_empty_schedule(self) -> None:
        schedule = create_empty(8)

        assert schedule.start_steps.shape == (8,)
        assert schedule.end_steps.shape == (8,)
        assert schedule.magnitudes.shape == (8,)
        assert schedule.type_ids.shape == (8,)
        assert int(schedule.count) == 0

    def test_add_event(self) -> None:
        schedule = create_empty(8)
        schedule = add_event(schedule, start_step=5, end_step=10, magnitude=2.0, type_id=DISTURBANCE_DEMAND_SLUG)

        assert int(schedule.count) == 1

    def test_active_disturbance_applied(self) -> None:
        transport = Transport.create(flow=50.0, chlorine_residual=1.0, demand=0.5)
        schedule = create_empty(8)
        schedule = add_event(schedule, start_step=0, end_step=10, magnitude=2.0, type_id=DISTURBANCE_DEMAND_SLUG)

        result = apply_active(schedule, transport, jnp.array(5, dtype=jnp.int32))

        assert float(result.composition.ammonia) > float(transport.composition.ammonia)

    def test_inactive_disturbance_not_applied(self) -> None:
        transport = Transport.create(flow=50.0, chlorine_residual=1.0, demand=0.5)
        schedule = create_empty(8)
        schedule = add_event(schedule, start_step=20, end_step=30, magnitude=2.0, type_id=DISTURBANCE_DEMAND_SLUG)

        result = apply_active(schedule, transport, jnp.array(5, dtype=jnp.int32))

        assert jnp.allclose(result.composition.ammonia, transport.composition.ammonia)

    def test_ph_config_applies_rain_event_to_inlet_flow(self) -> None:
        """A configured rain storm adds 10 * magnitude L/min to the pH process's inlet flow; without it flow is unchanged.

        Demand-slug events change composition fields the pH benchmark does not use, so only flow-affecting
        disturbances reach it.
        """
        nominal_config = PhNeutralizationConfig(
            flow_amplitude=0.0,
            min_flow=50.0,
            max_flow=50.0,
            flow_drift_scale=0.0,
            flow_slug=PulseTrainParams(0.0, 1.0, 0.0, 0.0),
            flow_noise_std=0.0,
        )
        disturbed_config = replace(nominal_config, disturbance_events=((0, 1, 1.0, DISTURBANCE_RAIN_STORM),))
        nominal_env = make_ph_neutralization_environment(nominal_config)
        disturbed_env = make_ph_neutralization_environment(disturbed_config)
        reset_key, step_key = jax.random.split(jax.random.PRNGKey(8))
        nominal_params = nominal_env.default_params()
        disturbed_params = disturbed_env.default_params()
        _, nominal_state = nominal_env.reset(reset_key, nominal_params)
        _, disturbed_state = disturbed_env.reset(reset_key, disturbed_params)

        _, _, _, _, nominal_info = nominal_env.step(step_key, nominal_state, jnp.array([0.5, 0.2]), nominal_params)
        _, _, _, _, disturbed_info = disturbed_env.step(step_key, disturbed_state, jnp.array([0.5, 0.2]), disturbed_params)

        assert nominal_info["flow"] == pytest.approx(50.0)
        assert disturbed_info["flow"] == pytest.approx(60.0)
        assert nominal_info["event_flow"] == pytest.approx(0.0)
        assert disturbed_info["event_flow"] == pytest.approx(10.0)

    def test_equalization_config_applies_rain_event_to_inlet(self) -> None:
        """Configured rain disturbances reach the equalization inlet flow."""
        common = dict(
            diurnal_amplitude=0.0,
            mean_flow=75.0,
            min_flow=75.0,
            max_flow=75.0,
            demand_noise_std=0.0,
            drift_scale=0.0,
            level_noise_std=0.0,
            level_t90=0.0,
            pump_max_ramp_rate=1_000.0,
        )
        nominal_config = EqualizationTankConfig(**common)
        disturbed_config = EqualizationTankConfig(
            **common,
            disturbance_events=((0, 1, 1.0, DISTURBANCE_RAIN_STORM),),
        )
        nominal_env = make_equalization_environment(nominal_config)
        disturbed_env = make_equalization_environment(disturbed_config)
        reset_key, step_key = jax.random.split(jax.random.PRNGKey(9))
        nominal_params = nominal_env.default_params()
        disturbed_params = disturbed_env.default_params()
        _, nominal_state = nominal_env.reset(reset_key, nominal_params)
        _, disturbed_state = disturbed_env.reset(reset_key, disturbed_params)

        _, _, _, _, nominal_info = nominal_env.step(
            step_key, nominal_state, jnp.array([75.0]), nominal_params
        )
        _, _, _, _, disturbed_info = disturbed_env.step(
            step_key, disturbed_state, jnp.array([75.0]), disturbed_params
        )

        assert disturbed_info["inlet_flow"] > nominal_info["inlet_flow"]

