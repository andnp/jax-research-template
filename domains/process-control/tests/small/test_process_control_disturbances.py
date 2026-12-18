import jax
import jax.numpy as jnp
from process_control.disturbances.types import (
    DISTURBANCE_DEMAND_SLUG,
    DISTURBANCE_NONE,
    DISTURBANCE_RAIN_STORM,
    apply_disturbance_type,
    demand_slug,
    rain_storm,
)
from process_control.transport import Transport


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

