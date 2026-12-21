"""Contracts for exchange and level following between the scrubber sump's active zone and stagnant reserve."""

import jax
import jax.numpy as jnp
from process_control.units.h2s_scrubber.sump import SumpReserveParams, reserve_exchange

ACTIVE_VOLUME_M3 = 100.0
RESERVE_FRACTION = 0.2
RESERVE_VOLUME_M3 = RESERVE_FRACTION / (1.0 - RESERVE_FRACTION) * ACTIVE_VOLUME_M3
EXCHANGE_M3_PER_H = 10.0
STEP_H = 1e-3


def _integrate_zero_net_flow(
    reserve: SumpReserveParams, active_amounts: jax.Array, reserve_amounts: jax.Array, steps: int
) -> tuple[jax.Array, jax.Array]:
    """Euler-integrate exchange with no net volume change, so the active volume stays fixed."""

    def advance(carry: tuple[jax.Array, jax.Array], _: None) -> tuple[tuple[jax.Array, jax.Array], None]:
        active, stored = carry
        exchange = reserve_exchange(
            reserve, jnp.zeros(()), jnp.asarray(ACTIVE_VOLUME_M3), active / ACTIVE_VOLUME_M3, stored
        )
        return (
            (active + exchange.active_amount_rate * STEP_H, stored + exchange.reserve_amount_rate * STEP_H),
            None,
        )

    (active, stored), _ = jax.lax.scan(advance, (active_amounts, reserve_amounts), None, length=steps)
    return active, stored


class TestReserveConservation:
    def test_tracer_amount_is_conserved_while_zones_exchange(self) -> None:
        """Active plus reserve amounts of every species stay fixed when exchange is the only transfer."""
        reserve = SumpReserveParams(RESERVE_FRACTION, EXCHANGE_M3_PER_H)
        active0 = jnp.array([200.0, 50.0, 10.0])
        reserve0 = jnp.array([0.0, 5.0, 30.0])

        active, stored = _integrate_zero_net_flow(reserve, active0, reserve0, steps=2000)

        assert jnp.allclose(active + stored, active0 + reserve0, rtol=1e-5)
        assert not jnp.allclose(stored, reserve0)


class TestReserveRelaxation:
    def test_reserve_and_active_concentrations_relax_with_exchange_time_constant(self) -> None:
        """The concentration difference decays by one e-fold over 1 / (Q_x (1/V_r + 1/V_a)) hours."""
        reserve = SumpReserveParams(RESERVE_FRACTION, EXCHANGE_M3_PER_H)
        active0 = jnp.array([2.0 * ACTIVE_VOLUME_M3])
        reserve0 = jnp.zeros(1)
        time_constant_h = 1.0 / (EXCHANGE_M3_PER_H * (1.0 / RESERVE_VOLUME_M3 + 1.0 / ACTIVE_VOLUME_M3))

        active, stored = _integrate_zero_net_flow(
            reserve, active0, reserve0, steps=round(time_constant_h / STEP_H)
        )

        initial_difference = reserve0[0] / RESERVE_VOLUME_M3 - active0[0] / ACTIVE_VOLUME_M3
        difference = stored[0] / RESERVE_VOLUME_M3 - active[0] / ACTIVE_VOLUME_M3
        assert jnp.allclose(difference / initial_difference, jnp.exp(-1.0), rtol=1e-2)


class TestLevelFollowing:
    def test_filling_takes_fraction_of_net_volume_carrying_active_liquor(self) -> None:
        """A net volume gain moves the reserve's share of it out of the active zone at active concentration."""
        reserve = SumpReserveParams(RESERVE_FRACTION, 0.0)
        exchange = reserve_exchange(
            reserve,
            jnp.asarray(5.0),
            jnp.asarray(ACTIVE_VOLUME_M3),
            jnp.array([2.0]),
            jnp.array([0.5 * RESERVE_VOLUME_M3]),
        )

        assert jnp.allclose(exchange.removed_flow_m3_per_h, 1.0)
        assert jnp.allclose(exchange.active_amount_rate, jnp.array([-2.0]))
        assert jnp.allclose(exchange.reserve_amount_rate, jnp.array([2.0]))

    def test_draining_returns_reserve_liquor_to_the_active_zone(self) -> None:
        """A net volume loss pulls the reserve's share back into the active zone at reserve concentration."""
        reserve = SumpReserveParams(RESERVE_FRACTION, 0.0)
        exchange = reserve_exchange(
            reserve,
            jnp.asarray(-5.0),
            jnp.asarray(ACTIVE_VOLUME_M3),
            jnp.array([2.0]),
            jnp.array([0.5 * RESERVE_VOLUME_M3]),
        )

        assert jnp.allclose(exchange.removed_flow_m3_per_h, -1.0)
        assert jnp.allclose(exchange.active_amount_rate, jnp.array([0.5]))
        assert jnp.allclose(exchange.reserve_amount_rate, jnp.array([-0.5]))


class TestZeroReserve:
    def test_zero_fraction_moves_nothing_even_with_an_exchange_rate(self) -> None:
        """Without reserve volume the exchange rate is inert, so no amount or volume moves."""
        reserve = SumpReserveParams(0.0, EXCHANGE_M3_PER_H)
        exchange = reserve_exchange(
            reserve,
            jnp.asarray(5.0),
            jnp.asarray(ACTIVE_VOLUME_M3),
            jnp.array([2.0]),
            jnp.zeros(1),
        )

        assert jnp.all(exchange.active_amount_rate == 0.0)
        assert jnp.all(exchange.reserve_amount_rate == 0.0)
        assert exchange.removed_flow_m3_per_h == 0.0
