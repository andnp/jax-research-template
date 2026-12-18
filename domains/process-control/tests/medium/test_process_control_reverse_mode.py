from collections.abc import Mapping
from typing import Literal

import jax
import jax.numpy as jnp
import pytest
from process_control.event_registry import EventRegistry, RegisteredEvent
from process_control.events import CrossingDirection, EventSpec, EventTolerance
from process_control.fields import LocalField, Phase
from process_control.flowsheet import Node, Port, build_flowsheet
from process_control.integration import (
    DEFAULT_BUDGET,
    GuardedSystem,
    StageResult,
    _advance_impl,
    _replay_accepted_path,
    advance,
    advance_ode,
    full_jvp_diagonal,
    state_check,
)
from process_control.integration_records import AdvanceStatus, IntegrationContext, check_result
from process_control.inventory import HoldupState
from process_control.streams import Stream
from process_control.units.h2s_scrubber.bulk_chlorine_decay import BulkChlorineDecayParams
from process_control.units.h2s_scrubber.chlorine_demand import FreeChlorineDemandParams
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.sulfide_oxidation import oxidation
from process_control.units.h2s_scrubber.sump import advance_sump, sump_concentrations, sump_params, sump_unit
from process_control.units.h2s_scrubber.thiosulfate_oxidation import ThiosulfateOxidationParams
from process_control.units.holdup import load_signal
from process_control_benchmarks.h2s_scrubber.config import H2SScrubberConfig


def test_reverse_mode_differentiates_a_guarded_advance_parameter() -> None:
    """Differentiate a constant rate through the guarded advance to verify the reverse-mode boundary."""
    initial = jnp.asarray((2.0,))
    duration = 1.5

    def derivative(state: jax.Array, rate: jax.Array) -> jax.Array:
        return jnp.full_like(state, rate)

    def final_state(rate: jax.Array) -> jax.Array:
        def slope(state: jax.Array) -> jax.Array:
            return derivative(state, rate)

        result = advance_ode(
            slope,
            lambda state: state,
            initial,
            duration,
            substeps=2,
        )
        return result.state[0]

    gradient = jax.grad(final_state)(jnp.asarray(0.25))

    assert float(gradient) == pytest.approx(duration, abs=1e-6)


def test_rejected_nonfinite_trial_does_not_poison_reverse_gradient() -> None:
    """The discarded full step has a singular RHS branch.

    Reverse mode must follow the accepted two-half-step path and match forward mode.
    """
    initial = jnp.asarray((0.2,))

    def derivative(state: jax.Array) -> jax.Array:
        return jnp.where(state < 1.0, 2.0 * (0.8 - state), jnp.sqrt(1.0 - state))

    def final_state(value: jax.Array) -> jax.Array:
        return advance_ode(derivative, lambda state: state, value, 1.0, substeps=1).state[0]

    primal = advance_ode(derivative, lambda state: state, initial, 1.0, substeps=1)
    reverse = jax.grad(final_state)(initial)
    forward = jax.jacfwd(final_state)(initial)[0]
    epsilon = jnp.asarray(1e-3)
    central = (final_state(initial + epsilon) - final_state(initial - epsilon)) / (2.0 * epsilon)

    assert primal.checks.retries == 1
    assert primal.status == AdvanceStatus.SUCCESS
    assert jnp.isfinite(reverse)
    assert jnp.allclose(reverse, forward, rtol=1e-6, atol=1e-8)
    assert jnp.allclose(reverse, central, rtol=2e-4, atol=3e-5)


def test_reverse_mode_replays_etdrk4_trials() -> None:
    """The accepted-path tangent uses the same ETDRK4 trial implementation.

    Reverse and forward derivatives agree for a traced linear decay rate.
    """
    initial = jnp.asarray((2.0,))

    def final_state(rate: jax.Array) -> jax.Array:
        def derivative(state: jax.Array) -> jax.Array:
            return rate * state

        result = advance_ode(
            derivative,
            lambda state: state,
            initial,
            0.5,
            substeps=2,
            integrator="etdrk4",
        )
        return result.state[0]

    rate = jnp.asarray(-0.4)
    reverse = jax.grad(final_state)(rate)
    forward = jax.jacfwd(final_state)(rate)

    assert jnp.isfinite(reverse)
    assert jnp.allclose(reverse, forward, rtol=1e-6, atol=1e-8)
    assert jnp.allclose(reverse, 0.5 * 2.0 * jnp.exp(0.5 * rate), rtol=1e-5, atol=1e-7)


def test_reverse_gradient_survives_a_mode_transition_with_inactive_tape_slots() -> None:
    """Inactive replay slots use the post-transition mode at the final accepted state."""
    def invalid_before_transition(state: jax.Array) -> jax.Array:
        return jnp.sqrt(1.5 - state[0])

    def after_transition(state: jax.Array) -> jax.Array:
        del state
        return jnp.ones(())

    def check(state: jax.Array, _: IntegrationContext):
        return state_check(check_result((~jnp.all(jnp.isfinite(state)),)), (False,))

    def stage(state: jax.Array, context: IntegrationContext) -> StageResult[jax.Array]:
        derivative = jax.lax.cond(
            context.modes["node.m"] == 0,
            invalid_before_transition,
            after_transition,
            state,
        )
        return StageResult(derivative, {}, check(state, context))

    def surface(
        state: jax.Array,
        _: None,
        __: Mapping[str, jax.Array],
        ___: Mapping[str, jax.Array],
        ____: Mapping[LocalField, jax.Array],
    ) -> jax.Array:
        return state[0] - 1.0

    def active(modes: Mapping[str, jax.Array]) -> jax.Array:
        return modes["m"] == 0

    def transition(_: Mapping[str, jax.Array]) -> Mapping[str, jax.Array]:
        return {"m": jnp.asarray(1, dtype=jnp.int32)}

    event = EventSpec(
        "cross",
        surface,
        "state",
        CrossingDirection.UP,
        active,
        EventTolerance(1e-9, 1e-9),
        transition,
        ("m",),
    )
    registry = EventRegistry((RegisteredEvent("node", event, ("m",)),))
    system = GuardedSystem(
        stage=stage,
        check=check,
        project=lambda state: state,
        diagonal=full_jvp_diagonal(stage),
        registry=registry,
        surfaces=lambda state, _: jnp.asarray((state[0] - 1.0,)),
    )
    context = IntegrationContext({"node.m": jnp.asarray(0, dtype=jnp.int32)})

    def final_state(initial: jax.Array) -> jax.Array:
        return advance(system, initial, context, 2.0, substeps=2).state[0]

    with jax.enable_x64(True):
        primal = advance(system, jnp.asarray((0.5,)), context, 2.0, substeps=2)
        reverse = jax.grad(final_state)(jnp.asarray((0.5,)))
        forward = jax.jacfwd(final_state)(jnp.asarray((0.5,)))

        assert primal.checks.transitions == 1
        assert primal.context.modes["node.m"] == 1
        assert primal.status == AdvanceStatus.SUCCESS
        assert primal.state[0] > 1.5
        assert jnp.isfinite(reverse).all()
        assert jnp.allclose(reverse, forward, rtol=1e-6, atol=1e-8)


def test_reverse_mode_replays_event_state_resets() -> None:
    """An event reset removes pre-event state from the post-event trajectory derivative."""
    def check(state: Mapping[str, jax.Array], _: IntegrationContext):
        return state_check(check_result((~jnp.all(jnp.isfinite(state["node"])),)), (False,))

    def stage(state: Mapping[str, jax.Array], context: IntegrationContext) -> StageResult[Mapping[str, jax.Array]]:
        node_state = state["node"]
        return StageResult({"node": jnp.asarray((1.0, node_state[0]))}, {}, check(state, context))

    def surface(
        state: jax.Array,
        _: None,
        __: Mapping[str, jax.Array],
        ___: Mapping[str, jax.Array],
        ____: Mapping[LocalField, jax.Array],
    ) -> jax.Array:
        return state[0] - 1.0

    def active(modes: Mapping[str, jax.Array]) -> jax.Array:
        return modes["m"] == 0

    def transition(_: Mapping[str, jax.Array]) -> Mapping[str, jax.Array]:
        return {"m": jnp.asarray(1, dtype=jnp.int32)}

    event = EventSpec(
        "reset",
        surface,
        "state",
        CrossingDirection.UP,
        active,
        EventTolerance(1e-10, 1e-10),
        transition,
        ("m",),
        reset_state=lambda state: state.at[0].set(0.0),
    )
    registry = EventRegistry((RegisteredEvent("node", event, ("m",)),))
    system = GuardedSystem(
        stage=stage,
        check=check,
        project=lambda state: state,
        diagonal=full_jvp_diagonal(stage),
        registry=registry,
        surfaces=lambda state, _: jnp.asarray((state["node"][0] - 1.0,)),
    )
    context = IntegrationContext({"node.m": jnp.asarray(0, dtype=jnp.int32)})

    def final_output(initial: jax.Array) -> jax.Array:
        return advance(system, {"node": initial}, context, 2.0, substeps=2).state["node"][1]

    with jax.enable_x64(True):
        initial = jnp.asarray((0.3, 0.0))
        primal = advance(system, {"node": initial}, context, 2.0, substeps=2)
        reverse = jax.grad(final_output)(initial)[0]
        forward = jax.jacfwd(final_output)(initial)[0]

        assert primal.checks.transitions == 1
        assert primal.state["node"][1] == pytest.approx(1.3, abs=1e-8)
        assert reverse == pytest.approx(1.0, abs=1e-8)
        assert forward == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("integrator", ("euler", "rk4", "etdrk4"))
def test_zero_duration_advance_has_finite_gradients(integrator: Literal["euler", "rk4", "etdrk4"]) -> None:
    """A zero-duration interval is the identity with the instantaneous rate as its time derivative."""
    def derivative(state: jax.Array) -> jax.Array:
        return 2.0 * state

    def final_state(initial: jax.Array, duration: jax.Array) -> jax.Array:
        return advance_ode(
            derivative,
            lambda state: state,
            initial,
            duration,
            substeps=1,
            integrator=integrator,
        ).state[0]

    initial = jnp.asarray((1.0,))
    duration = jnp.asarray(0.0)
    reverse = jax.grad(final_state, argnums=(0, 1))(initial, duration)
    forward = jax.jacfwd(final_state, argnums=(0, 1))(initial, duration)

    assert jnp.all(jnp.isfinite(reverse[0]))
    assert jnp.isfinite(reverse[1])
    assert jnp.allclose(reverse[0], forward[0], rtol=1e-6, atol=1e-8)
    assert jnp.allclose(reverse[1], forward[1], rtol=1e-6, atol=1e-8)
    assert jnp.allclose(reverse[0], 1.0, rtol=1e-6, atol=1e-8)
    assert jnp.allclose(reverse[1], 2.0, rtol=1e-6, atol=1e-8)


def test_reverse_gradients_match_forward_mode_and_finite_differences_on_m1b_retry_state() -> None:
    """Differentiate a two-interval H2S sump rollout from the M1b retry state."""
    with jax.enable_x64(True):
        config = H2SScrubberConfig()
        params = sump_params(
            config.sump.level_min_m,
            config.sump.geometry,
            config.sump.overflow_crest_m,
            config.sump.overflow_pipe_diameter_m,
            config.sump.overflow_discharge_coefficient,
        )
        volume = config.sump.geometry.volume_m3(config.sump.overflow_crest_m - 0.1)
        chart = oxidation(config.sulfate_fraction)
        amounts = jnp.zeros(len(LIQUID_SCHEMA.names))
        chlorine = 457.4320068359375
        amounts = amounts.at[LIQUID_SCHEMA.index("chloride")].set(30.0 * volume)
        amounts = amounts.at[LIQUID_SCHEMA.index("free_chlorine")].set(chlorine * volume)
        amounts = amounts.at[LIQUID_SCHEMA.index("thiosulfate")].set(0.02 * volume)
        amounts = amounts.at[LIQUID_SCHEMA.index("sodium")].set((chlorine + 30.14) * volume)
        initial = HoldupState(jnp.asarray(volume), chart.coordinates(amounts))
        zero_stream = Stream(
            jnp.asarray(0.0),
            jnp.zeros(len(LIQUID_SCHEMA.names)),
            jnp.asarray(298.15),
            jnp.asarray(101325.0),
            LIQUID_SCHEMA,
            Phase.LIQUID,
        )
        inlets = {name: zero_stream for name in ("makeup", "caustic", "bleach", "evaporation")}
        sulfate_index = LIQUID_SCHEMA.index("total_sulfate")
        thiosulfate_index = LIQUID_SCHEMA.index("thiosulfate")
        actions = jnp.asarray((0.1, 0.1))

        def loss(rate: jax.Array, action_values: jax.Array) -> jax.Array:
            def interval(state: HoldupState, action: jax.Array) -> tuple[HoldupState, jax.Array]:
                load = jnp.zeros(len(LIQUID_SCHEMA.names)).at[sulfate_index].set(action)
                advanced = advance_sump(
                    state,
                    inlets,
                    load,
                    jnp.asarray(25.0),
                    params,
                    jnp.asarray(config.dt),
                    config.sump.substeps,
                    config.sulfate_fraction,
                    thiosulfate=ThiosulfateOxidationParams(rate),
                )
                concentration = sump_concentrations(advanced.state, config.sulfate_fraction)
                return advanced.state, concentration[sulfate_index]

            _, sulfate = jax.lax.scan(interval, initial, action_values)
            return sulfate[-1]

        rate = jnp.asarray(0.8868774175643921)
        initial_load = jnp.zeros(len(LIQUID_SCHEMA.names))
        first = advance_sump(
            initial,
            inlets,
            initial_load,
            jnp.asarray(25.0),
            params,
            jnp.asarray(config.dt),
            config.sump.substeps,
            config.sulfate_fraction,
            thiosulfate=ThiosulfateOxidationParams(rate),
        )
        assert first.checks.retries > 0
        assert jnp.isfinite(sump_concentrations(first.state, config.sulfate_fraction)[thiosulfate_index])

        reverse = jax.grad(loss, argnums=(0, 1))(rate, actions)
        forward = jax.jacfwd(loss, argnums=(0, 1))(rate, actions)
        epsilon_rate = jnp.asarray(1e-3)
        finite_rate = (loss(rate + epsilon_rate, actions) - loss(rate - epsilon_rate, actions)) / (2.0 * epsilon_rate)
        epsilon_action = jnp.asarray(1e-3)
        action_delta = jnp.zeros_like(actions).at[0].set(epsilon_action)
        finite_action = (loss(rate, actions + action_delta) - loss(rate, actions - action_delta)) / (2.0 * epsilon_action)

        assert jnp.allclose(reverse[0], forward[0], rtol=1e-5, atol=1e-8)
        assert jnp.allclose(reverse[1], forward[1], rtol=1e-5, atol=1e-8)
        assert jnp.allclose(reverse[0], finite_rate, rtol=2e-2, atol=1e-8)
        assert jnp.allclose(reverse[1][0], finite_action, rtol=2e-2, atol=1e-8)
        assert jnp.isfinite(reverse[0])
        assert jnp.isfinite(reverse[1][0])
        assert jnp.abs(reverse[1][0]) > 0.0


def test_accepted_path_replay_matches_m1b_retry_primal() -> None:
    """Compare the M1b retry replay with the while-primal result.

    Decisions stay exact; state and quadrature values allow 1e-12 relative error, with zero absolute
    tolerance, to accommodate ulp differences from separately compiled replay.
    """
    with jax.enable_x64(True):
        config = H2SScrubberConfig()
        params = sump_params(
            config.sump.level_min_m,
            config.sump.geometry,
            config.sump.overflow_crest_m,
            config.sump.overflow_pipe_diameter_m,
            config.sump.overflow_discharge_coefficient,
        )
        volume = config.sump.geometry.volume_m3(config.sump.overflow_crest_m - 0.1)
        chart = oxidation(config.sulfate_fraction)
        chlorine = 457.4320068359375
        amounts = jnp.zeros(len(LIQUID_SCHEMA.names))
        amounts = amounts.at[LIQUID_SCHEMA.index("chloride")].set(30.0 * volume)
        amounts = amounts.at[LIQUID_SCHEMA.index("free_chlorine")].set(chlorine * volume)
        amounts = amounts.at[LIQUID_SCHEMA.index("thiosulfate")].set(0.02 * volume)
        amounts = amounts.at[LIQUID_SCHEMA.index("sodium")].set((chlorine + 30.14) * volume)
        state = {"sump": HoldupState(jnp.asarray(volume), chart.coordinates(amounts))}
        unit, policy = sump_unit(config.sulfate_fraction)
        plant = build_flowsheet(
            {"sump": Node(unit, params, policy=policy)},
            [],
            {name: Port("sump", name) for name in unit.inlet_ports},
            {name: Port("sump", name) for name in unit.outlet_ports},
        )
        zero_stream = Stream(
            jnp.asarray(0.0),
            jnp.zeros(len(LIQUID_SCHEMA.names)),
            jnp.asarray(298.15),
            jnp.asarray(101325.0),
            LIQUID_SCHEMA,
            Phase.LIQUID,
        )
        inlets = {name: zero_stream for name in unit.inlet_ports}
        inputs = {
            f"sump.{name}": value
            for name, value in {
                "temperature_k": jnp.asarray(298.15),
                load_signal("absorbed"): jnp.zeros(len(LIQUID_SCHEMA.names)),
                **BulkChlorineDecayParams().signals(),
                **FreeChlorineDemandParams().signals(),
                **ThiosulfateOxidationParams(jnp.asarray(0.8868774175643921)).signals(),
            }.items()
        }
        context = plant.initial_context({})
        system = plant._guarded_system(inlets, inputs)
        duration = jnp.asarray(config.dt)
        substeps = config.sump.substeps
        primal, tape = _advance_impl(
            system, state, context, duration, substeps, DEFAULT_BUDGET, "rk4", record=True
        )
        replay_state, replay_quadratures, replay_completed = _replay_accepted_path(
            system, state, context, duration, tape, primal.quadratures, primal.status,
            substeps, "rk4", None,
        )

        assert jnp.array_equal(primal.checks.retries, 30)
        assert jnp.array_equal(primal.checks.segments, 60)
        assert jnp.array_equal(primal.checks.transitions, 0)
        assert jnp.array_equal(primal.checks.event_index, -1)
        assert jnp.array_equal(primal.status, AdvanceStatus.SUCCESS)
        assert jnp.array_equal(tape.status, primal.status)
        assert all(
            bool(jnp.allclose(left, right, rtol=1e-12, atol=0.0))
            for left, right in zip(jax.tree.leaves(primal.state), jax.tree.leaves(replay_state), strict=True)
        )
        assert jnp.array_equal(
            jnp.sum(tape.active, dtype=jnp.int32),
            primal.checks.segments - primal.checks.retries,
        )
        state_relative_differences = [
            jnp.where(
                expected == 0.0,
                jnp.where(actual == expected, 0.0, jnp.inf),
                jnp.abs(actual - expected) / jnp.abs(expected),
            )
            for expected_leaf, actual_leaf in zip(
                jax.tree.leaves(primal.state), jax.tree.leaves(replay_state), strict=True
            )
            for expected, actual in zip(expected_leaf.reshape(-1), actual_leaf.reshape(-1), strict=True)
        ]
        max_relative_difference = float(jnp.max(jnp.stack(state_relative_differences)))
        print(f"M1b replay max_rel={max_relative_difference:.9g}")
        assert max_relative_difference <= 1e-12
        assert all(
            bool(jnp.allclose(left, right, rtol=1e-12, atol=0.0))
            for left, right in zip(
                jax.tree.leaves(primal.quadratures), jax.tree.leaves(replay_quadratures), strict=True
            )
        )
        assert jnp.array_equal(primal.completed_time_h, replay_completed)
