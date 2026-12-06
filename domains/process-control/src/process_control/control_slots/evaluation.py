"""Pure evaluation for open actions, built-in loops, and handle modulators."""

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp

from process_control.control_slots.action_space import ActionSpace
from process_control.control_slots.loop import Loop
from process_control.control_slots.modulator import Modulator, apply_modulator
from process_control.control_slots.sources import Source, evaluate_setpoint, evaluate_source

type Drive = Source | Loop


class ControlSlotsState(NamedTuple):
    held_open_values: dict[str, jax.Array]
    steps_until_decision: dict[str, jax.Array]
    loop_states: dict[str, object]


class LoopRecord(NamedTuple):
    mode: jax.Array
    setpoint: jax.Array
    raw_output: jax.Array
    residual: jax.Array
    applied_command: jax.Array
    saturated: jax.Array


class ControlSlotsOutput(NamedTuple):
    commands: dict[str, jax.Array]
    state: ControlSlotsState
    loops: dict[str, LoopRecord]


def initial_state(
    drives: Mapping[str, Drive],
    action_space: ActionSpace,
    key: jax.Array,
) -> ControlSlotsState:
    loop_items = tuple((name, drive) for name, drive in drives.items() if isinstance(drive, Loop))
    keys = jax.random.split(key, len(loop_items))
    loop_states = {name: drive.controller.reset(keys[index]) for index, (name, drive) in enumerate(loop_items)}
    held = {action.name: jnp.zeros_like(action_space.low[index]) for index, action in enumerate(action_space.actions)}
    counters = {action.name: jnp.asarray(0, dtype=jnp.int32) for action in action_space.actions}
    return ControlSlotsState(held_open_values=held, steps_until_decision=counters, loop_states=loop_states)


def latch_open_actions(
    action_space: ActionSpace,
    state: ControlSlotsState,
    actions: Mapping[str, jax.Array],
) -> ControlSlotsState:
    if set(actions) != set(action_space.names):
        raise ValueError(f"action names must be exactly {action_space.names}")

    held_values: dict[str, jax.Array] = {}
    next_counts: dict[str, jax.Array] = {}
    for action in action_space.actions:
        due = state.steps_until_decision[action.name] == 0
        held_values[action.name] = jnp.where(due, actions[action.name], state.held_open_values[action.name])
        period_in_env_steps = action.period // action_space.env_step_period
        next_counts[action.name] = jnp.where(
            due,
            period_in_env_steps - 1,
            state.steps_until_decision[action.name] - 1,
        )
    return ControlSlotsState(held_values, next_counts, state.loop_states)


def step_controls(
    drives: Mapping[str, Drive],
    modulators: Sequence[Modulator],
    handle_bounds: Mapping[str, tuple[float | jax.Array, float | jax.Array]],
    state: ControlSlotsState,
    time: jax.Array,
    context: Mapping[str, jax.Array] | None,
    measurements: Mapping[str, jax.Array],
    dt: jax.Array,
) -> ControlSlotsOutput:
    if set(drives) != set(handle_bounds):
        raise ValueError("handle bounds must be declared for every drive")
    for modulator in modulators:
        missing = set(modulator.handles) - set(drives)
        if missing:
            raise ValueError(f"modulator references unknown handles {sorted(missing)}")

    active_modulators = tuple(
        (modulator, modulator.active(state.held_open_values, time, context)) for modulator in modulators
    )
    hold_by_handle = {name: jnp.asarray(False) for name in drives}
    for modulator, active in active_modulators:
        for name in modulator.handles:
            hold_by_handle[name] = hold_by_handle[name] | ~active

    commands: dict[str, jax.Array] = {}
    loop_states: dict[str, object] = dict(state.loop_states)
    loop_records: dict[str, LoopRecord] = {}
    for name, drive in drives.items():
        low, high = handle_bounds[name]
        if isinstance(drive, Loop):
            setpoint = evaluate_setpoint(drive.setpoint, state.held_open_values, time, context)
            residual = jnp.asarray(0.0) if drive.residual is None else state.held_open_values[drive.residual.name]
            next_loop_state, result = drive.controller.step_with_diagnostics(
                state.loop_states[name], measurements[drive.measurement], setpoint, residual, low, high, dt, hold_by_handle[name]
            )
            loop_states[name] = next_loop_state
            commands[name] = result.applied
            loop_records[name] = LoopRecord(
                mode=jnp.asarray(drive.mode, dtype=jnp.int32),
                setpoint=setpoint,
                raw_output=result.raw,
                residual=residual,
                applied_command=result.applied,
                saturated=result.saturated,
            )
            continue

        value = evaluate_source(drive, state.held_open_values, time, context)
        commands[name] = jnp.clip(value, low, high)

    for modulator, active in active_modulators:
        commands = apply_modulator(modulator, commands, active)

    next_state = ControlSlotsState(
        held_open_values=state.held_open_values,
        steps_until_decision=state.steps_until_decision,
        loop_states=loop_states,
    )
    return ControlSlotsOutput(
        commands=commands,
        state=next_state,
        loops=loop_records,
    )
