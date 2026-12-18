from collections.abc import Callable
from enum import IntEnum

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.event_registry import EventRegistry
from process_control.events import CrossingDirection, EventTolerance
from process_control.integration_records import IntegrationContext


class LocatorStatus(IntEnum):
    NO_CROSSING = 0
    LOCATED = 1
    BRACKET_FAILED = 2
    NOT_CONVERGED = 3


@jax_dataclass
class Trial:
    """The surface value at the end of one complete trial, and whether that trial stayed in the valid domain."""

    surface: jax.Array
    admissible: jax.Array


@jax_dataclass
class Bracket:
    """Where a crossing was isolated: the bracket, its surface values, and the chosen near-boundary endpoint."""

    status: jax.Array
    lower_h: jax.Array
    upper_h: jax.Array
    lower_surface: jax.Array
    upper_surface: jax.Array
    event_h: jax.Array
    residual: jax.Array
    zero_time: jax.Array
    iterations: jax.Array


@jax_dataclass
class EventSelection:
    """The earliest located event, with every event within the tie tolerance of it."""

    any: jax.Array
    index: jax.Array
    simultaneous: jax.Array


@jax_dataclass
class ChainResult[S]:
    """Context after the zero-time transition chain, and why the chain stopped if it did not settle."""

    state: S
    context: IntegrationContext
    transitions: jax.Array
    selected: jax.Array
    exhausted: jax.Array
    incompatible: jax.Array


def locate_crossing(
    trial: Callable[[jax.Array], Trial],
    surface_start: jax.Array,
    h_max: jax.Array,
    direction: CrossingDirection,
    tolerance: EventTolerance,
    max_iterations: int,
) -> Bracket:
    """Isolate a directional surface crossing within (0, h_max] by bisection over complete trials.

    `trial(h)` must run the full step of length `h` from the accepted origin with the pre-event modes held
    fixed. A start on the surface fires at zero time only when the surface departs in the declared direction,
    so an event that has just fired is not found again. An inadmissible upper end is reduced by halving until
    an admissible sample exists; a crossing is only claimed when an admissible sample proves it, and a reduced
    interval without a sign change is a bracket failure rather than evidence of no crossing.
    """
    upper_h, upper_g, has_upper = _admissible_upper(trial, h_max, max_iterations)
    reduced = upper_h < h_max
    on_surface = jnp.abs(surface_start) <= tolerance.surface
    armed = _armed(direction, surface_start)
    departs = _departs(direction, upper_g, tolerance.surface)
    crosses = ~on_surface & armed & has_upper & (surface_start * upper_g <= 0.0)
    zero_time = on_surface & has_upper & departs
    side = jnp.sign(surface_start)

    def settled(lower_h: jax.Array, upper_h: jax.Array, lower_g: jax.Array, upper_g: jax.Array) -> jax.Array:
        narrow = upper_h - lower_h <= tolerance.time_h
        within = narrow & (jnp.minimum(jnp.abs(lower_g), jnp.abs(upper_g)) <= tolerance.surface)
        # A bracket whose midpoint rounds onto an end is as tight as the working precision allows, whatever the tolerance asks.
        mid = lower_h + 0.5 * (upper_h - lower_h)
        return within | (mid <= lower_h) | (mid >= upper_h)

    # A while loop rather than a fixed count: batched lanes with nothing to locate must not pay for every bisection.
    def unsettled(carry: tuple[jax.Array, ...]) -> jax.Array:
        lower_h, upper_h, lower_g, upper_g, failed, iterations = carry
        return (iterations < max_iterations) & crosses & ~failed & ~settled(lower_h, upper_h, lower_g, upper_g)

    def bisect(carry: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        lower_h, upper_h, lower_g, upper_g, _, iterations = carry
        mid = lower_h + 0.5 * (upper_h - lower_h)
        sample = trial(mid)
        move_lower = sample.admissible & (sample.surface * side > 0.0)
        move_upper = sample.admissible & ~move_lower
        return (
            jnp.where(move_lower, mid, lower_h),
            jnp.where(move_upper, mid, upper_h),
            jnp.where(move_lower, sample.surface, lower_g),
            jnp.where(move_upper, sample.surface, upper_g),
            ~sample.admissible,
            iterations + 1,
        )

    start = (jnp.zeros_like(h_max), upper_h, surface_start, upper_g, jnp.zeros((), bool), jnp.zeros((), jnp.int32))
    lower_h, upper_h, lower_g, upper_g, failed, iterations = jax.lax.while_loop(unsettled, bisect, start)

    status = jnp.select(
        [~has_upper, on_surface & departs, on_surface, ~armed, crosses & failed, crosses & settled(lower_h, upper_h, lower_g, upper_g), crosses, reduced],
        [
            LocatorStatus.BRACKET_FAILED,
            LocatorStatus.LOCATED,
            LocatorStatus.NO_CROSSING,
            LocatorStatus.NO_CROSSING,
            LocatorStatus.BRACKET_FAILED,
            LocatorStatus.LOCATED,
            LocatorStatus.NOT_CONVERGED,
            LocatorStatus.BRACKET_FAILED,
        ],
        LocatorStatus.NO_CROSSING,
    )
    residual = jnp.minimum(jnp.abs(lower_g), jnp.abs(upper_g))
    near_lower = jnp.abs(lower_g) <= jnp.abs(upper_g)
    return Bracket(
        status=status.astype(jnp.int32),
        lower_h=lower_h,
        upper_h=upper_h,
        lower_surface=lower_g,
        upper_surface=upper_g,
        event_h=jnp.where(zero_time, 0.0, jnp.where(near_lower, lower_h, upper_h)),
        residual=jnp.where(zero_time, jnp.abs(surface_start), residual),
        zero_time=zero_time,
        iterations=iterations,
    )


def _admissible_upper(trial: Callable[[jax.Array], Trial], h_max: jax.Array, max_halvings: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The longest of h_max, h_max / 2, ... whose trial is admissible, with its surface value and whether one exists."""

    def searching(carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array]) -> jax.Array:
        i, _, _, found = carry
        return (i <= max_halvings) & ~found

    def probe(carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        i = carry[0]
        candidate = h_max * 0.5**i
        sample = trial(candidate)
        return i + 1, candidate, sample.surface, sample.admissible

    start = (jnp.zeros((), jnp.int32), h_max, jnp.zeros_like(h_max), jnp.zeros((), bool))
    _, h, g, found = jax.lax.while_loop(searching, probe, start)
    return h, g, found


def _armed(direction: CrossingDirection, surface_start: jax.Array) -> jax.Array:
    match direction:
        case CrossingDirection.DOWN:
            return surface_start > 0.0
        case CrossingDirection.UP:
            return surface_start < 0.0
        case CrossingDirection.BOTH:
            return jnp.ones((), bool)


def _departs(direction: CrossingDirection, surface: jax.Array, tolerance: float) -> jax.Array:
    match direction:
        case CrossingDirection.DOWN:
            return surface < -tolerance
        case CrossingDirection.UP:
            return surface > tolerance
        case CrossingDirection.BOTH:
            return jnp.abs(surface) > tolerance


def select_earliest(found: jax.Array, times: jax.Array, tie_h: float) -> EventSelection:
    """Pick the earliest located event; events within `tie_h` of it are simultaneous and registry order picks among them."""
    if found.shape[0] == 0:
        return EventSelection(jnp.zeros((), bool), jnp.zeros((), jnp.int32), found)
    masked = jnp.where(found, times, jnp.inf)
    simultaneous = found & (masked <= jnp.min(masked) + tie_h)
    return EventSelection(jnp.any(found), jnp.argmax(simultaneous), simultaneous)


def run_zero_time_chain[S](
    registry: EventRegistry,
    state: S,
    context: IntegrationContext,
    fires: Callable[[S, IntegrationContext], jax.Array],
    max_transitions: int,
) -> ChainResult[S]:
    """Apply transitions of events firing at the current instant until none fires, within a static budget.

    `fires(context)` says which events' surfaces sit on their boundary with an outgoing crossing. Running out
    of budget means the transitions keep re-arming each other; a firing set whose transitions write the same
    mode is incompatible and halts the chain unapplied.
    """
    if not registry.events:
        return ChainResult(
            state, context, jnp.zeros((), jnp.int32), jnp.zeros((0,), bool),
            jnp.zeros((), bool), jnp.zeros((), bool),
        )

    def firing(plant: S, current: IntegrationContext) -> jax.Array:
        return fires(plant, current) & registry.active(current)

    def chaining(carry: tuple[S, IntegrationContext, jax.Array, jax.Array, jax.Array, jax.Array]) -> jax.Array:
        _, _, count, _, stopped, _ = carry
        return (count < max_transitions) & ~stopped

    def step(
        carry: tuple[S, IntegrationContext, jax.Array, jax.Array, jax.Array, jax.Array]
    ) -> tuple[S, IntegrationContext, jax.Array, jax.Array, jax.Array, jax.Array]:
        plant, current, count, incompatible, _, selected_events = carry
        pending = firing(plant, current)
        clash = incompatible | registry.conflicts(pending)
        go = jnp.any(pending) & ~clash
        def apply(current: IntegrationContext):
            return registry.apply(jnp.argmax(pending), current)

        def preserve(current: IntegrationContext):
            return current

        advanced = jax.lax.cond(go, apply, preserve, current)
        selected = (jnp.arange(len(registry.events)) == jnp.argmax(pending)) & go
        return (
            registry.reset(selected, plant), advanced, count + go.astype(jnp.int32), clash,
            ~go, selected_events | selected,
        )

    start = (
        state, context, jnp.zeros((), jnp.int32), jnp.zeros((), bool), jnp.zeros((), bool),
        jnp.zeros((len(registry.events),), bool),
    )
    plant, final, count, incompatible, _, selected = jax.lax.while_loop(chaining, step, start)
    return ChainResult(
        plant, final, count, selected, jnp.any(firing(plant, final)) & ~incompatible, incompatible
    )
