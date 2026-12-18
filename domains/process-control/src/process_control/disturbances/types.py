from dataclasses import replace

import jax
import jax.numpy as jnp

from process_control.chemistry.demand_model import compute_demand
from process_control.streams import Stream

DISTURBANCE_NONE = 0
DISTURBANCE_DEMAND_SLUG = 1
DISTURBANCE_RAIN_STORM = 2
FREE_CHLORINE = "free_chlorine"
DEMAND = "demand"
AMMONIA_N = "ammonia_n"
TURBIDITY = "turbidity"
ORGANICS = "organics"
DISTURBANCE_COMPONENTS = (FREE_CHLORINE, DEMAND, AMMONIA_N, TURBIDITY, ORGANICS)
DEMAND_SLUG_AMMONIA_PER_MAGNITUDE = 0.1
DEMAND_SLUG_TURBIDITY_PER_MAGNITUDE = 2.0
DEMAND_SLUG_ORGANICS_PER_MAGNITUDE = 0.5
RAIN_STORM_FLOW_PER_MAGNITUDE = 10.0
RAIN_STORM_AMMONIA_PER_MAGNITUDE = 0.2
RAIN_STORM_TURBIDITY_PER_MAGNITUDE = 15.0
RAIN_STORM_ORGANICS_PER_MAGNITUDE = 0.3


def _no_op(stream: Stream) -> Stream:
    return stream


def _channel_indices(stream: Stream) -> dict[str, int]:
    missing = [name for name in DISTURBANCE_COMPONENTS if name not in stream.schema.names]
    if missing:
        raise ValueError(f"disturbances act on components {missing}, absent from schema {stream.schema.names}")
    return {name: stream.schema.index(name) for name in DISTURBANCE_COMPONENTS}


def _component(stream: Stream, name: str) -> jax.Array:
    return stream.components[_channel_indices(stream)[name]]


def _with_components(stream: Stream, updates: dict[str, jax.Array]) -> Stream:
    _channel_indices(stream)
    components = jnp.stack(
        [
            updates[name] if name in updates else stream.components[index]
            for index, name in enumerate(stream.schema.names)
        ]
    )
    return replace(stream, components=components)


def rain_storm_flow(flow: jax.Array, magnitude: jax.Array) -> jax.Array:
    return flow + magnitude * RAIN_STORM_FLOW_PER_MAGNITUDE


def demand_slug(stream: Stream, magnitude: jax.Array) -> Stream:
    ammonia = _component(stream, AMMONIA_N) + magnitude * DEMAND_SLUG_AMMONIA_PER_MAGNITUDE
    turbidity = _component(stream, TURBIDITY) + magnitude * DEMAND_SLUG_TURBIDITY_PER_MAGNITUDE
    organics = _component(stream, ORGANICS) + magnitude * DEMAND_SLUG_ORGANICS_PER_MAGNITUDE
    return _with_components(
        stream,
        {
            AMMONIA_N: ammonia,
            TURBIDITY: turbidity,
            ORGANICS: organics,
            DEMAND: compute_demand(ammonia, organics, turbidity),
        },
    )


def rain_storm(stream: Stream, magnitude: jax.Array) -> Stream:
    flow = stream.flow
    new_flow = rain_storm_flow(flow, magnitude)
    safe_new_flow = jax.numpy.where(new_flow == 0.0, 1.0, new_flow)
    dilution_factor = jax.numpy.where(new_flow == 0.0, 1.0, flow / safe_new_flow)
    ammonia = _component(stream, AMMONIA_N) * dilution_factor + magnitude * RAIN_STORM_AMMONIA_PER_MAGNITUDE
    turbidity = _component(stream, TURBIDITY) + magnitude * RAIN_STORM_TURBIDITY_PER_MAGNITUDE
    organics = _component(stream, ORGANICS) * dilution_factor + magnitude * RAIN_STORM_ORGANICS_PER_MAGNITUDE
    diluted = _with_components(
        stream,
        {
            FREE_CHLORINE: _component(stream, FREE_CHLORINE) * dilution_factor,
            AMMONIA_N: ammonia,
            TURBIDITY: turbidity,
            ORGANICS: organics,
            DEMAND: compute_demand(ammonia, organics, turbidity),
        },
    )
    return replace(diluted, flow=new_flow)


def apply_disturbance_type(stream: Stream, type_id: jax.Array, magnitude: jax.Array) -> Stream:
    def apply_demand_slug(s: Stream) -> Stream:
        return demand_slug(s, magnitude)

    def apply_rain_storm(s: Stream) -> Stream:
        return rain_storm(s, magnitude)

    branches = [
        _no_op,
        apply_demand_slug,
        apply_rain_storm,
    ]
    return jax.lax.switch(type_id, branches, stream)
