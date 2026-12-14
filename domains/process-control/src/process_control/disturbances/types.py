import jax

from process_control.chemistry.demand_model import compute_demand
from process_control.transport import Composition, Hydraulics, Transport

DISTURBANCE_NONE = 0
DISTURBANCE_DEMAND_SLUG = 1
DISTURBANCE_RAIN_STORM = 2
DEMAND_SLUG_AMMONIA_PER_MAGNITUDE = 0.1
DEMAND_SLUG_TURBIDITY_PER_MAGNITUDE = 2.0
DEMAND_SLUG_ORGANICS_PER_MAGNITUDE = 0.5
RAIN_STORM_FLOW_PER_MAGNITUDE = 10.0
RAIN_STORM_AMMONIA_PER_MAGNITUDE = 0.2
RAIN_STORM_TURBIDITY_PER_MAGNITUDE = 15.0
RAIN_STORM_ORGANICS_PER_MAGNITUDE = 0.3


def _no_op(transport: Transport) -> Transport:
    return transport


def demand_slug(transport: Transport, magnitude: jax.Array) -> Transport:
    ammonia = transport.composition.ammonia + magnitude * DEMAND_SLUG_AMMONIA_PER_MAGNITUDE
    turbidity = transport.composition.turbidity + magnitude * DEMAND_SLUG_TURBIDITY_PER_MAGNITUDE
    organics = transport.composition.organics + magnitude * DEMAND_SLUG_ORGANICS_PER_MAGNITUDE
    new_composition = Composition(
        chlorine_residual=transport.composition.chlorine_residual,
        demand=compute_demand(ammonia, organics, turbidity),
        ammonia=ammonia,
        turbidity=turbidity,
        organics=organics,
    )
    return Transport(
        hydraulics=transport.hydraulics,
        composition=new_composition,
        bulk_properties=transport.bulk_properties,
    )


def rain_storm(transport: Transport, magnitude: jax.Array) -> Transport:
    flow = transport.hydraulics.flow
    added_flow = magnitude * RAIN_STORM_FLOW_PER_MAGNITUDE
    new_flow = flow + added_flow
    safe_new_flow = jax.numpy.where(new_flow == 0.0, 1.0, new_flow)
    dilution_factor = jax.numpy.where(new_flow == 0.0, 1.0, flow / safe_new_flow)
    new_hydraulics = Hydraulics(flow=new_flow)
    ammonia = transport.composition.ammonia * dilution_factor + magnitude * RAIN_STORM_AMMONIA_PER_MAGNITUDE
    turbidity = transport.composition.turbidity + magnitude * RAIN_STORM_TURBIDITY_PER_MAGNITUDE
    organics = transport.composition.organics * dilution_factor + magnitude * RAIN_STORM_ORGANICS_PER_MAGNITUDE
    new_composition = Composition(
        chlorine_residual=transport.composition.chlorine_residual * dilution_factor,
        demand=compute_demand(ammonia, organics, turbidity),
        ammonia=ammonia,
        turbidity=turbidity,
        organics=organics,
    )
    return Transport(
        hydraulics=new_hydraulics,
        composition=new_composition,
        bulk_properties=transport.bulk_properties,
    )


def apply_disturbance_type(transport: Transport, type_id: jax.Array, magnitude: jax.Array) -> Transport:
    def apply_demand_slug(t: Transport) -> Transport:
        return demand_slug(t, magnitude)

    def apply_rain_storm(t: Transport) -> Transport:
        return rain_storm(t, magnitude)

    branches = [
        _no_op,
        apply_demand_slug,
        apply_rain_storm,
    ]
    return jax.lax.switch(type_id, branches, transport)
