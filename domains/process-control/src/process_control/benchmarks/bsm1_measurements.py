"""Quantities measurable on the BSM1 activated-sludge plant, looked up by name.

Concentrations are in g/m³ (alkalinity in mol/m³), flows in m³/h, kLa in h⁻¹, heights in m, sludge age in
h and temperature in °C. Stream qualities follow Alex et al. (2008), Sec. 6:
https://www2.iea.lth.se/publications/Reports/LTH-IEA-7229.pdf
"""

from collections.abc import Callable, Mapping
from typing import NamedTuple

import jax
import jax.numpy as jnp

from process_control.conservation.composition import totals
from process_control.flowsheet import Flowsheet, Port
from process_control.plants.activated_sludge import ActivatedSludgeLayout
from process_control.streams import Stream
from process_control.units.asm1 import ASM1_SCHEMA, ASM1State
from process_control.units.asm1_composition import asm1_composition
from process_control.units.asm1_parameters import ASM1Params
from process_control.units.layered_settler import blanket_height, reactor_solids, settler_solids


class PlantSnapshot(NamedTuple):
    """The plant at one instant: reactors in flow order, settler layers bottom first, and its streams and handles."""

    reactors: jax.Array
    settler: jax.Array
    influent: Stream
    effluent: Stream
    underflow: Stream
    waste: Stream
    temperature: jax.Array
    handles: Mapping[str, jax.Array]
    setpoints: Mapping[str, jax.Array]
    split_deficit: jax.Array


type Measure = Callable[[PlantSnapshot], jax.Array]


def take_snapshot[P](
    flowsheet: Flowsheet,
    layout: ActivatedSludgeLayout[P],
    plant: Mapping[str, jax.Array],
    influent: Stream,
    signals: Mapping[str, jax.Array],
    handles: Mapping[str, jax.Array],
    setpoints: Mapping[str, jax.Array],
) -> PlantSnapshot:
    report = flowsheet.report(plant, {"influent": influent}, signals)
    return PlantSnapshot(
        reactors=jnp.stack([plant[name] for name in layout.reactors]),
        settler=plant["settler"],
        influent=influent,
        effluent=report.outlets["effluent"],
        underflow=report.streams[Port("settler", "underflow")],
        waste=report.outlets["waste"],
        temperature=signals["temperature"],
        handles=handles,
        setpoints=setpoints,
        split_deficit=sum(report.split_deficits.values(), jnp.zeros(())),
    )


def asm1_state(components: jax.Array) -> ASM1State:
    """ASM1 fields from component vectors whose last axis follows the ASM1 schema."""
    return ASM1State(**{name: components[..., index] for index, name in enumerate(ASM1_SCHEMA.names)})


def stream_qualities(components: jax.Array, params: ASM1Params) -> dict[str, jax.Array]:
    """Every ASM1 component plus the BSM1 aggregate qualities of a stream."""
    quality_values = totals(components, asm1_composition(params))
    return {
        **{name: components[..., index] for index, name in enumerate(ASM1_SCHEMA.names)},
        "cod": quality_values[..., 0],
        "tkn": quality_values[..., 1],
        "n_tot": quality_values[..., 2],
        "tss": quality_values[..., 3],
        "bod5": quality_values[..., 4],
    }


def measurements(
    layout: ActivatedSludgeLayout[ASM1Params], blanket_threshold: float, handles: tuple[str, ...], setpoints: tuple[str, ...]
) -> dict[str, Measure]:
    """Every named quantity the plant offers.

    Reactor quantities are `<quality>_<i>` with reactors counted from 1; stream quantities are
    `influent_`, `effluent_` or `underflow_` followed by a quality or `flow`. Qualities are the ASM1
    components and `tss`, `cod`, `bod5`, `tkn` and `n_tot`. `mlss` is the last reactor's TSS,
    `blanket_height` the settler's solids blanket, `temperature` the reactors' temperature, each handle
    name its realised value, and `<handle>_setpoint` the setpoint of a supervised controller.

    Both sludge ages divide solids held by the solids leaving in the waste and effluent: the
    `traditional_sludge_age` holds the reactors' solids, as the BSM1 reference results report it, and the
    `plant_sludge_age` the reactors' and settler's, as an actual plant measures it (Sec. 2.3.3).
    """
    params = layout.biology.kinetics_params
    volumes = jnp.array(layout.volumes)

    def reactor(index: int, quality: str) -> Measure:
        return lambda snapshot: stream_qualities(snapshot.reactors[index], params)[quality]

    def stream(pick: Callable[[PlantSnapshot], Stream], quality: str) -> Measure:
        return lambda snapshot: stream_qualities(pick(snapshot).components, params)[quality]

    def flow(pick: Callable[[PlantSnapshot], Stream]) -> Measure:
        return lambda snapshot: pick(snapshot).flow

    def handle(name: str) -> Measure:
        return lambda snapshot: snapshot.handles[name]

    def setpoint(name: str) -> Measure:
        return lambda snapshot: snapshot.setpoints[name]

    def solids_leaving(snapshot: PlantSnapshot) -> jax.Array:
        schema = layout.biology.schema
        leaving = snapshot.waste.flow * schema.tss(snapshot.waste.components) + snapshot.effluent.flow * schema.tss(snapshot.effluent.components)
        return jnp.maximum(leaving, 1e-9)

    def traditional_sludge_age(snapshot: PlantSnapshot) -> jax.Array:
        return reactor_solids(snapshot.reactors, volumes, layout.biology.schema) / solids_leaving(snapshot)

    def plant_sludge_age(snapshot: PlantSnapshot) -> jax.Array:
        held = reactor_solids(snapshot.reactors, volumes, layout.biology.schema) + settler_solids(snapshot.settler, layout.settler, layout.biology.schema)
        return held / solids_leaving(snapshot)

    qualities = (*ASM1_SCHEMA.names, "tss", "cod", "bod5", "tkn", "n_tot")
    streams: dict[str, Callable[[PlantSnapshot], Stream]] = {
        "influent": lambda snapshot: snapshot.influent,
        "effluent": lambda snapshot: snapshot.effluent,
        "underflow": lambda snapshot: snapshot.underflow,
    }
    catalog: dict[str, Measure] = {
        f"{quality}_{index + 1}": reactor(index, quality) for index in range(len(layout.volumes)) for quality in qualities
    }
    for prefix, pick in streams.items():
        catalog[f"{prefix}_flow"] = flow(pick)
        catalog.update({f"{prefix}_{quality}": stream(pick, quality) for quality in qualities})
    catalog.update({name: handle(name) for name in handles})
    catalog.update({f"{name}_setpoint": setpoint(name) for name in setpoints})
    catalog["mlss"] = lambda snapshot: ASM1_SCHEMA.tss(snapshot.reactors[-1])
    catalog["blanket_height"] = lambda snapshot: blanket_height(ASM1_SCHEMA.tss(snapshot.settler), layout.settler, blanket_threshold)
    catalog["traditional_sludge_age"] = traditional_sludge_age
    catalog["plant_sludge_age"] = plant_sludge_age
    catalog["temperature"] = lambda snapshot: snapshot.temperature
    return catalog


def measurement(
    quantity: str, layout: ActivatedSludgeLayout[ASM1Params], blanket_threshold: float, handles: tuple[str, ...], setpoints: tuple[str, ...]
) -> Measure:
    catalog = measurements(layout, blanket_threshold, handles, setpoints)
    if quantity not in catalog:
        raise ValueError(f"unknown plant quantity {quantity!r}; available: {sorted(catalog)}")
    return catalog[quantity]
