"""One-dimensional layered settler with the Takács double-exponential settling velocity.

Takács, Patry & Nolasco (1991), "A dynamic model of the clarification-thickening process",
Water Research 25(10); as configured for BSM1 in Alex et al. (2008), Sec. 2.3.3:
https://www2.iea.lth.se/publications/Reports/LTH-IEA-7229.pdf
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum

import jax
import jax.numpy as jnp

from process_control.citations import Citation
from process_control.components import ComponentSchema
from process_control.fields import CONTEXT_TEMPERATURE, EvaluationGroup, GroupResult, InputFieldSpec, LocalField, Phase, PortSpec, PrescribedContext, StreamField
from process_control.streams import Stream

OUTLETS = ("effluent", "underflow")
FEED_FLOW = LocalField("feed", StreamField.FLOW)
FEED_COMPONENTS = LocalField("feed", StreamField.COMPONENTS)


@dataclass(frozen=True)
class SettlerParams:
    """Settler geometry and Takács settling parameters; lengths in m, time in h, solids in g TSS/m³.

    `feed_layer` counts from 0 at the bottom. Settling velocity is
    clip(v0 (e^(−r_h ΔX) − e^(−r_p ΔX)), 0, v0_max) with ΔX = X − f_ns X_feed. Above the feed layer the
    flux leaving a layer is limited by the layer below only once that layer is thicker than x_t.
    """

    n_layers: int
    feed_layer: int
    area: float
    height: float
    v0_max: float
    v0: float
    r_h: float
    r_p: float
    f_ns: float
    x_t: float

    def __post_init__(self) -> None:
        if not 0 <= self.feed_layer < self.n_layers:
            raise ValueError(f"feed layer {self.feed_layer} is outside the {self.n_layers} layers")


BSM1_SETTLER = SettlerParams(
    n_layers=10,
    feed_layer=5,
    area=1500.0,
    height=4.0,
    v0_max=250.0 / 24.0,
    v0=474.0 / 24.0,
    r_h=0.000576,
    r_p=0.00286,
    f_ns=0.00228,
    x_t=3000.0,
)


def reactor_solids(reactors: jax.Array, volumes: jax.Array, schema: ComponentSchema) -> jax.Array:
    """Total suspended solids held across reactors, in grams."""
    return jnp.sum(schema.tss(reactors) * volumes)


def settler_solids(layers: jax.Array, params: SettlerParams, schema: ComponentSchema) -> jax.Array:
    """Total suspended solids held across settler layers, in grams."""
    return params.area * params.height / params.n_layers * jnp.sum(schema.tss(layers))


def blanket_height(layer_tss: jax.Array, params: SettlerParams, threshold: float) -> jax.Array:
    """Height above the floor where solids fall below the threshold, interpolated between layer centres."""
    layer_height = params.height / params.n_layers
    centres = (jnp.arange(params.n_layers) + 0.5) * layer_height
    thick = layer_tss >= threshold
    top = params.n_layers - 1 - jnp.argmax(thick[::-1])
    above = jnp.minimum(top + 1, params.n_layers - 1)
    drop = layer_tss[top] - layer_tss[above]
    crossing = centres[top] + jnp.where(drop > 0.0, (layer_tss[top] - threshold) / jnp.where(drop > 0.0, drop, 1.0), 0.0) * layer_height
    floor = centres[0] * layer_tss[0] / threshold
    return jnp.where(jnp.any(thick), jnp.minimum(crossing, centres[-1]), floor)


class ParticulateOutlets(Enum):
    """How the settler outlets compose their particulates."""

    FEED_FRACTIONS = "feed_fractions"
    """BSM1: each particulate keeps its feed share of TSS, so outlets are layer TSS × feed fractions."""
    LAYER_COMPOSITION = "layer_composition"
    """Outlets carry the particulates transported within their layer."""


@dataclass(frozen=True)
class LayeredSettler:
    """Non-reactive layered settler carrying every component per layer, bottom layer first.

    State has shape (n_layers, n_components). Solubles move with the bulk flow only; particulates also
    settle with their layer's solids flux, each in proportion to its share of the layer's TSS, so layer
    TSS follows the BSM1 solids balance whatever the particulate mix.

    `particulates` picks how outlets compose their particulates. The BSM1 default gives them the feed's
    fractions (Alex et al. 2008, Sec. 2.3.3), which makes outlet compositions depend on the feed and
    propagates fraction changes instantly; the layer composition delays them by the settler's retention.
    Both agree at steady state.

    The underflow takes the `q_underflow` input (m³/h), capped by the feed, and the effluent the rest,
    so the outlets always balance the feed. A draw on the underflow that exceeds it shows up as that
    splitter's deficit. Both outlets leave at the prescribed `context` temperature and pressure.
    """

    schema: ComponentSchema
    particulates: ParticulateOutlets = ParticulateOutlets.FEED_FRACTIONS
    context: PrescribedContext = field(kw_only=True)

    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        return {"feed": PortSpec(self.schema, Phase.LIQUID)}

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        return dict.fromkeys(OUTLETS, PortSpec(self.schema, Phase.LIQUID))

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        composition_reads = (FEED_COMPONENTS,) if self.particulates is ParticulateOutlets.FEED_FRACTIONS else ()
        return (
            EvaluationGroup(
                "flow", outputs=tuple(LocalField(name, StreamField.FLOW) for name in OUTLETS), reads=(FEED_FLOW,), input_names=("q_underflow",)
            ),
            EvaluationGroup(
                "composition",
                outputs=tuple(LocalField(name, StreamField.COMPONENTS) for name in OUTLETS),
                reads=composition_reads,
                reads_state=True,
            ),
            self.context.group(OUTLETS),
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return ("q_underflow", CONTEXT_TEMPERATURE)

    @property
    def input_fields(self) -> Mapping[str, InputFieldSpec]:
        return {"q_underflow": InputFieldSpec((), "m3/h"), CONTEXT_TEMPERATURE: InputFieldSpec((), "K")}

    @property
    def stateful(self) -> bool:
        return True

    def evaluate_group(
        self, group_name: str, state: jax.Array, reads: Mapping[LocalField, jax.Array], inputs: Mapping[str, jax.Array], params: SettlerParams
    ) -> GroupResult:
        match group_name:
            case "flow":
                return GroupResult(_hydraulics(reads[FEED_FLOW], inputs["q_underflow"]))
            case "composition":
                return GroupResult(self._outlet_compositions(state, reads))
            case "context":
                return self.context.evaluate(OUTLETS, inputs)
            case _:
                raise ValueError(f"layered settler has no group {group_name!r}")

    def derivatives(self, state: jax.Array, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: SettlerParams, outlets: Mapping[str, Stream]) -> jax.Array:
        feed = inlets["feed"]
        effluent = outlets["effluent"].flow
        underflow = outlets["underflow"].flow
        layer_height = params.height / params.n_layers
        return (self._advection(state, feed, effluent, underflow, params) + self._settling(state, feed, params)) / layer_height

    def project(self, state: jax.Array, params: SettlerParams) -> jax.Array:
        return jnp.maximum(state, 0.0)

    def _outlet_compositions(self, state: jax.Array, reads: Mapping[LocalField, jax.Array]) -> tuple[jax.Array, jax.Array]:
        layers = (state[-1], state[0])
        if self.particulates is ParticulateOutlets.LAYER_COMPOSITION:
            return layers
        feed = reads[FEED_COMPONENTS]
        feed_tss = self.schema.tss(feed)
        has_solids = feed_tss > 0.0
        fractions = feed / jnp.where(has_solids, feed_tss, 1.0)
        replaced = self.schema.particulate_mask & has_solids
        effluent, underflow = (jnp.where(replaced, self.schema.tss(layer) * fractions, layer) for layer in layers)
        return effluent, underflow

    def _advection(self, state: jax.Array, feed: Stream, effluent: jax.Array, underflow: jax.Array, params: SettlerParams) -> jax.Array:
        """Bulk transport flux per layer: up above the feed layer, down below it."""
        up = effluent / params.area
        down = underflow / params.area
        empty = jnp.zeros((1, state.shape[1]))
        from_below = jnp.concatenate([empty, state[:-1]])
        from_above = jnp.concatenate([state[1:], empty])

        layer = jnp.arange(params.n_layers)[:, None]
        rising = up * (from_below - state)
        sinking = down * (from_above - state)
        fed = feed.flow / params.area * feed.components - (up + down) * state
        return jnp.where(layer > params.feed_layer, rising, jnp.where(layer < params.feed_layer, sinking, fed))

    def _settling(self, state: jax.Array, feed: Stream, params: SettlerParams) -> jax.Array:
        """Gravity flux per layer, apportioned to particulates by their share of each layer's solids."""
        tss = self.schema.tss(state)
        excess = jnp.maximum(tss - params.f_ns * self.schema.tss(feed.components), 0.0)
        velocity = jnp.clip(params.v0 * (jnp.exp(-params.r_h * excess) - jnp.exp(-params.r_p * excess)), 0.0, params.v0_max)
        flux = velocity * tss

        # Boundary b lies between layer b + 1 above and layer b below.
        boundary = jnp.arange(1, params.n_layers)
        limited = jnp.minimum(flux[1:], flux[:-1])
        thickened = (boundary <= params.feed_layer) | (tss[:-1] > params.x_t)
        solids_flux = jnp.where(thickened, limited, flux[1:])

        source = state[1:] * self.schema.particulate_mask
        share = source / jnp.where(tss[1:] > 0.0, tss[1:], 1.0)[:, None]
        carried = solids_flux[:, None] * share
        empty = jnp.zeros((1, state.shape[1]))
        return jnp.concatenate([carried, empty]) - jnp.concatenate([empty, carried])


def _hydraulics(feed_flow: jax.Array, q_underflow: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Effluent and underflow flows: the underflow request clipped to the feed, the effluent the rest."""
    underflow = jnp.clip(q_underflow, 0.0, feed_flow)
    return feed_flow - underflow, underflow
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('I. Takács', 'P. Patry', 'D. Nolasco'),
        year=1991,
        title='A dynamic model of the clarification-thickening process',
        venue='Water Research',
        doi='10.1016/0043-1354(91)90066-Y',
        note='Double-exponential settling velocity and layered clarification model.',
    ),
    Citation(
        authors=('Alex et al.',),
        year=2008,
        title='Benchmark Simulation Model No. 1 (BSM1)',
        venue='Lund University report LTH-IEA-7229',
        url='https://www2.iea.lth.se/publications/Reports/LTH-IEA-7229.pdf',
        note='Section 2.3.3 BSM1 parameter configuration.',
    ),
)
