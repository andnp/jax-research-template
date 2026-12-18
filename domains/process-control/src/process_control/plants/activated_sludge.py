"""Activated-sludge plants: a train of aerated reactors with an internal recycle ahead of a layered settler.

The influent, internal recycle and return sludge mix into the first reactor. After the last reactor a
splitter draws the internal recycle (`q_a`) and sends the rest to the settler, whose underflow
(`q_underflow`) splits into the return sludge (`q_r`) and the waste sludge. Every reactor reads its own
`kla_<i>` signal, counted from 1, and the shared `temperature` signal (°C). Every reactor, the inlet mixer
and the settler leave at the layout's prescribed context, whose temperature is the `temperature_k` signal
(K). Flows are in m³/h and kLa in h⁻¹.

The BSM1 layout follows Alex et al. (2008), Sec. 2:
https://www2.iea.lth.se/publications/Reports/LTH-IEA-7229.pdf
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control.fields import Phase, PortSpec, PrescribedContext
from process_control.flowsheet import Flowsheet, Mixer, Node, Port, Splitter, build_flowsheet
from process_control.integration_policy import finite_only_policy
from process_control.kinetics import KineticSource
from process_control.plants.biology import ActivatedSludgeBiology
from process_control.units.asm1 import ASM1_SCHEMA
from process_control.units.asm1_composition import asm1_composition
from process_control.units.asm1_parameters import ASM1Params
from process_control.units.asm1_rates import ASM1Kinetics
from process_control.units.bsm1_oxygen import BSM1_PRESSURE_PA, bsm1_oxygen_saturation
from process_control.units.exchange import OXYGEN_BASIS, DissolvedGasExchange, DissolvedGasExchangeParams, ExchangeSource
from process_control.units.layered_settler import BSM1_SETTLER, LayeredSettler, ParticulateOutlets, SettlerParams
from process_control.units.reactive_cstr import ReactiveCSTR, ReactiveCSTRParams, nonnegative, unchanged


@dataclass(frozen=True)
class AdditionalFeedInlet:
    """A named feed entering a selected reactor in the activated-sludge train."""

    name: str
    reactor: str


@dataclass(frozen=True)
class ActivatedSludgeLayout[P]:
    """Reactor volumes in flow order (m³), the biology every reactor shares, and the secondary settler.

    Each reactor runs the biology kinetics and the aeration, whose oxygen binds to its oxygen channel, and
    `projection` keeps each integration substep's reactor state admissible. `context` sets the outlet
    temperature and pressure of every unit that does not forward its inlet's.
    """

    volumes: tuple[float, ...]
    biology: ActivatedSludgeBiology[P]
    aeration: DissolvedGasExchange
    aeration_params: DissolvedGasExchangeParams
    context: PrescribedContext
    projection: Callable[[jax.Array], jax.Array] = unchanged
    settler: SettlerParams = BSM1_SETTLER
    particulates: ParticulateOutlets = ParticulateOutlets.FEED_FRACTIONS
    additional_exchanges: tuple[tuple[DissolvedGasExchange, DissolvedGasExchangeParams, Mapping[str, str]], ...] = ()
    additional_inlets: tuple[AdditionalFeedInlet, ...] = ()

    def __post_init__(self) -> None:
        if not self.volumes or any(volume <= 0 for volume in self.volumes):
            raise ValueError(f"an activated-sludge plant needs at least one reactor of positive volume, got {self.volumes}")
        names = tuple(feed.name for feed in self.additional_inlets)
        unknown = tuple(feed.reactor for feed in self.additional_inlets if feed.reactor not in self.reactors)
        if len(set(names)) != len(names) or "influent" in names or unknown:
            raise ValueError(
                f"additional_inlets must use unique non-'influent' names and existing reactor names "
                f"from {self.reactors}; got {self.additional_inlets}"
            )

    @property
    def reactors(self) -> tuple[str, ...]:
        return tuple(f"reactor_{index}" for index in range(1, len(self.volumes) + 1))

    @property
    def kla_signals(self) -> tuple[str, ...]:
        return tuple(f"kla_{index}" for index in range(1, len(self.volumes) + 1))


BSM1_BIOLOGY = ActivatedSludgeBiology(
    schema=ASM1_SCHEMA,
    kinetics=ASM1Kinetics(),
    kinetics_params=ASM1Params(),
    composition_matrix=asm1_composition,
    oxygen_channel="s_o",
    influent_mapping=lambda components: components,
)

BSM1_LAYOUT = ActivatedSludgeLayout(
    volumes=(1000.0, 1000.0, 1333.0, 1333.0, 1333.0),
    biology=BSM1_BIOLOGY,
    aeration=DissolvedGasExchange("O2", OXYGEN_BASIS, bsm1_oxygen_saturation),
    aeration_params=DissolvedGasExchangeParams(kla_theta=1.024, kla_reference_temperature=15.0),
    context=PrescribedContext(pressure_pa=BSM1_PRESSURE_PA),
    projection=nonnegative,
)


def activated_sludge_flowsheet[P](layout: ActivatedSludgeLayout[P]) -> Flowsheet:
    """The plant with external influent, optional named reactor feeds, effluent, and waste."""
    biology = layout.biology
    schema = biology.schema
    sources = (
        KineticSource.bind(biology.kinetics, biology.kinetics_params, schema),
        ExchangeSource.bind(layout.aeration, layout.aeration_params, schema, {"O2": biology.oxygen_channel}),
        *(
            ExchangeSource.bind(model, params, schema, channel_map)
            for model, params, channel_map in layout.additional_exchanges
        ),
    )
    port = PortSpec(schema, Phase.LIQUID)
    reactor = ReactiveCSTR(schema, sources, projection=layout.projection, context=layout.context)
    first_reactor = layout.reactors[0]
    first_feeds = tuple(feed.name for feed in layout.additional_inlets if feed.reactor == first_reactor)
    nodes: dict[str, Node] = {
        "inlet": Node(
            Mixer(port, ("influent", "internal_recycle", "return_sludge", *first_feeds), layout.context),
            None,
            {"temperature_k": "temperature_k"},
            policy=finite_only_policy(),
        )
    }
    for name, signal, volume in zip(layout.reactors, layout.kla_signals, layout.volumes, strict=True):
        nodes[name] = Node(
            reactor,
            ReactiveCSTRParams(volume=volume),
            {"kla": signal, "temperature": "temperature", "temperature_k": "temperature_k"},
            policy=finite_only_policy(),
        )
    nodes["recycle_split"] = Node(Splitter(port, ("internal_recycle",), "settler_feed"), None, {"internal_recycle": "q_a"}, policy=finite_only_policy())
    nodes["settler"] = Node(
        LayeredSettler(schema, layout.particulates, context=layout.context),
        layout.settler,
        {"q_underflow": "q_underflow", "temperature_k": "temperature_k"},
        policy=finite_only_policy(),
    )
    nodes["sludge_split"] = Node(Splitter(port, ("return_sludge",), "waste"), None, {"return_sludge": "q_r"}, policy=finite_only_policy())

    external_inlets = {"influent": Port("inlet", "influent")}
    feeds_by_reactor = {
        name: tuple(feed for feed in layout.additional_inlets if feed.reactor == name) for name in layout.reactors
    }
    for feed in feeds_by_reactor[first_reactor]:
        external_inlets[feed.name] = Port("inlet", feed.name)

    connections = []
    upstream = Port("inlet", "out")
    for index, reactor_name in enumerate(layout.reactors):
        feeds = feeds_by_reactor[reactor_name]
        if index and feeds:
            mixer_name = f"{reactor_name}_feed_mixer"
            mixer_inlets = ("upstream", *(feed.name for feed in feeds))
            nodes[mixer_name] = Node(Mixer(port, mixer_inlets, layout.context), None, {"temperature_k": "temperature_k"}, policy=finite_only_policy())
            connections.append((upstream, Port(mixer_name, "upstream")))
            for feed in feeds:
                external_inlets[feed.name] = Port(mixer_name, feed.name)
            upstream = Port(mixer_name, "out")
        connections.append((upstream, Port(reactor_name, "in")))
        upstream = Port(reactor_name, "out")
    connections.extend(
        (
            (upstream, Port("recycle_split", "in")),
            (Port("recycle_split", "internal_recycle"), Port("inlet", "internal_recycle")),
            (Port("recycle_split", "settler_feed"), Port("settler", "feed")),
            (Port("settler", "underflow"), Port("sludge_split", "in")),
            (Port("sludge_split", "return_sludge"), Port("inlet", "return_sludge")),
        )
    )
    return build_flowsheet(
        nodes,
        connections,
        inlets=external_inlets,
        outlets={"effluent": Port("settler", "effluent"), "waste": Port("sludge_split", "waste")},
    )


def settled_state[P](layout: ActivatedSludgeLayout[P], reactors: jax.Array, layer_tss: jax.Array) -> dict[str, jax.Array]:
    """Flowsheet state from reactor compositions in flow order and settler layer TSS bottom first.

    Settler layers carry the last reactor's solubles and its particulate fractions of TSS, as the BSM1
    settler outlets do.
    """
    schema = layout.biology.schema
    feed = reactors[-1]
    fractions = jnp.where(schema.particulate_mask, feed / jnp.maximum(schema.tss(feed), 1e-12), 0.0)
    settler = jnp.where(schema.particulate_mask, layer_tss[:, None] * fractions, feed)
    return {**dict(zip(layout.reactors, reactors, strict=True)), "settler": settler}
