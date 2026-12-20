"""Membrane filtration unit model with fouling dynamics.

Models a low-pressure membrane (MF/UF) with:
- Reversible fouling (removed by backwash)
- Irreversible fouling (slow accumulation, requires CIP)
- Transmembrane pressure (TMP) that rises with fouling
- Air scour reduces fouling rate
- Backwash restores reversible permeability

The resistance-in-series model:
    TMP = J * mu * (R_m + R_rev + R_irr)
where J = flux (m/s), mu = viscosity, R = resistance.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.citations import Citation
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.events import CrossingDirection, EventSpec, EventTolerance, Modes
from process_control.fields import EvaluationGroup, GroupResult, InputFieldSpec, LocalField, Phase, PortSpec, StreamField
from process_control.flowsheet import RhsEvaluation
from process_control.fluids.water_viscosity import water_viscosity
from process_control.integration_policy import IntegrationPolicy
from process_control.integration_records import check_result
from process_control.ledger import LedgerSpec
from process_control.streams import Stream
from process_control.unit_registry import SECONDS_PER_HOUR


@jax_dataclass
class MembraneParams:
    area: float = 100.0  # membrane area (m²)
    pump_efficiency: float = 0.7
    # Measured clean UF/NF membrane resistances run ~1e12-1e14 1/m depending on
    # pore size (tighter membranes resist more): 2.2e13-9.0e13 1/m for 300-8000 Da
    # UF/NF membranes, https://pmc.ncbi.nlm.nih.gov/articles/PMC5618119/. This
    # benchmark models a looser MF/UF membrane, near the low end of that range.
    r_membrane: float = 1e12  # clean membrane resistance (1/m)
    water_temp_c: float = 20.0  # feed/membrane temperature (°C)
    max_tmp: float = 2.0e5  # max TMP before damage (Pa) — ~2 bar

    # Cake fouling: deposited cake mass per unit area grows as J*C*dt (the
    # classical cake-filtration form underlying the Darcy's-law resistance
    # model TMP = J*mu*(R_m + R_cake); Hermia, "Constant Pressure Blocking
    # Filtration Laws — Application to Power-law Non-Newtonian Fluids,"
    # Trans IChemE 60(3):183-187, 1982), and each mass increment adds
    # resistance alpha_cake * mass. Reported specific cake resistances for
    # particulate/NOM cakes span ~1e13-1e16 m/kg; alpha_cake below sits near
    # the low (more permeable) end for reduced-order tuning of this benchmark.
    alpha_cake: float = 5e13  # specific cake resistance (m/kg)
    # Fraction of each cake increment that remains after backwash (compaction
    # or pore blocking rather than a loose cake) — reduced-order tuning value,
    # not verified against a specific measured source.
    irr_fraction: float = 0.01
    air_scour_factor: float = 0.6  # fouling rate reduction at max air scour

    # Above the critical flux, fouling accelerates rather than merely scaling
    # with J (Field, Wu, Howell & Gupta 1995, "Critical flux concept for
    # microfiltration fouling", J. Membrane Sci. 100:259-272,
    # https://doi.org/10.1016/0376-7388(94)00265-Z). The gain is a reduced-order
    # tuning value, not itself from that source.
    flux_critical: float = 0.03  # critical flux (m/h)
    flux_critical_gain: float = 2.0  # extra fouling multiplier per m/h above critical

    # Backwash
    bw_recovery: float = 0.95  # fraction of reversible fouling removed per backwash
    bw_duration: float = 0.005  # backwash duration (h) — ~18s
    bw_flux_ratio: float = 2.0  # backwash flux as multiple of operating flux

    # Feed quality → permeate quality
    rejection: float = 0.999  # TSS rejection: -log10(1 - rejection) = 3 (log-3 removal)

    # CIP (chemical in place cleaning)
    cip_recovery: float = 0.80  # fraction of irreversible fouling removed per CIP
    # Assumed reversible-resistance recovery; the legacy trip clears it instantly.
    cip_reversible_recovery: float = 0.999
    cip_interval: float = 720.0  # hours between CIPs (~30 days)
    forced_cip_duration: float | None = None  # enabled when pressure-triggered CIP is configured


@jax_dataclass
class MembraneUnitState:
    r_reversible: jax.Array
    r_irreversible: jax.Array
    backwash_time: jax.Array
    cip_time: jax.Array


def membrane_ledger() -> LedgerSpec[Mapping[str, object], RhsEvaluation]:
    def rates(
        state: Mapping[str, object],
        evaluation: RhsEvaluation,
        inputs: Mapping[str, jax.Array],
        context: object,
    ) -> Mapping[str, jax.Array]:
        del state, inputs, context
        return {
            "backwash_time": evaluation.diagnostics[("membrane", "backwash_rate")],
            "cip_time": evaluation.diagnostics[("membrane", "cip_rate")],
            "pumping_energy": evaluation.diagnostics[("membrane", "pumping_power_kw")],
        }

    return LedgerSpec(
        "membrane",
        {
            "backwash_time": "dimensionless",
            "cip_time": "dimensionless",
            "pumping_energy": "kW",
        },
        rates,
    )


BACKWASH_ACTIVE = "backwash_active"
BACKWASH_LATCHED = "backwash_latched"
CIP_ACTIVE = "cip_active"
FLUX_INPUT = "flux_m_per_h"
SCOUR_INPUT = "air_scour"
BACKWASH_INPUT = "backwash_trigger"
BACKWASH_END_TOLERANCE = EventTolerance(time_h=1e-6, surface=1e-6)
CIP_END_TOLERANCE = EventTolerance(time_h=1e-6, surface=1e-6)
PRESSURE_TOLERANCE = EventTolerance(time_h=1e-6, surface=1e-1)


def membrane_schema() -> ComponentSchema:
    """Schema for total suspended solids carried by a membrane stream."""
    return ComponentSchema(
        names=("tss",),
        particulate=(True,),
        tss_factor=(1.0,),
        bases=(ComponentBasis("g/m3", Quantity.PROXY, "TSS"),),
    )


def initial_unit_state(dtype: jax.typing.DTypeLike = jnp.float32) -> MembraneUnitState:
    zero = jnp.zeros((), dtype=dtype)
    return MembraneUnitState(zero, zero, zero, zero)


@dataclass(frozen=True)
class MembraneFiltration:
    """A stream-balanced membrane with continuous fouling and event-driven cleaning."""

    schema: ComponentSchema

    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        return {"feed": PortSpec(self.schema, Phase.LIQUID)}

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        return {"permeate": PortSpec(self.schema, Phase.LIQUID), "retentate": PortSpec(self.schema, Phase.LIQUID)}

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        return (
            EvaluationGroup(
                "flow",
                outputs=(LocalField("permeate", StreamField.FLOW), LocalField("retentate", StreamField.FLOW)),
                reads=(LocalField("feed", StreamField.FLOW),),
                input_names=(FLUX_INPUT, BACKWASH_ACTIVE, CIP_ACTIVE),
                diagnostic_names=(
                    "tmp_pa",
                    "backwash_rate",
                    "cip_rate",
                    "pumping_power_kw",
                ),
            ),
            EvaluationGroup(
                "composition",
                outputs=(LocalField("permeate", StreamField.COMPONENTS), LocalField("retentate", StreamField.COMPONENTS)),
                reads=(LocalField("feed", StreamField.FLOW), LocalField("feed", StreamField.COMPONENTS)),
                input_names=(FLUX_INPUT, BACKWASH_ACTIVE, CIP_ACTIVE),
            ),
            EvaluationGroup(
                "conditions",
                outputs=(
                    LocalField("permeate", StreamField.TEMPERATURE),
                    LocalField("retentate", StreamField.TEMPERATURE),
                    LocalField("permeate", StreamField.PRESSURE),
                    LocalField("retentate", StreamField.PRESSURE),
                ),
                reads=(LocalField("feed", StreamField.TEMPERATURE), LocalField("feed", StreamField.PRESSURE)),
            ),
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return (FLUX_INPUT, SCOUR_INPUT, BACKWASH_INPUT, *self.mode_ports.values())

    @property
    def input_fields(self) -> Mapping[str, InputFieldSpec]:
        return {
            FLUX_INPUT: InputFieldSpec((), "m/h"),
            SCOUR_INPUT: InputFieldSpec((), "dimensionless"),
            BACKWASH_INPUT: InputFieldSpec((), "dimensionless"),
            **{name: InputFieldSpec((), "dimensionless") for name in self.mode_ports.values()},
        }

    @property
    def stateful(self) -> bool:
        return True

    @property
    def mode_ports(self) -> Mapping[str, str]:
        return {
            BACKWASH_ACTIVE: BACKWASH_ACTIVE,
            BACKWASH_LATCHED: BACKWASH_LATCHED,
            CIP_ACTIVE: CIP_ACTIVE,
        }

    def evaluate_group(
        self,
        group_name: str,
        state: MembraneUnitState,
        reads: Mapping[LocalField, jax.Array],
        inputs: Mapping[str, jax.Array],
        params: MembraneParams,
    ) -> GroupResult:
        match group_name:
            case "flow":
                feed_flow = reads[LocalField("feed", StreamField.FLOW)]
                permeate_flow = _permeate_flow(feed_flow, inputs, params)
                tmp = _unit_tmp(state, inputs, params)
                pumping_power = tmp * permeate_flow / (3.6e6 * params.pump_efficiency)
                return GroupResult(
                    (permeate_flow, feed_flow - permeate_flow),
                    (tmp, inputs[BACKWASH_ACTIVE], inputs[CIP_ACTIVE], pumping_power),
                )
            case "composition":
                feed_flow = reads[LocalField("feed", StreamField.FLOW)]
                feed_components = reads[LocalField("feed", StreamField.COMPONENTS)]
                permeate_flow = _permeate_flow(feed_flow, inputs, params)
                permeate_components = _permeate_components(feed_components, self.schema, params)
                retentate_flow = feed_flow - permeate_flow
                retentate_components = _retentate_components(
                    feed_flow, feed_components, permeate_flow, permeate_components, retentate_flow
                )
                return GroupResult((permeate_components, retentate_components))
            case "conditions":
                temperature = reads[LocalField("feed", StreamField.TEMPERATURE)]
                pressure = reads[LocalField("feed", StreamField.PRESSURE)]
                return GroupResult((temperature, temperature, pressure, pressure))
            case _:
                raise ValueError(f"membrane filtration has no group {group_name!r}")

    def derivatives(
        self,
        state: MembraneUnitState,
        inlets: Mapping[str, Stream],
        inputs: Mapping[str, jax.Array],
        params: MembraneParams,
        outlets: Mapping[str, Stream],
    ) -> MembraneUnitState:
        feed = inlets["feed"]
        flux = _operating_flux(inputs, params)
        washing = inputs[BACKWASH_ACTIVE] != 0
        cleaning = inputs[CIP_ACTIVE] != 0
        depositing = ~washing & ~cleaning
        deposition = membrane_deposition_rate(feed.schema.tss(feed.components), flux, inputs[SCOUR_INPUT], params)
        wash_decay = _decay_rate(params.bw_recovery, params.bw_duration)
        cip_duration = 1.0 if params.forced_cip_duration is None else params.forced_cip_duration
        cip_decay = _decay_rate(params.cip_reversible_recovery, cip_duration)
        cip_irreversible_decay = _decay_rate(params.cip_recovery, cip_duration)
        return MembraneUnitState(
            r_reversible=deposition * depositing - wash_decay * state.r_reversible * washing - cip_decay * state.r_reversible * cleaning,
            r_irreversible=(params.irr_fraction * deposition * depositing - cip_irreversible_decay * state.r_irreversible * cleaning),
            backwash_time=inputs[BACKWASH_ACTIVE].astype(state.backwash_time.dtype),
            cip_time=inputs[CIP_ACTIVE].astype(state.cip_time.dtype),
        )

    def project(self, state: MembraneUnitState, params: MembraneParams) -> MembraneUnitState:
        del params
        return MembraneUnitState(
            r_reversible=jnp.maximum(state.r_reversible, 0.0),
            r_irreversible=jnp.maximum(state.r_irreversible, 0.0),
            backwash_time=jnp.maximum(state.backwash_time, 0.0),
            cip_time=jnp.maximum(state.cip_time, 0.0),
        )


def membrane_policy(
    unit: MembraneFiltration,
    tolerance_h: float = 1e-6,
    resistance_tolerance: float = 1e-6,
) -> IntegrationPolicy[MembraneUnitState, MembraneParams]:
    """Declare membrane state validity and event-located wash and forced-CIP transitions."""
    def check_domain_state(
        state: MembraneUnitState,
        inputs: Mapping[str, jax.Array],
        params: MembraneParams,
        modes: Modes,
    ):
        del inputs, params, modes
        nonnegative = (
            (state.r_reversible >= -resistance_tolerance)
            & (state.r_irreversible >= -resistance_tolerance)
        )
        return check_result((~nonnegative,))

    def wash_start(state: MembraneUnitState, params: MembraneParams, modes: Modes, inputs: Mapping[str, jax.Array], fields: Mapping[LocalField, jax.Array]) -> jax.Array:
        del state, params, modes, fields
        return inputs[BACKWASH_INPUT] - 0.5

    def wash_is_ready(modes: Modes) -> jax.Array:
        return (modes[BACKWASH_ACTIVE] == 0) & (modes[BACKWASH_LATCHED] == 0) & (modes[CIP_ACTIVE] == 0)

    def enter_wash(modes: Modes) -> Modes:
        del modes
        return {BACKWASH_ACTIVE: jnp.asarray(1), BACKWASH_LATCHED: jnp.asarray(1)}

    def reset_wash_clock(state: MembraneUnitState) -> MembraneUnitState:
        return replace(state, backwash_time=jnp.zeros_like(state.backwash_time))

    def wash_complete(state: MembraneUnitState, params: MembraneParams, modes: Modes, inputs: Mapping[str, jax.Array], fields: Mapping[LocalField, jax.Array]) -> jax.Array:
        del inputs, fields
        del modes
        return state.backwash_time - params.bw_duration

    def wash_is_active(modes: Modes) -> jax.Array:
        return modes[BACKWASH_ACTIVE] != 0

    def exit_wash(modes: Modes) -> Modes:
        return {BACKWASH_ACTIVE: jnp.asarray(0)}

    def release_trigger(state: MembraneUnitState, params: MembraneParams, modes: Modes, inputs: Mapping[str, jax.Array], fields: Mapping[LocalField, jax.Array]) -> jax.Array:
        del state, params, modes, fields
        return inputs[BACKWASH_INPUT] - 0.5

    def trigger_is_latched(modes: Modes) -> jax.Array:
        return modes[BACKWASH_LATCHED] != 0

    def rearm_trigger(modes: Modes) -> Modes:
        return {BACKWASH_LATCHED: jnp.asarray(0)}

    def cip_start(state: MembraneUnitState, params: MembraneParams, modes: Modes, inputs: Mapping[str, jax.Array], fields: Mapping[LocalField, jax.Array]) -> jax.Array:
        del fields
        if params.forced_cip_duration is None:
            return jnp.asarray(-1.0, dtype=state.backwash_time.dtype)
        return _unit_tmp(state, {**inputs, **modes}, params) - params.max_tmp

    def cip_is_ready(modes: Modes) -> jax.Array:
        return (modes[CIP_ACTIVE] == 0) & (modes[BACKWASH_ACTIVE] == 0)

    def enter_cip(modes: Modes) -> Modes:
        del modes
        return {CIP_ACTIVE: jnp.asarray(1)}

    def reset_cip_clock(state: MembraneUnitState) -> MembraneUnitState:
        return replace(state, cip_time=jnp.zeros_like(state.cip_time))

    def cip_complete(state: MembraneUnitState, params: MembraneParams, modes: Modes, inputs: Mapping[str, jax.Array], fields: Mapping[LocalField, jax.Array]) -> jax.Array:
        del inputs, fields
        if params.forced_cip_duration is None:
            return jnp.asarray(-1.0, dtype=state.backwash_time.dtype)
        del modes
        return state.cip_time - params.forced_cip_duration

    def cip_is_active(modes: Modes) -> jax.Array:
        return modes[CIP_ACTIVE] != 0

    def exit_cip(modes: Modes) -> Modes:
        return {CIP_ACTIVE: jnp.asarray(0)}

    events = (
        EventSpec(
            "backwash_start", wash_start, "trigger fraction", CrossingDirection.UP, wash_is_ready,
            EventTolerance(tolerance_h, 1e-6), enter_wash, (BACKWASH_ACTIVE, BACKWASH_LATCHED),
            reset_state=reset_wash_clock,
        ),
        EventSpec(
            "backwash_complete", wash_complete, "h", CrossingDirection.UP, wash_is_active,
            BACKWASH_END_TOLERANCE, exit_wash, (BACKWASH_ACTIVE,), reset_state=reset_wash_clock,
        ),
        EventSpec(
            "backwash_rearm", release_trigger, "trigger fraction", CrossingDirection.DOWN, trigger_is_latched,
            EventTolerance(tolerance_h, 1e-6), rearm_trigger, (BACKWASH_LATCHED,),
        ),
        EventSpec(
            "forced_cip_start", cip_start, "Pa", CrossingDirection.UP, cip_is_ready,
            PRESSURE_TOLERANCE, enter_cip, (CIP_ACTIVE,), reset_state=reset_cip_clock,
        ),
        EventSpec(
            "forced_cip_complete", cip_complete, "h", CrossingDirection.UP, cip_is_active,
            CIP_END_TOLERANCE, exit_cip, (CIP_ACTIVE,), reset_state=reset_cip_clock,
        ),
    )
    return IntegrationPolicy(("nonnegative_resistance",), check_domain_state, modes=unit.mode_ports, finite_state=True, events=events)


def _tmp_from_resistance(flux: jax.Array, resistance: jax.Array, water_temp_c: float) -> jax.Array:
    return flux * water_viscosity(water_temp_c) * resistance


def membrane_deposition_rate(
    feed_tss_g_m3: jax.Array,
    flux_m_per_h: jax.Array,
    air_scour: jax.Array,
    params: MembraneParams,
) -> jax.Array:
    feed_tss_kg_m3 = feed_tss_g_m3 / 1000.0
    flux_above_critical = jnp.maximum(flux_m_per_h - params.flux_critical, 0.0)
    fouling_flux = flux_m_per_h + params.flux_critical_gain * flux_above_critical
    scour_effect = 1.0 - params.air_scour_factor * jnp.clip(air_scour, 0.0, 1.0)
    return params.alpha_cake * fouling_flux * feed_tss_kg_m3 * scour_effect


def _decay_rate(recovery_fraction: jax.Array | float, duration_h: jax.Array | float) -> jax.Array:
    fraction = jnp.clip(jnp.asarray(recovery_fraction), 0.0, 1.0 - 1e-7)
    duration = jnp.maximum(jnp.asarray(duration_h), jnp.finfo(fraction.dtype).tiny)
    return -jnp.log1p(-fraction) / duration


def _operating_flux(inputs: Mapping[str, jax.Array], params: MembraneParams) -> jax.Array:
    del params
    offline = (inputs[BACKWASH_ACTIVE] != 0) | (inputs[CIP_ACTIVE] != 0)
    return jnp.where(offline, 0.0, jnp.maximum(inputs[FLUX_INPUT], 0.0))


def _permeate_flow(feed_flow: jax.Array, inputs: Mapping[str, jax.Array], params: MembraneParams) -> jax.Array:
    requested = _operating_flux(inputs, params) * params.area
    return jnp.minimum(requested, jnp.maximum(feed_flow, 0.0) * (1.0 - 1e-6))


def _permeate_components(feed_components: jax.Array, schema: ComponentSchema, params: MembraneParams) -> jax.Array:
    rejection = jnp.where(schema.particulate_mask, params.rejection, 0.0)
    return feed_components * (1.0 - rejection)


def _retentate_components(
    feed_flow: jax.Array,
    feed_components: jax.Array,
    permeate_flow: jax.Array,
    permeate_components: jax.Array,
    retentate_flow: jax.Array,
) -> jax.Array:
    residual = feed_flow * feed_components - permeate_flow * permeate_components
    safe_flow = jnp.maximum(retentate_flow, jnp.finfo(retentate_flow.dtype).tiny)
    return residual / safe_flow


def _unit_tmp(state: MembraneUnitState, inputs: Mapping[str, jax.Array], params: MembraneParams) -> jax.Array:
    """Transmembrane pressure in Pa; the operating flux arrives in m/h and is converted to m/s."""
    flux_ms = _operating_flux(inputs, params) / SECONDS_PER_HOUR
    resistance = params.r_membrane + state.r_reversible + state.r_irreversible
    return _tmp_from_resistance(flux_ms, resistance, params.water_temp_c)
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Hermia',),
        year=1982,
        title='Constant pressure blocking filtration laws—application to power-law non-Newtonian fluids',
        venue='Transactions of the Institution of Chemical Engineers 60(3), 183–187',
        note='Cake filtration form underlying TMP resistance accumulation.',
    ),
    Citation(
        authors=('R. W. Field', 'D. Wu', 'J. A. Howell', 'B. Gupta'),
        year=1995,
        title='Critical flux concept for microfiltration fouling',
        venue='Journal of Membrane Science',
        doi='10.1016/0376-7388(94)00265-Z',
        note='Critical-flux fouling onset; the gain parameter is local reduced-order tuning.',
    ),
    Citation(
        authors=('J. Winter', 'B. Barbeau', 'C. Bérubé'),
        year=2017,
        title=(
            'Nanofiltration and Tight Ultrafiltration Membranes for Natural Organic Matter Removal—'
            'Contribution of Fouling and Concentration Polarization to Filtration Resistance'
        ),
        venue='Membranes 7(3), 34',
        doi='10.3390/membranes7030034',
        url='https://pmc.ncbi.nlm.nih.gov/articles/PMC5618119/',
        note='Reported filtration resistance contribution; benchmark uses its low-end resistance as a contextual bound.',
    ),
)
