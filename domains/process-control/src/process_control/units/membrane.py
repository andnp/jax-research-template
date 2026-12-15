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
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.events import CrossingDirection, EventSpec, EventTolerance, Modes
from process_control.fields import EvaluationGroup, GroupResult, LocalField, Phase, PortSpec, StreamField
from process_control.fluids.water_viscosity import water_viscosity
from process_control.integration_policy import IntegrationPolicy
from process_control.integration_records import check_result
from process_control.streams import Stream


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
class MembraneState:
    r_reversible: jax.Array  # reversible fouling resistance (1/m)
    r_irreversible: jax.Array  # irreversible fouling resistance (1/m)
    hours_since_bw: jax.Array  # hours since last backwash
    is_backwashing: jax.Array  # whether a backwash continues into the next step
    backwash_remaining: jax.Array  # remaining backwash time (h)
    backwash_trigger_latched: jax.Array  # prevents a held-high command from retriggering
    hours_since_cip: jax.Array  # hours since last CIP
    forced_cip_remaining: jax.Array  # hours remaining in pressure-triggered CIP
    permeate_volume: jax.Array  # cumulative permeate (m³)


@jax_dataclass
class MembraneUnitState:
    r_reversible: jax.Array
    r_irreversible: jax.Array
    backwash_time: jax.Array
    cip_time: jax.Array
    elapsed_time: jax.Array
    permeate_volume: jax.Array
    pumping_energy_kwh: jax.Array


BACKWASH_ACTIVE = "backwash_active"
BACKWASH_LATCHED = "backwash_latched"
BACKWASH_COUNT = "backwash_count"
CIP_ACTIVE = "cip_active"
CIP_COUNT = "cip_count"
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
    return MembraneUnitState(zero, zero, zero, zero, zero, zero, zero)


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
                    "backwash_time_h",
                    "cip_time_h",
                    "permeate_volume_m3",
                    "pumping_energy_kwh",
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
    def stateful(self) -> bool:
        return True

    @property
    def mode_ports(self) -> Mapping[str, str]:
        return {
            BACKWASH_ACTIVE: BACKWASH_ACTIVE,
            BACKWASH_LATCHED: BACKWASH_LATCHED,
            BACKWASH_COUNT: BACKWASH_COUNT,
            CIP_ACTIVE: CIP_ACTIVE,
            CIP_COUNT: CIP_COUNT,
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
                return GroupResult(
                    (permeate_flow, feed_flow - permeate_flow),
                    (tmp, state.backwash_time, state.cip_time, state.permeate_volume, state.pumping_energy_kwh),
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
        permeate_flow = _permeate_flow(feed.flow, inputs, params)
        tmp = _unit_tmp(state, inputs, params)
        return MembraneUnitState(
            r_reversible=deposition * depositing - wash_decay * state.r_reversible * washing - cip_decay * state.r_reversible * cleaning,
            r_irreversible=(params.irr_fraction * deposition * depositing - cip_irreversible_decay * state.r_irreversible * cleaning),
            backwash_time=inputs[BACKWASH_ACTIVE].astype(state.backwash_time.dtype),
            cip_time=inputs[CIP_ACTIVE].astype(state.cip_time.dtype),
            elapsed_time=jnp.ones_like(state.elapsed_time),
            permeate_volume=permeate_flow,
            pumping_energy_kwh=tmp * permeate_flow / (3.6e6 * params.pump_efficiency),
        )

    def project(self, state: MembraneUnitState, params: MembraneParams) -> MembraneUnitState:
        del params
        return MembraneUnitState(
            r_reversible=jnp.maximum(state.r_reversible, 0.0),
            r_irreversible=jnp.maximum(state.r_irreversible, 0.0),
            backwash_time=jnp.maximum(state.backwash_time, 0.0),
            cip_time=jnp.maximum(state.cip_time, 0.0),
            elapsed_time=jnp.maximum(state.elapsed_time, 0.0),
            permeate_volume=jnp.maximum(state.permeate_volume, 0.0),
            pumping_energy_kwh=jnp.maximum(state.pumping_energy_kwh, 0.0),
        )


def membrane_policy(
    unit: MembraneFiltration,
    tolerance_h: float = 1e-6,
    resistance_tolerance: float = 1e-6,
) -> IntegrationPolicy[MembraneUnitState, MembraneParams]:
    """Declare membrane state validity and event-located wash and forced-CIP transitions."""
    def check_state(
        state: MembraneUnitState,
        inputs: Mapping[str, jax.Array],
        params: MembraneParams,
        modes: Modes,
    ):
        del inputs, params, modes
        finite = jnp.all(jnp.stack(tuple(jnp.isfinite(value).all() for value in jax.tree.leaves(state))))
        nonnegative = (
            (state.r_reversible >= -resistance_tolerance)
            & (state.r_irreversible >= -resistance_tolerance)
            & (state.permeate_volume >= 0.0)
            & (state.pumping_energy_kwh >= 0.0)
        )
        return check_result((~finite, ~nonnegative))

    def wash_start(state: MembraneUnitState, params: MembraneParams, modes: Modes, inputs: Mapping[str, jax.Array], fields: Mapping[LocalField, jax.Array]) -> jax.Array:
        del state, params, modes, fields
        return inputs[BACKWASH_INPUT] - 0.5

    def wash_is_ready(modes: Modes) -> jax.Array:
        return (modes[BACKWASH_ACTIVE] == 0) & (modes[BACKWASH_LATCHED] == 0) & (modes[CIP_ACTIVE] == 0)

    def enter_wash(modes: Modes) -> Modes:
        return {
            BACKWASH_ACTIVE: jnp.asarray(1),
            BACKWASH_LATCHED: jnp.asarray(1),
            BACKWASH_COUNT: modes[BACKWASH_COUNT] + 1,
        }

    def wash_complete(state: MembraneUnitState, params: MembraneParams, modes: Modes, inputs: Mapping[str, jax.Array], fields: Mapping[LocalField, jax.Array]) -> jax.Array:
        del inputs, fields
        return state.backwash_time - modes[BACKWASH_COUNT] * params.bw_duration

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
            return jnp.asarray(-1.0, dtype=state.elapsed_time.dtype)
        return _unit_tmp(state, {**inputs, **modes}, params) - params.max_tmp

    def cip_is_ready(modes: Modes) -> jax.Array:
        return (modes[CIP_ACTIVE] == 0) & (modes[BACKWASH_ACTIVE] == 0)

    def enter_cip(modes: Modes) -> Modes:
        return {CIP_ACTIVE: jnp.asarray(1), CIP_COUNT: modes[CIP_COUNT] + 1}

    def cip_complete(state: MembraneUnitState, params: MembraneParams, modes: Modes, inputs: Mapping[str, jax.Array], fields: Mapping[LocalField, jax.Array]) -> jax.Array:
        del inputs, fields
        if params.forced_cip_duration is None:
            return jnp.asarray(-1.0, dtype=state.elapsed_time.dtype)
        return state.cip_time - modes[CIP_COUNT] * params.forced_cip_duration

    def cip_is_active(modes: Modes) -> jax.Array:
        return modes[CIP_ACTIVE] != 0

    def exit_cip(modes: Modes) -> Modes:
        return {CIP_ACTIVE: jnp.asarray(0)}

    events = (
        EventSpec(
            "backwash_start", wash_start, "trigger fraction", CrossingDirection.UP, wash_is_ready,
            EventTolerance(tolerance_h, 1e-6), enter_wash, (BACKWASH_ACTIVE, BACKWASH_LATCHED, BACKWASH_COUNT),
        ),
        EventSpec("backwash_complete", wash_complete, "h", CrossingDirection.UP, wash_is_active, BACKWASH_END_TOLERANCE, exit_wash, (BACKWASH_ACTIVE,)),
        EventSpec(
            "backwash_rearm", release_trigger, "trigger fraction", CrossingDirection.DOWN, trigger_is_latched,
            EventTolerance(tolerance_h, 1e-6), rearm_trigger, (BACKWASH_LATCHED,),
        ),
        EventSpec("forced_cip_start", cip_start, "Pa", CrossingDirection.UP, cip_is_ready, PRESSURE_TOLERANCE, enter_cip, (CIP_ACTIVE, CIP_COUNT)),
        EventSpec("forced_cip_complete", cip_complete, "h", CrossingDirection.UP, cip_is_active, CIP_END_TOLERANCE, exit_cip, (CIP_ACTIVE,)),
    )
    return IntegrationPolicy(("finite", "nonnegative_resistance"), check_state, modes=unit.mode_ports, events=events)


def reset(params: MembraneParams, rng_key: jax.Array):
    return MembraneState(
        r_reversible=jnp.array(0.0),
        r_irreversible=jnp.array(0.0),
        hours_since_bw=jnp.array(0.0),
        is_backwashing=jnp.array(False),
        backwash_remaining=jnp.array(0.0),
        backwash_trigger_latched=jnp.array(False),
        hours_since_cip=jnp.array(0.0),
        forced_cip_remaining=jnp.array(0.0),
        permeate_volume=jnp.array(0.0),
    )


def compute_tmp(
    flux: jax.Array,
    state: MembraneState | MembraneUnitState,
    params: MembraneParams,
):
    """Compute transmembrane pressure (Pa) for given flux."""
    r_total = params.r_membrane + state.r_reversible + state.r_irreversible
    return _tmp_from_resistance(flux, r_total, params.water_temp_c)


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
    flux_ms = _operating_flux(inputs, params) / 3600.0
    resistance = params.r_membrane + state.r_reversible + state.r_irreversible
    return _tmp_from_resistance(flux_ms, resistance, params.water_temp_c)


def relative_permeability(state: MembraneState | MembraneUnitState, params: MembraneParams) -> jax.Array:
    resistance = params.r_membrane + state.r_reversible + state.r_irreversible
    return params.r_membrane / (resistance + 1e-10)


def step(
    state: MembraneState,
    feed_tss: jax.Array,
    flux: jax.Array,
    air_scour: jax.Array,
    do_backwash: jax.Array,
    params: MembraneParams,
    dt: jax.Array,
):
    """Advance membrane by one timestep.

    Args:
        feed_tss: feed TSS (g/m³)
        flux: permeate flux setpoint (m/h) — converted internally to m/s
        air_scour: normalised air scour intensity (0-1)
        do_backwash: rising-edge trigger (1.0 starts one backwash)
        dt: timestep (h)

    Returns:
        (new_state, operating tmp (Pa), permeate_tss, q_permeate, backwash_started, cip_started)
    """
    requested = do_backwash > 0.5
    rising_edge = requested & ~state.backwash_trigger_latched
    start_backwash = rising_edge & ~state.is_backwashing
    duration = jnp.asarray(params.bw_duration)
    remaining_at_start = jnp.where(start_backwash, duration, state.backwash_remaining)
    backwash_active = state.is_backwashing | start_backwash

    # A backwash may occupy only part of a timestep. Held-high and repeated
    # triggers are ignored until the command first returns low.
    wash_time = jnp.where(backwash_active, jnp.minimum(dt, remaining_at_start), 0.0)
    instant_backwash = start_backwash & (duration <= 0.0)
    operating_time = dt - wash_time
    new_bw_remaining = jnp.maximum(remaining_at_start - wash_time, 0.0)
    new_is_backwashing = backwash_active & (new_bw_remaining > 0.0)

    # Cake mass deposits as flux * feed concentration * time; resistance
    # grows as alpha_cake * deposited mass, so higher flux fouls faster for
    # the same feed load. Above the critical flux, deposition accelerates
    # rather than merely scaling with flux (see MembraneParams.flux_critical).
    deposition_rate = membrane_deposition_rate(feed_tss, flux, air_scour, params)
    d_r_rev = deposition_rate * operating_time
    d_r_irr = params.irr_fraction * d_r_rev

    new_r_rev = state.r_reversible
    new_r_irr = state.r_irreversible + d_r_irr

    # Apply cleaning continuously so total recovery does not depend on dt.
    recovery_fraction = jnp.clip(params.bw_recovery, 0.0, 1.0)
    safe_duration = jnp.maximum(duration, jnp.finfo(wash_time.dtype).tiny)
    wash_fraction = jnp.where(duration > 0.0, wash_time / safe_duration, 0.0)
    recovery_multiplier = (1.0 - recovery_fraction) ** wash_fraction
    recovery_multiplier = jnp.where(instant_backwash, 1.0 - recovery_fraction, recovery_multiplier)
    new_r_rev = new_r_rev * recovery_multiplier + d_r_rev

    # Automatic CIP at interval
    do_cip = (state.hours_since_cip + dt) >= params.cip_interval
    new_r_irr = jnp.where(
        do_cip,
        new_r_irr * (1.0 - params.cip_recovery),
        new_r_irr,
    )

    # Report the timestep-average gross permeate flow. Backwash water use is not
    # subtracted; the membrane simply produces no permeate during wash time.
    safe_dt = jnp.maximum(dt, jnp.finfo(operating_time.dtype).tiny)
    operating_fraction = jnp.where(dt > 0.0, operating_time / safe_dt, 0.0)
    effective_flux = flux * operating_fraction
    q_permeate = effective_flux * params.area  # m³/h

    # TMP at current conditions
    # Operating TMP: the pressure while permeating, not diluted by wash time
    # within the step; zero only when the whole step is a wash.
    flux_ms = jnp.where(operating_time > 0.0, flux, 0.0) / 3600.0  # m/h → m/s
    r_total = params.r_membrane + new_r_rev + new_r_irr
    tmp = _tmp_from_resistance(flux_ms, r_total, params.water_temp_c)

    if params.forced_cip_duration is None:
        forced_cip_started = jnp.array(False)
        forced_cip_remaining = jnp.maximum(state.forced_cip_remaining - dt, 0.0)
    else:
        forced_cip_started = tmp >= params.max_tmp
        new_r_rev = jnp.where(forced_cip_started, 0.0, new_r_rev)
        new_r_irr = jnp.where(
            forced_cip_started,
            new_r_irr * (1.0 - params.cip_recovery),
            new_r_irr,
        )
        forced_cip_remaining = jnp.where(
            forced_cip_started,
            params.forced_cip_duration,
            jnp.maximum(state.forced_cip_remaining - dt, 0.0),
        )

    # Permeate quality
    permeate_tss = feed_tss * (1.0 - params.rejection)

    new_state = MembraneState(
        r_reversible=new_r_rev,
        r_irreversible=new_r_irr,
        hours_since_bw=jnp.where(
            backwash_active | instant_backwash,
            operating_time,
            state.hours_since_bw + dt,
        ),
        is_backwashing=new_is_backwashing,
        backwash_remaining=new_bw_remaining,
        backwash_trigger_latched=requested,
        hours_since_cip=jnp.where(do_cip, jnp.array(0.0), state.hours_since_cip + dt),
        forced_cip_remaining=forced_cip_remaining,
        permeate_volume=state.permeate_volume + q_permeate * dt,
    )

    return new_state, tmp, permeate_tss, q_permeate, start_backwash, forced_cip_started
