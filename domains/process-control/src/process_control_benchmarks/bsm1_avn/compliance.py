"""Declared quadrature-backed compliance accumulators for BSM1-AvN."""

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.compliance.composite_sample import CompositeSampleState
from process_control.compliance.composite_sample import advance as advance_composite
from process_control.compliance.composite_sample import reset as reset_composite
from process_control.compliance.rolling_average import RollingAverageState
from process_control.compliance.rolling_average import advance as advance_rolling
from process_control.compliance.rolling_average import mean as rolling_mean
from process_control.compliance.rolling_average import reset as reset_rolling
from process_control.permits.de_abwv_annex1 import ABWV_CLASS_4


@jax_dataclass
class AvNComplianceState:
    """Persistent rolling, composite and annual compliance records."""

    nh4_values: jax.Array
    nh4_weights: jax.Array
    nh4_index: jax.Array
    nges_values: jax.Array
    nges_weights: jax.Array
    nges_index: jax.Array
    nh4_composite_weighted_total: jax.Array
    nh4_composite_total_weight: jax.Array
    nh4_composite_elapsed: jax.Array
    nges_composite_weighted_total: jax.Array
    nges_composite_total_weight: jax.Array
    nges_composite_elapsed: jax.Array
    rolling_nh4: jax.Array
    rolling_nges: jax.Array
    last_composite_nh4: jax.Array
    last_composite_nges: jax.Array
    last_composite_assessed: jax.Array
    composite_count: jax.Array
    assessed_composite_count: jax.Array
    nh4_violation_count: jax.Array
    nges_violation_count: jax.Array
    maximum_nges_exceedance_percent: jax.Array
    levy_assessment_year: jax.Array
    annual_nges_violation_count: jax.Array
    annual_maximum_nges_exceedance_percent: jax.Array
    last_action_aerated_fraction: jax.Array
    last_action_carbon_flow: jax.Array


def reset(window_steps: int = 24 * 60) -> AvNComplianceState:
    """Create empty 24-hour rolling and two-hour composite records."""
    nh4 = reset_rolling(window_steps)
    nges = reset_rolling(window_steps)
    nh4_composite = reset_composite()
    nges_composite = reset_composite()
    return AvNComplianceState(
        nh4.values,
        nh4.weights,
        nh4.index,
        nges.values,
        nges.weights,
        nges.index,
        nh4_composite.weighted_total,
        nh4_composite.total_weight,
        nh4_composite.elapsed,
        nges_composite.weighted_total,
        nges_composite.total_weight,
        nges_composite.elapsed,
        jnp.zeros(()),
        jnp.zeros(()),
        jnp.zeros(()),
        jnp.zeros(()),
        jnp.asarray(False),
        jnp.zeros((), dtype=jnp.int32),
        jnp.zeros((), dtype=jnp.int32),
        jnp.zeros((), dtype=jnp.int32),
        jnp.zeros((), dtype=jnp.int32),
        jnp.zeros(()),
        jnp.asarray(-1, dtype=jnp.int32),
        jnp.zeros((), dtype=jnp.int32),
        jnp.zeros(()),
        jnp.asarray(1.0),
        jnp.zeros(()),
    )


def advance(
    state: AvNComplianceState,
    effluent_volume_m3: jax.Array,
    nh4_mass_g: jax.Array,
    nges_mass_g: jax.Array,
    temperature_hours: jax.Array,
    calendar_year: jax.Array,
    aerated_fraction: jax.Array,
    carbon_flow_m3: jax.Array,
    dt_h: jax.Array,
    composite_window_h: jax.Array | float = 2.0,
) -> AvNComplianceState:
    """Advance one interval from accepted SDK quadratures.

    Concentrations are reconstructed from integrated mass divided by integrated
    flow. No endpoint sample participates in rolling or composite accounting.
    """
    volume = jnp.maximum(effluent_volume_m3, 0.0)
    nh4 = nh4_mass_g / jnp.maximum(volume, jnp.finfo(nh4_mass_g.dtype).tiny)
    nges = nges_mass_g / jnp.maximum(volume, jnp.finfo(nges_mass_g.dtype).tiny)
    temperature = temperature_hours / jnp.maximum(dt_h, jnp.finfo(dt_h.dtype).tiny)
    nh4_rolling = advance_rolling(
        RollingAverageState(state.nh4_values, state.nh4_weights, state.nh4_index), nh4, volume
    )
    nges_rolling = advance_rolling(
        RollingAverageState(state.nges_values, state.nges_weights, state.nges_index), nges, volume
    )
    nh4_composite, nh4_result = advance_composite(
        CompositeSampleState(
            state.nh4_composite_weighted_total,
            state.nh4_composite_total_weight,
            state.nh4_composite_elapsed,
        ),
        nh4,
        volume / jnp.maximum(dt_h, jnp.finfo(dt_h.dtype).tiny),
        temperature,
        dt_h,
        composite_window_h,
    )
    nges_composite, nges_result = advance_composite(
        CompositeSampleState(
            state.nges_composite_weighted_total,
            state.nges_composite_total_weight,
            state.nges_composite_elapsed,
        ),
        nges,
        volume / jnp.maximum(dt_h, jnp.finfo(dt_h.dtype).tiny),
        temperature,
        dt_h,
        composite_window_h,
    )
    assessed = nh4_result.assessed & nges_result.assessed
    nh4_violation = assessed & (nh4_result.value > ABWV_CLASS_4.ammonium_n_mg_l)
    nges_violation = assessed & (nges_result.value > ABWV_CLASS_4.total_n_mg_l)
    exceedance = jnp.maximum(nges_result.value / ABWV_CLASS_4.total_n_mg_l - 1.0, 0.0) * 100.0
    new_year = calendar_year != state.levy_assessment_year
    annual_count = jnp.where(new_year, 0, state.annual_nges_violation_count)
    annual_maximum = jnp.where(new_year, 0.0, state.annual_maximum_nges_exceedance_percent)
    return AvNComplianceState(
        nh4_rolling.values,
        nh4_rolling.weights,
        nh4_rolling.index,
        nges_rolling.values,
        nges_rolling.weights,
        nges_rolling.index,
        nh4_composite.weighted_total,
        nh4_composite.total_weight,
        nh4_composite.elapsed,
        nges_composite.weighted_total,
        nges_composite.total_weight,
        nges_composite.elapsed,
        rolling_mean(nh4_rolling),
        rolling_mean(nges_rolling),
        jnp.where(nh4_result.closed, nh4_result.value, state.last_composite_nh4),
        jnp.where(nges_result.closed, nges_result.value, state.last_composite_nges),
        jnp.where(nges_result.closed, assessed, state.last_composite_assessed),
        state.composite_count + nges_result.closed.astype(jnp.int32),
        state.assessed_composite_count + assessed.astype(jnp.int32),
        state.nh4_violation_count + nh4_violation.astype(jnp.int32),
        state.nges_violation_count + nges_violation.astype(jnp.int32),
        jnp.maximum(state.maximum_nges_exceedance_percent, jnp.where(nges_violation, exceedance, 0.0)),
        calendar_year,
        annual_count + nges_violation.astype(jnp.int32),
        jnp.maximum(annual_maximum, jnp.where(nges_violation, exceedance, 0.0)),
        aerated_fraction,
        carbon_flow_m3,
    )
