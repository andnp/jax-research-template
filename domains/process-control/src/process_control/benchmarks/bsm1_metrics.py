"""BSM1 performance indices: effluent quality, limit compliance and operating cost.

Pure functions over trajectories (arrays indexed by time), following the
performance-assessment definitions in Alex et al. (2008) §6:
https://www2.iea.lth.se/publications/Reports/LTH-IEA-7229.pdf

All integrals in the reference are rectangular (constant time step), so a
time integral divided by the observation period T reduces to a plain mean;
only sludge production, which divides an inventory change by T, takes the
period. `operational_cost_index` requires every term, so a plant without a
carbon source states EC = 0 rather than inheriting it.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control.benchmarks.bsm1_measurements import stream_qualities
from process_control.units.asm1 import ASM1Params, ASM1State


@dataclass(frozen=True)
class EQIWeights:
    """Pollution-unit weights (g pollution unit / g), Alex et al. (2008) Table 10."""

    b_ss: float = 2.0
    b_cod: float = 1.0
    b_nkj: float = 30.0
    b_no: float = 10.0
    b_bod5: float = 2.0


def effluent_quality_index(
    effluent: ASM1State,
    params: ASM1Params,
    q_e: jax.Array,
    weights: EQIWeights | None = None,
) -> jax.Array:
    """Time-averaged Effluent Quality Index (kg pollution units/d).

    `effluent` fields and `q_e` (m³/d) share a leading time axis.
    """
    if weights is None:
        weights = EQIWeights()
    components = jnp.stack(jax.tree.leaves(effluent), axis=-1)
    qualities = stream_qualities(components, params)
    pollution_load = (
        weights.b_ss * qualities["tss"]
        + weights.b_cod * qualities["cod"]
        + weights.b_nkj * qualities["tkn"]
        + weights.b_no * qualities["s_no"]
        + weights.b_bod5 * qualities["bod5"]
    ) * q_e
    return jnp.mean(pollution_load) / 1000.0


@dataclass(frozen=True)
class EffluentLimits:
    """Effluent quality limits (g/m³), Alex et al. (2008) Table 9."""

    n_tot: float = 18.0
    cod: float = 100.0
    s_nh: float = 4.0
    tss: float = 30.0
    bod5: float = 10.0

    def items(self) -> tuple[tuple[str, float], ...]:
        return (("n_tot", self.n_tot), ("cod", self.cod), ("s_nh", self.s_nh), ("tss", self.tss), ("bod5", self.bod5))


def time_above_limit(concentration: jax.Array, limit: float) -> jax.Array:
    """Fraction of the evaluation time an effluent concentration, sampled at a constant step, exceeds its limit."""
    return jnp.mean(concentration > limit)


def limit_violations(concentration: jax.Array, limit: float) -> jax.Array:
    """Number of violations: crossings of the limit from below to above, along the leading time axis."""
    above = concentration > limit
    return jnp.sum(above[1:] & ~above[:-1])


def percentile_95(concentration: jax.Array) -> jax.Array:
    """The concentration exceeded 5 % of the evaluation time, as BSM1 reports for S_NH, N_tot and TSS."""
    return jnp.percentile(concentration, 95.0)


def aeration_energy(kla_per_day: jax.Array, volumes: jax.Array, s_o_sat: float = 8.0) -> jax.Array:
    """Time-averaged aeration energy AE (kWh/d).

    `kla_per_day` has shape (T, n_reactors) in d⁻¹ (not h⁻¹); `volumes` (m³)
    has shape (n_reactors,).
    """
    kla_volume = jnp.sum(kla_per_day * volumes, axis=-1)
    return s_o_sat / (1.8 * 1000.0) * jnp.mean(kla_volume)


def pumping_energy(q_a: jax.Array, q_r: jax.Array, q_w: jax.Array) -> jax.Array:
    """Time-averaged pumping energy PE (kWh/d) for internal recycle, return sludge, and waste flows (m³/d)."""
    return jnp.mean(0.004 * q_a + 0.008 * q_r + 0.05 * q_w)


def mixing_energy(volumes: jax.Array, kla_per_day: jax.Array, unmixed_threshold: float = 20.0) -> jax.Array:
    """Time-averaged mixing energy ME (kWh/d).

    Any compartment with KLa below `unmixed_threshold` (d⁻¹) needs mechanical
    mixing to keep solids in suspension; aerated compartments normally clear
    the threshold and contribute zero. `volumes`/`kla_per_day` cover all
    reactors, shapes matching `aeration_energy`.
    """
    needs_mixing = kla_per_day < unmixed_threshold
    mixing_load = jnp.sum(jnp.where(needs_mixing, 0.005 * volumes, 0.0), axis=-1)
    return 24.0 * jnp.mean(mixing_load)


def sludge_production(solids_start: jax.Array, solids_end: jax.Array, waste_solids: jax.Array, period: float) -> jax.Array:
    """Sludge production SP (kg SS/d) over `period` days.

    The change in solids held in the reactors and settler (kg SS) from start to end of the period, plus
    the time-averaged wasted solids flow `waste_solids` (kg SS/d).
    """
    return (solids_end - solids_start) / period + jnp.mean(waste_solids)


def operational_cost_index(
    ae: jax.Array,
    pe: jax.Array,
    sp: jax.Array,
    ec: jax.Array | float,
    me: jax.Array,
) -> jax.Array:
    """Operational Cost Index OCI = AE + PE + 5·SP + 3·EC + ME (Alex et al., 2008, §6)."""
    return ae + pe + 5.0 * sp + 3.0 * ec + me


PERCENTILE_QUALITIES = ("s_nh", "n_tot", "tss")
INDICES = ("effluent_quality", "aeration_energy", "pumping_energy", "mixing_energy", "sludge_production", "operational_cost")


@dataclass(frozen=True)
class BSM1EvaluationReport:
    """The BSM1 performance report of Alex et al. (2008) Sec. 6 over an evaluation window.

    `effluent` holds the flow-weighted average effluent components and aggregate qualities (g/m³);
    `indices` EQ, AE, PE, ME, SP and OCI in their per-day units; `percent_time_above_limit` and
    `violations` each Table 9 limit's exceedance; `percentile_95` the effluent S_NH, N_tot and TSS
    exceeded 5 % of the time.
    """

    effluent: Mapping[str, jax.Array]
    indices: Mapping[str, jax.Array]
    percent_time_above_limit: Mapping[str, jax.Array]
    violations: Mapping[str, jax.Array]
    percentile_95: Mapping[str, jax.Array]


def evaluate(
    info: Mapping[str, jax.Array],
    start: int,
    end: int,
    params: ASM1Params | None = None,
    limits: EffluentLimits | None = None,
) -> BSM1EvaluationReport:
    """Report a BSM1 rollout over agent steps [start, end) from its per-step `info`, stacked along time.

    Every step spans the same time, so each index over the window is the mean of its per-step values,
    and the per-step flow-weighted effluent qualities are the samples the limits and percentiles read.
    """
    if params is None:
        params = ASM1Params()
    if limits is None:
        limits = EffluentLimits()
    window = {name: values[start:end] for name, values in info.items()}

    average = jnp.sum(window["effluent_load"], axis=0) / jnp.sum(window["effluent_flow"])
    samples = {quality: window[f"effluent_{quality}"] for quality, _ in limits.items()}
    return BSM1EvaluationReport(
        effluent=stream_qualities(average, params),
        indices={name: jnp.mean(window[name]) for name in INDICES},
        percent_time_above_limit={quality: 100.0 * time_above_limit(samples[quality], limit) for quality, limit in limits.items()},
        violations={quality: limit_violations(samples[quality], limit) for quality, limit in limits.items()},
        percentile_95={quality: percentile_95(samples[quality]) for quality in PERCENTILE_QUALITIES},
    )
