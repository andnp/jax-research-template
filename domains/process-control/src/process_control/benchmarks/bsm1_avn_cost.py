"""Euro cost accounting for BSM1 AvN, per one-hour agent step."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control.benchmarks.bsm1 import BSM1State
from process_control.benchmarks.bsm1_measurements import stream_qualities
from process_control.components import ComponentSchema
from process_control.economics.bsm1_energy import aeration_energy, mixing_energy, pumping_energy
from process_control.economics.de_abwag import assessed_annual_levy_eur
from process_control.economics.eu_ets_2025 import ALLOWANCE_EUR_PER_KG_CO2E
from process_control.economics.eurostat_electricity_2026s1 import ELECTRICITY_EUR_PER_KWH
from process_control.economics.gwp_ipcc_ar6 import N2O_GWP_100
from process_control.economics.methanex_methanol_2026q4 import METHANOL_EUR_PER_KG_COD
from process_control.feeds.bsm1_external_carbon import EXTERNAL_CARBON_COD_G_M3
from process_control.permits.de_abwv_annex1 import ABWV_CLASS_4
from process_control.units.exchange import DissolvedGasExchange, DissolvedGasExchangeParams

REWARD_SCALE = 0.03
CARBON_COD_KG_M3 = EXTERNAL_CARBON_COD_G_M3 / 1000.0


@dataclass(frozen=True)
class AvNCostScorer:
    volumes: tuple[float, ...]
    schema: ComponentSchema
    composition_matrix: jax.Array
    exchanges: tuple[tuple[DissolvedGasExchange, DissolvedGasExchangeParams, Mapping[str, str]], ...]
    annual_influent_flow_m3: float
    interval_hours: float
    reward_scale: float = REWARD_SCALE

    def score(
        self,
        record: Mapping[str, jax.Array],
        start: BSM1State,
        end: BSM1State,
        info: Mapping[str, jax.Array],
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        del info
        duration_h = record["kla"].shape[0] * self.interval_hours
        duration_days = duration_h / 24.0
        kla_per_day = record["kla"] * 24.0
        aeration_eur = aeration_energy(kla_per_day, jnp.asarray(self.volumes)) * duration_days * ELECTRICITY_EUR_PER_KWH
        pumping_eur = pumping_energy(record["q_a"] * 24.0, record["q_r"] * 24.0, record["q_w"] * 24.0) * duration_days * ELECTRICITY_EUR_PER_KWH
        mixing_eur = mixing_energy(jnp.asarray(self.volumes), kla_per_day) * duration_days * ELECTRICITY_EUR_PER_KWH
        energy = aeration_eur + pumping_eur + mixing_eur
        carbon_flow = record.get("additional_inlet_external_carbon_flow", jnp.zeros_like(record["q_in"]))
        carbon_proxy = jnp.sum(carbon_flow) * self.interval_hours * CARBON_COD_KG_M3 * METHANOL_EUR_PER_KG_COD
        n2o_n_kg = self._stripped_n2o(record) * self.interval_hours / 1000.0
        n2o_eur = n2o_n_kg * (44.0 / 28.0) * N2O_GWP_100 * ALLOWANCE_EUR_PER_KG_CO2E
        permit_previous = self._assessed_levy(start.extension_state)
        annual_starting_levy = assessed_annual_levy_eur(ABWV_CLASS_4.total_n_mg_l, self.annual_influent_flow_m3, 0.0, 0)
        permit_previous = jnp.where(
            start.extension_state["levy_assessment_year"] != end.extension_state["levy_assessment_year"],
            annual_starting_levy,
            permit_previous,
        )
        permit_current = self._assessed_levy(end.extension_state)
        permit_increment = permit_current - permit_previous
        influent_n_kg = jnp.sum(record["q_in"] * record["influent_n_tot"]) * self.interval_hours / 1000.0
        emission_factor = n2o_n_kg / jnp.maximum(influent_n_kg, jnp.finfo(influent_n_kg.dtype).tiny)
        average_effluent = jnp.sum(record["effluent"] * record["effluent_flow"][:, None], axis=0) / jnp.maximum(
            jnp.sum(record["effluent_flow"]), jnp.finfo(record["effluent_flow"].dtype).tiny
        )
        qualities = stream_qualities(average_effluent, self.composition_matrix, self.schema)
        nh4 = qualities["s_nh"]
        no2 = average_effluent[self.schema.index("s_no2")]
        no3 = average_effluent[self.schema.index("s_no3")]
        oxidized_n = no2 + no3
        extension = end.extension_state
        total = energy + carbon_proxy + n2o_eur + permit_increment
        cost_info = {
            "aeration_eur": aeration_eur,
            "pumping_eur": pumping_eur,
            "mixing_eur": mixing_eur,
            "carbon_proxy_eur": carbon_proxy,
            "n2o_eur": n2o_eur,
            "permit_levy_increment_eur": permit_increment,
            "constraint_cost": (
                extension["nh4_violation_count"]
                - start.extension_state["nh4_violation_count"]
                + extension["n_ges_violation_count"]
                - start.extension_state["n_ges_violation_count"]
            ),
            "total_cost_eur": total,
            "energy_eur": energy,
            "n2o_n_kg": n2o_n_kg,
            "influent_n_kg": influent_n_kg,
            "n2o_emission_factor": emission_factor,
            "effluent_nh4_mg_l": nh4,
            "effluent_no2_mg_l": no2,
            "effluent_no3_mg_l": no3,
            "effluent_tn_mg_l": qualities["n_tot"],
            "effluent_n_ges_mg_l": qualities["s_nh"] + qualities["s_nox"],
            "rolling_24h_effluent_nh4_mg_l": extension["rolling_24h_effluent_nh4"],
            "rolling_24h_effluent_n_ges_mg_l": extension["rolling_24h_effluent_n_ges"],
            "composite_nh4_mg_l": extension["last_composite_nh4"],
            "composite_n_ges_mg_l": extension["last_composite_n_ges"],
            "composite_assessed": extension["last_composite_assessed"],
            "composite_count": extension["composite_count"],
            "assessed_composite_count": extension["assessed_composite_count"],
            "nh4_violation_count": extension["nh4_violation_count"],
            "n_ges_violation_count": extension["n_ges_violation_count"],
            "maximum_n_ges_exceedance_percent": extension["maximum_n_ges_exceedance_percent"],
            "nitrite_share_oxidized_n": no2 / jnp.maximum(oxidized_n, jnp.finfo(oxidized_n.dtype).tiny),
            "do_setpoint": record["action_do_setpoint"][-1],
            "aerated_fraction": record["action_aerated_fraction"][-1],
            "carbon_flow_m3_h": record["action_carbon_flow"][-1],
        }
        return -self.reward_scale * total, cost_info

    def _assessed_levy(self, state: Mapping[str, jax.Array]) -> jax.Array:
        return assessed_annual_levy_eur(
            ABWV_CLASS_4.total_n_mg_l,
            self.annual_influent_flow_m3,
            state["annual_maximum_n_ges_exceedance_percent"],
            state["annual_n_ges_violation_count"],
        )

    def _stripped_n2o(self, record: Mapping[str, jax.Array]) -> jax.Array:
        exchange, params, channel_map = next(
            (exchange, params, channel_map) for exchange, params, channel_map in self.exchanges if exchange.gas == "N2O"
        )
        component_index = self.schema.index(channel_map["N2O"])
        reactor_indices = tuple(range(len(self.volumes)))
        volumes = jnp.asarray(self.volumes)

        def interval_flux(reactors: jax.Array, kla: jax.Array, temperature_k: jax.Array) -> jax.Array:
            def reactor_flux(index: int) -> jax.Array:
                concentration = reactors[index, component_index]
                rate = exchange.rates(jnp.array([concentration]), {"kla": kla[index]}, temperature_k, params)[0]
                return jnp.maximum(-rate, 0.0) * volumes[index]

            return sum((reactor_flux(index) for index in reactor_indices), jnp.zeros(()))

        return jnp.sum(jax.vmap(interval_flux)(record["reactors"], record["kla"], record["temperature_k"]))
