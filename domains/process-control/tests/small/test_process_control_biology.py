from dataclasses import dataclass

import jax
import jax.numpy as jnp
from process_control.binding import NamedAccess
from process_control.components import ComponentSchema
from process_control.conservation.composition import totals
from process_control.plants.biology import BIOLOGY_QUALITIES, ActivatedSludgeBiology
from process_control.units.asm1 import ASM1_SCHEMA


@dataclass(frozen=True)
class NoOpKinetics:
    @property
    def access(self) -> NamedAccess:
        return NamedAccess()

    def rates(self, reads: jax.Array, temperature_k: jax.Array, params: None):
        return jnp.zeros((*reads.shape[:-1], 0))


def toy_biology() -> ActivatedSludgeBiology[None]:
    schema = ComponentSchema(
        names=("s_o", "s_nh", "s_no3", "s_no2"),
        particulate=(False, False, False, False),
        tss_factor=(0.0, 0.0, 0.0, 0.0),
        bases=(ASM1_SCHEMA.bases[7], ASM1_SCHEMA.bases[9], ASM1_SCHEMA.bases[8], ASM1_SCHEMA.bases[8]),
    )
    matrix = jnp.zeros((4, len(BIOLOGY_QUALITIES)))
    matrix = matrix.at[1, 5].set(1.0).at[2, 6].set(1.0).at[3, 6].set(1.0)
    return ActivatedSludgeBiology(schema, NoOpKinetics(), None, lambda _: matrix, "s_o", lambda components: components)


def test_biology_totals_sum_two_nox_components() -> None:
    """The fixed s_nox total combines nitrate and nitrite in a toy biology."""
    biology = toy_biology()
    components = jnp.array([8.0, 2.0, 3.0, 4.0])

    quality_values = totals(components, biology.composition_matrix(biology.kinetics_params))

    assert quality_values.shape == (len(BIOLOGY_QUALITIES),)
    assert BIOLOGY_QUALITIES == ("cod", "tkn", "n_tot", "tss", "bod5", "s_nh", "s_nox")
    assert quality_values[5] == 2.0
    assert quality_values[6] == 7.0
