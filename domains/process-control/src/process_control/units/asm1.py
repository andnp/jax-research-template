import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.binding import NamedAccess, Requirement
from process_control.citations import Citation
from process_control.components import ComponentBasis, ComponentSchema, Quantity


@jax_dataclass
class ASM1State:
    """Full ASM1 state for one CSTR reactor (13 components).

    Units: g COD/m³ for organic carbon fractions (s_i through x_p),
           g O₂/m³ for s_o, g N/m³ for nitrogen fractions,
           mol HCO₃⁻/m³ for s_alk.
    """

    s_i: jax.Array  # soluble inert organic matter (g COD/m³)
    s_s: jax.Array  # readily biodegradable substrate (g COD/m³)
    x_i: jax.Array  # inert particulate organic matter (g COD/m³)
    x_s: jax.Array  # slowly biodegradable substrate (g COD/m³)
    x_bh: jax.Array  # heterotrophic biomass (g COD/m³)
    x_ba: jax.Array  # autotrophic biomass (g COD/m³)
    x_p: jax.Array  # inert particulate products from decay (g COD/m³)
    s_o: jax.Array  # dissolved oxygen (g O₂/m³)
    s_no: jax.Array  # nitrate + nitrite (g N/m³)
    s_nh: jax.Array  # ammonium (g N/m³)
    s_nd: jax.Array  # soluble biodegradable organic nitrogen (g N/m³)
    x_nd: jax.Array  # particulate biodegradable organic nitrogen (g N/m³)
    s_alk: jax.Array  # alkalinity (mol HCO₃⁻/m³)

    @staticmethod
    def create(
        s_i: float = 30.0,
        s_s: float = 2.0,
        x_i: float = 1000.0,
        x_s: float = 60.0,
        x_bh: float = 2500.0,
        x_ba: float = 150.0,
        x_p: float = 450.0,
        s_o: float = 0.0,
        s_no: float = 8.0,
        s_nh: float = 5.0,
        s_nd: float = 1.0,
        x_nd: float = 4.0,
        s_alk: float = 5.0,
    ) -> "ASM1State":
        return ASM1State(
            s_i=jnp.array(s_i),
            s_s=jnp.array(s_s),
            x_i=jnp.array(x_i),
            x_s=jnp.array(x_s),
            x_bh=jnp.array(x_bh),
            x_ba=jnp.array(x_ba),
            x_p=jnp.array(x_p),
            s_o=jnp.array(s_o),
            s_no=jnp.array(s_no),
            s_nh=jnp.array(s_nh),
            s_nd=jnp.array(s_nd),
            x_nd=jnp.array(x_nd),
            s_alk=jnp.array(s_alk),
        )


ASM1_SCHEMA = ComponentSchema(
    names=("s_i", "s_s", "x_i", "x_s", "x_bh", "x_ba", "x_p", "s_o", "s_no", "s_nh", "s_nd", "x_nd", "s_alk"),
    particulate=(False, False, True, True, True, True, True, False, False, False, False, True, False),
    tss_factor=(0.0, 0.0, 0.75, 0.75, 0.75, 0.75, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    # Alex et al. (2008), Table 6; alkalinity counts acid-neutralizing equivalents by ASM1 convention,
    # not bicarbonate concentration or total inorganic carbon.
    bases=(
        *(ComponentBasis("g/m3", Quantity.COD, "COD"),) * 7,
        ComponentBasis("g/m3", Quantity.SPECIES, "O2"),
        *(ComponentBasis("g/m3", Quantity.ELEMENT, "N"),) * 4,
        ComponentBasis("mol/m3", Quantity.EQUIVALENT, "HCO3-"),
    ),
)


def _asm1_requirements(*names: str) -> tuple[Requirement, ...]:
    return tuple(Requirement(name, ASM1_SCHEMA.bases[ASM1_SCHEMA.index(name)]) for name in names)


# s_i and x_i take part in no reaction; x_p and s_alk are produced but never limit a rate.
ASM1_ACCESS = NamedAccess(
    reads=_asm1_requirements("s_s", "x_s", "x_bh", "x_ba", "s_o", "s_no", "s_nh", "s_nd", "x_nd"),
    writes=_asm1_requirements("s_s", "x_s", "x_bh", "x_ba", "x_p", "s_o", "s_no", "s_nh", "s_nd", "x_nd", "s_alk"),
)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('M. Henze', 'C. P. L. Grady Jr.', 'W. Gujer', 'G. V. R. Marais', 'T. Matsuo'),
        year=1987,
        title='A general model for single-sludge wastewater treatment systems',
        venue='Water Research 21(5), 505–515',
        doi='10.1016/0043-1354(87)90058-3',
    ),
)
