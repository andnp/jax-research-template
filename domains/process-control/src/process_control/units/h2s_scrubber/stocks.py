"""Caustic and hypochlorite dosing stocks for the scrubber liquor."""

from jax.typing import ArrayLike

from process_control.chemistry.stocks import StockChannels, caustic_from_mass_fraction, hypochlorite_from_assay
from process_control.chemistry.thermo import STANDARD_PRESSURE_PA

STOCK_CHANNELS = StockChannels(
    sodium="sodium", chloride="chloride", chlorate="chlorate", free_chlorine="free_chlorine", carbonate="total_carbonate"
)

def caustic_stock(mass_fraction: ArrayLike, density_kg_per_l: ArrayLike, temperature_k: ArrayLike):
    """Sodium hydroxide dosing stock."""
    return caustic_from_mass_fraction(
        channels=STOCK_CHANNELS,
        mass_fraction=mass_fraction,
        density_kg_per_l=density_kg_per_l,
        temperature_k=temperature_k,
        pressure_pa=STANDARD_PRESSURE_PA,
        source="configured caustic strength",
        date="nominal",
    )


def hypochlorite_stock(
    available_cl2_g_per_l: ArrayLike, density_kg_per_l: ArrayLike, temperature_k: ArrayLike, excess_naoh_g_per_l: ArrayLike = 0.0
):
    """Sodium hypochlorite dosing stock from its available-chlorine assay."""
    return hypochlorite_from_assay(
        channels=STOCK_CHANNELS,
        available_cl2_g_per_l=available_cl2_g_per_l,
        density_kg_per_l=density_kg_per_l,
        temperature_k=temperature_k,
        pressure_pa=STANDARD_PRESSURE_PA,
        source="configured hypochlorite assay",
        date="nominal",
        excess_naoh_g_per_l=excess_naoh_g_per_l,
    )

CITATION_EXCEPTION: str = 'Builds caller-configured caustic and bleach stock streams; concentrations and assay metadata are supplied by the caller.'
