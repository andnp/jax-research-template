"""Fixed-yield sulfide oxidation follows Choppin & Faulkenberry (1937), doi:10.1021/ja01290a033."""

from fractions import Fraction
from functools import cache

import numpy as np

from process_control.chemistry.aqueous import DEFAULT_REGISTRY
from process_control.chemistry.fast_closure import make_fixed_yield_closure
from process_control.chemistry.reactions import Reaction, compile_reactions
from process_control.citations import Citation
from process_control.units.h2s_scrubber.liquor import LIQUID_BASIS, LIQUID_SCHEMA

_CHOPPIN_FAULKENBERRY = Citation(
    authors=("Choppin", "Faulkenberry"),
    year=1937,
    title="The Oxidation of Aqueous Sulfide Solutions by Hypochlorites",
    venue="Journal of the American Chemical Society 59(11), 2203–2207",
    doi="10.1021/ja01290a033",
    note="Table V",
)

SULFIDE_TO_SULFATE = Reaction(
    "sulfide_to_sulfate",
    (("HS-", -1), ("OCl-", -4), ("SO4--", 1), ("Cl-", 4), ("H+", 1)),
    "per mol S(-II) oxidised",
    sources=(_CHOPPIN_FAULKENBERRY,),
)
SULFIDE_TO_SULFUR = Reaction(
    "sulfide_to_sulfur",
    (("HS-", -1), ("OCl-", -1), ("S8(s)", Fraction(1, 8)), ("Cl-", 1), ("OH-", 1)),
    "per mol S(-II) oxidised",
    sources=(_CHOPPIN_FAULKENBERRY,),
)
_OXIDATION_REACTIONS = compile_reactions(DEFAULT_REGISTRY, (SULFIDE_TO_SULFATE, SULFIDE_TO_SULFUR))

# Choppin & Faulkenberry (1937), Table V: NaOCl equivalents per Na2S at 25 C.
_TABLE_V_PH = np.array([1.00, 2.00, 3.3, 5.4, 7.3, 8.4, 10.0, 11.8, 12.5, 13.4, 13.8, 14.0])
_TABLE_V_NAOCL_PER_NA2S = np.array([4.01, 4.01, 3.74, 3.00, 1.85, 1.63, 1.50, 1.67, 1.86, 2.72, 3.71, 3.98])


def sulfate_yield(ph: float) -> float:
    """Sulfate share of absorbed sulfide at a pH, from the paper's equivalents by X + Y = 1 and X + 4Y = r."""
    # Fixed for a trajectory because it defines the fast-closure chart.
    equivalents = np.interp(ph, _TABLE_V_PH, _TABLE_V_NAOCL_PER_NA2S)
    # The acid-end readings (4.01) sit within experimental error above the all-sulfate limit of 4.
    return float(np.clip((equivalents - 1.0) / 3.0, 0.0, 1.0))


@cache
def oxidation(sulfate_fraction: float):
    """Send the configured sulfide share to sulfate and the remainder to elemental sulfur."""
    return make_fixed_yield_closure(
        LIQUID_BASIS,
        _OXIDATION_REACTIONS,
        {SULFIDE_TO_SULFATE.name: sulfate_fraction, SULFIDE_TO_SULFUR.name: 1.0 - sulfate_fraction},
        "total_sulfide",
        "free_chlorine",
        ("chloride",),
        LIQUID_SCHEMA,
    )

CITATIONS: tuple[Citation, ...] = (
    _CHOPPIN_FAULKENBERRY,
)
