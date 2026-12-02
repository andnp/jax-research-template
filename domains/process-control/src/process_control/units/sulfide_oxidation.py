"""Fixed-yield sulfide oxidation follows Choppin & Faulkenberry (1937), doi:10.1021/ja01290a033."""

from fractions import Fraction
from functools import cache

from process_control.chemistry.aqueous import DEFAULT_REGISTRY
from process_control.chemistry.fast_closure import make_fixed_yield_closure
from process_control.chemistry.reactions import Reaction, compile_reactions
from process_control.units.scrubber_liquid_chemistry import LIQUID_BASIS, LIQUID_SCHEMA

SULFIDE_TO_SULFATE = Reaction(
    "sulfide_to_sulfate",
    (("HS-", -1), ("OCl-", -4), ("SO4--", 1), ("Cl-", 4), ("H+", 1)),
    "per mol S(-II) oxidised",
    sources=("Choppin & Faulkenberry 1937, https://doi.org/10.1021/ja01290a033",),
)
SULFIDE_TO_SULFUR = Reaction(
    "sulfide_to_sulfur",
    (("HS-", -1), ("OCl-", -1), ("S8(s)", Fraction(1, 8)), ("Cl-", 1), ("OH-", 1)),
    "per mol S(-II) oxidised",
    sources=("Choppin & Faulkenberry 1937, https://doi.org/10.1021/ja01290a033",),
)
_OXIDATION_REACTIONS = compile_reactions(DEFAULT_REGISTRY, (SULFIDE_TO_SULFATE, SULFIDE_TO_SULFUR))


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
