"""Report-only nitrogen permit context from EU wastewater directives and their annual-mean regimes.

The corrigendum to Directive (EU) 2024/3019 dated 16 January 2025 has not been checked.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class NitrogenPreset:
    directive: str
    population_equivalent: str
    total_n_mg_l: float
    annual_mean: bool
    alternative_reduction_percent: float


DIRECTIVE_91_271 = (
    NitrogenPreset("91/271/EEC", "10,000–100,000", 15.0, True, 70.0),
    NitrogenPreset("91/271/EEC", ">100,000", 10.0, True, 70.0),
)
DIRECTIVE_2024_3019 = (
    NitrogenPreset("(EU) 2024/3019", "10,000–150,000", 10.0, True, 80.0),
    NitrogenPreset("(EU) 2024/3019", "≥150,000", 8.0, True, 80.0),
)
