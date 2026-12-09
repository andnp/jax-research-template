"""Operating costs of the H2S scrubber's chemical dosing and makeup water."""

from dataclasses import dataclass


@dataclass(frozen=True)
class H2SOperatingCosts:
    """The reward's OPEX weight and the hourly cost of each dosing pump's speed and the makeup flow."""

    weight: float = 0.12  # Preserves the prior tradeoff for 5-minute steps after integrating $/h.
    caustic_per_rpm_h: float = 0.4536  # $/h per rpm.
    bleach_per_rpm_h: float = 1.355  # $/h per rpm (1.632 L/h per rpm × $0.83/L)
    makeup_per_l_per_min_h: float = 0.084  # $/h per L/min (plant OPEX tag coefficient)
