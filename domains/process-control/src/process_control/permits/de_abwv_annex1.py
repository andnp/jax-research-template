"""N requirements from German AbwV Anhang 1, Part C(1), for wastewater treatment plants."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NitrogenLimits:
    ammonium_n_mg_l: float
    total_n_mg_l: float


ABWV_CLASS_4 = NitrogenLimits(ammonium_n_mg_l=10.0, total_n_mg_l=18.0)
ABWV_CLASS_5 = NitrogenLimits(ammonium_n_mg_l=10.0, total_n_mg_l=13.0)
MIN_NITROGEN_ASSESSMENT_TEMPERATURE_C = 12.0


def size_class_from_raw_bod5_kg_d(load: float) -> int:
    """Select class 4 or 5 from the raw BOD5 load, in kg O₂/d."""
    if load < 600.0:
        raise ValueError("this module selects only AbwV size classes 4 and 5")
    return 4 if load <= 6000.0 else 5
