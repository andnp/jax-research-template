"""Known unit labels with their physical dimension and SI scale."""

from collections.abc import Mapping
from difflib import get_close_matches
from math import pi
from types import MappingProxyType

UNIT_REGISTRY: Mapping[str, tuple[str, float]] = MappingProxyType(
    {
        "%": ("dimensionless", 0.01),
        "1": ("dimensionless", 1.0),
        "K": ("temperature", 1.0),
        "L": ("volume", 1e-3),
        "L/h": ("volume_flow", 1e-3 / 3600.0),
        "L/h/rpm": ("volume_per_rotation", 1e-3 / 3600.0 * 60.0 / (2.0 * pi)),
        "L/min": ("volume_flow", 1e-3 / 60.0),
        "NTU": ("turbidity", 1.0),
        "Pa": ("pressure", 1.0),
        "degC": ("temperature", 1.0),
        "dimensionless": ("dimensionless", 1.0),
        "eq/m3": ("equivalent_concentration", 1.0),
        "fraction": ("dimensionless", 1.0),
        "g": ("mass", 1e-3),
        "g/m3": ("mass_concentration", 1e-3),
        "h": ("time", 3600.0),
        "h-1": ("frequency", 1.0 / 3600.0),
        "kWh": ("energy", 3.6e6),
        "kg": ("mass", 1.0),
        "kg N": ("mass", 1.0),
        "kg/h": ("mass_flow", 1.0 / 3600.0),
        "kg/m3": ("mass_concentration", 1.0),
        "m": ("length", 1.0),
        "m/h": ("velocity", 1.0 / 3600.0),
        "m3": ("volume", 1.0),
        "m3/d": ("volume_flow", 1.0 / 86400.0),
        "m3/h": ("volume_flow", 1.0 / 3600.0),
        "mV": ("voltage", 1e-3),
        "mg COD/L": ("mass_concentration", 1e-3),
        "mg Fe/L": ("mass_concentration", 1e-3),
        "mg N/L": ("mass_concentration", 1e-3),
        "mg O2/L": ("mass_concentration", 1e-3),
        "mg P/L": ("mass_concentration", 1e-3),
        "mg-COD/L": ("mass_concentration", 1e-3),
        "mg-CaCO3/L": ("mass_concentration", 1e-3),
        "mg/L": ("mass_concentration", 1e-3),
        "mg/L as Cl2": ("mass_concentration", 1e-3),
        "mg/L as N": ("mass_concentration", 1e-3),
        "mol/h": ("molar_flow", 1.0 / 3600.0),
        "mol/m3": ("molar_concentration", 1.0),
        "mol/min": ("molar_flow", 1.0 / 60.0),
        "mol/mol": ("dimensionless", 1.0),
        "pH": ("pH", 1.0),
        "ppmv": ("dimensionless", 1e-6),
        "rpm": ("frequency", 2.0 * pi / 60.0),
        "°C": ("temperature", 1.0),
        "°C·h": ("temperature_time", 3600.0),
    }
)


def unit_definition(label: str) -> tuple[str, float]:
    """Return a unit label's dimension and scale to SI, or suggest a known label."""
    try:
        return UNIT_REGISTRY[label]
    except KeyError as error:
        nearest = get_close_matches(label, tuple(UNIT_REGISTRY), n=1, cutoff=0.0)
        suggestion = f"; nearest known unit is {nearest[0]!r}" if nearest else ""
        raise ValueError(f"unknown unit {label!r}{suggestion}") from error


def validate_unit(unit: str | tuple[str, ...]) -> None:
    """Reject unknown labels, preserving component-unit tuples."""
    labels = (unit,) if isinstance(unit, str) else unit
    for label in labels:
        unit_definition(label)
