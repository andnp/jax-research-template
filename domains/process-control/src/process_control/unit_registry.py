"""Known unit labels with their physical dimension and SI scale.

A label converts as `value_SI = scale * value + offset`; only affine temperatures (`degC`) carry a nonzero
offset, so a converter cannot treat them as kelvin by scale alone. A basis qualifier is part of the dimension,
written `dimension[basis]` (`kg N` is `mass[N]`), so `mg N/L` and `mg/L` are not interchangeable.
"""

from collections.abc import Mapping
from difflib import get_close_matches
from math import isclose, pi
from types import MappingProxyType
from typing import NamedTuple

import jax
import jax.numpy as jnp


class UnitDefinition(NamedTuple):
    dimension: str
    scale: float
    offset: float = 0.0


UNIT_REGISTRY: Mapping[str, UnitDefinition] = MappingProxyType(
    {
        "%": UnitDefinition("dimensionless", 0.01),
        "K": UnitDefinition("temperature", 1.0),
        "L": UnitDefinition("volume", 1e-3),
        "L/h": UnitDefinition("volume_flow", 1e-3 / 3600.0),
        "L/h/rpm": UnitDefinition("volume_per_rotation", 1e-3 / 3600.0 * 60.0 / (2.0 * pi)),
        "L/min": UnitDefinition("volume_flow", 1e-3 / 60.0),
        "m3/min": UnitDefinition("volume_flow", 1.0 / 60.0),
        "m3/s": UnitDefinition("volume_flow", 1.0),
        "mL/s": UnitDefinition("volume_flow", 1e-6),
        "NTU": UnitDefinition("turbidity", 1.0),
        "Pa": UnitDefinition("pressure", 1.0),
        "degC": UnitDefinition("temperature", 1.0, 273.15),
        "dimensionless": UnitDefinition("dimensionless", 1.0),
        "eq charge/h": UnitDefinition("equivalent_flow[charge]", 1.0 / 3600.0),
        "eq/m3": UnitDefinition("equivalent_concentration", 1.0),
        "fraction": UnitDefinition("dimensionless", 1.0),
        "cm": UnitDefinition("length", 1e-2),
        "g": UnitDefinition("mass", 1e-3),
        "g/h": UnitDefinition("mass_flow", 1e-3 / 3600.0),
        "g COD": UnitDefinition("mass[COD]", 1e-3),
        "g COD/h": UnitDefinition("mass_flow[COD]", 1e-3 / 3600.0),
        "g N": UnitDefinition("mass[N]", 1e-3),
        "g N/h": UnitDefinition("mass_flow[N]", 1e-3 / 3600.0),
        "g P": UnitDefinition("mass[P]", 1e-3),
        "g CaCO3/h": UnitDefinition("mass_flow[CaCO3]", 1e-3 / 3600.0),
        "g CO2/h": UnitDefinition("mass_flow[CO2]", 1e-3 / 3600.0),
        "g Cl2/h": UnitDefinition("mass_flow[Cl2]", 1e-3 / 3600.0),
        "g P/h": UnitDefinition("mass_flow[P]", 1e-3 / 3600.0),
        "g/m3": UnitDefinition("mass_concentration", 1e-3),
        "h": UnitDefinition("time", 3600.0),
        "h-1": UnitDefinition("frequency", 1.0 / 3600.0),
        "kWh": UnitDefinition("energy", 3.6e6),
        "kW": UnitDefinition("power", 3.6e6 / 3600.0),
        "kg": UnitDefinition("mass", 1.0),
        "kg COD": UnitDefinition("mass[COD]", 1.0),
        "kg COD/h": UnitDefinition("mass_flow[COD]", 1.0 / 3600.0),
        "kg N": UnitDefinition("mass[N]", 1.0),
        "kg N/h": UnitDefinition("mass_flow[N]", 1.0 / 3600.0),
        "kg P": UnitDefinition("mass[P]", 1.0),
        "kg P/h": UnitDefinition("mass_flow[P]", 1.0 / 3600.0),
        "kg/h": UnitDefinition("mass_flow", 1.0 / 3600.0),
        "kg/m3": UnitDefinition("mass_concentration", 1.0),
        "m": UnitDefinition("length", 1.0),
        "m2": UnitDefinition("area", 1.0),
        "m/h": UnitDefinition("velocity", 1.0 / 3600.0),
        "m3": UnitDefinition("volume", 1.0),
        "m3/d": UnitDefinition("volume_flow", 1.0 / 86400.0),
        "m3/h": UnitDefinition("volume_flow", 1.0 / 3600.0),
        "m3/h/V": UnitDefinition("volume_flow_per_voltage", 1.0 / 3600.0),
        "mm": UnitDefinition("length", 1e-3),
        "V": UnitDefinition("voltage", 1.0),
        "mV": UnitDefinition("voltage", 1e-3),
        "mA": UnitDefinition("current", 1e-3),
        "mg CO2/L": UnitDefinition("mass_concentration[CO2]", 1e-3),
        "mg COD/L": UnitDefinition("mass_concentration[COD]", 1e-3),
        "mg Fe/L": UnitDefinition("mass_concentration[Fe]", 1e-3),
        "mg N/L": UnitDefinition("mass_concentration[N]", 1e-3),
        "mg O2/L": UnitDefinition("mass_concentration[O2]", 1e-3),
        "mg P/L": UnitDefinition("mass_concentration[P]", 1e-3),
        "mg-CaCO3/L": UnitDefinition("mass_concentration[CaCO3]", 1e-3),
        "mg/L": UnitDefinition("mass_concentration", 1e-3),
        "mg/L as Cl2": UnitDefinition("mass_concentration[Cl2]", 1e-3),
        "min": UnitDefinition("time", 60.0),
        "mol": UnitDefinition("molar", 1.0),
        "mol C/h": UnitDefinition("molar_flow[C]", 1.0 / 3600.0),
        "mol S/h": UnitDefinition("molar_flow[S]", 1.0 / 3600.0),
        "mol Cl/h": UnitDefinition("molar_flow[Cl]", 1.0 / 3600.0),
        "mol HCO3-": UnitDefinition("molar[HCO3-]", 1.0),
        "mol HCO3-/h": UnitDefinition("molar_flow[HCO3-]", 1.0 / 3600.0),
        "mol/h": UnitDefinition("molar_flow", 1.0 / 3600.0),
        "mol/m3": UnitDefinition("molar_concentration", 1.0),
        "mol/m3/h": UnitDefinition("molar_concentration_rate", 1.0 / 3600.0),
        "mol/min": UnitDefinition("molar_flow", 1.0 / 60.0),
        "m3/mol/h": UnitDefinition("volume_per_molar_rate", 1.0 / 3600.0),
        "mol/mol": UnitDefinition("dimensionless", 1.0),
        "pH": UnitDefinition("pH", 1.0),
        "ppmv": UnitDefinition("dimensionless", 1e-6),
        "rpm": UnitDefinition("frequency", 2.0 * pi / 60.0),
        "s": UnitDefinition("time", 1.0),
        "°C·h": UnitDefinition("temperature_time", 3600.0),
    }
)

SECONDS_PER_HOUR = UNIT_REGISTRY["h"].scale


def unit_definition(label: str) -> UnitDefinition:
    """Return a unit label's dimension, SI scale and offset, or suggest a known label."""
    try:
        return UNIT_REGISTRY[label]
    except KeyError as error:
        nearest = get_close_matches(label, tuple(UNIT_REGISTRY), n=1, cutoff=0.0)
        suggestion = f"; nearest known unit is {nearest[0]!r}" if nearest else ""
        raise ValueError(f"unknown unit {label!r}{suggestion}") from error


def label_for(dimension: str, scale: float) -> str:
    """Return the only registered label with this dimension and SI scale, or raise naming what matched."""
    matches = [
        label
        for label, definition in UNIT_REGISTRY.items()
        if definition.dimension == dimension and isclose(definition.scale, scale, rel_tol=1e-12)
    ]
    if len(matches) != 1:
        found = f"matches {matches}" if matches else "no registered label matches"
        raise ValueError(f"needs a unit with dimension {dimension!r} and scale {scale!r}; {found}")
    return matches[0]


def integrated_unit(rate: str) -> str:
    """Return the amount label produced by integrating one hourly rate."""
    if rate == "dimensionless":
        return "h"
    if rate == "kW":
        return "kWh"
    if not rate.endswith("/h"):
        raise ValueError(f"rate label {rate!r} must be an hourly rate ending in '/h'")
    amount = rate.removesuffix("/h")
    base, bracket, basis = unit_definition(amount).dimension.partition("[")
    if unit_definition(rate).dimension != f"{base}_flow{bracket}{basis}":
        raise ValueError(f"rate {rate!r} does not integrate to a {unit_definition(amount).dimension} amount")
    return amount


def validate_unit(unit: str | tuple[str, ...]) -> None:
    """Reject unknown labels, preserving component-unit tuples."""
    labels = (unit,) if isinstance(unit, str) else unit
    for label in labels:
        unit_definition(label)


def convert_unit(value: float | jax.Array, source: str, target: str) -> jax.Array:
    if source == target:
        return jnp.asarray(value)
    source_definition = unit_definition(source)
    target_definition = unit_definition(target)
    if source_definition.dimension != target_definition.dimension:
        raise ValueError(f"cannot convert {source!r} ({source_definition.dimension}) to {target!r} ({target_definition.dimension})")
    si_value = jnp.asarray(value) * source_definition.scale + source_definition.offset
    return (si_value - target_definition.offset) / target_definition.scale
