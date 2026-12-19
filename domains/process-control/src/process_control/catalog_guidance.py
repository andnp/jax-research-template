"""Typed pre-instantiation guidance declared beside each unit type."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class UnitGuidance:
    required_connections: str
    port_configuration: str
    example: str
    example_inlet_ports: tuple[str, ...]
    example_outlet_ports: tuple[str, ...]
