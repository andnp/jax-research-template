"""Voltage and per-volt flow labels, as the T-101 trial declares its native units."""

import math

import pytest
from process_control.unit_registry import (
    SECONDS_PER_HOUR,
    UNIT_REGISTRY,
    integrated_unit,
    label_for,
    unit_definition,
    validate_unit,
)


class TestSecondsPerHour:
    """The kernel's hour convention meets SI seconds through one constant."""

    def test_seconds_per_hour_is_exactly_3600(self) -> None:
        """One hour is 3600 seconds, taken from the registry's hour label so laws cannot diverge from it."""
        assert SECONDS_PER_HOUR == 3600.0
        assert SECONDS_PER_HOUR == unit_definition("h").scale


class TestVoltageLabels:
    """Command and sensor voltages carry the voltage dimension at SI scale."""

    def test_volt_shares_the_voltage_dimension_at_unit_scale(self) -> None:
        """A volt label is the SI unit of the existing millivolt dimension."""
        volt = unit_definition("V")

        assert volt.dimension == unit_definition("mV").dimension
        assert volt.scale == 1.0

    def test_per_volt_flow_converts_hourly_gain_to_cubic_metres_per_second_per_volt(self) -> None:
        """A pump gain of 0.01188 m3/h per volt is 3.3 mL/s per volt, and the label validates."""
        validate_unit("m3/h/V")

        gain_si = unit_definition("m3/h/V").scale * 0.01188

        assert math.isclose(gain_si, 3.3e-6, rel_tol=1e-12)


class TestEngineeringLabels:
    """Plant authoring labels retain distinct physical dimensions and SI scales."""

    def test_declares_flow_area_and_signal_labels(self) -> None:
        """Current stays distinct from voltage while the requested flow and area labels validate."""
        assert unit_definition("mA") == ("current", 1e-3, 0.0)
        assert unit_definition("m2") == ("area", 1.0, 0.0)
        assert unit_definition("m3/s").dimension == "volume_flow"
        assert unit_definition("m3/s").scale == 1.0
        assert unit_definition("mL/s").dimension == "volume_flow"
        assert unit_definition("mL/s").scale == 1e-6
        assert unit_definition("m3/min").dimension == "volume_flow"
        assert unit_definition("m3/min").scale == 1.0 / 60.0


class TestMassRateLabels:
    """Gram-per-hour rates share the kilogram-per-hour dimension at gram scale."""

    def test_gram_per_hour_is_gram_flow_with_the_hour_divided_out(self) -> None:
        """One gram per hour is 1e-3 / 3600 kg/s, so an hourly rate integrates to its gram amount."""
        rate = unit_definition("g/h")

        assert rate.dimension == "mass_flow"
        assert math.isclose(rate.scale, unit_definition("kg/h").scale * 1e-3, rel_tol=1e-12)


class TestBasisQualifiedMassLabels:
    """Element and COD masses carry their basis in the dimension, at the same scale as plain mass."""

    @pytest.mark.parametrize("mass", ["g", "kg"])
    @pytest.mark.parametrize("basis", ["COD", "N", "P"])
    def test_amount_and_hourly_rate_share_the_plain_mass_scale(self, mass: str, basis: str) -> None:
        """A basis-qualified amount is labelled mass[basis] and its hourly rate is mass_flow[basis] at plain scale."""
        amount = unit_definition(f"{mass} {basis}")
        rate = unit_definition(f"{mass} {basis}/h")

        assert amount.dimension == f"mass[{basis}]"
        assert rate.dimension == f"mass_flow[{basis}]"
        assert amount.scale == unit_definition(mass).scale
        assert rate.scale == unit_definition(f"{mass}/h").scale


class TestIntegratedUnit:
    """An hourly rate integrates over one hour to the amount label it strips down to."""

    @pytest.mark.parametrize(
        ("rate", "amount"),
        [("m3/h", "m3"), ("g/h", "g"), ("kg/h", "kg"), ("g COD/h", "g COD"), ("kg N/h", "kg N"), ("mol HCO3-/h", "mol HCO3-")],
    )
    def test_hourly_rate_integrates_to_its_amount(self, rate: str, amount: str) -> None:
        """Volume, plain mass and basis-qualified mass rates each name their integrated amount."""
        assert integrated_unit(rate) == amount

    def test_fractional_time_and_power_integrate_to_time_and_energy(self) -> None:
        """Dimensionless activity integrates to hours and power integrates to energy."""
        assert integrated_unit("dimensionless") == "h"
        assert integrated_unit("kW") == "kWh"


    @pytest.mark.parametrize(
        ("rate", "message"),
        [("kg/m3", "ending in '/h'"), ("m/h", "does not integrate"), ("eq/h", "unknown unit 'eq'")],
    )
    def test_non_flow_or_unregistered_rates_are_rejected(self, rate: str, message: str) -> None:
        """Concentrations, velocities and rates without a registered amount fail with the reason."""
        with pytest.raises(ValueError, match=message):
            integrated_unit(rate)


class TestMolarBasisLabels:
    """Molar amounts and bicarbonate-equivalent amounts share the molar dimension at unit scale."""

    @pytest.mark.parametrize("basis", ["", " HCO3-"])
    def test_amount_and_hourly_rate_share_the_plain_molar_scale(self, basis: str) -> None:
        """A molar amount, qualified by its reference when present, is at scale one with its hourly rate at mol/h scale."""
        amount = unit_definition(f"mol{basis}")
        rate = unit_definition(f"mol{basis}/h")

        assert amount.dimension == f"molar{'[HCO3-]' if basis else ''}"
        assert rate.dimension == f"molar_flow{'[HCO3-]' if basis else ''}"
        assert amount.scale == 1.0
        assert rate.scale == unit_definition("mol/h").scale


class TestFlowLabelUniqueness:
    """Every hourly flow dimension has exactly one label, so a converter can name its output without a suffix rule."""

    def test_each_flow_dimension_and_scale_names_one_label(self) -> None:
        """Two labels sharing a flow dimension and scale would make the transfer ledger's unit ambiguous."""
        flows = [(definition.dimension, definition.scale) for definition in UNIT_REGISTRY.values() if "_flow" in definition.dimension]
        for dimension, scale in flows:
            matches = [label for label, definition in UNIT_REGISTRY.items() if (definition.dimension, definition.scale) == (dimension, scale)]
            assert len(matches) == 1, (dimension, matches)

    def test_label_for_returns_the_registered_label(self) -> None:
        """A dimension and scale resolve to the label that carries them."""
        assert label_for("mass_flow[N]", 1e-3 / 3600.0) == "g N/h"

    def test_label_for_names_the_dimension_when_nothing_matches(self) -> None:
        """A missing label is reported with the dimension and scale it would need."""
        with pytest.raises(ValueError, match="needs a unit with dimension 'molar_flow\\[N\\]'.*no registered label matches"):
            label_for("molar_flow[N]", 1.0 / 3600.0)
