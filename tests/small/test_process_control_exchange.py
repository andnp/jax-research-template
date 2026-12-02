import jax
import jax.numpy as jnp
from process_control.components import ComponentBasis, Quantity
from process_control.units.exchange import OXYGEN_BASIS, DissolvedGasExchange, DissolvedGasExchangeParams


def _exchange(kla_ratio: float = 1.0) -> DissolvedGasExchange:
    return DissolvedGasExchange("O2", OXYGEN_BASIS, lambda temperature: jnp.full_like(temperature, 10.0), kla_ratio)


def _kla(value: float) -> dict[str, jax.Array]:
    return {"kla": jnp.array(value)}


def _kelvin(celsius: float) -> jax.Array:
    return jnp.array(celsius) + 273.15


class TestDissolvedGasExchange:
    def test_source_is_kla_times_the_saturation_deficit(self) -> None:
        """
        At the reference temperature the source is kLa (S_O,sat − S_O), per channel of the read.
        """
        source = _exchange().rates(jnp.array([4.0]), _kla(3.0), _kelvin(15.0), DissolvedGasExchangeParams())

        assert jnp.allclose(source, jnp.array([18.0]))

    def test_no_source_at_saturation_or_without_aeration(self) -> None:
        """
        Neither a saturated liquid nor kLa = 0 transfers oxygen.
        """
        exchange = _exchange()
        params = DissolvedGasExchangeParams()

        assert jnp.allclose(exchange.rates(jnp.array([10.0]), _kla(3.0), _kelvin(15.0), params), 0.0)
        assert jnp.allclose(exchange.rates(jnp.array([2.0]), _kla(0.0), _kelvin(15.0), params), 0.0)

    def test_kla_is_corrected_with_the_parameter_pack(self) -> None:
        """
        The correction uses the pack's θ and its reference temperature in °C.
        """
        params = DissolvedGasExchangeParams(kla_theta=1.1, kla_reference_temperature=10.0)

        source = _exchange().rates(jnp.array([0.0]), _kla(2.0), _kelvin(12.0), params)

        assert jnp.allclose(source, jnp.array([2.0 * 1.1**2 * 10.0]))

    def test_saturation_reads_celsius(self) -> None:
        """
        A temperature passed in K reaches the saturation policy in °C.
        """
        exchange = DissolvedGasExchange("O2", OXYGEN_BASIS, lambda temperature: temperature)

        source = exchange.rates(jnp.array([0.0]), _kla(1.0), _kelvin(15.0), DissolvedGasExchangeParams())

        assert jnp.allclose(source, jnp.array([15.0]))

    def test_declares_oxygen_as_its_only_channel_and_kla_as_its_signal(self) -> None:
        """
        The source needs one oxygen channel, read and written, and one kLa signal.
        """
        exchange = _exchange()

        assert [r.name for r in exchange.access.reads] == [r.name for r in exchange.access.writes] == ["O2"]
        assert exchange.signals == ("kla",)

    def test_transfer_uses_the_declared_gas_kla_ratio_and_basis(self) -> None:
        """
        A non-oxygen gas scales the oxygen kLa signal and declares its own concentration basis.
        """
        n2o_basis = ComponentBasis("g/m3", Quantity.SPECIES, "N2O")
        exchange = DissolvedGasExchange("N2O", n2o_basis, lambda temperature: jnp.full_like(temperature, 10.0), 0.964)

        source = exchange.rates(jnp.array([4.0]), _kla(3.0), _kelvin(15.0), DissolvedGasExchangeParams())

        assert jnp.allclose(source, jnp.array([0.964 * 3.0 * 6.0]))
        assert exchange.access.reads[0].name == "N2O"
        assert exchange.access.reads[0].basis == n2o_basis

    def test_optional_kla_floor_applies_after_gas_ratio(self) -> None:
        """
        Foley et al. (2010), p. 837, gives 3–4 d⁻¹ in quiescent zones, including anoxic zones.
        """
        params = DissolvedGasExchangeParams()
        n2_basis = ComponentBasis("g/m3", Quantity.SPECIES, "N2")
        above = DissolvedGasExchange("N2", n2_basis, lambda temperature: jnp.full_like(temperature, 10.0), 0.5, 3.5)
        below = DissolvedGasExchange("N2", n2_basis, lambda temperature: jnp.full_like(temperature, 10.0), 0.5, 3.5)
        zero = DissolvedGasExchange("N2", n2_basis, lambda temperature: jnp.full_like(temperature, 10.0), 0.5, 0.0)

        assert jnp.allclose(above.rates(jnp.array([4.0]), _kla(10.0), _kelvin(15.0), params), jnp.array([30.0]))
        assert jnp.allclose(below.rates(jnp.array([4.0]), _kla(2.0), _kelvin(15.0), params), jnp.array([21.0]))
        assert jnp.allclose(zero.rates(jnp.array([4.0]), _kla(0.0), _kelvin(15.0), params), jnp.array([0.0]))
