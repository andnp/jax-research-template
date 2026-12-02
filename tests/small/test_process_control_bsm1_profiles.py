import numpy as np
from process_control.feeds.bsm1_profiles import bsm1_influent, bsm1_influent_profiles
from process_control.plants.activated_sludge import BSM1_BIOLOGY
from process_control.units.asm1 import ASM1_SCHEMA
from process_control.units.bsm1_oxygen import BSM1_PRESSURE_PA


def test_bsm1_profile_loader_keeps_the_four_reference_profiles() -> None:
    """The feed loader exposes the constant and all three packaged weather profiles."""
    profiles = bsm1_influent_profiles()

    assert tuple(profiles) == ("constant", "dry", "rain", "storm")
    assert profiles["constant"].flow[0] == 18446.0 / 24.0
    assert profiles["constant"].temperature[0] == 15.0
    assert profiles["dry"].times[0] == 0.0
    assert profiles["rain"].components.shape[1] == len(ASM1_SCHEMA.names)
    assert profiles["storm"].components.shape[1] == len(ASM1_SCHEMA.names)


def test_bsm1_influent_uses_the_asm1_schema_and_benchmark_pressure() -> None:
    """The feed factory preserves the existing BSM1 schema and pressure settings."""
    params = bsm1_influent(BSM1_BIOLOGY)

    assert params.schema == ASM1_SCHEMA
    assert params.pressure_pa == BSM1_PRESSURE_PA
    assert np.array_equal(params.profiles["constant"].components[0], profiles_vector())


def profiles_vector() -> np.ndarray:
    return np.array([30.0, 69.5, 51.2, 202.32, 28.17, 0.0, 0.0, 0.0, 0.0, 31.56, 6.95, 10.59, 7.0])
