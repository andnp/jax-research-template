from process_control_benchmarks.dewatering.config import DewateringConfig
from process_control_benchmarks.dewatering.model import build_dewatering_model


def test_dewatering_model_declares_bounded_actions_and_sensors() -> None:
    """The bound model exposes the two controls and all named process readings."""
    model = build_dewatering_model(DewateringConfig())

    assert {action.name for action in model.specs.actions} == {"polymer_dose", "belt_flow"}
    assert {sensor.name for sensor in model.specs.sensors} == {
        "dryness",
        "dryness_ideal",
        "filtrate_tss",
        "filtrate_ideal",
        "throughput",
        "cake_flow",
        "filtrate_flow",
        "polymer_dose",
        "tank_tss",
        "tank_volume",
        "overflow",
        "polymer_mass",
        "cake_volume",
        "overflow_volume",
        "filtrate_solids_kg",
        "press_shortfall_volume",
    }
