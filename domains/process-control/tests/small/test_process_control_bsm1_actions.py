from process_control.benchmarks.bsm1 import bsm1_action_space, bsm1_supervisory_control
from process_control.control_slots.loop import Loop


def test_existing_supervisory_action_names_and_order_are_preserved() -> None:
    """Supervisory oxygen and nitrate setpoints retain their prior order and names."""
    assert bsm1_action_space(bsm1_supervisory_control()).names == ("kla_5_setpoint", "q_a_setpoint")


def test_loop_setpoint_type_is_still_a_control_slot_loop() -> None:
    """The supervisory preset exposes a slot Loop instead of a BSM1-specific PI wrapper."""
    assert isinstance(bsm1_supervisory_control().drives["kla_5"], Loop)
