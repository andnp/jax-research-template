import dataclasses

import pytest
from process_control.benchmarks.bsm1 import (
    BSM1_OXYGEN_CONTROL,
    AgentSetpoint,
    BSM1Handles,
    Fixed,
    action_space,
    bsm1_supervisory_control,
)


def test_existing_supervisory_action_names_and_order_are_preserved() -> None:
    """
    Default PI setpoints keep their prior per-handle action names and insertion order.
    """
    assert action_space(bsm1_supervisory_control().handles).names == ("kla_5_setpoint", "q_a_setpoint")


def test_multiple_pi_handles_can_share_one_setpoint_action() -> None:
    """
    Three DO controllers map to one setpoint action when their bounds match.
    """
    setpoint = AgentSetpoint(0.3, 3.0, action="do_setpoint")
    control = dataclasses.replace(BSM1_OXYGEN_CONTROL, setpoint=setpoint)
    handles = BSM1Handles(
        kla_1=Fixed(0.0),
        kla_2=Fixed(0.0),
        kla_3=control,
        kla_4=control,
        kla_5=control,
        q_a=Fixed(0.0),
        q_r=Fixed(0.0),
        q_w=Fixed(0.0),
    )

    assert action_space(handles).names == ("do_setpoint",)


def test_shared_setpoint_requires_matching_bounds() -> None:
    """
    A shared PI action cannot silently impose different setpoint limits on its controllers.
    """
    first = dataclasses.replace(BSM1_OXYGEN_CONTROL, setpoint=AgentSetpoint(0.3, 3.0, action="do_setpoint"))
    second = dataclasses.replace(BSM1_OXYGEN_CONTROL, setpoint=AgentSetpoint(0.5, 3.0, action="do_setpoint"))
    handles = BSM1Handles(kla_3=first, kla_4=second)

    with pytest.raises(ValueError, match="different limits"):
        action_space(handles)
