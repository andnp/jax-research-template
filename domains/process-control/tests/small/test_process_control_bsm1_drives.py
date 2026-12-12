import pytest
from process_control.benchmarks.bsm1 import (
    HANDLE_LIMITS,
    BSM1Config,
    bsm1_action_space,
    default_bsm1_drives,
)
from process_control.control_slots.loop import Loop, PIControllerAdapter
from process_control.control_slots.sources import Fixed, Open, Source
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import BSM1_NITRATE_CONTROLLER

KLA_MAX = 360.0 / 24.0


class TestActionSpace:
    def test_default_actions_share_kla_3_and_4(self) -> None:
        """Default drives share one kLa action for reactors 3 and 4."""
        space = bsm1_action_space(BSM1Config())

        assert space.names == ("kla_34", "kla_5", "q_w")
        assert tuple(space.low) == (0.0, 0.0, 0.0)
        assert tuple(space.high) == (KLA_MAX, KLA_MAX, 1844.6 / 24.0)

    def test_fixed_and_fixed_setpoint_drives_add_no_actions(self) -> None:
        """Fixed sources and fixed loop setpoints do not add agent actions."""
        drives: dict[str, Source | Loop] = {name: Fixed(0.0) for name in default_bsm1_drives()}
        drives["q_a"] = Loop(PIControllerAdapter(BSM1_NITRATE_CONTROLLER), "s_nox_2", Fixed(1.0), LoopModeCodes(1, 0))

        assert bsm1_action_space(BSM1Config(drives=drives, drive_sensors={"q_a": BSM1Config().drive_sensors["q_a"]})).names == ()

    def test_loop_setpoint_is_declared_after_physical_open_drives(self) -> None:
        """A supervised setpoint appears after direct kLa and Qw actions."""
        drives = default_bsm1_drives()
        drives["q_a"] = Loop(
            PIControllerAdapter(BSM1_NITRATE_CONTROLLER), "s_nox_2", Open("qa_setpoint", 0.0, 4.0), LoopModeCodes(1, 0)
        )

        assert bsm1_action_space(BSM1Config(drives=drives)).names == ("kla_34", "kla_5", "q_w", "qa_setpoint")

    def test_missing_physical_drive_is_rejected(self) -> None:
        """Every physical BSM1 handle needs a drive declaration."""
        drives = default_bsm1_drives()
        del drives["q_w"]

        with pytest.raises(ValueError, match="missing handles"):
            BSM1Config(drives=drives)

    @pytest.mark.parametrize(
        ("handle", "value"),
        [("q_w", -1.0), ("kla_1", KLA_MAX + 1.0), ("q_r", HANDLE_LIMITS["q_r"][1] * 2.0)],
    )
    def test_fixed_physical_values_must_respect_handle_limits(self, handle: str, value: float) -> None:
        """Fixed commands outside the BSM1 handle range are rejected."""
        drives = default_bsm1_drives()
        drives[handle] = Fixed(value)

        with pytest.raises(ValueError, match=f"fixed {handle}"):
            BSM1Config(drives=drives)
