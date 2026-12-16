from dataclasses import replace

import pytest
from process_control_benchmarks.h2s_scrubber.config import H2SScrubberConfig
from process_control_benchmarks.h2s_scrubber.model import build_h2s_scrubber_model


def test_bound_scrubber_declares_legacy_actions_and_operation_inputs():
    """Declare the public H2S action and replay input contract.

    Historian operation modes and signals are available to bound replay.
    """
    config = H2SScrubberConfig()
    model = build_h2s_scrubber_model(config)

    assert tuple(action.name for action in model.specs.actions) == ("ph_setpoint", "orp_setpoint", "makeup_setpoint")
    assert len(model.specs.sensors) == 20
    exogenous_targets = {spec.target for spec in model.specs.exogenous}
    assert {"caustic_mode", "caustic_local_setpoint", "caustic_manual_output"} <= exogenous_targets
    assert {"bleach_mode", "bleach_local_setpoint", "bleach_manual_output"} <= exogenous_targets
    assert {"makeup_mode", "makeup_local_setpoint", "makeup_manual_output"} <= exogenous_targets
    assert {"caustic_active", "caustic_device", "bleach_active", "bleach_device"} <= exogenous_targets


def test_scrubber_rejects_a_supervisory_period_between_process_steps():
    """Require the supervisory interval to align with plant advances.

    The bound environment rejects partial process intervals.
    """
    with pytest.raises(ValueError, match="multiple of the process step"):
        H2SScrubberConfig(dt=0.07)


def test_scrubber_rejects_invalid_objective_and_analyzer_ranges():
    """Reject objective and analyzer settings outside finite ranges.

    Invalid physical configuration fails before model construction.
    """
    config = H2SScrubberConfig()
    with pytest.raises(ValueError, match="objective profile values"):
        H2SScrubberConfig(objective=replace(config.objective, target_efficiency=1.1))
    with pytest.raises(ValueError, match="analyzer ranges"):
        H2SScrubberConfig(analyzers=replace(config.analyzers, outlet_max_ppm=0.0))
