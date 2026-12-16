from process_control_benchmarks.h2s_scrubber.config import H2SScrubberConfig
from process_control_benchmarks.h2s_scrubber.model import build_h2s_scrubber_model


def test_bound_scrubber_declares_legacy_actions_and_operation_inputs():
    """The bound H2S model declares the legacy action shape and replay operation signals."""
    config = H2SScrubberConfig()
    model = build_h2s_scrubber_model(config)

    assert tuple(action.name for action in model.specs.actions) == ("ph_setpoint", "orp_setpoint", "makeup_setpoint")
    assert len(model.specs.sensors) == 20
    exogenous_targets = {spec.target for spec in model.specs.exogenous}
    assert {"caustic_mode", "caustic_local_setpoint", "caustic_manual_output"} <= exogenous_targets
    assert {"bleach_mode", "bleach_local_setpoint", "bleach_manual_output"} <= exogenous_targets
    assert {"makeup_mode", "makeup_local_setpoint", "makeup_manual_output"} <= exogenous_targets
    assert {"caustic_active", "caustic_device", "bleach_active", "bleach_device"} <= exogenous_targets
