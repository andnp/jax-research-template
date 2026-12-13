import pytest
from process_control.scenarios.pulse_train import PulseTrainParams
from process_control_benchmarks.ph_neutralization.config import PhNeutralizationConfig


@pytest.fixture(name="STEADY")
def steady_config() -> PhNeutralizationConfig:
    no_pulses = PulseTrainParams(0.0, 1.0, 0.0, 0.0)
    return PhNeutralizationConfig(
        flow_amplitude=0.0,
        min_flow=50.0,
        max_flow=50.0,
        flow_drift_scale=0.0,
        flow_slug=no_pulses,
        acid_amplitude=0.0,
        acid_drift_scale=0.0,
        acid_slug=no_pulses,
        alk_drift_scale=0.0,
        alk_drift_clip=0.0,
        ph_noise_std=0.0,
        flow_noise_std=0.0,
    )
