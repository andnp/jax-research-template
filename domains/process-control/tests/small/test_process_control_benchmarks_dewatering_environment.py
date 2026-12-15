from process_control_benchmarks.dewatering.environment import make_dewatering_environment


def test_dewatering_environment_declares_six_observations_and_two_actions() -> None:
    """The gymnax-compatible spaces retain the dewatering benchmark contract."""
    environment = make_dewatering_environment()

    assert environment.observation_space.shape == (6,)
    assert environment.action_space.shape == (2,)
    assert tuple(environment.observation_space.low) == (0.0,) * 6
    assert tuple(environment.observation_space.high) == (1.0,) * 6
