import jax
from process_control.benchmarks.bsm1 import bsm1_reference_closed_loop, make_bsm1_benchmark
from process_control.benchmarks.bsm1_avn import BSM1AvNBenchmarkConfig, make_bsm1_avn_benchmark

from tests.small.control_slot_legacy_trace import assert_legacy_trace


def test_bsm1_closed_loop_trace_matches_recorded_output() -> None:
    """Compare an 8-step, bound-spanning trace recorded from core at HEAD 717eed4c, to pin BSM1 behaviour across the engine refactor."""
    with jax.enable_x64(True):
        reset, step = make_bsm1_benchmark(bsm1_reference_closed_loop())
        assert_legacy_trace("bsm1", reset, step)


def test_bsm1_avn_trace_matches_recorded_output() -> None:
    """Compare an 8-step, bound-spanning trace recorded from core at HEAD 717eed4c, to pin BSM1-AvN behaviour across the engine refactor."""
    with jax.enable_x64(True):
        reset, step = make_bsm1_avn_benchmark(BSM1AvNBenchmarkConfig())
        assert_legacy_trace("bsm1_avn", reset, step)
