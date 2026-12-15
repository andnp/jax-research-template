"""Bound-model and flowsheet contracts for Combined N+P."""

from process_control.flowsheet import Port
from process_control_benchmarks.combined_np.environment import make_combined_np_environment


class TestCombinedNPModel:
    def test_recycles_are_flowsheet_connections(self) -> None:
        """Both recycle streams close inside the plant graph.

        The clarifier underflow draw and aerobic recycle are graph connections.
        """
        environment = make_combined_np_environment()
        sources = environment.model.flowsheet.sources

        assert sources[Port("sludge_split", "in")] == Port("clarifier", "return_sludge")
        assert sources[Port("anaerobic_mixer", "return_sludge")] == Port("sludge_split", "return_sludge")
        assert sources[Port("anoxic_mixer", "internal_recycle")] == Port("recycle_split", "internal_recycle")
