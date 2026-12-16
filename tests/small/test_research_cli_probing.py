import math

from research_cli.probing import unmeasured
from research_runner.runtime_model import DeviceFit, RuntimeModel
from research_runner.simulate import PendingJob


def _model(devices: dict[str, dict[str, float]]) -> RuntimeModel:
    fits = {
        device: DeviceFit(
            alpha=1.0,
            beta=0.0,
            log_costs={job: math.log(cost) for job, cost in costs.items()},
            compile_seconds={job: 0.0 for job in costs},
            algorithms={job: "algo" for job in costs},
            log_residuals=(0.0,),
        )
        for device, costs in devices.items()
    }
    return RuntimeModel(devices=fits)


class TestUnmeasured:
    def test_a_group_measured_on_a_device_is_not_probed_there(self) -> None:
        """A job the model measured on a device needs no probe on that device."""
        model = _model({"cpu": {"job-a": 1.0}})

        assert unmeasured(model, {"g1": PendingJob("job-a", "algo", runs=2, steps=10)}, ["cpu"]) == []

    def test_a_group_borrowing_its_cost_from_its_algorithm_is_probed(self) -> None:
        """A job with no measurement of its own borrows from its algorithm, so the model predicts it only by borrowing."""
        model = _model({"cpu": {"job-a": 1.0}})

        assert unmeasured(model, {"g1": PendingJob("job-b", "algo", runs=2, steps=10)}, ["cpu"]) == [("g1", "cpu")]

    def test_a_group_is_probed_only_on_the_devices_that_lack_it(self) -> None:
        """Measurements are per device: a job measured on the CPU alone is still probed on the GPU."""
        model = _model({"cpu": {"job-a": 1.0}})

        assert unmeasured(model, {"g1": PendingJob("job-a", "algo", runs=2, steps=10)}, ["cpu", "gpu"]) == [
            ("g1", "gpu"),
        ]

    def test_pairs_are_listed_by_group_then_device(self) -> None:
        """Every unmeasured (group, device) pair appears once, ordered by group key and then device."""
        model = _model({})
        jobs = {
            "b": PendingJob("job-b", "algo", runs=1, steps=10),
            "a": PendingJob("job-a", "algo", runs=1, steps=10),
        }

        assert unmeasured(model, jobs, ["gpu", "cpu"]) == [("a", "cpu"), ("a", "gpu"), ("b", "cpu"), ("b", "gpu")]

    def test_no_pending_groups_need_no_probes(self) -> None:
        """With nothing pending there is nothing to probe, whatever the model knows."""
        assert unmeasured(_model({}), {}, ["cpu", "gpu"]) == []
