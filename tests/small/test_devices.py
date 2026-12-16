import pytest
from research_cli.devices import gpu_backend_requested, parse_devices


class TestParseDevices:
    def test_accepts_cpu(self) -> None:
        """The cpu device name parses to a set holding cpu."""
        assert parse_devices("cpu") == frozenset({"cpu"})

    def test_accepts_gpu(self) -> None:
        """The gpu device name parses to a set holding gpu."""
        assert parse_devices("gpu") == frozenset({"gpu"})

    @pytest.mark.parametrize("text", ["cpu,gpu", "gpu,cpu", " cpu , gpu "])
    def test_accepts_both_devices_in_any_order_with_whitespace(self, text: str) -> None:
        """A comma-separated pair parses to both devices regardless of order or surrounding whitespace."""
        assert parse_devices(text) == frozenset({"cpu", "gpu"})

    @pytest.mark.parametrize("text", ["", "cpu,", "tpu", "cpu,cpu"])
    def test_rejects_malformed_values(self, text: str) -> None:
        """Empty, empty-item, unknown and repeated device names are rejected with an error naming the accepted values."""
        with pytest.raises(ValueError, match="accepted values: cpu, gpu"):
            parse_devices(text)


class TestGpuBackendRequested:
    def test_space_separated_gpu_requests_backend(self) -> None:
        """An experiment run with --devices gpu selects the GPU backend."""
        assert gpu_backend_requested(["research", "experiment", "run", "sweep.py", "--devices", "gpu"])

    def test_equals_form_gpu_requests_backend(self) -> None:
        """An experiment run with --devices=gpu selects the GPU backend."""
        assert gpu_backend_requested(["research", "experiment", "run", "sweep.py", "--devices=gpu"])

    def test_cpu_and_gpu_keeps_supervisor_on_cpu(self) -> None:
        """An experiment run with --devices cpu,gpu is the supervisor and keeps the CPU backend."""
        assert not gpu_backend_requested(["research", "experiment", "run", "sweep.py", "--devices", "cpu,gpu"])

    def test_cpu_does_not_request_backend(self) -> None:
        """An experiment run with --devices cpu keeps the CPU backend."""
        assert not gpu_backend_requested(["research", "experiment", "run", "sweep.py", "--devices", "cpu"])

    def test_missing_flag_does_not_request_backend(self) -> None:
        """An experiment run without --devices keeps the CPU backend."""
        assert not gpu_backend_requested(["research", "experiment", "run", "sweep.py"])

    def test_flag_without_value_does_not_request_backend(self) -> None:
        """A trailing --devices with no value does not select the GPU backend; typer reports it."""
        assert not gpu_backend_requested(["research", "experiment", "run", "sweep.py", "--devices"])

    def test_malformed_value_does_not_request_backend(self) -> None:
        """A --devices value that does not parse does not select the GPU backend; the run command reports it."""
        assert not gpu_backend_requested(["research", "experiment", "run", "sweep.py", "--devices", "tpu"])

    def test_other_subcommand_does_not_request_backend(self) -> None:
        """--devices gpu under a different subcommand does not select the GPU backend."""
        assert not gpu_backend_requested(["research", "experiment", "status", "--devices", "gpu"])

    def test_execute_batch_device_gpu_requests_backend(self) -> None:
        """An execute-batch with --device gpu selects the GPU backend."""
        assert gpu_backend_requested(["research", "experiment", "execute-batch", "--device", "gpu"])

    def test_execute_batch_device_equals_gpu_requests_backend(self) -> None:
        """An execute-batch with --device=gpu selects the GPU backend."""
        assert gpu_backend_requested(["research", "experiment", "execute-batch", "--device=gpu"])

    def test_probe_device_gpu_requests_backend(self) -> None:
        """A probe with --device gpu selects the GPU backend."""
        assert gpu_backend_requested(["research", "experiment", "probe", "sweep.py", "--device", "gpu"])

    def test_probe_device_equals_gpu_requests_backend(self) -> None:
        """A probe with --device=gpu selects the GPU backend."""
        assert gpu_backend_requested(["research", "experiment", "probe", "sweep.py", "--device=gpu"])

    def test_probe_without_device_keeps_cpu(self) -> None:
        """A probe without --device keeps the CPU backend."""
        assert not gpu_backend_requested(["research", "experiment", "probe", "sweep.py", "--group", "abc"])

    def test_execute_batch_without_device_keeps_cpu(self) -> None:
        """An execute-batch without --device keeps the CPU backend."""
        assert not gpu_backend_requested(["research", "experiment", "execute-batch", "--execution-id", "3"])

    def test_execute_batch_device_cpu_keeps_cpu(self) -> None:
        """An execute-batch with --device cpu keeps the CPU backend."""
        assert not gpu_backend_requested(["research", "experiment", "execute-batch", "--device", "cpu"])

    def test_execute_batch_devices_flag_is_not_device(self) -> None:
        """--devices=gpu under execute-batch is a different flag and does not select the GPU backend."""
        assert not gpu_backend_requested(["research", "experiment", "execute-batch", "--devices=gpu"])
