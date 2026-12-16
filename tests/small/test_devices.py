import pytest
from research_cli.devices import gpu_backend_requested, parse_devices


class TestParseDevices:
    def test_accepts_cpu(self) -> None:
        """The cpu device name parses to itself."""
        assert parse_devices("cpu") == "cpu"

    def test_accepts_gpu(self) -> None:
        """The gpu device name parses to itself."""
        assert parse_devices("gpu") == "gpu"

    @pytest.mark.parametrize("text", ["cpu,gpu", "tpu", ""])
    def test_rejects_unsupported_values(self, text: str) -> None:
        """Combined, unknown and empty device names are rejected with an error naming the accepted values."""
        with pytest.raises(ValueError, match="accepted values: cpu, gpu"):
            parse_devices(text)


class TestGpuBackendRequested:
    def test_space_separated_gpu_requests_backend(self) -> None:
        """An experiment run with --devices gpu selects the GPU backend."""
        assert gpu_backend_requested(["research", "experiment", "run", "sweep.py", "--devices", "gpu"])

    def test_equals_form_gpu_requests_backend(self) -> None:
        """An experiment run with --devices=gpu selects the GPU backend."""
        assert gpu_backend_requested(["research", "experiment", "run", "sweep.py", "--devices=gpu"])

    def test_cpu_does_not_request_backend(self) -> None:
        """An experiment run with --devices cpu keeps the CPU backend."""
        assert not gpu_backend_requested(["research", "experiment", "run", "sweep.py", "--devices", "cpu"])

    def test_missing_flag_does_not_request_backend(self) -> None:
        """An experiment run without --devices keeps the CPU backend."""
        assert not gpu_backend_requested(["research", "experiment", "run", "sweep.py"])

    def test_flag_without_value_does_not_request_backend(self) -> None:
        """A trailing --devices with no value does not select the GPU backend; typer reports it."""
        assert not gpu_backend_requested(["research", "experiment", "run", "sweep.py", "--devices"])

    def test_other_subcommand_does_not_request_backend(self) -> None:
        """--devices gpu under a different subcommand does not select the GPU backend."""
        assert not gpu_backend_requested(["research", "experiment", "status", "--devices", "gpu"])
