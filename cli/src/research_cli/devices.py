"""Device selection for experiment runs, free of JAX and typer imports so the CLI bootstrap can read it before JAX loads."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

Device = Literal["cpu", "gpu"]


def parse_devices(text: str) -> frozenset[Device]:
    """Return the devices in a comma-separated list, or raise ValueError listing the accepted values."""
    devices: set[Device] = set()
    for item in text.split(","):
        name = item.strip()
        device: Device
        if name == "cpu":
            device = "cpu"
        elif name == "gpu":
            device = "gpu"
        else:
            raise ValueError(f"unknown device '{name}'; accepted values: cpu, gpu")
        if device in devices:
            raise ValueError(f"device '{name}' given twice; accepted values: cpu, gpu")
        devices.add(device)
    return frozenset(devices)


def gpu_backend_requested(argv: Sequence[str]) -> bool:
    """Return whether argv asks for the GPU backend, read the way typer will read it."""
    if "experiment" not in argv:
        return False
    position = argv.index("experiment") + 1
    if position >= len(argv):
        return False
    subcommand, options = argv[position], argv[position + 1 :]
    if subcommand == "run":
        value = _option_value(options, "--devices")
        if value is None:
            return False
        try:
            return parse_devices(value) == frozenset({"gpu"})
        except ValueError:
            return False
    if subcommand in ("execute-batch", "probe"):
        return _option_value(options, "--device") == "gpu"
    return False


def _option_value(options: Sequence[str], flag: str) -> str | None:
    value: str | None = None
    for index, arg in enumerate(options):
        if arg == flag and index + 1 < len(options):
            value = options[index + 1]
        elif arg.startswith(f"{flag}="):
            value = arg.removeprefix(f"{flag}=")
    return value
