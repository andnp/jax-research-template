"""Device selection for experiment runs, free of JAX and typer imports so the CLI bootstrap can read it before JAX loads."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

Devices = Literal["cpu", "gpu"]


def parse_devices(text: str) -> Devices:
    """Return the device named by text, or raise ValueError listing the accepted values."""
    if text == "cpu":
        return "cpu"
    if text == "gpu":
        return "gpu"
    raise ValueError(f"unknown device '{text}'; accepted values: cpu, gpu")


def gpu_backend_requested(argv: Sequence[str]) -> bool:
    """Return whether argv is an experiment run asking for --devices gpu, read the way typer will read it."""
    if "experiment" not in argv or "run" not in argv:
        return False
    value: str | None = None
    for index, arg in enumerate(argv):
        if arg == "--devices" and index + 1 < len(argv):
            value = argv[index + 1]
        elif arg.startswith("--devices="):
            value = arg.removeprefix("--devices=")
    return value == "gpu"
