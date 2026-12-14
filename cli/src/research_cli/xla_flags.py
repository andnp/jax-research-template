"""XLA flags for CPU runs, free of JAX imports so the CLI bootstrap can apply them before JAX loads."""

_FAST_MIN_MAX = "--xla_cpu_enable_fast_min_max"


def cpu_xla_flags(xla_flags: str | None) -> str:
    """Append the hardware min/max lowering to XLA_FLAGS, leaving any explicit setting of it untouched."""
    flags = (xla_flags or "").split()
    if any(flag.split("=", 1)[0] == _FAST_MIN_MAX for flag in flags):
        return " ".join(flags)
    return " ".join([*flags, f"{_FAST_MIN_MAX}=true"])
