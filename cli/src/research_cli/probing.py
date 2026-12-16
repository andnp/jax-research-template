"""Choose the pending groups whose device cost the runtime model cannot predict, so a sweep probes them first."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from research_runner.runtime_model import RuntimeModel
from research_runner.simulate import PendingJob

from research_cli.devices import Device


def unmeasured(
    model: RuntimeModel, jobs: Mapping[str, PendingJob], devices: Sequence[Device]
) -> list[tuple[str, Device]]:
    """The (group, device) pairs the model predicts only by borrowing or cannot predict, by group then device."""
    pairs: list[tuple[str, Device]] = []
    for key in sorted(jobs):
        job = jobs[key]
        for device in sorted(devices):
            prediction = model.per_step(job.job, job.algorithm, device, width=1, load=1.0)
            if prediction is None or prediction.borrowed:
                pairs.append((key, device))
    return pairs
