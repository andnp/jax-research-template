"""A chunk's progress line shows the time left only while chunks remain, and durations read at a glance."""

import pytest
from research_runner.batch import ChunkProgress
from research_runner.runner import _format_duration, format_progress


def test_a_middle_chunk_shows_the_estimated_time_left() -> None:
    """Sixteen chunks remain after chunk 4 of 20, so the time left is the mean chunk time times 16."""
    progress = ChunkProgress(chunk=4, chunks=20, done_steps=200_000, total_steps=1_000_000, seconds=412.3)

    line = format_progress(7, progress, mean_seconds=462.5)

    assert line == "execution 7: chunk 4/20 (200000/1000000 steps), 412.3 s/chunk, ~2h03m left"


def test_the_last_chunk_shows_no_time_left() -> None:
    """Nothing remains after the final chunk, so the line ends at the chunk's own time."""
    progress = ChunkProgress(chunk=5, chunks=5, done_steps=500, total_steps=500, seconds=3.0)

    line = format_progress(7, progress, mean_seconds=3.0)

    assert line == "execution 7: chunk 5/5 (500/500 steps), 3.0 s/chunk"


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, "0s"),
        (9, "9s"),
        (59, "59s"),
        (60, "1m00s"),
        (845, "14m05s"),
        (3599, "59m59s"),
        (3600, "1h00m"),
        (7380, "2h03m"),
    ],
)
def test_durations_read_in_seconds_minutes_or_hours(seconds: int, expected: str) -> None:
    """Each duration uses the largest unit that is at least one, with the smaller units zero-padded."""
    assert _format_duration(seconds) == expected
