"""Tests for the throughput harness's repeat summary and run comparison."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_env_throughput.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("benchmark_env_throughput", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


harness = _load_script()


def _row(benchmark: str, lanes: int, low: float, median: float, high: float) -> dict[str, object]:
    return {"benchmark": benchmark, "lanes": lanes, "steps_per_s": {"min": low, "median": median, "max": high}}


class TestSummarize:
    def test_reports_fastest_median_and_slowest_repeats(self) -> None:
        """Wall time spans the repeats, and steps/s is lanes times steps over each time, ordered min to max."""
        case = harness.summarize("reject_water", lanes=4, steps=10, compile_s=1.5, timings=[0.5, 1.0, 2.0])

        assert case.wall_s == harness.Spread(0.5, 1.0, 2.0)
        assert case.steps_per_s == harness.Spread(20.0, 40.0, 80.0)
        assert case.compile_s == 1.5

    def test_single_repeat_collapses_the_range(self) -> None:
        """One repeat gives equal min, median and max rather than an invented spread."""
        case = harness.summarize("chlorine", lanes=2, steps=5, compile_s=0.0, timings=[0.25])

        assert case.wall_s == harness.Spread(0.25, 0.25, 0.25)
        assert case.steps_per_s == harness.Spread(40.0, 40.0, 40.0)


class TestCompare:
    def test_ratio_uses_medians_and_prints_both_ranges(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """B/A is the ratio of medians, with each run's min..max printed beside its median."""
        before = tmp_path / "before.json"
        after = tmp_path / "after.json"
        before.write_text(json.dumps([_row("reject_water", 4, 90.0, 100.0, 110.0)]))
        after.write_text(json.dumps([_row("reject_water", 4, 140.0, 150.0, 160.0)]))

        harness.compare(before, after)

        line = capsys.readouterr().out.splitlines()[1]
        assert "B/A 1.500" in line
        assert "[90..110]" in line
        assert "[140..160]" in line

    def test_cases_missing_from_either_run_are_skipped(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Only benchmark and lane pairs measured in both runs are compared."""
        before = tmp_path / "before.json"
        after = tmp_path / "after.json"
        before.write_text(json.dumps([_row("chlorine", 4, 1.0, 1.0, 1.0), _row("reject_water", 4, 1.0, 1.0, 1.0)]))
        after.write_text(json.dumps([_row("reject_water", 4, 2.0, 2.0, 2.0), _row("chlorine", 256, 1.0, 1.0, 1.0)]))

        harness.compare(before, after)

        lines = capsys.readouterr().out.splitlines()[1:]
        assert len(lines) == 1
        assert lines[0].startswith("reject_water")
