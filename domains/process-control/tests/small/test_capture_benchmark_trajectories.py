import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import TypedDict

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "capture_benchmark_trajectories.py"


class PathReport(TypedDict):
    path: str
    status: str
    max_abs: float | None
    max_rel: float | None
    detail: str


class BenchmarkReport(TypedDict):
    name: str
    error: str | None
    passed: bool
    paths: list[PathReport]
    added: list[str]


class Report(TypedDict):
    passed: bool
    benchmarks: list[BenchmarkReport]


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("capture_benchmark_trajectories", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _load_script()


def _write_capture(directory: Path, benchmarks: dict[str, dict[str, np.ndarray] | str]) -> None:
    """Write a capture directory in the tool's layout; a string value marks a failed benchmark."""
    directory.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict[str, object]] = {}
    for name, value in benchmarks.items():
        if isinstance(value, str):
            records[name] = {"status": "error", "error": value}
            continue
        np.savez(directory / f"{name}.npz", np.array(list(value)), *value.values())
        records[name] = {"status": "ok", "file": f"{name}.npz", "leaves": len(value)}
    manifest = {"git_head": "0" * 40, "git_dirty": False, "lanes": 2, "steps": 3, "seed": 0, "benchmarks": records}
    (directory / "manifest.json").write_text(json.dumps(manifest))


def _compare(before: Path, after: Path, tmp_path: Path) -> tuple[int, Report]:
    report_path = tmp_path / "report.json"
    code = tool.main(["compare", str(before), str(after), "--json", str(report_path)])
    return code, json.loads(report_path.read_text())


def _path_results(report: Report, benchmark: str) -> dict[str, PathReport]:
    row = next(row for row in report["benchmarks"] if row["name"] == benchmark)
    return {result["path"]: result for result in row["paths"]}


BASE = {
    "['observation']": np.array([[1.0, np.nan], [2.0, 3.0]], dtype=np.float32),
    "['info']['flag']": np.array([[True, False], [False, True]]),
}


class TestCompareExitCodes:
    def test_identical_captures_pass_including_nan_payloads(self, tmp_path: Path) -> None:
        """Bitwise-identical captures pass, and NaN entries compare equal to themselves."""
        _write_capture(tmp_path / "a", {"bench": BASE})
        _write_capture(tmp_path / "b", {"bench": BASE})

        code, report = _compare(tmp_path / "a", tmp_path / "b", tmp_path)

        assert code == 0
        assert report["passed"] is True
        assert {result["status"] for result in _path_results(report, "bench").values()} == {"equal"}

    def test_value_drift_fails_and_reports_max_difference(self, tmp_path: Path) -> None:
        """A changed value fails the comparison and reports its absolute and relative size."""
        drifted = {**BASE, "['observation']": np.array([[1.0, np.nan], [2.0, 3.5]], dtype=np.float32)}
        _write_capture(tmp_path / "a", {"bench": BASE})
        _write_capture(tmp_path / "b", {"bench": drifted})

        code, report = _compare(tmp_path / "a", tmp_path / "b", tmp_path)

        result = _path_results(report, "bench")["['observation']"]
        assert code == 1
        assert result["status"] == "differ"
        assert result["max_abs"] == pytest.approx(0.5)
        assert result["max_rel"] == pytest.approx(0.5 / 3.5)

    def test_signed_zero_flip_counts_as_drift(self, tmp_path: Path) -> None:
        """Comparison is bitwise, so -0.0 and 0.0 are a difference even though they are numerically equal."""
        _write_capture(tmp_path / "a", {"bench": {"['x']": np.array([0.0])}})
        _write_capture(tmp_path / "b", {"bench": {"['x']": np.array([-0.0])}})

        code, report = _compare(tmp_path / "a", tmp_path / "b", tmp_path)

        assert code == 1
        assert _path_results(report, "bench")["['x']"]["status"] == "differ"

    def test_missing_path_fails(self, tmp_path: Path) -> None:
        """A path recorded in BEFORE but absent from AFTER fails the comparison."""
        _write_capture(tmp_path / "a", {"bench": BASE})
        _write_capture(tmp_path / "b", {"bench": {"['observation']": BASE["['observation']"]}})

        code, report = _compare(tmp_path / "a", tmp_path / "b", tmp_path)

        assert code == 1
        assert _path_results(report, "bench")["['info']['flag']"]["status"] == "missing"

    def test_dtype_change_fails_as_changed(self, tmp_path: Path) -> None:
        """Equal values stored under a different dtype fail, because the dtype is part of the contract."""
        widened = {**BASE, "['observation']": BASE["['observation']"].astype(np.float64)}
        _write_capture(tmp_path / "a", {"bench": BASE})
        _write_capture(tmp_path / "b", {"bench": widened})

        code, report = _compare(tmp_path / "a", tmp_path / "b", tmp_path)

        assert code == 1
        assert _path_results(report, "bench")["['observation']"]["status"] == "changed"

    def test_added_path_passes_and_is_listed_separately(self, tmp_path: Path) -> None:
        """A path only in AFTER does not fail the comparison and is reported as added."""
        extended = {**BASE, "['reward']": np.array([0.5, 0.25])}
        _write_capture(tmp_path / "a", {"bench": BASE})
        _write_capture(tmp_path / "b", {"bench": extended})

        code, report = _compare(tmp_path / "a", tmp_path / "b", tmp_path)

        rows = report["benchmarks"]
        assert code == 0
        assert rows[0]["added"] == ["['reward']"]


class TestBenchmarkErrors:
    def test_benchmark_error_in_after_fails_with_its_message(self, tmp_path: Path) -> None:
        """A benchmark that fails in AFTER is reported with the exception text and fails the run."""
        _write_capture(tmp_path / "a", {"bench": BASE})
        _write_capture(tmp_path / "b", {"bench": "ValueError: boom"})

        code, report = _compare(tmp_path / "a", tmp_path / "b", tmp_path)

        assert code == 1
        assert report["benchmarks"][0]["error"] == "AFTER: ValueError: boom"

    def test_benchmark_error_in_before_fails_the_run(self, tmp_path: Path) -> None:
        """A BEFORE benchmark with no reference trajectories cannot establish equality, so the run fails."""
        _write_capture(tmp_path / "a", {"bench": "RuntimeError: no reference"})
        _write_capture(tmp_path / "b", {"bench": BASE})

        code, report = _compare(tmp_path / "a", tmp_path / "b", tmp_path)

        assert code == 1
        assert report["benchmarks"][0]["error"] == "BEFORE: RuntimeError: no reference"
