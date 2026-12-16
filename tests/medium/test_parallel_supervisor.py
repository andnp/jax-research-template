"""End-to-end tests of `research experiment run --workers` on a toy spec with three groups.

The supervisor runs as a real subprocess, because process groups, signals and the parent-death
signal are the behavior under test.
"""

from __future__ import annotations

import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pytest
from experiment_definition.db import DatabaseManager
from research_runner.observations import current_host, current_jax_version, read_observations

_DEADLINE_SECONDS = 180.0
_BUDGET = 4
_WORKER_START = re.compile(r"worker start group=\S+ pending=\d+ nproc=\d+ pid=(\d+)")


def _write_spec(tmp_path: Path) -> Path:
    spec_file = tmp_path / "toy_spec.py"
    spec_file.write_text(
        textwrap.dedent(f"""\
            import os
            import signal
            import time
            from dataclasses import dataclass
            from pathlib import Path

            from experiment_definition.component import Component, ComponentType
            from experiment_definition.experiment import Experiment
            from research_runner.registry import spec
            from research_runner.types import ExperimentSpec


            @dataclass(frozen=True)
            class Toy:
                learning_rate: float = 0.1


            def train(config: Toy, key):
                # Runs while the batch is traced, so a Python side effect happens once per batch.
                marker = Path(os.environ.get("TOY_KILL_MARKER", "{tmp_path}/unused"))
                if str(config.learning_rate) == os.environ.get("TOY_KILL_LR") and not marker.exists():
                    marker.touch()
                    os.kill(os.getpid(), signal.SIGKILL)
                time.sleep(float(os.environ["TOY_SLEEP"]))
                return None, {{}}


            @spec
            def toy() -> ExperimentSpec:
                experiment = Experiment("toy")
                with experiment.for_component(Component(name="algo", path=Path("algo.py"), type=ComponentType.ALGO)):
                    experiment.add_parameter("learning_rate", [0.1, 0.2, 0.3])
                with experiment.for_component(Component(name="env", path=Path("env.py"), type=ComponentType.ENV)):
                    pass
                experiment.add_parameter("seed", [0, 1])
                return ExperimentSpec(
                    experiment, config=Toy(), train=train, results_root=Path("{tmp_path}/results"), capture_git=False
                )
        """),
    )
    return spec_file


def _write_chunked_spec(tmp_path: Path, name: str, seeds: tuple[int, ...]) -> Path:
    spec_file = tmp_path / name
    spec_file.write_text(
        textwrap.dedent(f"""\
            from dataclasses import dataclass
            from pathlib import Path

            import jax.numpy as jnp
            from experiment_definition.component import Component, ComponentType
            from experiment_definition.experiment import Experiment
            from research_runner.registry import spec
            from research_runner.types import ChunkedTrain, ExperimentSpec


            @dataclass(frozen=True)
            class Toy:
                learning_rate: float = 0.1


            def _start(config: Toy, key):
                return jnp.zeros((), jnp.float32)


            def _advance(config: Toy, state, first_step):
                return state, {{}}


            def _steps(config: Toy) -> int:
                return 4


            @spec
            def toy() -> ExperimentSpec:
                experiment = Experiment("toy")
                with experiment.for_component(Component(name="algo", path=Path("algo.py"), type=ComponentType.ALGO)):
                    experiment.add_parameter("learning_rate", [0.1, 0.2, 0.3])
                with experiment.for_component(Component(name="env", path=Path("env.py"), type=ComponentType.ENV)):
                    pass
                experiment.add_parameter("seed", {list(seeds)!r})
                return ExperimentSpec(
                    experiment,
                    config=Toy(),
                    train=ChunkedTrain(start=_start, advance=_advance, steps=_steps, chunk=2),
                    results_root=Path("{tmp_path}/results"),
                    capture_git=False,
                )
        """),
    )
    return spec_file


@dataclass
class _Supervisor:
    process: subprocess.Popen[bytes]
    log: Path

    def output(self) -> str:
        return self.log.read_text()

    def worker_pids(self) -> list[int]:
        return [int(pid) for pid in _WORKER_START.findall(self.output())]

    def wait(self) -> int:
        return self.process.wait(timeout=_DEADLINE_SECONDS)


@dataclass(frozen=True)
class _Execution:
    status: str
    run_ids: list[int]
    start_time: str | None
    end_time: str | None
    metadata: dict[str, object]


@pytest.fixture
def launch(tmp_path: Path) -> Iterator[Callable[..., _Supervisor]]:
    launched: list[_Supervisor] = []
    toy_spec = _write_spec(tmp_path)

    def start(
        *,
        sleep: float,
        budget: int = _BUDGET,
        worker_memory: str = "0.01",
        max_runs: int | None = None,
        extra: Sequence[str] = (),
        spec_file: Path | None = None,
        **toy_env: str,
    ) -> _Supervisor:
        log = tmp_path / f"supervisor-{len(launched)}.log"
        env = {**os.environ, "TOY_SLEEP": str(sleep), **toy_env}
        command = [
            sys.executable, "-m", "research_cli.main", "experiment", "run", str(toy_spec if spec_file is None else spec_file),
            "--workers", str(budget), "--worker-memory", worker_memory, "--memory-reserve", "0",
        ]
        if max_runs is not None:
            command += ["--max-runs", str(max_runs)]
        command += extra
        with log.open("wb") as handle:
            process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, env=env)
        supervisor = _Supervisor(process, log)
        launched.append(supervisor)
        return supervisor

    yield start
    for supervisor in launched:
        if supervisor.process.poll() is None:
            supervisor.process.kill()
            supervisor.process.wait()


def _wait_until(condition: Callable[[], bool], what: str, timeout: float = _DEADLINE_SECONDS) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.05)


def _alive(pid: int) -> bool:
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except FileNotFoundError:
        return False
    return "\nState:\tZ" not in status


def _executions(tmp_path: Path) -> list[_Execution]:
    db_path = tmp_path / "results" / "experiments.sqlite"
    if not db_path.exists():
        return []
    with DatabaseManager(db_path) as database:
        try:
            experiment = database.get_experiment("toy")
        except sqlite3.OperationalError:
            return []  # the supervisor is still creating the schema
        if experiment is None:
            return []
        executions: list[_Execution] = []
        for row in database.list_executions(experiment.id):
            artifacts = database.get_execution_artifacts(row.id)
            metadata = json.loads(artifacts.metadata_json) if artifacts and artifacts.metadata_json else {}
            run_ids = [run.id for run in database.list_execution_runs(row.id)]
            executions.append(_Execution(row.status, run_ids, row.start_time, row.end_time, metadata))
    return executions


def _completed_runs(tmp_path: Path) -> set[int]:
    return {run for e in _executions(tmp_path) if e.status == "COMPLETED" for run in e.run_ids}


def _running_count(tmp_path: Path) -> int:
    return sum(e.status == "RUNNING" for e in _executions(tmp_path))


def _runtime(execution: _Execution) -> dict[str, object]:
    runtime = execution.metadata["runtime"]
    assert isinstance(runtime, dict)
    return runtime


def _peak_concurrent_nproc(executions: list[_Execution]) -> int:
    intervals = [
        (datetime.fromisoformat(str(e.start_time)), datetime.fromisoformat(str(e.end_time)), int(str(_runtime(e)["nproc"])))
        for e in executions
    ]
    return max(sum(nproc for start, end, nproc in intervals if start <= instant <= end) for instant, _, _ in intervals)


class TestCompletion:
    def test_every_run_completes_within_the_thread_budget(self, launch: Callable[..., _Supervisor], tmp_path: Path) -> None:
        """All three groups run at once, each worker sees its NPROC, and concurrent NPROC never exceeds W.

        W = 4 over three groups spreads to 2, 1 and 1 threads.
        """
        supervisor = launch(sleep=1.0)

        assert supervisor.wait() == 0, supervisor.output()

        executions = _executions(tmp_path)
        assert [e.status for e in executions] == ["COMPLETED"] * 3
        assert len(_completed_runs(tmp_path)) == 6
        assert sorted(int(str(_runtime(e)["nproc"])) for e in executions) == [1, 1, 2]
        assert _peak_concurrent_nproc(executions) <= _BUDGET
        output = supervisor.output()
        assert output.count("worker start") == 3
        assert output.rindex("worker start") < output.index("worker exit"), output

    def test_max_runs_chunks_from_one_group_run_in_parallel(
        self, launch: Callable[..., _Supervisor], tmp_path: Path
    ) -> None:
        """A large static group fills workers with independent max-runs chunks."""
        supervisor = launch(sleep=1.0, max_runs=1)
        _wait_until(lambda: len(supervisor.worker_pids()) >= _BUDGET, "four chunk workers")

        assert supervisor.wait() == 0, supervisor.output()

        executions = _executions(tmp_path)
        assert len(executions) == 6
        assert all(execution.status == "COMPLETED" and len(execution.run_ids) == 1 for execution in executions)
        assert 1 < _peak_concurrent_nproc(executions) <= _BUDGET
        groups = re.findall(r"worker start group=(\S+)", supervisor.output())
        assert len(groups) == 6
        assert len(set(groups)) == 3


class TestShutdown:
    def test_sigterm_stops_every_worker_and_fails_their_executions(self, launch: Callable[..., _Supervisor], tmp_path: Path) -> None:
        """SIGTERM stops the workers through their process groups.

        Executions the supervisor planned for a terminated worker become FAILED, so a relaunch replans them.
        """
        supervisor = launch(sleep=600.0)
        _wait_until(lambda: _running_count(tmp_path) == 3, "three running executions")
        workers = supervisor.worker_pids()

        supervisor.process.send_signal(signal.SIGTERM)

        assert supervisor.wait() != 0
        _wait_until(lambda: not any(_alive(pid) for pid in workers), "every worker to exit")
        assert len(workers) == 3
        assert [e.status for e in _executions(tmp_path)] == ["FAILED"] * 3

    def test_sigkill_of_the_supervisor_leaves_no_worker(self, launch: Callable[..., _Supervisor], tmp_path: Path) -> None:
        """SIGKILL, which cannot be handled, stops the workers through the parent-death signal."""
        supervisor = launch(sleep=600.0)
        _wait_until(lambda: _running_count(tmp_path) == 3, "three running executions")
        workers = supervisor.worker_pids()

        supervisor.process.send_signal(signal.SIGKILL)

        assert supervisor.wait() != 0
        _wait_until(lambda: not any(_alive(pid) for pid in workers), "every worker to exit")
        assert len(workers) == 3

    def test_groups_not_yet_admitted_are_never_planned(self, launch: Callable[..., _Supervisor], tmp_path: Path) -> None:
        """With room for one worker, stopping the supervisor leaves one FAILED execution and nothing PENDING."""
        supervisor = launch(sleep=600.0, budget=1)
        _wait_until(lambda: _running_count(tmp_path) == 1, "one running execution")

        supervisor.process.send_signal(signal.SIGTERM)

        assert supervisor.wait() != 0
        assert [e.status for e in _executions(tmp_path)] == ["FAILED"]


class TestAdmission:
    def test_an_impossible_admission_exits_without_planning_anything(
        self, launch: Callable[..., _Supervisor], tmp_path: Path
    ) -> None:
        """A worker that can never fit in memory fails the launch before any execution is planned."""
        supervisor = launch(sleep=0.1, worker_memory="1000000")

        assert supervisor.wait() == 1, supervisor.output()
        assert _executions(tmp_path) == []
        assert "worker start" not in supervisor.output()


class TestWorkerDeath:
    def test_a_killed_worker_fails_its_execution_and_a_relaunch_completes(
        self, launch: Callable[..., _Supervisor], tmp_path: Path
    ) -> None:
        """A worker that dies by SIGKILL mid-batch fails the sweep with its execution FAILED, and a relaunch finishes its runs."""
        supervisor = launch(sleep=0.1, TOY_KILL_LR="0.2", TOY_KILL_MARKER=str(tmp_path / "killed"))

        assert supervisor.wait() != 0
        statuses = sorted(e.status for e in _executions(tmp_path))
        assert statuses == ["COMPLETED", "COMPLETED", "FAILED"], supervisor.output()
        assert "status=signal SIGKILL" in supervisor.output()

        relaunch = launch(sleep=0.1)

        assert relaunch.wait() == 0, relaunch.output()
        assert len(_completed_runs(tmp_path)) == 6

    def test_a_killed_worker_fails_only_its_chunk(
        self, launch: Callable[..., _Supervisor], tmp_path: Path
    ) -> None:
        """A worker owns one max-runs chunk, so its failure does not fail sibling chunks."""
        supervisor = launch(sleep=0.1, max_runs=1, TOY_KILL_LR="0.2", TOY_KILL_MARKER=str(tmp_path / "killed"))

        assert supervisor.wait() != 0
        statuses = sorted(e.status for e in _executions(tmp_path))
        assert statuses == ["COMPLETED"] * 5 + ["FAILED"], supervisor.output()

        relaunch = launch(sleep=0.1, max_runs=1)

        assert relaunch.wait() == 0, relaunch.output()
        assert len(_completed_runs(tmp_path)) == 6


_WORKER_CODE = textwrap.dedent("""\
    import os
    import time
    from pathlib import Path

    from research_cli.supervisor import die_with_supervisor

    die_with_supervisor()
    Path(os.environ["WORKER_PID_FILE"]).write_text(str(os.getpid()))
    time.sleep(600)
""")

# The stand-in supervisor starts its worker through bash without exec, so bash stays between them as in a real wrapper.
_STAND_IN_SUPERVISOR = textwrap.dedent("""\
    import os
    import subprocess
    import sys
    import time

    from experiment_definition.ownership import local_owner

    env = {
        **os.environ,
        "RESEARCH_SUPERVISOR_PID": str(os.getpid()),
        "RESEARCH_SUPERVISOR_OWNER": local_owner(),
        "RESEARCH_WORKER_WRAPPED": "1",
    }
    subprocess.Popen(["bash", "-c", '"$@"; exit $?', "_", sys.executable, "-c", sys.argv[1]], env=env)
    time.sleep(600)
""")


class TestWrappedWorkerWatchdog:
    def test_wrapped_worker_stops_when_its_supervisor_is_sigkilled(self, tmp_path: Path) -> None:
        """A wrapped worker is not covered by the parent-death signal, so it watches its supervisor and stops once it dies."""
        pid_file = tmp_path / "worker.pid"
        supervisor = subprocess.Popen(
            [sys.executable, "-c", _STAND_IN_SUPERVISOR, _WORKER_CODE],
            env={**os.environ, "WORKER_PID_FILE": str(pid_file)},
        )
        try:
            _wait_until(lambda: pid_file.exists() and pid_file.read_text() != "", "the wrapped worker to start", timeout=10.0)
            worker = int(pid_file.read_text())
            time.sleep(2.0)
            assert _alive(worker), "the watchdog stopped the worker while its supervisor was alive"

            supervisor.send_signal(signal.SIGKILL)
            supervisor.wait(timeout=10.0)

            _wait_until(lambda: not _alive(worker), "the wrapped worker to stop", timeout=10.0)
        finally:
            if supervisor.poll() is None:
                supervisor.kill()
                supervisor.wait()
            if pid_file.exists() and pid_file.read_text() and _alive(int(pid_file.read_text())):
                os.kill(int(pid_file.read_text()), signal.SIGKILL)

    def test_wrapped_worker_without_the_wrapped_flag_exits_as_an_orphan(self, tmp_path: Path) -> None:
        """A worker whose parent is not the supervisor exits at startup when it is not marked as wrapped."""
        pid_file = tmp_path / "worker.pid"
        env = {**os.environ, "RESEARCH_SUPERVISOR_PID": str(os.getpid()), "WORKER_PID_FILE": str(pid_file)}
        env.pop("RESEARCH_WORKER_WRAPPED", None)

        result = subprocess.run(
            ["bash", "-c", '"$@"; exit $?', "_", sys.executable, "-c", _WORKER_CODE], env=env, timeout=10.0, check=False
        )

        assert result.returncode != 0
        assert not pid_file.exists()


_TWO_DEVICES = ("--devices", "cpu,gpu", "--gpu-max-runs", "1")
_WORKER_DEVICE = re.compile(r"worker start .* device=(cpu|gpu)\b")


def _launcher(tmp_path: Path, script: str) -> str:
    path = tmp_path / "gpu-launcher"
    path.write_text(script)
    path.chmod(0o755)
    return str(path)


class TestTwoDevices:
    def test_gpu_and_cpu_workers_share_the_sweep(self, launch: Callable[..., _Supervisor], tmp_path: Path) -> None:
        """A GPU worker runs beside CPU workers, and together they complete every run of the sweep."""
        launcher = _launcher(tmp_path, f'#!/usr/bin/env bash\nshift\n"{sys.executable}" "$@"; exit $?\n')
        supervisor = launch(sleep=1.0, budget=3, max_runs=1, extra=_TWO_DEVICES, RESEARCH_GPU_LAUNCHER=launcher)

        assert supervisor.wait() == 0, supervisor.output()

        assert len(_completed_runs(tmp_path)) == 6
        devices = _WORKER_DEVICE.findall(supervisor.output())
        assert "gpu" in devices
        assert "cpu" in devices

    def test_failing_gpu_falls_back_to_cpu(self, launch: Callable[..., _Supervisor], tmp_path: Path) -> None:
        """A GPU worker that exits nonzero closes the GPU slot, and its runs finish on the CPU without a nonzero exit."""
        launcher = _launcher(tmp_path, "#!/usr/bin/env bash\nexit 3\n")
        supervisor = launch(sleep=0.1, budget=3, max_runs=1, extra=_TWO_DEVICES, RESEARCH_GPU_LAUNCHER=launcher)

        assert supervisor.wait() == 0, supervisor.output()

        assert len(_completed_runs(tmp_path)) == 6
        assert "gpu slot closed" in supervisor.output()
        assert _WORKER_DEVICE.findall(supervisor.output()).count("gpu") == 1

    def test_missing_gpu_launcher_falls_back_to_cpu(self, launch: Callable[..., _Supervisor], tmp_path: Path) -> None:
        """A GPU launcher that does not exist fails to start, which closes the GPU slot and finishes the runs on the CPU."""
        supervisor = launch(
            sleep=0.1,
            budget=3,
            max_runs=1,
            extra=_TWO_DEVICES,
            RESEARCH_GPU_LAUNCHER=str(tmp_path / "no-such-launcher"),
        )

        assert supervisor.wait() == 0, supervisor.output()

        assert len(_completed_runs(tmp_path)) == 6
        assert "gpu slot closed" in supervisor.output()


class TestAutoStrategy:
    def test_probes_each_unmeasured_group_on_cpu_then_completes_every_run(
        self, launch: Callable[..., _Supervisor], tmp_path: Path
    ) -> None:
        """With nothing measured, each group gets one CPU probe, the probes are recorded, and every run still completes."""
        runtime_db = tmp_path / "runtime.sqlite"
        spec = _write_chunked_spec(tmp_path, "chunked.py", seeds=(0, 1))
        supervisor = launch(sleep=0.0, spec_file=spec, extra=("--strategy", "auto"), RESEARCH_RUNTIME_DB=str(runtime_db))

        assert supervisor.wait() == 0, supervisor.output()

        output = supervisor.output()
        assert "supervisor: probing 3 (group, device) pair(s)" in output
        probed = re.findall(r"probe start group=(\S+) device=cpu", output)
        exited = re.findall(r"probe exit group=(\S+) device=cpu status=0", output)
        assert len(set(probed)) == 3
        assert sorted(exited) == sorted(probed)
        assert len(_completed_runs(tmp_path)) == 6
        observations = read_observations(runtime_db, host=current_host(), jax_version=current_jax_version())
        probe_jobs = {observation.job for observation in observations if observation.probe}
        assert len(probe_jobs) == 3
        assert {observation.job for observation in observations if not observation.probe} == probe_jobs

    def test_a_job_measured_on_this_host_is_not_probed_again(self, launch: Callable[..., _Supervisor], tmp_path: Path) -> None:
        """A later sweep that adds a seed reuses the host's measurements, so it probes nothing and completes its new runs."""
        runtime_db = tmp_path / "runtime.sqlite"
        first = launch(
            sleep=0.0,
            spec_file=_write_chunked_spec(tmp_path, "chunked.py", seeds=(0, 1)),
            extra=("--strategy", "auto"),
            RESEARCH_RUNTIME_DB=str(runtime_db),
        )
        assert first.wait() == 0, first.output()

        second = launch(
            sleep=0.0,
            spec_file=_write_chunked_spec(tmp_path, "chunked_more.py", seeds=(0, 1, 2)),
            extra=("--strategy", "auto"),
            RESEARCH_RUNTIME_DB=str(runtime_db),
        )

        assert second.wait() == 0, second.output()
        assert "supervisor: probing 0 (group, device) pair(s)" in second.output()
        assert "probe start" not in second.output()
        assert len(_completed_runs(tmp_path)) == 9

    def test_auto_refuses_a_plain_train_before_starting_any_worker(self, launch: Callable[..., _Supervisor]) -> None:
        """A plain train cannot be probed, so auto exits nonzero, names the cause, and starts no worker."""
        supervisor = launch(sleep=0.0, extra=("--strategy", "auto"))

        assert supervisor.wait() != 0
        assert "needs a chunked train" in supervisor.output()
        assert supervisor.worker_pids() == []

    def test_auto_logs_every_candidate_then_the_strategy_it_runs_or_why_it_pulls(
        self, launch: Callable[..., _Supervisor], tmp_path: Path
    ) -> None:
        """Each CPU candidate is projected on one line, then either one chosen strategy runs or the model's distrust is named."""
        runtime_db = tmp_path / "runtime.sqlite"
        spec = _write_chunked_spec(tmp_path, "chunked.py", seeds=(0, 1))
        supervisor = launch(sleep=0.0, spec_file=spec, extra=("--strategy", "auto"), RESEARCH_RUNTIME_DB=str(runtime_db))

        assert supervisor.wait() == 0, supervisor.output()

        output = supervisor.output()
        assert output.count("supervisor: candidate cpu") == 4
        assert ("supervisor: strategy " in output) != ("runtime model not trusted" in output)
        assert len(_completed_runs(tmp_path)) == 6
