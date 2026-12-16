"""Parallel local experiment runs: one worker subprocess per batch of pending runs, within a thread and memory budget.

The supervisor process only syncs, plans and reads the database; it never initialises a JAX backend.
It plans each worker's batch, owned by itself, when it admits the worker, and fails a worker's executions
that are still live when the worker exits nonzero or the supervisor stops.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import FrameType
from typing import Literal

from experiment_definition.db import DatabaseManager, RunBatch
from experiment_definition.ownership import OwnerState, local_owner, local_owner_state
from experiment_definition.records import ExecutionArtifactRow
from experiment_definition.status import ExecutionStatus
from research_runner.runner import format_duration
from research_runner.runtime_model import RuntimeModel, fit_runtime_model
from research_runner.simulate import (
    Objective,
    PendingJob,
    Projection,
    Strategy,
    best_projection,
    candidate_strategies,
    simulate,
)
from research_runner.types import ChunkedTrain, ExperimentSpec

from research_cli.devices import Device
from research_cli.estimate import pending_jobs, read_host_observations
from research_cli.parallel_policy import (
    Admission,
    MemInfo,
    RunningWorker,
    admit_worker,
    parse_meminfo,
    parse_vm_rss,
    worker_projection,
    worker_threads,
)
from research_cli.probing import unmeasured
from research_cli.reclaim import reclaim_dead

SUPERVISOR_PID_ENV = "RESEARCH_SUPERVISOR_PID"
SUPERVISOR_OWNER_ENV = "RESEARCH_SUPERVISOR_OWNER"
WORKER_WRAPPED_ENV = "RESEARCH_WORKER_WRAPPED"
GPU_LAUNCHER_ENV = "RESEARCH_GPU_LAUNCHER"
GPU_LAUNCHER = Path(__file__).resolve().parents[3] / "scripts" / "rocm-run.sh"
GIB = 2**30

_PR_SET_PDEATHSIG = 1
_TICK_SECONDS = 1.0
_TERMINATE_GRACE_SECONDS = 10.0
TRUST_LIMIT = 1.5


@dataclass(frozen=True)
class PendingGroup:
    key: str
    pending_runs: int


def pending_groups(batches: Sequence[RunBatch]) -> list[PendingGroup]:
    """One schedulable item per group holding all its pending runs, largest first; ties keep listing order."""
    runs_by_key: dict[str, int] = {}
    for batch in batches:
        runs_by_key[batch.group_key] = runs_by_key.get(batch.group_key, 0) + len(batch.run_ids)
    return sorted((PendingGroup(key, runs) for key, runs in runs_by_key.items()), key=_most_pending_first)


def requeue(waiting: Sequence[PendingGroup], group: PendingGroup) -> list[PendingGroup]:
    """The waiting groups with a batch's runs put back: added to the waiting group of its key, or appended."""
    if not any(item.key == group.key for item in waiting):
        return [*waiting, group]
    return [
        PendingGroup(item.key, item.pending_runs + group.pending_runs) if item.key == group.key else item
        for item in waiting
    ]


def waiting_batches(groups: Sequence[PendingGroup], width: int | None) -> int:
    """Batches left if each group is cut into batches of at most width runs; one per group when width is None."""
    if width is None:
        return len(groups)
    return sum(math.ceil(group.pending_runs / width) for group in groups)


def next_group(groups: Sequence[PendingGroup]) -> PendingGroup:
    """The group with the most pending runs; the first of them on ties."""
    return min(groups, key=_most_pending_first)


def _most_pending_first(group: PendingGroup) -> int:
    return -group.pending_runs


def next_device(gpu_enabled: bool, gpu_running: bool, cpu_enabled: bool) -> Device | None:
    """The slot the next worker takes: the GPU when enabled and idle, else a CPU when enabled, else None."""
    if gpu_enabled and not gpu_running:
        return "gpu"
    return "cpu" if cpu_enabled else None


SupervisorStrategy = Literal["pull", "auto"]


@dataclass(frozen=True)
class SupervisorSettings:
    spec_file: Path
    spec_name: str
    results_root: str | None
    budget: int
    cores_per_worker: int | None
    max_runs: int | None
    worker_memory_bytes: int
    memory_reserve_bytes: int
    only_clauses: Mapping[str, str] | None
    cpu: bool
    gpu: bool
    gpu_max_runs: int | None
    strategy: SupervisorStrategy
    probe_chunks: int
    objective: Objective


@dataclass(frozen=True)
class _Worker:
    group: PendingGroup
    threads: int
    process: subprocess.Popen[bytes]
    execution_ids: list[int]
    device: Device


class _StopRequest:
    def __init__(self) -> None:
        self.signal: int | None = None
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, self._request)

    def _request(self, signum: int, _frame: FrameType | None) -> None:
        self.signal = signum


def die_with_supervisor() -> None:
    """Make a worker receive SIGTERM when the supervisor that started it dies, even by SIGKILL."""
    supervisor_pid = os.environ.get(SUPERVISOR_PID_ENV)
    if supervisor_pid is None:
        return
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    # A supervisor that died before prctl took effect never signals; its orphan has been reparented.
    guard = worker_guard(os.getppid(), int(supervisor_pid), os.environ.get(WORKER_WRAPPED_ENV) == "1")
    if guard == "orphaned":
        raise SystemExit("supervisor exited before this worker started")
    if guard == "watch":
        owner = os.environ.get(SUPERVISOR_OWNER_ENV)
        if owner is None:
            raise SystemExit("wrapped worker has no supervisor owner to watch")
        # The wrapper, not the supervisor, is the parent, so the parent-death signal cannot cover it.
        threading.Thread(target=_stop_when_owner_dies, args=(owner,), daemon=True).start()


def worker_guard(parent_pid: int, supervisor_pid: int, wrapped: bool) -> Literal["direct", "watch", "orphaned"]:
    """How a worker notices its supervisor dying: a direct child needs nothing more, a wrapped one must watch."""
    if parent_pid == supervisor_pid:
        return "direct"
    return "watch" if wrapped else "orphaned"


def _stop_when_owner_dies(owner: str) -> None:
    while local_owner_state(owner) is OwnerState.ALIVE:
        time.sleep(_TICK_SECONDS)
    os.kill(os.getpid(), signal.SIGTERM)


def supervise(experiment_spec: ExperimentSpec, settings: SupervisorSettings) -> int:
    """Run the spec's pending runs in worker processes, one batch each; the exit code is nonzero if any failed."""
    if not settings.cpu and not settings.gpu:
        raise ValueError("supervisor needs a cpu slot, a gpu slot, or both")
    experiment_id = _prepare(experiment_spec, settings)
    with DatabaseManager(experiment_spec.db_path) as database:
        batches = database.list_unsatisfied_run_batches(experiment_id, only=settings.only_clauses)
        jobs = _auto_jobs(database, experiment_spec, batches) if settings.strategy == "auto" else None
    if jobs is not None:
        _probe_unmeasured(experiment_spec, settings, jobs)
        settings = _choose_strategy(settings, jobs)
    return _Supervisor(experiment_spec, settings, experiment_id).run(pending_groups(batches))


def _auto_jobs(
    database: DatabaseManager, experiment_spec: ExperimentSpec, batches: Sequence[RunBatch]
) -> dict[str, PendingJob]:
    train = experiment_spec.train
    if not isinstance(train, ChunkedTrain):
        raise ValueError("--strategy auto needs a chunked train: a probe times the first chunks of a run")
    return pending_jobs(database, experiment_spec, train, batches)


def _probe_unmeasured(experiment_spec: ExperimentSpec, settings: SupervisorSettings, jobs: Mapping[str, PendingJob]) -> None:
    devices: list[Device] = []
    if settings.cpu:
        devices.append("cpu")
    if settings.gpu:
        devices.append("gpu")
    model = fit_runtime_model(read_host_observations(os.environ))
    probes = unmeasured(model, jobs, devices)
    _log(f"supervisor: probing {len(probes)} (group, device) pair(s)")
    run_probes(experiment_spec, settings, jobs, probes)


@dataclass(frozen=True)
class _Probe:
    group: str
    device: Device
    process: subprocess.Popen[bytes]


def run_probes(
    experiment_spec: ExperimentSpec,
    settings: SupervisorSettings,
    jobs: Mapping[str, PendingJob],
    probes: Sequence[tuple[str, Device]],
) -> None:
    """Run one probe per pair: GPU probes one at a time, beside CPU probes sharing the thread budget."""
    stop = _StopRequest()
    owner = local_owner()
    gpu_waiting = [probe for probe in probes if probe[1] == "gpu"]
    cpu_waiting = [probe for probe in probes if probe[1] == "cpu"]
    running: list[_Probe] = []
    while (gpu_waiting or cpu_waiting or running) and stop.signal is None:
        for probe in [probe for probe in running if probe.process.poll() is not None]:
            running.remove(probe)
            _log_probe_exit(probe)
        if gpu_waiting and not _device_busy(running, "gpu"):
            group, device = gpu_waiting.pop(0)
            started = _start_probe(experiment_spec, settings, jobs, group, device, owner)
            if started is not None:
                running.append(started)
        cpu_capacity = settings.budget - (1 if _device_busy(running, "gpu") else 0)
        while cpu_waiting and _device_count(running, "cpu") < cpu_capacity:
            group, device = cpu_waiting.pop(0)
            started = _start_probe(experiment_spec, settings, jobs, group, device, owner)
            if started is not None:
                running.append(started)
        time.sleep(_TICK_SECONDS)

    if stop.signal is not None:
        _log(f"supervisor: received {signal.Signals(stop.signal).name}, stopping {len(running)} probe(s)")
        _terminate_processes([probe.process for probe in running])
        raise SystemExit(128 + stop.signal)


def _start_probe(
    experiment_spec: ExperimentSpec,
    settings: SupervisorSettings,
    jobs: Mapping[str, PendingJob],
    group: str,
    device: Device,
    owner: str,
) -> _Probe | None:
    runs = jobs[group].runs
    if device == "gpu":
        width = runs
    else:
        width = min(runs, settings.max_runs or experiment_spec.max_runs_per_batch or runs)
    command = _launch_prefix(device) + [
        "-m", "research_cli.main", "experiment", "probe", str(settings.spec_file.resolve()),
        "--spec", settings.spec_name, "--group", group, "--width", str(width),
        "--chunks", str(settings.probe_chunks), "--device", device,
    ]
    if settings.results_root is not None:
        command += ["--results-root", settings.results_root]
    try:
        process = subprocess.Popen(command, env=_worker_env(device, 1, owner), process_group=0)
    except OSError as error:
        _log(f"probe start failed group={group} device={device}: {error}", err=True)
        return None
    _log(f"probe start group={group} device={device} width={width} pid={process.pid}")
    return _Probe(group, device, process)


def _log_probe_exit(probe: _Probe) -> None:
    returncode = probe.process.returncode
    _log(
        f"probe exit group={probe.group} device={probe.device} status={_describe_exit(returncode)}",
        err=returncode != 0,
    )


def _device_busy(running: Sequence[_Probe], device: Device) -> bool:
    return _device_count(running, device) > 0


def _device_count(running: Sequence[_Probe], device: Device) -> int:
    return sum(probe.device == device for probe in running)


def _choose_strategy(settings: SupervisorSettings, jobs: Mapping[str, PendingJob]) -> SupervisorSettings:
    """The settings of the strategy the refitted model projects best, or the given settings when it is not trusted."""
    if not jobs:
        return settings
    model = fit_runtime_model(read_host_observations(os.environ))
    candidates = [
        strategy
        for strategy in candidate_strategies(settings.budget, gpu=settings.gpu)
        if strategy.cpu_workers == 0 or settings.cpu
    ]
    pending = list(jobs.values())
    projections = [simulate(model, pending, strategy) for strategy in candidates]
    for strategy, projection in zip(candidates, projections, strict=True):
        _log(f"supervisor: candidate {strategy.label}: {_describe_projection(projection)}")
    best = best_projection([projection for projection in projections if projection is not None], settings.objective)
    if best is None:
        _log("supervisor: runtime model not trusted (no candidate could be projected); pulling with the given settings")
        return settings
    problem = _model_problem(model, best.strategy)
    if problem is not None:
        _log(f"supervisor: runtime model not trusted ({problem}); pulling with the given settings")
        return settings
    _log(f"supervisor: strategy {best.strategy.label} (objective {settings.objective})")
    return apply_strategy(settings, best.strategy, max(job.runs for job in pending))


def apply_strategy(settings: SupervisorSettings, strategy: Strategy, largest_group: int) -> SupervisorSettings:
    """The settings that run a strategy: its slots and thread budget, one thread per CPU worker, and its widths."""
    return replace(
        settings,
        gpu=strategy.gpu,
        cpu=strategy.cpu_workers > 0,
        budget=strategy.cpu_workers + (1 if strategy.gpu else 0),
        cores_per_worker=1,
        # A None width means the whole group here, while max_runs=None would mean the spec's batch width.
        max_runs=largest_group if strategy.cpu_width is None else strategy.cpu_width,
        gpu_max_runs=strategy.gpu_width,
    )


def _describe_projection(projection: Projection | None) -> str:
    if projection is None:
        return "unmeasured"
    borrowed = ", borrowed" if projection.borrowed else ""
    return f"finish {format_duration(projection.finish_seconds)}, cpu core-h {projection.cpu_core_seconds / 3600:.1f}{borrowed}"


def _model_problem(model: RuntimeModel, strategy: Strategy) -> str | None:
    """Why the model's error is too large to trust for a device the strategy uses, or None when it is trusted."""
    devices: list[str] = []
    if strategy.cpu_workers:
        devices.append("cpu")
    if strategy.gpu:
        devices.append("gpu")
    for device in devices:
        error = model.typical_error(device)
        if error is None:
            return f"{device} has no error estimate"
        if error > TRUST_LIMIT:
            return f"{device} ×{error:.2f} typical error, above {TRUST_LIMIT}"
    return None


def _prepare(experiment_spec: ExperimentSpec, settings: SupervisorSettings) -> int:
    experiment_spec.db_path.parent.mkdir(parents=True, exist_ok=True)
    experiment_spec.sync(experiment_spec.db_path)
    with DatabaseManager(experiment_spec.db_path) as database:
        database.initialize()
        experiment = database.get_experiment(experiment_spec.experiment.name)
        if experiment is None:
            raise RuntimeError(f"Experiment {experiment_spec.experiment.name!r} was not synced.")
        _log(reclaim_dead(database, experiment.id))
    return experiment.id


def _launch_prefix(device: Device) -> list[str]:
    if device == "gpu":
        return [os.environ.get(GPU_LAUNCHER_ENV, str(GPU_LAUNCHER)), "python"]
    return [sys.executable]


def _worker_env(device: Device, threads: int, owner: str) -> dict[str, str]:
    env = dict(os.environ)
    if device == "gpu":
        env.pop("JAX_PLATFORMS", None)
        env[WORKER_WRAPPED_ENV] = "1"
    else:
        env["JAX_PLATFORMS"] = "cpu"
    env["NPROC"] = str(threads)
    env[SUPERVISOR_PID_ENV] = str(os.getpid())
    env[SUPERVISOR_OWNER_ENV] = owner
    return env


class _Supervisor:
    def __init__(self, experiment_spec: ExperimentSpec, settings: SupervisorSettings, experiment_id: int) -> None:
        self._db_path = experiment_spec.db_path
        self._executions_root = experiment_spec.executions_root
        self._max_runs_per_batch = settings.max_runs if settings.max_runs is not None else experiment_spec.max_runs_per_batch
        self._owner = local_owner()
        self._settings = settings
        self._experiment_id = experiment_id
        self._running: list[_Worker] = []
        self._waiting: list[PendingGroup] = []
        self._gpu_open = True
        self._failed = 0
        self._waiting_on_others = False
        self._projection = self._read_projection()

    def run(self, groups: list[PendingGroup]) -> int:
        gpu_slot = "on" if self._settings.gpu else "off"
        cpu_slots = "on" if self._settings.cpu else "off"
        _log(
            f"supervisor: {len(groups)} group(s), {sum(g.pending_runs for g in groups)} pending run(s), "
            f"budget {self._settings.budget}, gpu slot {gpu_slot}, cpu slots {cpu_slots}"
        )
        self._waiting = list(groups)
        stop = _StopRequest()
        reserve = self._settings.memory_reserve_bytes

        while (self._waiting or self._running) and stop.signal is None:
            admission = self._admit(reserve)
            if admission is Admission.IMPOSSIBLE:
                return 1
            if not self._reap() and admission is not Admission.ADMIT:
                time.sleep(_TICK_SECONDS)

        if stop.signal is not None:
            _log(f"supervisor: received {signal.Signals(stop.signal).name}, stopping {len(self._running)} worker(s)")
            self._terminate()
            return 128 + stop.signal
        _log(f"supervisor: done, {self._failed} worker(s) failed")
        return 1 if self._failed else 0

    def _admit(self, reserve: int) -> Admission | None:
        """Start a worker for the next waiting group if threads and memory allow; None when no slot or thread budget is free."""
        gpu_running = any(worker.device == "gpu" for worker in self._running)
        device = next_device(
            self._settings.gpu and self._gpu_open and bool(self._waiting), gpu_running, self._settings.cpu
        )
        if device is None:
            return None
        running_threads = [worker.threads for worker in self._running]
        if device == "gpu":
            threads = worker_threads(self._settings.budget, running_threads, 1, fixed=1)
        else:
            threads = worker_threads(
                self._settings.budget,
                running_threads,
                waiting_batches(self._waiting, self._max_runs_per_batch),
                fixed=self._settings.cores_per_worker,
            )
        if threads is None:
            return None
        memory = _read_meminfo()
        running = [RunningWorker(self._projection, _rss_bytes(worker)) for worker in self._running]
        admission = admit_worker(memory, reserve, self._projection, running)
        if admission is Admission.IMPOSSIBLE:
            _log(
                f"error: a worker is projected to need {self._projection / GIB:.2f} GiB but the machine has only "
                f"{memory.total_bytes / GIB:.2f} GiB with {reserve / GIB:.2f} GiB reserved",
                err=True,
            )
        if admission is Admission.WAIT and not self._running and not self._waiting_on_others:
            _log(
                f"supervisor: waiting for memory other jobs hold: {self._projection / GIB:.2f} GiB projected, "
                f"{memory.available_bytes / GIB:.2f} GiB available with {reserve / GIB:.2f} GiB reserved"
            )
        self._waiting_on_others = admission is Admission.WAIT and not self._running
        if admission is Admission.ADMIT:
            worker = self._start(device, threads)
            if worker is not None:
                self._running.append(worker)
        return admission

    def _start(self, device: Device, threads: int) -> _Worker | None:
        settings = self._settings
        group = next_group(self._waiting)
        position = self._waiting.index(group)
        max_runs = settings.gpu_max_runs if device == "gpu" else self._max_runs_per_batch
        with DatabaseManager(self._db_path) as database:
            planned = database.plan_next_execution_batch(
                self._experiment_id,
                self._executions_root,
                max_runs_per_batch=max_runs,
                only=settings.only_clauses,
                group=group.key,
                owner=self._owner,
            )
        if planned is None:
            del self._waiting[position]
            _log(f"worker skip group={group.key}: nothing left to plan")
            return None
        batch_runs = len(planned.run_ids)
        remaining = group.pending_runs - batch_runs
        if remaining > 0:
            self._waiting[position] = PendingGroup(group.key, remaining)
        else:
            del self._waiting[position]
        execution_ids = [planned.execution_id]

        command = self._command(device, execution_ids)
        # The worker sets its own parent-death signal at startup, which avoids a preexec_fn in a
        # process whose imported libraries may already run threads.
        try:
            process = subprocess.Popen(command, env=_worker_env(device, threads, self._owner), process_group=0)
        except OSError as error:
            _log(f"worker start failed group={group.key}: {error}; {self._fail(execution_ids)}", err=True)
            if device == "gpu":
                self._replan_on_cpu(PendingGroup(group.key, batch_runs), f"failed to start: {error}")
            else:
                self._failed += 1
            return None
        _log(f"worker start group={group.key} pending={batch_runs} nproc={threads} pid={process.pid} device={device}")
        return _Worker(PendingGroup(group.key, batch_runs), threads, process, execution_ids, device)

    def _command(self, device: Device, execution_ids: list[int]) -> list[str]:
        settings = self._settings
        command = _launch_prefix(device) + [
            "-m", "research_cli.main", "experiment", "execute-batch",
            "--spec-file", str(settings.spec_file.resolve()), "--spec", settings.spec_name,
        ]
        if settings.results_root is not None:
            command += ["--results-root", settings.results_root]
        for execution_id in execution_ids:
            command += ["--execution-id", str(execution_id)]
        if device == "gpu":
            command += ["--device", "gpu"]
        return command

    def _reap(self) -> bool:
        finished = [worker for worker in self._running if worker.process.poll() is not None]
        for worker in finished:
            self._running.remove(worker)
            self._finish(worker, replan=True)
        if finished:
            self._projection = self._read_projection()
        return bool(finished)

    def _terminate(self) -> None:
        _terminate_processes([worker.process for worker in self._running])
        for worker in self._running:
            self._finish(worker, replan=False)
        self._running.clear()

    def _finish(self, worker: _Worker, *, replan: bool) -> None:
        returncode = worker.process.returncode
        line = (
            f"worker exit group={worker.group.key} pending={worker.group.pending_runs} "
            f"nproc={worker.threads} pid={worker.process.pid} status={_describe_exit(returncode)}"
        )
        if returncode == 0:
            _log(f"{line} device={worker.device}")
            return
        line += f" {self._fail(worker.execution_ids)}"
        _log(f"{line} device={worker.device}")
        if replan and worker.device == "gpu":
            self._replan_on_cpu(worker.group, f"failed (status {_describe_exit(returncode)})")
        else:
            self._failed += 1

    def _replan_on_cpu(self, batch: PendingGroup, cause: str) -> None:
        self._gpu_open = False
        if not self._settings.cpu:
            pending = batch.pending_runs + sum(group.pending_runs for group in self._waiting)
            _log(f"supervisor: gpu worker {cause}; gpu slot closed and no cpu slots, {pending} run(s) left pending")
            self._failed += 1
            self._waiting = []
            return
        self._waiting = requeue(self._waiting, batch)
        _log(f"supervisor: gpu worker {cause}; gpu slot closed, replanning {batch.pending_runs} run(s) on cpu")

    def _fail(self, execution_ids: list[int]) -> str:
        with DatabaseManager(self._db_path) as database:
            failed = database.fail_executions(execution_ids)
        return f"failed_executions={failed}"

    def _read_projection(self) -> int:
        with DatabaseManager(self._db_path) as database:
            executions = database.find_executions_for_experiment(self._experiment_id)
            artifacts = [
                database.get_execution_artifacts(execution.id)
                for execution in executions
                if execution.status == ExecutionStatus.COMPLETED
            ]
        peaks = [peak for peak in map(_reported_peak_rss, artifacts) if peak is not None]
        return worker_projection(peaks, self._settings.worker_memory_bytes)


def _reported_peak_rss(artifacts: ExecutionArtifactRow | None) -> int | None:
    if artifacts is None or artifacts.metadata_json is None:
        return None
    metadata = json.loads(artifacts.metadata_json)
    runtime = metadata.get("runtime") if isinstance(metadata, dict) else None
    peak = runtime.get("peak_rss_bytes") if isinstance(runtime, dict) else None
    return peak if isinstance(peak, int) else None


def _read_meminfo() -> MemInfo:
    return parse_meminfo(Path("/proc/meminfo").read_bytes())


def _rss_bytes(worker: _Worker) -> int:
    try:
        return parse_vm_rss(Path(f"/proc/{worker.process.pid}/status").read_bytes())
    except FileNotFoundError:
        return 0


def _terminate_processes(processes: Sequence[subprocess.Popen[bytes]]) -> None:
    for process in processes:
        _signal_group(process, signal.SIGTERM)
    deadline = time.monotonic() + _TERMINATE_GRACE_SECONDS
    for process in processes:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            _signal_group(process, signal.SIGKILL)
            process.wait()


def _signal_group(process: subprocess.Popen[bytes], signum: signal.Signals) -> None:
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass


def _describe_exit(returncode: int) -> str:
    return f"signal {signal.Signals(-returncode).name}" if returncode < 0 else str(returncode)


def _log(message: str, *, err: bool = False) -> None:
    print(message, file=sys.stderr if err else sys.stdout, flush=True)
