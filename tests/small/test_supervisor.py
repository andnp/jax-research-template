from experiment_definition.db import RunBatch
from research_cli.supervisor import (
    PendingGroup,
    next_device,
    next_group,
    pending_groups,
    requeue,
    waiting_batches,
    worker_guard,
)


def _batch(group_key: str, runs: int) -> RunBatch:
    return RunBatch(None, None, None, {}, None, list(range(runs)), group_key)


class TestNextDevice:
    def test_idle_gpu_takes_the_slot_when_enabled(self) -> None:
        """With the GPU enabled and idle, the next worker is a GPU worker."""
        assert next_device(gpu_enabled=True, gpu_running=False, cpu_enabled=True) == "gpu"

    def test_busy_gpu_leaves_the_slot_to_cpu(self) -> None:
        """While a GPU worker runs, the next worker is a CPU worker."""
        assert next_device(gpu_enabled=True, gpu_running=True, cpu_enabled=True) == "cpu"

    def test_disabled_gpu_never_takes_a_slot(self) -> None:
        """Without a GPU slot every worker is a CPU worker."""
        assert next_device(gpu_enabled=False, gpu_running=False, cpu_enabled=True) == "cpu"

    def test_busy_gpu_without_cpu_slots_leaves_nothing_to_start(self) -> None:
        """A GPU-only supervisor with its GPU busy has no slot free, so nothing starts."""
        assert next_device(gpu_enabled=True, gpu_running=True, cpu_enabled=False) is None

    def test_cpu_only_takes_every_slot(self) -> None:
        """Without a GPU slot the CPU slots take every worker."""
        assert next_device(gpu_enabled=False, gpu_running=False, cpu_enabled=True) == "cpu"

    def test_no_slots_starts_nothing(self) -> None:
        """With neither GPU nor CPU slots enabled there is no device for any worker."""
        assert next_device(gpu_enabled=False, gpu_running=False, cpu_enabled=False) is None


class TestPendingGroups:
    def test_batches_of_one_group_merge_into_one_item(self) -> None:
        """All pending runs of a group form one schedulable item, however many batches list them."""
        assert pending_groups([_batch("a", 2), _batch("a", 2), _batch("a", 1)]) == [PendingGroup("a", 5)]

    def test_most_pending_group_starts_first(self) -> None:
        """Groups are ordered by descending pending runs, keeping listing order for ties."""
        batches = [_batch("small", 1), _batch("tie-1", 2), _batch("big", 3), _batch("tie-2", 2)]
        assert [group.key for group in pending_groups(batches)] == ["big", "tie-1", "tie-2", "small"]


class TestRequeue:
    def test_runs_join_the_waiting_group_with_the_same_key(self) -> None:
        """A requeued batch adds its runs to the waiting group of the same key."""
        assert requeue([PendingGroup("a", 3), PendingGroup("b", 1)], PendingGroup("a", 2)) == [
            PendingGroup("a", 5),
            PendingGroup("b", 1),
        ]

    def test_key_not_waiting_is_appended_as_a_new_group(self) -> None:
        """A requeued batch whose group is no longer waiting is appended as a group of its own."""
        assert requeue([PendingGroup("a", 3)], PendingGroup("b", 2)) == [PendingGroup("a", 3), PendingGroup("b", 2)]

    def test_requeue_into_an_empty_list_holds_just_the_batch(self) -> None:
        """With nothing waiting, the requeued batch is the only waiting group."""
        assert requeue([], PendingGroup("a", 2)) == [PendingGroup("a", 2)]

    def test_other_groups_are_left_untouched(self) -> None:
        """Groups whose key differs from the requeued batch keep their pending runs and order."""
        groups = [PendingGroup("x", 4), PendingGroup("a", 1), PendingGroup("y", 2)]
        assert requeue(groups, PendingGroup("a", 1)) == [PendingGroup("x", 4), PendingGroup("a", 2), PendingGroup("y", 2)]


class TestWaitingBatches:
    def test_one_batch_per_group_when_width_is_unbounded(self) -> None:
        """Without a width cap each group is a single batch, whatever its size."""
        assert waiting_batches([PendingGroup("a", 5), PendingGroup("b", 1)], None) == 2

    def test_group_divides_evenly_into_width(self) -> None:
        """A group whose runs are a multiple of the width is cut into exact batches."""
        assert waiting_batches([PendingGroup("a", 4), PendingGroup("b", 2)], 2) == 3

    def test_group_with_remainder_needs_a_final_short_batch(self) -> None:
        """A group whose runs leave a remainder needs one more batch for the leftover runs."""
        assert waiting_batches([PendingGroup("a", 5)], 2) == 3


class TestNextGroup:
    def test_group_with_most_pending_runs_is_picked(self) -> None:
        """The group with the most pending runs is claimed next, regardless of position."""
        assert next_group([PendingGroup("a", 1), PendingGroup("b", 3), PendingGroup("c", 2)]) == PendingGroup("b", 3)

    def test_first_group_wins_a_tie(self) -> None:
        """Among equally large groups, the one listed first is claimed next."""
        assert next_group([PendingGroup("a", 2), PendingGroup("b", 2)]) == PendingGroup("a", 2)


class TestWorkerGuard:
    def test_direct_child_of_the_supervisor_needs_no_watch(self) -> None:
        """A worker whose parent is the supervisor is stopped by the parent-death signal alone."""
        assert worker_guard(parent_pid=10, supervisor_pid=10, wrapped=False) == "direct"

    def test_wrapping_does_not_change_a_direct_child(self) -> None:
        """A worker launched directly stays direct even if the wrapped flag is set."""
        assert worker_guard(parent_pid=10, supervisor_pid=10, wrapped=True) == "direct"

    def test_unwrapped_worker_under_another_parent_is_orphaned(self) -> None:
        """Without a wrapper, a worker whose parent is not the supervisor has been orphaned and must exit."""
        assert worker_guard(parent_pid=11, supervisor_pid=10, wrapped=False) == "orphaned"

    def test_wrapped_worker_under_another_parent_is_watched(self) -> None:
        """A wrapper is the parent of a wrapped worker, so the worker must watch the supervisor itself."""
        assert worker_guard(parent_pid=11, supervisor_pid=10, wrapped=True) == "watch"
