from experiment_definition.db import RunBatch
from research_cli.supervisor import PendingGroup, next_group, pending_groups, waiting_batches


def _batch(group_key: str, runs: int) -> RunBatch:
    return RunBatch(None, None, None, {}, None, list(range(runs)), group_key)


class TestPendingGroups:
    def test_batches_of_one_group_merge_into_one_item(self) -> None:
        """All pending runs of a group form one schedulable item, however many batches list them."""
        assert pending_groups([_batch("a", 2), _batch("a", 2), _batch("a", 1)]) == [PendingGroup("a", 5)]

    def test_most_pending_group_starts_first(self) -> None:
        """Groups are ordered by descending pending runs, keeping listing order for ties."""
        batches = [_batch("small", 1), _batch("tie-1", 2), _batch("big", 3), _batch("tie-2", 2)]
        assert [group.key for group in pending_groups(batches)] == ["big", "tie-1", "tie-2", "small"]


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
