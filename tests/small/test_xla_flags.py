from research_cli.xla_flags import cpu_xla_flags


class TestCpuXlaFlags:
    def test_unset_xla_flags_become_the_fast_min_max_flag_alone(self) -> None:
        """With no inherited XLA_FLAGS, the result is exactly the CPU min/max flag."""
        assert cpu_xla_flags(None) == "--xla_cpu_enable_fast_min_max=true"
        assert cpu_xla_flags("") == "--xla_cpu_enable_fast_min_max=true"

    def test_existing_flags_are_kept_and_the_fast_min_max_flag_is_appended(self) -> None:
        """Flags already set are preserved in order, with the CPU min/max flag added after them."""
        assert cpu_xla_flags("--xla_dump_to=/tmp/dump --xla_gpu_enable_latency_hiding_scheduler=true") == (
            "--xla_dump_to=/tmp/dump --xla_gpu_enable_latency_hiding_scheduler=true --xla_cpu_enable_fast_min_max=true"
        )

    def test_an_explicit_fast_min_max_setting_is_left_as_the_user_wrote_it(self) -> None:
        """A user's own value for the flag is respected, neither overridden nor duplicated."""
        assert cpu_xla_flags("--xla_cpu_enable_fast_min_max=false --xla_dump_to=/tmp/d") == (
            "--xla_cpu_enable_fast_min_max=false --xla_dump_to=/tmp/d"
        )

    def test_applying_the_flag_twice_adds_it_once(self) -> None:
        """Repeated launches that re-read XLA_FLAGS never accumulate copies of the flag."""
        once = cpu_xla_flags("--xla_dump_to=/tmp/dump")

        assert cpu_xla_flags(once) == once
        assert once.count("--xla_cpu_enable_fast_min_max") == 1
