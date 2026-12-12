import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_control.controllers.loop_mode import LoopModeCodes

CODES = LoopModeCodes(remote=32, local=16, manual=(8, 4))


class TestSetpoint:
    def test_each_loop_follows_its_remote_or_local_setpoint(self):
        """Remote loops take the remote setpoint; local and manual loops keep their local one."""
        modes = jnp.array([32, 16, 8])
        selected = jax.jit(CODES.setpoint)(modes, jnp.array([9.5, 720.0, 25.0]), jnp.array([9.7, 680.0, 17.0]))
        assert jnp.allclose(selected, jnp.array([9.5, 680.0, 17.0]))


class TestManual:
    def test_only_manual_codes_hold_the_output(self):
        """Manual codes mark a held output; setpoint-following codes do not."""
        assert CODES.is_manual(jnp.array([32, 16, 8, 4])).tolist() == [False, False, True, True]

    def test_without_manual_codes_nothing_is_manual(self):
        """A loop with no manual codes always follows a setpoint."""
        assert not bool(LoopModeCodes(remote=32, local=16).is_manual(jnp.array(8)))


class TestValidation:
    def test_unknown_logged_codes_are_rejected(self):
        """A replay carrying a code outside the mapping cannot be interpreted."""
        with pytest.raises(ValueError, match=r"unknown loop mode codes \[2\]"):
            CODES.check(np.array([32, 16, 2]))

    def test_codes_must_be_distinct(self):
        """One code cannot mean two modes."""
        with pytest.raises(ValueError, match="distinct"):
            LoopModeCodes(remote=32, local=32)
