import jax
import jax.numpy as jnp
import pytest
from process_control.conservation.composition import totals
from process_control.units.asm1 import ASM1State
from process_control.units.asm1_composition import asm1_composition
from process_control.units.asm1_parameters import ASM1Params


class TestASM1Composition:
    def test_totals_reproduce_each_bsm1_effluent_quality(self):
        """Every matrix column reproduces the published BSM1 quality formula.

        The state has nonzero organic, particulate, oxygen and nitrogen components.
        """
        params = ASM1Params(f_p=0.12, i_xb=0.09, i_xp=0.07)
        state = ASM1State.create(
            s_i=30.0,
            s_s=0.889,
            x_i=4.39,
            x_s=0.188,
            x_bh=9.78,
            x_ba=0.573,
            x_p=1.73,
            s_o=0.491,
            s_no=10.4,
            s_nh=1.73,
            s_nd=0.688,
            x_nd=0.0135,
            s_alk=4.13,
        )
        components = jnp.stack(jax.tree.leaves(state))

        cod = state.s_i + state.s_s + state.x_i + state.x_s + state.x_bh + state.x_ba + state.x_p
        tkn = (
            state.s_nh
            + state.s_nd
            + state.x_nd
            + params.i_xb * (state.x_bh + state.x_ba)
            + params.i_xp * (state.x_p + state.x_i)
        )
        n_tot = tkn + state.s_no
        tss = 0.75 * (state.x_i + state.x_s + state.x_bh + state.x_ba + state.x_p)
        bod5 = 0.25 * (state.s_s + state.x_s + (1.0 - params.f_p) * (state.x_bh + state.x_ba))
        qualities = totals(components, asm1_composition(params))

        assert float(qualities[0]) == pytest.approx(float(cod))
        assert float(qualities[1]) == pytest.approx(float(tkn))
        assert float(qualities[2]) == pytest.approx(float(n_tot))
        assert float(qualities[3]) == pytest.approx(float(tss))
        assert float(qualities[4]) == pytest.approx(float(bod5))
        assert jnp.array_equal(qualities[5:], jnp.array([state.s_nh, state.s_no]))
