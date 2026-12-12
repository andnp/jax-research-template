import jax.numpy as jnp
from process_control.units.asmg1.composition import asmg1_composition, asmg1_conservation_composition
from process_control.units.asmg1.parameters import ASMG1Params
from process_control.units.asmg1.schema import ASMG1_SCHEMA


def test_quality_columns_use_bsm1_order_and_asmg1_nitrogen_species():
    """
    Guo (2014), Table 4.2 and App. F p. 191; H&G (2008a) Table 2; Alex et al. (2008), Sec. 6; 91/271/EEC Annex I Table 2 n.2.
    """
    matrix = asmg1_composition(ASMG1Params())

    assert matrix.shape == (len(ASMG1_SCHEMA.names), 7)
    assert jnp.allclose(matrix[:, 0], jnp.array([0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0]))
    assert jnp.allclose(matrix[:, 1], jnp.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0.06, 0, 0.086, 0.086, 0.086, 0.06, 1]))
    assert jnp.allclose(matrix[:, 2], jnp.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0.06, 0, 0.086, 0.086, 0.086, 0.06, 1]))
    assert jnp.allclose(
        matrix[:, 3], jnp.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0])
    )
    assert jnp.allclose(matrix[:, 4], jnp.array([0, 0.25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.25, 0.23, 0.23, 0.23, 0, 0]))
    assert jnp.allclose(matrix[:, 5], jnp.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]))
    assert jnp.allclose(matrix[:, 6], jnp.array([0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]))


def test_conservation_weights_correct_oxidized_nitrogen_cod_and_alkalinity_charge():
    """
    Guo (2014), Appendix F, p. 191, supplies the COD/N/charge matrix with the audited COD and P6 corrections.
    """
    matrix = asmg1_conservation_composition(ASMG1Params())

    assert matrix.shape == (len(ASMG1_SCHEMA.names), 3)
    assert jnp.allclose(matrix[4:9, 0], jnp.array([-64 / 14, -48 / 14, -40 / 14, -32 / 14, -24 / 14]))
    assert jnp.allclose(matrix[3:9, 1], jnp.ones(6))
    assert matrix[3, 2] == 1 / 14
    assert matrix[4, 2] == -1 / 14
    assert matrix[11, 1] == ASMG1Params().i_n_xp
    assert matrix[10, 2] == -1.0
